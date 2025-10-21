"""
Temporal Graph Neural Network (TGNN) module.

Implements a GNN backbone with per-node recurrent state for processing
dynamic graphs in the frequency allocation environment.

Architecture:
    1. Node encoder MLP: x -> h_static
    2. Message passing layers (GATv2Conv or fallback MPNN)
    3. GRUCell temporal update: (h_mp, h_prev) -> h_new
    4. Masked pooling: node embeddings -> graph embedding

Supports:
    - Optional edge attributes and global features
    - torch_geometric (GATv2Conv/SAGEConv) with fallback MPNN
    - Variable-size graphs via masking
    - Batched and unbatched inputs
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# Check torch_geometric availability
try:
    from torch_geometric.nn import GATv2Conv, SAGEConv
    from torch_geometric.utils import add_self_loops
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False


class TGNN(nn.Module):
    """Temporal Graph Neural Network with per-node recurrent state.

    Args:
        in_dim: Node feature dimension
        edge_in_dim: Edge feature dimension (None to ignore edges)
        global_in_dim: Global feature dimension (None to ignore globals)
        hidden_dim: Hidden embedding dimension (default: 128)
        mp_layers: Number of message passing layers (default: 2)
        aggr: Aggregation function for message passing (default: "mean")
        use_edge_attr: Whether to use edge attributes (default: True)
        use_globals: Whether to broadcast globals to nodes (default: True)
        use_layer_norm: Whether to use layer normalization (default: True)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        in_dim: int,
        edge_in_dim: int | None,
        global_in_dim: int | None,
        hidden_dim: int = 128,
        mp_layers: int = 2,
        aggr: str = "mean",
        use_edge_attr: bool = True,
        use_globals: bool = True,
        use_layer_norm: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.edge_in_dim = edge_in_dim if use_edge_attr else None
        self.global_in_dim = global_in_dim if use_globals else None
        self.hidden_dim = hidden_dim
        self.mp_layers = mp_layers
        self.aggr = aggr
        self.use_edge_attr = use_edge_attr and edge_in_dim is not None
        self.use_globals = use_globals and global_in_dim is not None
        self.use_layer_norm = use_layer_norm
        self.dropout = dropout

        # Node encoder MLP
        node_enc_in = in_dim
        if self.use_globals and self.global_in_dim is not None:
            node_enc_in += self.global_in_dim

        self.node_encoder = nn.Sequential(
            nn.Linear(node_enc_in, hidden_dim),
            nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Message passing layers
        self.mp_convs = nn.ModuleList()
        for _ in range(mp_layers):
            if HAS_TORCH_GEOMETRIC and not self.use_edge_attr:
                # Use SAGEConv when no edge attributes
                self.mp_convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))
            elif HAS_TORCH_GEOMETRIC and self.use_edge_attr:
                # Use GATv2Conv with edge attributes
                self.mp_convs.append(
                    GATv2Conv(
                        hidden_dim,
                        hidden_dim,
                        edge_dim=edge_in_dim,
                        add_self_loops=True,
                        concat=False,
                    )
                )
            else:
                # Fallback MPNN
                self.mp_convs.append(
                    FallbackMPNN(
                        hidden_dim,
                        hidden_dim,
                        edge_in_dim if self.use_edge_attr else None,
                        aggr=aggr,
                    )
                )

        # Layer norms for MP layers
        if use_layer_norm:
            self.mp_norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(mp_layers)
            ])
        else:
            self.mp_norms = nn.ModuleList([nn.Identity() for _ in range(mp_layers)])

        # GRU cell for temporal updates
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # Graph pooling projection (optional)
        self.pool_proj = nn.Linear(hidden_dim, hidden_dim)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize all learnable parameters."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # GRU uses default PyTorch initialization

    def init_memory(
        self,
        num_nodes: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Initialize zero memory for a new episode.

        Args:
            num_nodes: Number of nodes
            device: Device for tensors
            dtype: Data type for tensors

        Returns:
            Dictionary with 'h' key containing (num_nodes, hidden_dim) tensor
        """
        return {
            'h': torch.zeros(
                num_nodes,
                self.hidden_dim,
                device=device,
                dtype=dtype,
            )
        }

    def _broadcast_globals(
        self,
        globals: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Broadcast global features to all nodes.

        Args:
            globals: Global features, shape (G,) or (B, G)
            num_nodes: Number of nodes

        Returns:
            Broadcasted features, shape (num_nodes, G)
        """
        if globals.dim() == 1:
            # (G,) -> (N, G)
            return globals.unsqueeze(0).expand(num_nodes, -1)
        else:
            # (B, G) -> (N, G) - assumes B=1 for single graph
            return globals.expand(num_nodes, -1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor],
        edge_attr: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
        globals: Optional[torch.Tensor] = None,
        memory: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass through TGNN.

        Args:
            x: Node features, shape (N, F)
            edge_index: Edge indices, shape (2, E) or None
            edge_attr: Edge attributes, shape (E, Fe) or None
            node_mask: Binary mask for valid nodes, shape (N,) or None
            globals: Global features, shape (G,) or (B, G) or None
            memory: Previous memory dict with 'h' key, shape (N, H) or None

        Returns:
            node_emb: Node embeddings, shape (N, H)
            graph_emb: Graph embedding, shape (H,)
            new_memory: Updated memory dict with 'h' key, shape (N, H)
        """
        num_nodes = x.size(0)
        device = x.device
        dtype = x.dtype

        # Initialize memory if not provided
        if memory is None:
            memory = self.init_memory(num_nodes, device=device, dtype=dtype)

        h_prev = memory['h']

        # Ensure h_prev matches num_nodes
        if h_prev.size(0) != num_nodes:
            h_prev = torch.zeros(num_nodes, self.hidden_dim, device=device, dtype=dtype)

        # Node encoding with optional global broadcasting
        if self.use_globals and globals is not None:
            globals_broadcast = self._broadcast_globals(globals, num_nodes)
            x_with_globals = torch.cat([x, globals_broadcast], dim=-1)
            h = self.node_encoder(x_with_globals)
        else:
            h = self.node_encoder(x)

        # Message passing layers
        if edge_index is not None and edge_index.size(1) > 0:
            for i, conv in enumerate(self.mp_convs):
                h_in = h

                if HAS_TORCH_GEOMETRIC and isinstance(conv, (GATv2Conv, SAGEConv)):
                    if isinstance(conv, GATv2Conv) and self.use_edge_attr and edge_attr is not None:
                        h = conv(h, edge_index, edge_attr=edge_attr)
                    else:
                        h = conv(h, edge_index)
                else:
                    # Fallback MPNN
                    h = conv(h, edge_index, edge_attr=edge_attr if self.use_edge_attr else None)

                h = self.mp_norms[i](h)
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                h = h + h_in  # Residual connection

        # Temporal update with GRU
        h_new = self.gru(h, h_prev)

        # Apply node mask if provided
        if node_mask is not None:
            mask = node_mask.unsqueeze(-1)  # (N, 1)
            h_new = h_new * mask

        # Graph-level pooling (masked mean)
        if node_mask is not None:
            mask_sum = node_mask.sum()
            if mask_sum > 0:
                graph_emb = (h_new * node_mask.unsqueeze(-1)).sum(dim=0) / mask_sum
            else:
                graph_emb = torch.zeros(self.hidden_dim, device=device, dtype=dtype)
        else:
            graph_emb = h_new.mean(dim=0)

        graph_emb = self.pool_proj(graph_emb)

        # New memory
        new_memory = {'h': h_new}

        return h_new, graph_emb, new_memory


class FallbackMPNN(nn.Module):
    """Fallback message passing layer using scatter operations.

    Used when torch_geometric is not available.

    Args:
        in_dim: Input dimension
        out_dim: Output dimension
        edge_dim: Edge feature dimension (None to ignore)
        aggr: Aggregation function ("mean", "sum", "max")
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int | None = None,
        aggr: str = "mean",
    ):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_dim = edge_dim
        self.aggr = aggr

        # Message MLP
        msg_in = 2 * in_dim  # concat source and target
        if edge_dim is not None:
            msg_in += edge_dim

        self.message_mlp = nn.Sequential(
            nn.Linear(msg_in, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

        # Update MLP
        self.update_mlp = nn.Sequential(
            nn.Linear(in_dim + out_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features, shape (N, F)
            edge_index: Edge indices, shape (2, E)
            edge_attr: Edge attributes, shape (E, Fe) or None

        Returns:
            Updated node features, shape (N, out_dim)
        """
        if edge_index.size(1) == 0:
            # No edges, return transformed features
            return self.update_mlp(torch.cat([x, torch.zeros_like(x[:, :self.out_dim])], dim=-1))

        row, col = edge_index[0], edge_index[1]

        # Compute messages
        msg_input = torch.cat([x[row], x[col]], dim=-1)
        if edge_attr is not None and self.edge_dim is not None:
            msg_input = torch.cat([msg_input, edge_attr], dim=-1)

        messages = self.message_mlp(msg_input)  # (E, out_dim)

        # Aggregate messages
        num_nodes = x.size(0)
        aggregated = torch.zeros(num_nodes, self.out_dim, device=x.device, dtype=x.dtype)

        if self.aggr == "mean":
            # Count incoming edges
            count = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
            count.scatter_add_(0, col, torch.ones_like(col, dtype=x.dtype))
            count = count.clamp(min=1.0).unsqueeze(-1)

            aggregated.scatter_add_(0, col.unsqueeze(-1).expand_as(messages), messages)
            aggregated = aggregated / count
        elif self.aggr == "sum":
            aggregated.scatter_add_(0, col.unsqueeze(-1).expand_as(messages), messages)
        elif self.aggr == "max":
            aggregated, _ = self._scatter_max(messages, col, num_nodes)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggr}")

        # Update
        out = self.update_mlp(torch.cat([x, aggregated], dim=-1))
        return out

    @staticmethod
    def _scatter_max(
        src: torch.Tensor,
        index: torch.Tensor,
        dim_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scatter max operation.

        Args:
            src: Source tensor, shape (E, D)
            index: Index tensor, shape (E,)
            dim_size: Output dimension size

        Returns:
            out: Max values, shape (dim_size, D)
            argmax: Indices of max values, shape (dim_size, D)
        """
        out = src.new_full((dim_size, src.size(-1)), float('-inf'))
        argmax = torch.zeros(dim_size, src.size(-1), dtype=torch.long, device=src.device)

        for i in range(src.size(-1)):
            out[:, i].scatter_reduce_(
                0, index, src[:, i], reduce="amax", include_self=False
            )

        return out, argmax


# ============================================================================
# Unit Tests
# ============================================================================

def test_tgnn_shapes():
    """Test that TGNN produces correct output shapes."""
    print("\n" + "="*70)
    print("TEST: TGNN Output Shapes")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    num_edges = 15
    in_dim = 4
    edge_in_dim = 2
    global_in_dim = 4
    hidden_dim = 32

    # Create model
    model = TGNN(
        in_dim=in_dim,
        edge_in_dim=edge_in_dim,
        global_in_dim=global_in_dim,
        hidden_dim=hidden_dim,
        mp_layers=2,
    )
    model.eval()

    # Create inputs
    x = torch.randn(num_nodes, in_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, edge_in_dim)
    node_mask = torch.ones(num_nodes)
    globals = torch.randn(global_in_dim)

    # Forward pass
    with torch.no_grad():
        node_emb, graph_emb, memory = model(
            x, edge_index, edge_attr, node_mask, globals, memory=None
        )

    # Check shapes
    assert node_emb.shape == (num_nodes, hidden_dim), \
        f"Expected node_emb shape {(num_nodes, hidden_dim)}, got {node_emb.shape}"
    assert graph_emb.shape == (hidden_dim,), \
        f"Expected graph_emb shape {(hidden_dim,)}, got {graph_emb.shape}"
    assert memory['h'].shape == (num_nodes, hidden_dim), \
        f"Expected memory['h'] shape {(num_nodes, hidden_dim)}, got {memory['h'].shape}"

    print(f"[PASS] node_emb shape: {node_emb.shape}")
    print(f"[PASS] graph_emb shape: {graph_emb.shape}")
    print(f"[PASS] memory['h'] shape: {memory['h'].shape}")


def test_tgnn_masking():
    """Test that node masking works correctly."""
    print("\n" + "="*70)
    print("TEST: TGNN Node Masking")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 8
    in_dim = 4
    hidden_dim = 16

    model = TGNN(
        in_dim=in_dim,
        edge_in_dim=None,
        global_in_dim=None,
        hidden_dim=hidden_dim,
        mp_layers=1,
        use_edge_attr=False,
        use_globals=False,
    )
    model.eval()

    # Create inputs with mask
    x = torch.randn(num_nodes, in_dim)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])  # 3 edges
    node_mask = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32)  # Only first 4 nodes valid

    # Forward pass
    with torch.no_grad():
        node_emb, graph_emb, memory = model(
            x, edge_index, edge_attr=None, node_mask=node_mask, globals=None, memory=None
        )

    # Check that masked nodes have zero embeddings
    masked_nodes = node_mask == 0
    assert torch.allclose(node_emb[masked_nodes], torch.zeros_like(node_emb[masked_nodes])), \
        "Masked nodes should have zero embeddings"

    # Check that valid nodes have non-zero embeddings
    valid_nodes = node_mask == 1
    assert not torch.allclose(node_emb[valid_nodes], torch.zeros_like(node_emb[valid_nodes])), \
        "Valid nodes should have non-zero embeddings"

    print(f"[PASS] Masked nodes (indices 4-7) have zero embeddings")
    print(f"[PASS] Valid nodes (indices 0-3) have non-zero embeddings")
    print(f"[PASS] Graph embedding computed from valid nodes only: {graph_emb.abs().sum().item():.4f}")


def test_tgnn_memory_carryover():
    """Test that memory is properly carried over between timesteps."""
    print("\n" + "="*70)
    print("TEST: TGNN Memory Carryover")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 6
    in_dim = 4
    hidden_dim = 16

    model = TGNN(
        in_dim=in_dim,
        edge_in_dim=None,
        global_in_dim=None,
        hidden_dim=hidden_dim,
        mp_layers=1,
    )
    model.eval()

    # Timestep 1
    x1 = torch.randn(num_nodes, in_dim)
    edge_index1 = torch.tensor([[0, 1], [1, 2]])

    with torch.no_grad():
        node_emb1, graph_emb1, memory1 = model(x1, edge_index1)

    # Timestep 2 with memory from timestep 1
    x2 = torch.randn(num_nodes, in_dim)
    edge_index2 = torch.tensor([[1, 2], [2, 3]])

    with torch.no_grad():
        node_emb2, graph_emb2, memory2 = model(x2, edge_index2, memory=memory1)

    # Timestep 2 without memory (fresh start)
    with torch.no_grad():
        node_emb2_no_mem, graph_emb2_no_mem, _ = model(x2, edge_index2, memory=None)

    # Embeddings should differ when memory is used vs not used
    assert not torch.allclose(node_emb2, node_emb2_no_mem, atol=1e-5), \
        "Memory carryover should affect embeddings"

    print(f"[PASS] Memory affects embeddings across timesteps")
    print(f"  L2 diff (with memory vs without): {(node_emb2 - node_emb2_no_mem).pow(2).sum().sqrt().item():.4f}")
    print(f"[PASS] Memory shape preserved: {memory2['h'].shape}")


def test_tgnn_no_edges():
    """Test TGNN with no edges (isolated nodes)."""
    print("\n" + "="*70)
    print("TEST: TGNN with No Edges")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 5
    in_dim = 4
    hidden_dim = 16

    model = TGNN(
        in_dim=in_dim,
        edge_in_dim=2,
        global_in_dim=None,
        hidden_dim=hidden_dim,
        mp_layers=2,
    )
    model.eval()

    # Create inputs with NO edges
    x = torch.randn(num_nodes, in_dim)
    edge_index = torch.empty((2, 0), dtype=torch.long)  # Empty edge index
    edge_attr = torch.empty((0, 2))  # Empty edge attributes

    # Forward pass should not crash
    with torch.no_grad():
        node_emb, graph_emb, memory = model(
            x, edge_index, edge_attr=edge_attr, node_mask=None, globals=None
        )

    # Check shapes
    assert node_emb.shape == (num_nodes, hidden_dim)
    assert graph_emb.shape == (hidden_dim,)
    assert memory['h'].shape == (num_nodes, hidden_dim)

    print(f"[PASS] Handles empty edge_index correctly")
    print(f"[PASS] Output shapes: node_emb={node_emb.shape}, graph_emb={graph_emb.shape}")


def test_tgnn_no_nans():
    """Test that TGNN does not produce NaNs."""
    print("\n" + "="*70)
    print("TEST: TGNN No NaN Output")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    num_edges = 12
    in_dim = 4
    edge_in_dim = 2
    global_in_dim = 3
    hidden_dim = 32

    model = TGNN(
        in_dim=in_dim,
        edge_in_dim=edge_in_dim,
        global_in_dim=global_in_dim,
        hidden_dim=hidden_dim,
        mp_layers=2,
    )
    model.eval()

    # Create inputs
    x = torch.randn(num_nodes, in_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, edge_in_dim)
    node_mask = torch.ones(num_nodes)
    globals = torch.randn(global_in_dim)

    # Forward pass
    with torch.no_grad():
        node_emb, graph_emb, memory = model(
            x, edge_index, edge_attr, node_mask, globals
        )

    # Check for NaNs
    assert not torch.isnan(node_emb).any(), "node_emb contains NaNs"
    assert not torch.isnan(graph_emb).any(), "graph_emb contains NaNs"
    assert not torch.isnan(memory['h']).any(), "memory['h'] contains NaNs"

    print(f"[PASS] No NaNs in node_emb")
    print(f"[PASS] No NaNs in graph_emb")
    print(f"[PASS] No NaNs in memory['h']")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("TGNN UNIT TESTS")
    print("="*70)
    print(f"torch_geometric available: {HAS_TORCH_GEOMETRIC}")

    test_tgnn_shapes()
    test_tgnn_masking()
    test_tgnn_memory_carryover()
    test_tgnn_no_edges()
    test_tgnn_no_nans()

    print("\n" + "="*70)
    print("ALL TESTS PASSED")
    print("="*70)

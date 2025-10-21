"""
Policy and value heads for reinforcement learning on graphs.

Provides modular heads for:
    - Node selection (which node to recolor)
    - Color selection (which color to assign)
    - Value estimation (state-value function)

Supports two policy variants:
    A. Arrival-triggered: Given a specific node, predict color
    B. Budgeted recolor: Choose both node AND color jointly

All heads support proper masking to handle invalid actions.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeSelectorHead(nn.Module):
    """Head for selecting which node to recolor.

    Produces logits over all candidate nodes. Uses masking to handle
    variable-size graphs and invalid nodes.

    Args:
        hidden_dim: Node embedding dimension
        use_graph_context: Whether to condition on graph embedding (default: True)
    """

    def __init__(
        self,
        hidden_dim: int,
        use_graph_context: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.use_graph_context = use_graph_context

        # MLP for node scoring
        mlp_in = hidden_dim
        if use_graph_context:
            mlp_in += hidden_dim  # Concatenate graph embedding

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Scalar logit per node
        )

    def forward(
        self,
        node_emb: torch.Tensor,
        graph_emb: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute node selection logits.

        Args:
            node_emb: Node embeddings, shape (N, H)
            graph_emb: Graph embedding, shape (H,) or (B, H)
            node_mask: Binary mask for valid nodes, shape (N,) or None

        Returns:
            logits: Node selection logits, shape (N,)
                   Invalid nodes have -inf logits
        """
        num_nodes = node_emb.size(0)

        # Broadcast graph_emb to all nodes
        if graph_emb.dim() == 1:
            graph_emb_expanded = graph_emb.unsqueeze(0).expand(num_nodes, -1)  # (N, H)
        else:
            graph_emb_expanded = graph_emb.expand(num_nodes, -1)  # (N, H)

        # Concatenate node and graph embeddings if needed
        if self.use_graph_context:
            x = torch.cat([node_emb, graph_emb_expanded], dim=-1)  # (N, 2H)
        else:
            x = node_emb  # (N, H)

        # Compute logits
        logits = self.mlp(x).squeeze(-1)  # (N,)

        # Apply mask (set invalid nodes to -inf)
        if node_mask is not None:
            logits = logits.masked_fill(node_mask == 0, torch.finfo(logits.dtype).min)

        return logits


class ColorHead(nn.Module):
    """Head for selecting which color to assign to a node.

    Produces logits over all possible colors for a specific node.
    Uses feasibility masking to prevent invalid color assignments.

    Args:
        hidden_dim: Node embedding dimension
        num_colors: Maximum number of colors (k_max)
        use_graph_context: Whether to condition on graph embedding (default: True)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_colors: int,
        use_graph_context: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_colors = num_colors
        self.use_graph_context = use_graph_context

        # MLP for color scoring
        mlp_in = hidden_dim
        if use_graph_context:
            mlp_in += hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_colors),  # Logits for each color
        )

    def forward(
        self,
        node_emb: torch.Tensor,
        graph_emb: torch.Tensor,
        node_index: int,
        feas_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute color selection logits for a specific node.

        Args:
            node_emb: Node embeddings, shape (N, H)
            graph_emb: Graph embedding, shape (H,) or (B, H)
            node_index: Index of the node to color
            feas_mask: Feasibility mask, shape (N, K) or (K,)
                      1=feasible, 0=infeasible

        Returns:
            logits: Color logits for the selected node, shape (K,)
                   Infeasible colors have -inf logits
        """
        # Extract embedding for the specific node
        node_vec = node_emb[node_index]  # (H,)

        # Broadcast graph embedding
        if graph_emb.dim() == 1:
            graph_vec = graph_emb  # (H,)
        else:
            graph_vec = graph_emb.squeeze(0)  # (H,)

        # Concatenate if using graph context
        if self.use_graph_context:
            x = torch.cat([node_vec, graph_vec], dim=-1)  # (2H,)
        else:
            x = node_vec  # (H,)

        # Compute logits
        logits = self.mlp(x)  # (K,)

        # Extract mask for this node
        if feas_mask.dim() == 2:
            mask = feas_mask[node_index]  # (K,)
        else:
            mask = feas_mask  # (K,)

        # Apply mask (set infeasible colors to -inf)
        logits = logits.masked_fill(mask == 0, torch.finfo(logits.dtype).min)

        return logits


class ValueHead(nn.Module):
    """Head for estimating state value.

    Produces a scalar value estimate from graph embedding.

    Args:
        hidden_dim: Graph embedding dimension
    """

    def __init__(self, hidden_dim: int):
        super().__init__()

        self.hidden_dim = hidden_dim

        # MLP for value estimation
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Scalar value
        )

    def forward(self, graph_emb: torch.Tensor) -> torch.Tensor:
        """Compute state value.

        Args:
            graph_emb: Graph embedding, shape (H,) or (B, H)

        Returns:
            value: State value, shape () or (B,)
        """
        if graph_emb.dim() == 1:
            value = self.mlp(graph_emb).squeeze(-1)  # ()
        else:
            value = self.mlp(graph_emb).squeeze(-1)  # (B,)

        return value


class PolicyValue(nn.Module):
    """Combined policy and value network.

    Provides two policy variants:
        A. Arrival-triggered: Given a node, predict color
        B. Budgeted recolor: Choose both node AND color

    Args:
        hidden_dim: Embedding dimension from TGNN
        num_colors: Maximum number of colors (k_max)
        use_graph_context: Whether heads use graph embedding (default: True)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_colors: int,
        use_graph_context: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_colors = num_colors
        self.use_graph_context = use_graph_context

        # Initialize heads
        self.node_selector = NodeSelectorHead(hidden_dim, use_graph_context)
        self.color_head = ColorHead(hidden_dim, num_colors, use_graph_context)
        self.value_head = ValueHead(hidden_dim)

    def forward_variant_a(
        self,
        node_emb: torch.Tensor,
        graph_emb: torch.Tensor,
        node_index: int,
        feas_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Variant A: Arrival-triggered policy.

        Given a specific node (e.g., newly arrived), predict which color to assign.

        Args:
            node_emb: Node embeddings, shape (N, H)
            graph_emb: Graph embedding, shape (H,)
            node_index: Index of the node to color
            feas_mask: Feasibility mask for colors, shape (N, K) or (K,)

        Returns:
            color_logits: Logits over colors, shape (K,)
            value: State value, shape ()
        """
        # Color selection for given node
        color_logits = self.color_head(node_emb, graph_emb, node_index, feas_mask)

        # Value estimation
        value = self.value_head(graph_emb)

        return color_logits, value

    def forward_variant_b(
        self,
        node_emb: torch.Tensor,
        graph_emb: torch.Tensor,
        node_mask: Optional[torch.Tensor],
        feas_mask_per_node: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Variant B: Budgeted recolor policy.

        Choose which node to recolor AND which color to assign.

        Args:
            node_emb: Node embeddings, shape (N, H)
            graph_emb: Graph embedding, shape (H,)
            node_mask: Binary mask for valid nodes, shape (N,) or None
            feas_mask_per_node: Feasibility mask per node, shape (N, K)

        Returns:
            node_logits: Logits over nodes, shape (N,)
            color_logits_all: Logits over colors for each node, shape (N, K)
            value: State value, shape ()
        """
        num_nodes = node_emb.size(0)

        # Node selection
        node_logits = self.node_selector(node_emb, graph_emb, node_mask)

        # Color selection for ALL nodes
        # Broadcast graph embedding
        if graph_emb.dim() == 1:
            graph_emb_expanded = graph_emb.unsqueeze(0).expand(num_nodes, -1)  # (N, H)
        else:
            graph_emb_expanded = graph_emb.expand(num_nodes, -1)

        # Concatenate node and graph embeddings
        if self.use_graph_context:
            x = torch.cat([node_emb, graph_emb_expanded], dim=-1)  # (N, 2H)
        else:
            x = node_emb  # (N, H)

        # Compute color logits for all nodes
        color_logits_all = self.color_head.mlp(x)  # (N, K)

        # Apply feasibility mask
        color_logits_all = color_logits_all.masked_fill(
            feas_mask_per_node == 0,
            torch.finfo(color_logits_all.dtype).min
        )

        # Value estimation
        value = self.value_head(graph_emb)

        return node_logits, color_logits_all, value


# ============================================================================
# Unit Tests
# ============================================================================

def test_node_selector_head():
    """Test NodeSelectorHead output shapes and masking."""
    print("\n" + "="*70)
    print("TEST: NodeSelectorHead")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    hidden_dim = 32

    head = NodeSelectorHead(hidden_dim, use_graph_context=True)
    head.eval()

    # Create inputs
    node_emb = torch.randn(num_nodes, hidden_dim)
    graph_emb = torch.randn(hidden_dim)
    node_mask = torch.ones(num_nodes)
    node_mask[7:] = 0  # Mask last 3 nodes

    # Forward pass
    with torch.no_grad():
        logits = head(node_emb, graph_emb, node_mask)

    # Check shape
    assert logits.shape == (num_nodes,), f"Expected shape {(num_nodes,)}, got {logits.shape}"

    # Check masking
    assert torch.isinf(logits[7:]).all(), "Masked nodes should have -inf logits"
    assert not torch.isinf(logits[:7]).any(), "Valid nodes should not have -inf logits"

    print(f"[PASS] Output shape: {logits.shape}")
    print(f"[PASS] Masked nodes have -inf logits")
    print(f"[PASS] Valid nodes have finite logits")


def test_color_head():
    """Test ColorHead output shapes and masking."""
    print("\n" + "="*70)
    print("TEST: ColorHead")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 8
    hidden_dim = 32
    num_colors = 8

    head = ColorHead(hidden_dim, num_colors, use_graph_context=True)
    head.eval()

    # Create inputs
    node_emb = torch.randn(num_nodes, hidden_dim)
    graph_emb = torch.randn(hidden_dim)
    node_index = 3
    feas_mask = torch.ones(num_nodes, num_colors)
    feas_mask[node_index, 5:] = 0  # Colors 5-7 infeasible for node 3

    # Forward pass
    with torch.no_grad():
        logits = head(node_emb, graph_emb, node_index, feas_mask)

    # Check shape
    assert logits.shape == (num_colors,), f"Expected shape {(num_colors,)}, got {logits.shape}"

    # Check masking
    assert torch.isinf(logits[5:]).all(), "Infeasible colors should have -inf logits"
    assert not torch.isinf(logits[:5]).any(), "Feasible colors should not have -inf logits"

    print(f"[PASS] Output shape: {logits.shape}")
    print(f"[PASS] Infeasible colors have -inf logits")
    print(f"[PASS] Feasible colors have finite logits")


def test_value_head():
    """Test ValueHead output shape."""
    print("\n" + "="*70)
    print("TEST: ValueHead")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    hidden_dim = 32

    head = ValueHead(hidden_dim)
    head.eval()

    # Test with (H,) input
    graph_emb_unbatched = torch.randn(hidden_dim)
    with torch.no_grad():
        value_unbatched = head(graph_emb_unbatched)

    assert value_unbatched.shape == (), f"Expected scalar, got {value_unbatched.shape}"
    print(f"[PASS] Unbatched output shape: {value_unbatched.shape} (scalar)")

    # Test with (B, H) input
    batch_size = 4
    graph_emb_batched = torch.randn(batch_size, hidden_dim)
    with torch.no_grad():
        value_batched = head(graph_emb_batched)

    assert value_batched.shape == (batch_size,), f"Expected shape {(batch_size,)}, got {value_batched.shape}"
    print(f"[PASS] Batched output shape: {value_batched.shape}")


def test_policy_value_variant_a():
    """Test PolicyValue variant A (arrival-triggered)."""
    print("\n" + "="*70)
    print("TEST: PolicyValue Variant A (Arrival-Triggered)")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    hidden_dim = 32
    num_colors = 8

    model = PolicyValue(hidden_dim, num_colors, use_graph_context=True)
    model.eval()

    # Create inputs
    node_emb = torch.randn(num_nodes, hidden_dim)
    graph_emb = torch.randn(hidden_dim)
    node_index = 5
    feas_mask = torch.ones(num_nodes, num_colors)
    feas_mask[node_index, 6:] = 0  # Colors 6-7 infeasible

    # Forward pass
    with torch.no_grad():
        color_logits, value = model.forward_variant_a(
            node_emb, graph_emb, node_index, feas_mask
        )

    # Check shapes
    assert color_logits.shape == (num_colors,), f"Expected shape {(num_colors,)}, got {color_logits.shape}"
    assert value.shape == (), f"Expected scalar, got {value.shape}"

    # Check masking
    assert torch.isinf(color_logits[6:]).all(), "Infeasible colors should have -inf logits"

    print(f"[PASS] color_logits shape: {color_logits.shape}")
    print(f"[PASS] value shape: {value.shape}")
    print(f"[PASS] Infeasible colors masked correctly")


def test_policy_value_variant_b():
    """Test PolicyValue variant B (budgeted recolor)."""
    print("\n" + "="*70)
    print("TEST: PolicyValue Variant B (Budgeted Recolor)")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    hidden_dim = 32
    num_colors = 8

    model = PolicyValue(hidden_dim, num_colors, use_graph_context=True)
    model.eval()

    # Create inputs
    node_emb = torch.randn(num_nodes, hidden_dim)
    graph_emb = torch.randn(hidden_dim)
    node_mask = torch.ones(num_nodes)
    node_mask[8:] = 0  # Last 2 nodes invalid
    feas_mask_per_node = torch.ones(num_nodes, num_colors)
    feas_mask_per_node[3, 5:] = 0  # Node 3: colors 5-7 infeasible
    feas_mask_per_node[7, :3] = 0  # Node 7: colors 0-2 infeasible

    # Forward pass
    with torch.no_grad():
        node_logits, color_logits_all, value = model.forward_variant_b(
            node_emb, graph_emb, node_mask, feas_mask_per_node
        )

    # Check shapes
    assert node_logits.shape == (num_nodes,), f"Expected shape {(num_nodes,)}, got {node_logits.shape}"
    assert color_logits_all.shape == (num_nodes, num_colors), \
        f"Expected shape {(num_nodes, num_colors)}, got {color_logits_all.shape}"
    assert value.shape == (), f"Expected scalar, got {value.shape}"

    # Check node masking
    assert torch.isinf(node_logits[8:]).all(), "Invalid nodes should have -inf logits"

    # Check color masking
    assert torch.isinf(color_logits_all[3, 5:]).all(), "Node 3 infeasible colors should have -inf"
    assert torch.isinf(color_logits_all[7, :3]).all(), "Node 7 infeasible colors should have -inf"

    print(f"[PASS] node_logits shape: {node_logits.shape}")
    print(f"[PASS] color_logits_all shape: {color_logits_all.shape}")
    print(f"[PASS] value shape: {value.shape}")
    print(f"[PASS] Node masking correct")
    print(f"[PASS] Color masking correct")


def test_no_nans():
    """Test that all heads produce no NaNs."""
    print("\n" + "="*70)
    print("TEST: No NaN Outputs")
    print("="*70)

    torch.manual_seed(42)

    # Setup
    num_nodes = 10
    hidden_dim = 32
    num_colors = 8

    model = PolicyValue(hidden_dim, num_colors)
    model.eval()

    # Create inputs
    node_emb = torch.randn(num_nodes, hidden_dim)
    graph_emb = torch.randn(hidden_dim)
    node_mask = torch.ones(num_nodes)
    feas_mask_per_node = torch.ones(num_nodes, num_colors)

    # Test variant A
    with torch.no_grad():
        color_logits_a, value_a = model.forward_variant_a(
            node_emb, graph_emb, 0, feas_mask_per_node
        )

    assert not torch.isnan(color_logits_a).any(), "Variant A color_logits contains NaNs"
    assert not torch.isnan(value_a).any(), "Variant A value contains NaNs"

    # Test variant B
    with torch.no_grad():
        node_logits_b, color_logits_b, value_b = model.forward_variant_b(
            node_emb, graph_emb, node_mask, feas_mask_per_node
        )

    assert not torch.isnan(node_logits_b).any(), "Variant B node_logits contains NaNs"
    assert not torch.isnan(color_logits_b).any(), "Variant B color_logits contains NaNs"
    assert not torch.isnan(value_b).any(), "Variant B value contains NaNs"

    print(f"[PASS] Variant A produces no NaNs")
    print(f"[PASS] Variant B produces no NaNs")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("POLICY & VALUE HEADS UNIT TESTS")
    print("="*70)

    test_node_selector_head()
    test_color_head()
    test_value_head()
    test_policy_value_variant_a()
    test_policy_value_variant_b()
    test_no_nans()

    print("\n" + "="*70)
    print("ALL TESTS PASSED")
    print("="*70)

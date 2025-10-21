import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Any, List

import numpy as np
import networkx as nx

from src.utils.logger import setup_logger
from src.utils.paths import get_path
from src.utils.config import load_config
from src.env.datasets import SynthDataset, SynthEpisode  

# ----------------------------
# Configuration dataclass
# ----------------------------
@dataclass
class EnvConfig:
    # graph & physics
    initial_n: int = 20
    radius: float = 0.25                 # for random geometric graph (unit square)
    p_arrival: float = 0.1               # prob of a new node per step
    p_remove: float = 0.05               # prob any node is removed
    motion_sigma: float = 0.01           # Gaussian jitter per step
    max_nodes: int = 200

    # colors
    k_max: int = 8                       # K_max palette size (0..k_max-1)
    use_new_color_token: bool = False    # keep False for simplicity

    # episode
    horizon: int = 200
    seed: Optional[int] = 42

    # reward weights (see paper Eq. 5-8)
    w_conflict: float = 1.0
    w_colors: float = 0.3
    w_recolor: float = 0.2
    w_edit: float = 0.05
    edit_lambda: float = 1.0             # λ_E in edit cost

    # normalization eps
    eps: float = 1e-8

    # logging
    log_name: str = "graph_env"

    history_window: int = 16          # L: number of past steps to keep
    track_history: bool = True        # enable/disable H_t construction
    include_deltas: bool = True       # expose first-order deltas in observation
    include_event_counters: bool = True  # arrivals/removals/moves within window

# ----------------------------
# Helper utilities
# ----------------------------
def _count_conflicts(G: nx.Graph, colors: Dict[int, int]) -> int:
    conflicts = 0
    for u, v in G.edges():
        if colors.get(u, -1) != -1 and colors.get(u, -1) == colors.get(v, -1):
            conflicts += 1
    return conflicts

def _num_colors_used(colors: Dict[int, int]) -> int:
    used = {c for c in colors.values() if c != -1}
    return len(used)

def _feasible_color_mask(G: nx.Graph, node: int, colors: Dict[int, int], k_max: int) -> np.ndarray:
    """
    Mask M_i^t where 1 = feasible, 0 = immediate neighbor-conflict if chosen.
    """
    mask = np.ones(k_max, dtype=np.float32)
    for c in range(k_max):
        for nbr in G.neighbors(node):
            if colors.get(nbr, -1) == c:
                mask[c] = 0.0
                break
    return mask


# ----------------------------
# Environment
# ----------------------------
class GraphColorEnv:
    """
    Minimal MDP for dynamic frequency assignment:
    - State: {graph, node_features, globals, feasible_color_masks}
    - Action (arrival-triggered variant): (node_id, color)
    - Transition: recolor + exogenous events (arrivals, motion, removals)
    - Reward: conflicts, colors used, recolor churn, edit cost
    """

    def __init__(self, cfg: Optional[EnvConfig] = None, cfg_path: Optional[str] = None,
                 replay_meta_path: Optional[str] = None, replay_ep_idx: Optional[int] = None):
        if cfg_path is not None:
            raw = load_config(cfg_path)
            self.cfg = EnvConfig(**raw)
        else:
            self.cfg = cfg or EnvConfig()

        # RNG
        if self.cfg.seed is not None:
            random.seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)

        # Use global singleton logger to prevent spam
        self.logger = setup_logger()

        # internal state
        self.G: nx.Graph = nx.Graph()
        self.pos: Dict[int, Tuple[float, float]] = {}
        self.colors: Dict[int, int] = {}          # node -> color (-1 = UNCOLORED)
        self.t: int = 0
        self.episode_steps: int = 0

        # metrics from previous step (for churn)
        self.prev_colors: Dict[int, int] = {}

        self.replay_dataset: Optional[SynthDataset] = None   
        self.replay_episode: Optional[SynthEpisode] = None   
        self.replay_ep_idx: Optional[int] = replay_ep_idx     
        self.replay_mode: bool = False   

        # --- history buffers (H_t) ---
        self.hist_globals: List[Tuple[int,int,int,int,int,int]] = []  
        # each entry: (|V|, |E|, K, conflicts, recolors, t)

        self.hist_events: List[Tuple[int,int,int]] = []              
        # each entry: (#arrivals, #removals, #moves)

        # per-node recolor tracking (time-since-recolor)
        self.last_recolor_step: Dict[int, int] = {}


        if replay_meta_path is not None:
            self.replay_dataset = SynthDataset(replay_meta_path)
            if self.replay_ep_idx is None:
                self.replay_ep_idx = 0
            self.replay_episode = self.replay_dataset.episode(self.replay_ep_idx)
            self.replay_mode = True
            self.cfg.horizon = self.replay_episode.horizon  # align horizon to data

        self.reset()

    def _apply_snapshot(self, snap: Dict[str, np.ndarray]) -> None:
        """Apply node_ids, positions, edges to G, pos, colors (keep existing colors if node persists)."""
        node_ids = snap["node_ids"].tolist()
        positions = snap["positions"]
        edges = snap["edges"]

        # rebuild pos for present nodes
        new_pos = {int(n): (float(positions[i,0]), float(positions[i,1])) for i, n in enumerate(node_ids)}
        # carry over colors for surviving nodes; drop colors for removed nodes
        new_colors = {int(n): self.colors.get(int(n), -1) for n in node_ids}

        # rebuild graph
        G = nx.Graph()
        G.add_nodes_from(node_ids)
        G.add_edges_from([(int(u), int(v)) for (u, v) in edges.tolist()])

        self.G = G
        self.pos = new_pos
        self.colors = new_colors

        self.last_recolor_step = {int(n): self.last_recolor_step.get(int(n), 0) for n in node_ids}

    def reset(self) -> Dict[str, Any]:
        self.t = 0
        self.episode_steps = 0
        self.hist_globals = []
        self.hist_events = []


        if self.replay_mode:
            snap0 = self.replay_episode.get_step(0)
            self._apply_snapshot(snap0)
            # on first frame, do a greedy color init for any uncolored nodes
            for n in list(self.G.nodes()):
                if self.colors.get(n, -1) == -1:
                    mask = _feasible_color_mask(self.G, n, self.colors, self.cfg.k_max)
                    feas = np.where(mask > 0.0)[0]
                    self.colors[n] = int(feas[0]) if len(feas) else -1
        else:
            # original random initialization path
            self.pos = {i: (np.random.rand(), np.random.rand()) for i in range(self.cfg.initial_n)}
            self._rebuild_graph()
            self.colors = {i: -1 for i in self.G.nodes()}
            self._greedy_color_init()

        self.prev_colors = self.colors.copy()
        self.last_recolor_step = {n: 0 for n in self.G.nodes()}   # <-- add this line
        return self._build_observation()

    def step(self, action: Tuple[int, int]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        node_id, color = action
        info: Dict[str, Any] = {}

        # action feasibility (same as before)
        if node_id in self.G.nodes:
            mask = _feasible_color_mask(self.G, node_id, self.colors, self.cfg.k_max)
            if 0 <= color < self.cfg.k_max and mask[color] > 0.0:
                self.colors[node_id] = color
                info["edited"] = [node_id]
                # track recolor time
                self.last_recolor_step[node_id] = self.t


        # transition
        if self.replay_mode:
            # replay path
            next_t = min(self.t + 1, self.replay_episode.horizon)
            snap = self.replay_episode.get_step(next_t)
            self._apply_snapshot(snap)
            arrivals = removals = moves = 0   # unknown in replay; keep zeros
        else:
            arrivals, removals, moves = self._exogenous_updates()


        reward, terms = self._compute_reward(info.get("edited", []))
        info.update(terms)
        self._push_history(
            conflicts=int(terms["conflicts"]),
            changed=int(terms["churn"]),
            arrivals=arrivals,
            removals=removals,
            moves=moves
        )


        self.episode_steps += 1
        self.t = min(self.t + 1, self.cfg.horizon)

        done = self.episode_steps >= self.cfg.horizon or self.G.number_of_nodes() > self.cfg.max_nodes

        state = self._build_observation()
        self.prev_colors = self.colors.copy()
        return state, reward, done, info

    def render(self) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.logger.info("matplotlib not installed; skipping render.")
            return

        if self.G.number_of_nodes() == 0:
            self.logger.info(f"t={self.t}: empty graph")
            return

        plt.figure(figsize=(5, 5))
        node_color = ["lightgray" if self.colors.get(n, -1) == -1 else self.colors[n] for n in self.G.nodes()]
        nx.draw(
            self.G,
            pos=self.pos,
            node_color=node_color,
            with_labels=True,
            node_size=400,
            font_size=8,
        )
        plt.title(f"t={self.t} | |V|={self.G.number_of_nodes()} | |E|={self.G.number_of_edges()}")
        plt.margins(0.05)
        plt.axis("equal")
        plt.show()



    @staticmethod
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        import math
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # --------------- Core pieces ---------------
    def _rebuild_graph(self) -> None:
        """Rebuild edges via radius r on current positions."""
        self.G = nx.Graph()
        for i, p in self.pos.items():
            self.G.add_node(i)
        r = self.cfg.radius
        nodes = list(self.pos.keys())
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if self._dist(self.pos[u], self.pos[v]) <= r:
                    self.G.add_edge(u, v)

    def _greedy_color_init(self) -> None:
        """Simple greedy pass: assign smallest feasible color."""
        for n in self.G.nodes():
            mask = _feasible_color_mask(self.G, n, self.colors, self.cfg.k_max)
            feasible_colors = np.where(mask > 0.0)[0]
            self.colors[n] = int(feasible_colors[0]) if len(feasible_colors) else -1

    def _exogenous_updates(self) -> Tuple[int,int,int]:
        """
        Returns (#arrivals, #removals, #moves)
        """
        # (a) motion
        sigma = self.cfg.motion_sigma
        moves = 0
        for n in list(self.pos.keys()):
            x, y = self.pos[n]
            newx = np.clip(x + np.random.randn() * sigma, 0.0, 1.0)
            newy = np.clip(y + np.random.randn() * sigma, 0.0, 1.0)
            if (abs(newx - x) > 0 or abs(newy - y) > 0):
                moves += 1
            self.pos[n] = (newx, newy)
        self._rebuild_graph()

        # (b) removals
        to_remove = [n for n in list(self.G.nodes()) if np.random.rand() < self.cfg.p_remove]
        for n in to_remove:
            self.G.remove_node(n)
            self.pos.pop(n, None)
            self.colors.pop(n, None)
            self.last_recolor_step.pop(n, None)
        removals = len(to_remove)

        # (c) arrivals
        arrivals = 0
        if np.random.rand() < self.cfg.p_arrival:
            new_id = 0 if len(self.pos) == 0 else max(self.pos.keys()) + 1
            self.pos[new_id] = (np.random.rand(), np.random.rand())
            self.colors[new_id] = -1
            self.last_recolor_step[new_id] = 0
            self.G.add_node(new_id)
            for other in list(self.pos.keys()):
                if other == new_id:
                    continue
                if self._dist(self.pos[new_id], self.pos[other]) <= self.cfg.radius:
                    self.G.add_edge(new_id, other)
            # minimal arrival color
            mask = _feasible_color_mask(self.G, new_id, self.colors, self.cfg.k_max)
            feas = np.where(mask > 0.0)[0]
            if len(feas):
                self.colors[new_id] = int(feas[0])
            arrivals = 1

        return arrivals, removals, moves

    def _compute_reward(self, edited_nodes: List[int]) -> Tuple[float, Dict[str, float]]:
        """
        r = - wC * (C/|E|)
            - wK * (K / K_max)
            - wR * (R/|V|)
            - wE * λE * |edit|
        """
        E = max(self.G.number_of_edges(), 1)
        V = max(self.G.number_of_nodes(), 1)

        conflicts = _count_conflicts(self.G, self.colors)
        colors_used = _num_colors_used(self.colors)

        # recolor churn: nodes whose color changed since previous step
        changed = 0
        for n in self.G.nodes():
            if n in self.prev_colors and self.prev_colors[n] != self.colors.get(n, -1):
                changed += 1

        # normalized terms
        term_conf = conflicts / (E + self.cfg.eps)
        term_colors = colors_used / max(self.cfg.k_max, 1)
        term_recolor = changed / (V + self.cfg.eps)
        term_edit = self.cfg.edit_lambda * float(len(edited_nodes))

        # weights
        r = (
            - self.cfg.w_conflict * term_conf
            - self.cfg.w_colors   * term_colors
            - self.cfg.w_recolor  * term_recolor
            - self.cfg.w_edit     * term_edit
        )

        return r, dict(
            conflicts=conflicts,
            colors_used=colors_used,
            churn=changed,
            term_conf=term_conf,
            term_colors=term_colors,
            term_recolor=term_recolor,
            term_edit=term_edit,
            reward=r
        )

    def _edge_arrays(self):
        """
        Returns:
        edge_index: (E, 2) int64
        edge_features: (E, 2) float32 columns: [adjacency=1.0, distance]
        """
        edges = list(self.G.edges())
        if not edges:
            return np.zeros((0, 2), np.int64), np.zeros((0, 2), np.float32)

        edge_index = np.array(edges, dtype=np.int64)
        feats = np.empty((len(edges), 2), dtype=np.float32)
        for k, (u, v) in enumerate(edges):
            (x1, y1), (x2, y2) = self.pos[u], self.pos[v]
            feats[k, 0] = 1.0
            feats[k, 1] = math.hypot(x1 - x2, y1 - y2)
        return edge_index, feats

    def _push_history(self, conflicts: int, changed: int, arrivals: int, removals: int, moves: int) -> None:
        if not self.cfg.track_history:
            return
        V = self.G.number_of_nodes()
        E = self.G.number_of_edges()
        K = _num_colors_used(self.colors)
        self.hist_globals.append((V, E, K, conflicts, changed, self.t))
        self.hist_events.append((arrivals, removals, moves))

        # cap window
        L = self.cfg.history_window
        if len(self.hist_globals) > L:
            self.hist_globals = self.hist_globals[-L:]
        if len(self.hist_events) > L:
            self.hist_events = self.hist_events[-L:]

    def _build_observation(self) -> Dict[str, Any]:
        node_ids = list(self.G.nodes())
        deg = dict(self.G.degree())

        # saturation: #distinct neighbor colors
        sat = {}
        for n in node_ids:
            nbr_colors = {self.colors.get(nb, -1) for nb in self.G.neighbors(n) if self.colors.get(nb, -1) != -1}
            sat[n] = len(nbr_colors)

        # time-since-recolor (clipped to history window)
        L = max(1, self.cfg.history_window)
        tsr = []
        for n in node_ids:
            last = self.last_recolor_step.get(n, 0)
            tsr.append(min(self.t - last, L))

        # node features: [degree, saturation, color, time_since_recolor]
        feats, masks = [], []
        for i, n in enumerate(node_ids):
            feats.append([deg[n], sat[n], self.colors.get(n, -1), tsr[i]])
            masks.append(_feasible_color_mask(self.G, n, self.colors, self.cfg.k_max))

        node_features = np.array(feats, dtype=np.float32) if feats else np.zeros((0, 4), np.float32)
        feasible_masks = np.stack(masks, axis=0) if masks else np.zeros((0, self.cfg.k_max), np.float32)

        # globals
        V, E = self.G.number_of_nodes(), self.G.number_of_edges()
        K = _num_colors_used(self.colors)
        globals_vec = np.array([V, E, K, self.t], dtype=np.float32)

        # edge tensors (always present)
        edge_index, edge_features = self._edge_arrays()

        # history window (H_t)
        H = {}
        if self.cfg.track_history and len(self.hist_globals) > 0:
            g = np.array(self.hist_globals, dtype=np.int64)    # (m, 6): |V|,|E|,K,conflicts,recolors,t
            ev = np.array(self.hist_events, dtype=np.int64)    # (m, 3): arrivals, removals, moves
            m = g.shape[0]
            pad = L - m
            if pad > 0:
                g = np.vstack([np.zeros((pad, g.shape[1]), dtype=np.int64), g])
                ev = np.vstack([np.zeros((pad, ev.shape[1]), dtype=np.int64), ev])
            H["globals_window"] = g[-L:].astype(np.float32)
            H["events_window"]  = ev[-L:].astype(np.float32)
            if self.cfg.include_deltas:
                dg = np.diff(H["globals_window"], axis=0, prepend=H["globals_window"][0:1])
                H["globals_deltas"] = dg.astype(np.float32)
            if self.cfg.include_event_counters:
                H["events_cum"] = np.cumsum(H["events_window"], axis=0).astype(np.float32)
        else:
            H["globals_window"] = np.zeros((L, 6), np.float32)
            H["events_window"]  = np.zeros((L, 3), np.float32)
            if self.cfg.include_deltas:
                H["globals_deltas"] = np.zeros((L, 6), np.float32)
            if self.cfg.include_event_counters:
                H["events_cum"] = np.zeros((L, 3), np.float32)

        state = dict(
            node_ids=node_ids,
            node_features=node_features,
            feasible_color_masks=feasible_masks,
            globals=globals_vec,
            edge_index=edge_index,          # <-- always present
            edge_features=edge_features,    # <-- always present
            history=H,
        )
        return state




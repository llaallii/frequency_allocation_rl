import os
import math
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import networkx as nx

from src.utils.paths import get_path
from src.utils.logger import setup_logger


@dataclass
class SynthConfig:
    # episode setup
    num_episodes: int = 10
    horizon: int = 200

    # initial graph
    initial_n: int = 20
    radius: float = 0.25            # RGG connectivity radius on unit square

    # dynamics
    motion_sigma: float = 0.01      # Gaussian jitter per step
    p_arrival: float = 0.10         # probability of one arrival event per step
    p_remove: float = 0.05          # per-node removal probability per step

    # dataset paths
    out_dir: str = "data/raw/synth_v1"

    # reproducibility
    seed: Optional[int] = 123


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _rebuild_edges(pos: Dict[int, Tuple[float, float]], radius: float) -> List[Tuple[int, int]]:
    nodes = list(pos.keys())
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            if _dist(pos[u], pos[v]) <= radius:
                edges.append((u, v))
    return edges


def _step_dynamics(
    pos: Dict[int, Tuple[float, float]],
    radius: float,
    motion_sigma: float,
    p_arrival: float,
    p_remove: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """
    One dynamics step:
      1) jitter positions (Gaussian, clipped to [0,1]^2)
      2) remove nodes i.i.d. with probability p_remove
      3) with probability p_arrival, add one new node uniformly at random
      4) rebuild edge list using radius graph
    Returns a dict with arrays for serialization.
    """
    # 1) motion
    for n in list(pos.keys()):
        x, y = pos[n]
        x = np.clip(x + rng.normal(0.0, motion_sigma), 0.0, 1.0)
        y = np.clip(y + rng.normal(0.0, motion_sigma), 0.0, 1.0)
        pos[n] = (x, y)

    # 2) removals
    to_remove = [n for n in list(pos.keys()) if rng.random() < p_remove]
    for n in to_remove:
        pos.pop(n, None)

    # 3) arrival (at most one per step; simple & sufficient for experiments)
    if rng.random() < p_arrival:
        new_id = 0 if len(pos) == 0 else (max(pos.keys()) + 1)
        pos[new_id] = (rng.random(), rng.random())

    # 4) rebuild edges
    edges = _rebuild_edges(pos, radius)

    # serialize snapshot
    node_ids = np.array(sorted(pos.keys()), dtype=np.int64)
    positions = np.array([pos[n] for n in node_ids], dtype=np.float32)
    edges_arr = np.array(edges, dtype=np.int64) if len(edges) else np.zeros((0, 2), dtype=np.int64)

    return dict(node_ids=node_ids, positions=positions, edges=edges_arr)


def generate_synthetic_dataset(cfg: SynthConfig) -> None:
    """
    Produce num_episodes rollouts. Each episode is saved as:
      - NPZ with arrays:
          step_k/node_ids, step_k/positions, step_k/edges      for k=0..T
      - A meta.json with config + episode-level stats (avg |V|, |E|)
    Compatible with the environment’s assumptions about topology evolution:
    random geometric graphs + arrivals/removals + motion. :contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}
    """
    logger = setup_logger("synth_data")
    rng = np.random.default_rng(cfg.seed)

    out_dir = get_path(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "config": asdict(cfg),
        "episodes": []
    }

    for ep in range(cfg.num_episodes):
        # initial positions
        pos: Dict[int, Tuple[float, float]] = {
            i: (rng.random(), rng.random()) for i in range(cfg.initial_n)
        }
        # initial edges
        edges0 = _rebuild_edges(pos, cfg.radius)

        # store snapshots
        snapshots = {}
        # t=0
        node_ids0 = np.array(sorted(pos.keys()), dtype=np.int64)
        positions0 = np.array([pos[n] for n in node_ids0], dtype=np.float32)
        edges0_arr = np.array(edges0, dtype=np.int64) if len(edges0) else np.zeros((0, 2), dtype=np.int64)
        snapshots[f"step_0/node_ids"] = node_ids0
        snapshots[f"step_0/positions"] = positions0
        snapshots[f"step_0/edges"] = edges0_arr

        V_cum, E_cum = [len(node_ids0)], [len(edges0_arr)]

        # roll forward
        for t in range(1, cfg.horizon + 1):
            snap = _step_dynamics(
                pos=pos,
                radius=cfg.radius,
                motion_sigma=cfg.motion_sigma,
                p_arrival=cfg.p_arrival,
                p_remove=cfg.p_remove,
                rng=rng,
            )
            snapshots[f"step_{t}/node_ids"] = snap["node_ids"]
            snapshots[f"step_{t}/positions"] = snap["positions"]
            snapshots[f"step_{t}/edges"] = snap["edges"]

            V_cum.append(int(snap["node_ids"].shape[0]))
            E_cum.append(int(snap["edges"].shape[0]))

        # write episode npz
        ep_path = os.path.join(out_dir, f"episode_{ep:04d}.npz")
        np.savez_compressed(ep_path, **snapshots)

        stats = {
            "episode": ep,
            "avg_nodes": float(np.mean(V_cum)),
            "avg_edges": float(np.mean(E_cum)),
            "final_nodes": int(V_cum[-1]),
            "final_edges": int(E_cum[-1]),
            "path": ep_path,
        }
        meta["episodes"].append(stats)
        logger.info(f"wrote {ep_path} | avg |V|={stats['avg_nodes']:.1f} avg |E|={stats['avg_edges']:.1f}")

    # write meta.json
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"dataset complete -> {meta_path}")


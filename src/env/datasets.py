# src/env/datasets.py
import json
import os
from typing import Dict, Any, Tuple
import numpy as np

class SynthEpisode:
    def __init__(self, npz_path: str):
        self.npz_path = npz_path
        self._npz = np.load(npz_path, allow_pickle=False)
        # figure out horizon from keys like "step_k/..."
        self.horizon = max(
            int(k.split("/")[0].split("_")[1])
            for k in self._npz.keys() if k.startswith("step_")
        )

    def get_step(self, t: int) -> Dict[str, np.ndarray]:
        """Return dict with node_ids, positions, edges for step t."""
        key = f"step_{t}"
        return dict(
            node_ids=self._npz[f"{key}/node_ids"],
            positions=self._npz[f"{key}/positions"],
            edges=self._npz[f"{key}/edges"],
        )

class SynthDataset:
    def __init__(self, meta_json_path: str):
        with open(meta_json_path, "r") as f:
            meta = json.load(f)
        self.root = os.path.dirname(meta_json_path)
        self.episodes_meta = meta["episodes"]  # list of dicts with "path", stats...

    def __len__(self) -> int:
        return len(self.episodes_meta)

    def episode(self, idx: int) -> SynthEpisode:
        npz_path = self.episodes_meta[idx]["path"]
        if not os.path.isabs(npz_path):
            npz_path = os.path.join(self.root, os.path.basename(npz_path))
        return SynthEpisode(npz_path)

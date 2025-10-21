"""
Gymnasium wrapper for GraphColorEnv with fixed-shape observation space.

Provides a Gymnasium-compliant interface with:
- Fixed-shape Dict observation space (padded tensors)
- Fixed MultiDiscrete action space
- Proper (obs, reward, terminated, truncated, info) return format
- Action masking via info dict
- Input validation and seeding
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from typing import Dict, Tuple, Optional, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.env.graph_env import GraphColorEnv, EnvConfig


class Wrapper(gym.Env):
    """
    Gymnasium wrapper for GraphColorEnv with fixed-shape observations.

    Wraps the variable-size graph observations into fixed-size padded tensors,
    making it compatible with standard RL libraries (Stable-Baselines3, Ray RLlib).

    Observation Space (Dict):
        - node_features: (max_nodes, 4) float32 - [degree, saturation, color, time_since_recolor]
        - feasible_masks: (max_nodes, k_max) float32 - 1=feasible, 0=conflict
        - node_mask: (max_nodes,) float32 - 1=valid node, 0=padding
        - globals: (4,) float32 - [|V|, |E|, K, t]
        - edge_index: (max_edges, 2) int64 - edge list, padded with -1
        - edge_features: (max_edges, 2) float32 - [adjacency, distance]
        - history_globals: (L, 6) float32 - temporal window
        - history_events: (L, 3) float32 - event counts

    Action Space:
        - MultiDiscrete([max_nodes, k_max]) - (node_id_idx, color)
        - node_id_idx: index into current valid nodes (use node_mask)
        - color: color value in [0, k_max-1]

    Args:
        env_config: EnvConfig for underlying GraphColorEnv
        max_nodes: Maximum nodes to allocate space for (default: 200)
        max_edges: Maximum edges to allocate space for (default: 2000)
        kwargs: Additional arguments passed to GraphColorEnv (replay_meta_path, etc.)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        env_config: Optional[EnvConfig] = None,
        max_nodes: int = 200,
        max_edges: int = 2000,
        **kwargs
    ):
        super().__init__()

        # Create underlying environment
        self.env = GraphColorEnv(cfg=env_config or EnvConfig(), **kwargs)
        self.cfg = self.env.cfg

        # Fixed-shape dimensions
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.k_max = self.cfg.k_max
        self.history_window = self.cfg.history_window

        # Validate configuration
        if self.cfg.max_nodes > self.max_nodes:
            raise ValueError(
                f"env_config.max_nodes ({self.cfg.max_nodes}) exceeds "
                f"wrapper max_nodes ({self.max_nodes})"
            )

        # Define observation space
        self.observation_space = spaces.Dict({
            "node_features": spaces.Box(
                low=-1, high=np.inf,
                shape=(self.max_nodes, 4),
                dtype=np.float32
            ),
            "feasible_masks": spaces.Box(
                low=0, high=1,
                shape=(self.max_nodes, self.k_max),
                dtype=np.float32
            ),
            "node_mask": spaces.Box(
                low=0, high=1,
                shape=(self.max_nodes,),
                dtype=np.float32
            ),
            "globals": spaces.Box(
                low=0, high=np.inf,
                shape=(4,),
                dtype=np.float32
            ),
            "edge_index": spaces.Box(
                low=-1, high=self.max_nodes-1,
                shape=(self.max_edges, 2),
                dtype=np.int64
            ),
            "edge_features": spaces.Box(
                low=0, high=np.inf,
                shape=(self.max_edges, 2),
                dtype=np.float32
            ),
            "history_globals": spaces.Box(
                low=0, high=np.inf,
                shape=(self.history_window, 6),
                dtype=np.float32
            ),
            "history_events": spaces.Box(
                low=0, high=np.inf,
                shape=(self.history_window, 3),
                dtype=np.float32
            ),
        })

        # Define action space: MultiDiscrete([max_nodes, k_max])
        self.action_space = spaces.MultiDiscrete([self.max_nodes, self.k_max])

        # Track current node IDs for action translation
        self._current_node_ids = []

    def _pad_observation(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Pad variable-size observation to fixed shape.

        Args:
            obs: Raw observation from GraphColorEnv

        Returns:
            Padded observation dict matching observation_space
        """
        node_ids = obs["node_ids"]
        n_nodes = len(node_ids)
        n_edges = obs["edge_index"].shape[0]

        # Store node IDs for action translation
        self._current_node_ids = node_ids

        # Pad node features
        node_features = np.zeros((self.max_nodes, 4), dtype=np.float32)
        if n_nodes > 0:
            node_features[:n_nodes] = obs["node_features"]

        # Pad feasible masks
        feasible_masks = np.zeros((self.max_nodes, self.k_max), dtype=np.float32)
        if n_nodes > 0:
            feasible_masks[:n_nodes] = obs["feasible_color_masks"]

        # Create node mask (1 for valid nodes, 0 for padding)
        node_mask = np.zeros(self.max_nodes, dtype=np.float32)
        node_mask[:n_nodes] = 1.0

        # Pad edge index (use -1 for invalid edges)
        edge_index = np.full((self.max_edges, 2), -1, dtype=np.int64)
        if n_edges > 0:
            # Map node IDs to indices in padded array
            node_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
            edges_mapped = np.array([
                [node_id_to_idx[u], node_id_to_idx[v]]
                for u, v in obs["edge_index"]
            ], dtype=np.int64)
            edge_index[:n_edges] = edges_mapped

        # Pad edge features
        edge_features = np.zeros((self.max_edges, 2), dtype=np.float32)
        if n_edges > 0:
            edge_features[:n_edges] = obs["edge_features"]

        # History (already fixed-shape from environment)
        history = obs["history"]
        history_globals = history.get("globals_window",
            np.zeros((self.history_window, 6), dtype=np.float32))
        history_events = history.get("events_window",
            np.zeros((self.history_window, 3), dtype=np.float32))

        return {
            "node_features": node_features,
            "feasible_masks": feasible_masks,
            "node_mask": node_mask,
            "globals": obs["globals"],
            "edge_index": edge_index,
            "edge_features": edge_features,
            "history_globals": history_globals,
            "history_events": history_events,
        }

    def _translate_action(self, action: np.ndarray) -> Tuple[int, int]:
        """
        Translate padded action space to (node_id, color).

        Args:
            action: [node_idx, color] where node_idx is index into valid nodes

        Returns:
            (node_id, color) tuple for underlying environment
        """
        node_idx, color = int(action[0]), int(action[1])

        # Validate action bounds
        if not (0 <= node_idx < self.max_nodes):
            raise ValueError(f"Invalid node_idx {node_idx}, must be in [0, {self.max_nodes})")
        if not (0 <= color < self.k_max):
            raise ValueError(f"Invalid color {color}, must be in [0, {self.k_max})")

        # Map to actual node ID (clamp to valid range)
        n_nodes = len(self._current_node_ids)
        if n_nodes == 0:
            # No nodes available, return dummy action
            return (0, 0)

        node_idx = min(node_idx, n_nodes - 1)  # Clamp to valid range
        node_id = self._current_node_ids[node_idx]

        return (node_id, color)

    def _build_info_dict(self, raw_info: Dict[str, Any], padded_obs: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Augment info dict with action mask for valid actions.

        Args:
            raw_info: Info dict from underlying environment
            padded_obs: Optional already-padded observation (to avoid rebuilding)

        Returns:
            Enhanced info dict with action_mask
        """
        info = raw_info.copy()

        # Build action mask: (max_nodes, k_max)
        # 1 = valid action, 0 = invalid action
        # Use padded_obs if available, otherwise build from current state
        if padded_obs is not None and 'feasible_masks' in padded_obs:
            action_mask = padded_obs['feasible_masks'].copy()
        else:
            action_mask = np.zeros((self.max_nodes, self.k_max), dtype=np.float32)
            n_nodes = len(self._current_node_ids)
            if n_nodes > 0:
                # Get current observation and extract feasible masks
                raw_obs = self.env._build_observation()
                action_mask[:n_nodes] = raw_obs["feasible_color_masks"]

        info["action_mask"] = action_mask
        info["n_valid_nodes"] = len(self._current_node_ids)
        info["node_ids"] = self._current_node_ids.copy()

        return info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Reset environment and return initial observation.

        Args:
            seed: Random seed for reproducibility
            options: Additional options (currently unused)

        Returns:
            (observation, info) tuple
        """
        # Handle seeding
        if seed is not None:
            self.env.cfg.seed = seed
            np.random.seed(seed)

        # Options parameter reserved for future use
        _ = options

        # Reset underlying environment
        raw_obs = self.env.reset()

        # Pad observation
        obs = self._pad_observation(raw_obs)

        # Build info dict (pass padded obs to avoid rebuilding)
        info = self._build_info_dict({}, padded_obs=obs)

        return obs, info

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Execute action and return next observation.

        Args:
            action: [node_idx, color] from action_space

        Returns:
            (observation, reward, terminated, truncated, info) tuple
            - terminated: True if episode ends due to max_nodes overflow
            - truncated: True if episode ends due to horizon limit
        """
        # Validate action type
        if isinstance(action, (list, tuple)):
            action = np.array(action, dtype=np.int64)

        # Translate action
        try:
            node_id, color = self._translate_action(action)
        except ValueError as e:
            # Invalid action - return current state with zero reward
            obs = self._pad_observation(self.env._build_observation())
            info = self._build_info_dict({"error": str(e)})
            return obs, 0.0, False, False, info

        # Execute step in underlying environment
        raw_obs, reward, done, raw_info = self.env.step((node_id, color))

        # Pad observation
        obs = self._pad_observation(raw_obs)

        # Determine termination vs truncation
        terminated = self.env.G.number_of_nodes() > self.cfg.max_nodes
        truncated = done and not terminated  # Episode ended due to horizon

        # Build info dict with action mask (pass padded obs to avoid rebuilding)
        info = self._build_info_dict(raw_info, padded_obs=obs)

        return obs, float(reward), terminated, truncated, info

    def render(self) -> None:
        """Render the environment (delegates to underlying env)."""
        self.env.render()

    def close(self) -> None:
        """Clean up resources."""
        pass

    def get_wrapper_attr(self, name: str) -> Any:
        """Get attribute from wrapper or underlying environment."""
        if hasattr(self, name):
            return getattr(self, name)
        return getattr(self.env, name)

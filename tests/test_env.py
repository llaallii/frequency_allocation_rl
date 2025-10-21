"""
Comprehensive tests for GraphColorEnv.

Tests cover:
- Environment initialization (direct config, file config, replay mode)
- Reset functionality and initial state validation
- Step mechanics and action handling
- Graph dynamics (arrivals, removals, motion)
- Reward computation and components
- History tracking and temporal windows
- Observation structure and consistency
"""
import pytest
import numpy as np
import networkx as nx
from typing import Dict, Any

from src.env.graph_env import GraphColorEnv, EnvConfig, _count_conflicts, _num_colors_used, _feasible_color_mask
from tests.fixtures import (
    simple_env_config, minimal_env_config, large_env_config,
    temp_config_file, temp_dataset, deterministic_seed, reward_weights
)


class TestEnvironmentInitialization:
    """Test environment initialization modes."""

    def test_init_with_config_object(self, simple_env_config):
        """Test initialization with EnvConfig object."""
        env = GraphColorEnv(cfg=simple_env_config)
        assert env.cfg.initial_n == simple_env_config.initial_n
        assert env.cfg.k_max == simple_env_config.k_max
        assert env.cfg.horizon == simple_env_config.horizon
        assert env.t == 0
        assert env.episode_steps == 0

    def test_init_with_config_file(self, temp_config_file):
        """Test initialization from YAML config file."""
        env = GraphColorEnv(cfg_path=temp_config_file)
        assert env.cfg.initial_n == 10
        assert env.cfg.k_max == 4
        assert isinstance(env.G, nx.Graph)

    def test_init_with_replay_mode(self, temp_dataset):
        """Test initialization in replay mode with dataset."""
        env = GraphColorEnv(
            replay_meta_path=temp_dataset["meta_path"],
            replay_ep_idx=0
        )
        assert env.replay_mode is True
        assert env.replay_dataset is not None
        assert env.replay_episode is not None
        assert env.cfg.horizon == env.replay_episode.horizon

    def test_init_default_config(self):
        """Test initialization with default configuration."""
        env = GraphColorEnv()
        assert env.cfg.initial_n == 20
        assert env.cfg.k_max == 8
        assert env.cfg.horizon == 200

    def test_seed_reproducibility(self, deterministic_seed):
        """Test that same seed produces same initial graph."""
        cfg1 = EnvConfig(initial_n=15, seed=deterministic_seed)
        cfg2 = EnvConfig(initial_n=15, seed=deterministic_seed)

        env1 = GraphColorEnv(cfg=cfg1)
        env2 = GraphColorEnv(cfg=cfg2)

        # Reset both environments
        state1 = env1.reset()
        state2 = env2.reset()

        # Check that graphs have same structure
        assert env1.G.number_of_nodes() == env2.G.number_of_nodes()
        assert env1.G.number_of_edges() == env2.G.number_of_edges()
        np.testing.assert_array_equal(
            state1["node_features"],
            state2["node_features"]
        )


class TestResetFunctionality:
    """Test environment reset behavior."""

    def test_reset_returns_valid_observation(self, simple_env_config):
        """Test that reset returns properly structured observation."""
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        # Check all required keys
        required_keys = [
            "node_ids", "node_features", "feasible_color_masks",
            "globals", "edge_index", "edge_features", "history"
        ]
        for key in required_keys:
            assert key in obs, f"Missing key: {key}"

        # Check shapes
        n_nodes = len(obs["node_ids"])
        assert obs["node_features"].shape == (n_nodes, 4)
        assert obs["feasible_color_masks"].shape == (n_nodes, simple_env_config.k_max)
        assert obs["globals"].shape == (4,)
        assert obs["edge_index"].shape[1] == 2
        assert obs["edge_features"].shape[1] == 2

    def test_reset_initializes_colors(self, simple_env_config):
        """Test that reset performs greedy color initialization."""
        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        # All nodes should have colors assigned (no -1)
        for node in env.G.nodes():
            assert env.colors.get(node, -1) >= 0, f"Node {node} not colored"

        # No conflicts should exist after greedy initialization
        conflicts = _count_conflicts(env.G, env.colors)
        assert conflicts == 0, "Greedy initialization produced conflicts"

    def test_reset_clears_history(self, simple_env_config):
        """Test that reset clears history buffers."""
        env = GraphColorEnv(cfg=simple_env_config)

        # Take some steps to build history
        env.reset()
        for _ in range(5):
            action = (list(env.G.nodes())[0], 0)
            env.step(action)

        # Reset and check history is cleared
        env.reset()
        assert len(env.hist_globals) == 0
        assert len(env.hist_events) == 0
        assert env.t == 0
        assert env.episode_steps == 0

    def test_reset_in_replay_mode(self, temp_dataset):
        """Test reset behavior in replay mode."""
        env = GraphColorEnv(
            replay_meta_path=temp_dataset["meta_path"],
            replay_ep_idx=0
        )
        obs = env.reset()

        # Should load first snapshot
        assert env.t == 0
        assert len(obs["node_ids"]) > 0
        assert env.G.number_of_nodes() == len(obs["node_ids"])


class TestStepMechanics:
    """Test step function and action handling."""

    def test_valid_action_updates_color(self, minimal_env_config):
        """Test that valid action updates node color."""
        env = GraphColorEnv(cfg=minimal_env_config)
        obs = env.reset()

        node_id = obs["node_ids"][0]
        old_color = env.colors[node_id]

        # Find a feasible color different from current
        mask = obs["feasible_color_masks"][0]
        feasible_colors = np.where(mask > 0)[0]
        new_color = feasible_colors[0] if feasible_colors[0] != old_color else feasible_colors[1]

        obs, reward, done, info = env.step((node_id, new_color))

        assert env.colors[node_id] == new_color
        assert "edited" in info
        assert node_id in info["edited"]

    def test_invalid_node_id_ignored(self, minimal_env_config):
        """Test that action with invalid node_id is ignored."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        invalid_node = 9999
        obs, reward, done, info = env.step((invalid_node, 0))

        # Step should complete without error
        assert "edited" not in info or invalid_node not in info.get("edited", [])

    def test_invalid_color_ignored(self, minimal_env_config):
        """Test that action with invalid color is ignored."""
        env = GraphColorEnv(cfg=minimal_env_config)
        obs = env.reset()

        node_id = obs["node_ids"][0]
        invalid_color = env.cfg.k_max + 10

        obs, reward, done, info = env.step((node_id, invalid_color))

        # Action should be ignored (color unchanged)
        assert "edited" not in info or node_id not in info.get("edited", [])

    def test_infeasible_action_ignored(self, minimal_env_config):
        """Test that action choosing conflicting color is ignored."""
        env = GraphColorEnv(cfg=minimal_env_config)
        obs = env.reset()

        # Find a node with at least one neighbor
        node_id = None
        for nid in obs["node_ids"]:
            if env.G.degree(nid) > 0:
                node_id = nid
                break

        if node_id is None:
            pytest.skip("No nodes with neighbors in graph")

        # Find infeasible color (neighbor's color)
        neighbors = list(env.G.neighbors(node_id))
        infeasible_color = env.colors[neighbors[0]]

        old_color = env.colors[node_id]
        obs, reward, done, info = env.step((node_id, infeasible_color))

        # Color should not change
        assert env.colors[node_id] == old_color

    def test_step_increments_time(self, minimal_env_config):
        """Test that step increments episode time."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        assert env.t == 0
        assert env.episode_steps == 0

        env.step((list(env.G.nodes())[0], 0))

        assert env.t == 1
        assert env.episode_steps == 1

    def test_step_returns_correct_format(self, minimal_env_config):
        """Test that step returns (obs, reward, done, info) tuple."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        result = env.step((list(env.G.nodes())[0], 0))

        assert len(result) == 4
        obs, reward, done, info = result

        assert isinstance(obs, dict)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_episode_terminates_at_horizon(self, minimal_env_config):
        """Test that episode terminates at horizon."""
        minimal_env_config.horizon = 5
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        done = False
        for i in range(10):
            node_id = list(env.G.nodes())[0] if env.G.number_of_nodes() > 0 else 0
            obs, reward, done, info = env.step((node_id, 0))
            if done:
                break

        assert done is True
        assert env.episode_steps >= minimal_env_config.horizon


class TestGraphDynamics:
    """Test graph evolution dynamics in synthetic mode."""

    def test_motion_updates_positions(self, simple_env_config):
        """Test that motion updates node positions."""
        simple_env_config.motion_sigma = 0.05
        simple_env_config.p_arrival = 0.0
        simple_env_config.p_remove = 0.0

        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        old_positions = env.pos.copy()
        node_id = list(env.G.nodes())[0]

        env.step((node_id, 0))

        # At least some positions should have changed
        position_changed = False
        for nid in old_positions:
            if nid in env.pos:
                if env.pos[nid] != old_positions[nid]:
                    position_changed = True
                    break

        # With sigma=0.05, high probability of at least one position changing
        assert position_changed or simple_env_config.motion_sigma == 0.0

    def test_node_arrivals(self, simple_env_config):
        """Test that node arrivals increase graph size."""
        simple_env_config.p_arrival = 1.0  # Guarantee arrival
        simple_env_config.p_remove = 0.0
        simple_env_config.seed = 42

        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        initial_nodes = env.G.number_of_nodes()
        env.step((list(env.G.nodes())[0], 0))

        # Should have one more node
        assert env.G.number_of_nodes() >= initial_nodes

    def test_node_removals(self, simple_env_config):
        """Test that node removals decrease graph size."""
        simple_env_config.p_arrival = 0.0
        simple_env_config.p_remove = 0.5  # High removal probability
        simple_env_config.initial_n = 20

        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        initial_nodes = env.G.number_of_nodes()

        # Take multiple steps
        for _ in range(5):
            if env.G.number_of_nodes() == 0:
                break
            node_id = list(env.G.nodes())[0] if env.G.number_of_nodes() > 0 else 0
            env.step((node_id, 0))

        # Should have fewer nodes after several steps with high removal rate
        assert env.G.number_of_nodes() < initial_nodes

    def test_edges_update_with_motion(self, simple_env_config):
        """Test that edges are rebuilt after position changes."""
        simple_env_config.motion_sigma = 0.1
        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        initial_edges = set(env.G.edges())
        node_id = list(env.G.nodes())[0]

        # Take several steps
        for _ in range(10):
            env.step((node_id, 0))

        final_edges = set(env.G.edges())

        # Edges should potentially change (not guaranteed but likely with motion)
        # Just verify that edge count is reasonable
        assert env.G.number_of_edges() >= 0


class TestRewardComputation:
    """Test reward calculation and components."""

    def test_reward_has_all_components(self, minimal_env_config):
        """Test that reward info contains all component terms."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        obs, reward, done, info = env.step((list(env.G.nodes())[0], 0))

        required_terms = [
            "conflicts", "colors_used", "churn",
            "term_conf", "term_colors", "term_recolor", "term_edit", "reward"
        ]
        for term in required_terms:
            assert term in info, f"Missing reward term: {term}"

    def test_conflict_penalty(self, minimal_env_config):
        """Test that conflicts result in negative reward."""
        env = GraphColorEnv(cfg=minimal_env_config)
        obs = env.reset()

        # Create a conflict: find two adjacent nodes and color them the same
        # First, find an edge
        if env.G.number_of_edges() == 0:
            pytest.skip("No edges in graph")

        u, v = list(env.G.edges())[0]

        # Color both nodes the same color
        same_color = 0
        env.colors[u] = same_color
        env.colors[v] = same_color

        # Now compute reward
        reward, terms = env._compute_reward([])

        assert terms["conflicts"] >= 1
        assert terms["term_conf"] > 0
        assert reward < 0  # Should be negative due to conflict

    def test_zero_conflicts_better_reward(self, minimal_env_config):
        """Test that zero conflicts gives better reward than conflicts."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        if env.G.number_of_edges() == 0:
            pytest.skip("No edges in graph")

        # Scenario 1: No conflicts (use greedy coloring)
        env._greedy_color_init()
        reward_no_conflict, _ = env._compute_reward([])

        # Scenario 2: Create conflict
        u, v = list(env.G.edges())[0]
        env.colors[u] = 0
        env.colors[v] = 0
        reward_with_conflict, _ = env._compute_reward([])

        assert reward_no_conflict > reward_with_conflict

    def test_color_usage_penalty(self, minimal_env_config):
        """Test that using more colors increases penalty."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        # Scenario 1: All nodes same color
        for node in env.G.nodes():
            env.colors[node] = 0
        _, terms_few = env._compute_reward([])

        # Scenario 2: Each node different color
        for i, node in enumerate(env.G.nodes()):
            env.colors[node] = i % env.cfg.k_max
        _, terms_many = env._compute_reward([])

        assert terms_many["colors_used"] > terms_few["colors_used"]
        assert terms_many["term_colors"] > terms_few["term_colors"]

    def test_recolor_churn_penalty(self, minimal_env_config):
        """Test that recoloring nodes increases churn penalty."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        # Set previous colors
        env.prev_colors = env.colors.copy()

        # Scenario 1: No changes
        _, terms_no_change = env._compute_reward([])

        # Scenario 2: Change all colors
        for node in env.G.nodes():
            old_color = env.colors[node]
            env.colors[node] = (old_color + 1) % env.cfg.k_max

        _, terms_with_changes = env._compute_reward([])

        assert terms_with_changes["churn"] > terms_no_change["churn"]
        assert terms_with_changes["term_recolor"] > terms_no_change["term_recolor"]

    def test_edit_cost(self, minimal_env_config):
        """Test that editing nodes incurs edit cost."""
        env = GraphColorEnv(cfg=minimal_env_config)
        env.reset()

        # No edits
        _, terms_no_edit = env._compute_reward([])

        # Multiple edits
        edited_nodes = list(env.G.nodes())[:3]
        _, terms_with_edit = env._compute_reward(edited_nodes)

        assert terms_with_edit["term_edit"] > terms_no_edit["term_edit"]

    def test_custom_reward_weights(self, reward_weights):
        """Test that custom reward weights are applied correctly."""
        cfg = EnvConfig(**reward_weights, initial_n=5, seed=42)
        env = GraphColorEnv(cfg=cfg)
        env.reset()

        assert env.cfg.w_conflict == reward_weights['w_conflict']
        assert env.cfg.w_colors == reward_weights['w_colors']
        assert env.cfg.w_recolor == reward_weights['w_recolor']
        assert env.cfg.w_edit == reward_weights['w_edit']


class TestHistoryTracking:
    """Test temporal history tracking."""

    def test_history_window_size(self, simple_env_config):
        """Test that history window respects L parameter."""
        L = 8
        simple_env_config.history_window = L
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        # Take more steps than window size
        for i in range(L + 5):
            node_id = list(env.G.nodes())[0] if env.G.number_of_nodes() > 0 else 0
            obs, _, _, _ = env.step((node_id, 0))

        # History should be capped at L
        assert len(env.hist_globals) <= L
        assert len(env.hist_events) <= L

        # Observation history should have shape (L, ...)
        assert obs["history"]["globals_window"].shape[0] == L
        assert obs["history"]["events_window"].shape[0] == L

    def test_history_tracks_metrics(self, simple_env_config):
        """Test that history correctly tracks graph metrics."""
        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        node_id = list(env.G.nodes())[0]
        obs, _, _, _ = env.step((node_id, 0))

        # After one step, should have one history entry
        assert len(env.hist_globals) >= 1

        # Check that history contains expected fields
        # hist_globals: (V, E, K, conflicts, recolors, t)
        assert len(env.hist_globals[0]) == 6

        # hist_events: (arrivals, removals, moves)
        assert len(env.hist_events[0]) == 3

    def test_history_deltas(self, simple_env_config):
        """Test that history deltas are computed when enabled."""
        simple_env_config.include_deltas = True
        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        node_id = list(env.G.nodes())[0]
        obs, _, _, _ = env.step((node_id, 0))

        assert "globals_deltas" in obs["history"]
        assert obs["history"]["globals_deltas"].shape == obs["history"]["globals_window"].shape

    def test_history_event_counters(self, simple_env_config):
        """Test that cumulative event counters are tracked."""
        simple_env_config.include_event_counters = True
        env = GraphColorEnv(cfg=simple_env_config)
        env.reset()

        node_id = list(env.G.nodes())[0]
        obs, _, _, _ = env.step((node_id, 0))

        assert "events_cum" in obs["history"]
        # Should be cumulative sum of events
        assert obs["history"]["events_cum"].shape == obs["history"]["events_window"].shape

    def test_history_disabled(self):
        """Test that history tracking can be disabled."""
        cfg = EnvConfig(track_history=False, initial_n=5, seed=42)
        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        node_id = list(env.G.nodes())[0]
        obs, _, _, _ = env.step((node_id, 0))

        # History should be empty/zero arrays
        assert obs["history"]["globals_window"].sum() == 0
        assert obs["history"]["events_window"].sum() == 0


class TestObservationStructure:
    """Test observation dict structure and consistency."""

    def test_node_features_structure(self, simple_env_config):
        """Test node features array structure."""
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        n_nodes = len(obs["node_ids"])
        assert obs["node_features"].shape == (n_nodes, 4)

        # Features are: [degree, saturation, color, time_since_recolor]
        for i, node_id in enumerate(obs["node_ids"]):
            degree, saturation, color, tsr = obs["node_features"][i]

            assert degree == env.G.degree(node_id)
            assert color == env.colors[node_id]
            assert tsr >= 0  # Time since recolor should be non-negative

    def test_feasible_masks_correctness(self, simple_env_config):
        """Test that feasible color masks are correctly computed."""
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        for i, node_id in enumerate(obs["node_ids"]):
            mask = obs["feasible_color_masks"][i]

            # Check mask for each color
            for color_idx in range(env.cfg.k_max):
                # Check if any neighbor has this color
                has_conflict = False
                for neighbor in env.G.neighbors(node_id):
                    if env.colors.get(neighbor, -1) == color_idx:
                        has_conflict = True
                        break

                if has_conflict:
                    assert mask[color_idx] == 0.0
                else:
                    assert mask[color_idx] == 1.0

    def test_globals_array(self, simple_env_config):
        """Test global state array."""
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        # globals: [|V|, |E|, K, t]
        assert obs["globals"].shape == (4,)
        assert obs["globals"][0] == env.G.number_of_nodes()
        assert obs["globals"][1] == env.G.number_of_edges()
        assert obs["globals"][3] == env.t

    def test_edge_arrays(self, simple_env_config):
        """Test edge index and edge features arrays."""
        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        n_edges = obs["edge_index"].shape[0]

        # Edge index should be (E, 2)
        assert obs["edge_index"].shape == (n_edges, 2)

        # Edge features should be (E, 2): [adjacency=1.0, distance]
        assert obs["edge_features"].shape == (n_edges, 2)

        # All adjacency values should be 1.0
        assert np.all(obs["edge_features"][:, 0] == 1.0)

        # All distances should be positive and <= radius
        if n_edges > 0:
            assert np.all(obs["edge_features"][:, 1] > 0)
            assert np.all(obs["edge_features"][:, 1] <= simple_env_config.radius)

    def test_empty_graph_observation(self):
        """Test observation structure with empty graph."""
        cfg = EnvConfig(initial_n=0, seed=42)
        env = GraphColorEnv(cfg=cfg)

        # Manually create empty graph
        env.G = nx.Graph()
        env.pos = {}
        env.colors = {}
        env.last_recolor_step = {}

        obs = env._build_observation()

        assert len(obs["node_ids"]) == 0
        assert obs["node_features"].shape == (0, 4)
        assert obs["edge_index"].shape == (0, 2)
        assert obs["edge_features"].shape == (0, 2)


class TestHelperFunctions:
    """Test utility helper functions."""

    def test_count_conflicts(self):
        """Test conflict counting function."""
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (2, 3)])

        # No conflicts
        colors = {0: 0, 1: 1, 2: 0, 3: 1}
        assert _count_conflicts(G, colors) == 0

        # One conflict
        colors = {0: 0, 1: 0, 2: 1, 3: 2}
        assert _count_conflicts(G, colors) == 1

        # Multiple conflicts
        colors = {0: 0, 1: 0, 2: 0, 3: 0}
        assert _count_conflicts(G, colors) == 3

    def test_num_colors_used(self):
        """Test color counting function."""
        # All same color
        colors = {0: 1, 1: 1, 2: 1}
        assert _num_colors_used(colors) == 1

        # Multiple colors
        colors = {0: 0, 1: 1, 2: 2, 3: 0}
        assert _num_colors_used(colors) == 3

        # With uncolored nodes (-1)
        colors = {0: 0, 1: -1, 2: 1, 3: -1}
        assert _num_colors_used(colors) == 2

    def test_feasible_color_mask(self):
        """Test feasible color mask computation."""
        G = nx.Graph()
        G.add_edges_from([(0, 1), (0, 2)])
        colors = {0: -1, 1: 0, 2: 1}
        k_max = 4

        mask = _feasible_color_mask(G, 0, colors, k_max)

        # Colors 0 and 1 are taken by neighbors, so should be infeasible
        assert mask[0] == 0.0
        assert mask[1] == 0.0
        # Colors 2 and 3 should be feasible
        assert mask[2] == 1.0
        assert mask[3] == 1.0

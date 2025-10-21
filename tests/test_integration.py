"""
Integration tests for end-to-end scenarios.

Tests cover:
- Full episode rollouts in synthetic and replay modes
- State consistency throughout episodes
- Edge cases (graph overflow, empty graph)
- Deterministic behavior with seeding
- Dataset generation and replay fidelity
- Multi-episode testing
"""
import pytest
import numpy as np
import os

from src.env.graph_env import GraphColorEnv, EnvConfig
from src.env.gym_wrapper import Wrapper
from src.data.synthetic import SynthConfig, generate_synthetic_dataset
from src.env.datasets import SynthDataset, SynthEpisode

from tests.fixtures import (
    simple_env_config, minimal_env_config, temp_dataset, deterministic_seed
)


class TestFullEpisodeRollouts:
    """Test complete episode rollouts."""

    def test_random_policy_synthetic_mode(self, simple_env_config):
        """Test full episode with random actions in synthetic mode."""
        simple_env_config.horizon = 50
        simple_env_config.seed = 42

        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        total_reward = 0
        steps = 0

        for step in range(simple_env_config.horizon + 10):
            # Random valid action
            if len(obs["node_ids"]) == 0:
                break

            node_idx = np.random.randint(0, len(obs["node_ids"]))
            node_id = obs["node_ids"][node_idx]
            color = np.random.randint(0, simple_env_config.k_max)

            obs, reward, done, info = env.step((node_id, color))
            total_reward += reward
            steps += 1

            # Validate observation structure
            assert "node_features" in obs
            assert "globals" in obs
            assert obs["globals"].shape == (4,)

            if done:
                break

        assert steps > 0
        assert steps <= simple_env_config.horizon + 1

    def test_random_policy_replay_mode(self, temp_dataset):
        """Test full episode with random actions in replay mode."""
        env = GraphColorEnv(
            replay_meta_path=temp_dataset["meta_path"],
            replay_ep_idx=0
        )
        obs = env.reset()

        horizon = env.cfg.horizon
        total_reward = 0
        steps = 0

        for step in range(horizon + 5):
            if len(obs["node_ids"]) == 0:
                break

            node_idx = np.random.randint(0, len(obs["node_ids"]))
            node_id = obs["node_ids"][node_idx]
            color = np.random.randint(0, env.cfg.k_max)

            obs, reward, done, info = env.step((node_id, color))
            total_reward += reward
            steps += 1

            if done:
                break

        assert steps > 0
        assert steps <= horizon + 1

    def test_greedy_policy_minimizes_conflicts(self, minimal_env_config):
        """Test that greedy policy (always choose feasible color) has no conflicts."""
        minimal_env_config.horizon = 20
        minimal_env_config.p_arrival = 0.0
        minimal_env_config.p_remove = 0.0
        minimal_env_config.motion_sigma = 0.0

        env = GraphColorEnv(cfg=minimal_env_config)
        obs = env.reset()

        for step in range(minimal_env_config.horizon):
            if len(obs["node_ids"]) == 0:
                break

            # Pick first node with a conflict or arbitrary node
            node_idx = 0
            node_id = obs["node_ids"][node_idx]

            # Choose first feasible color
            mask = obs["feasible_color_masks"][node_idx]
            feasible_colors = np.where(mask > 0)[0]

            if len(feasible_colors) > 0:
                color = feasible_colors[0]
            else:
                color = 0

            obs, reward, done, info = env.step((node_id, color))

            # With greedy feasible coloring, conflicts should be zero
            assert info["conflicts"] == 0

            if done:
                break

    def test_wrapper_full_episode(self, simple_env_config):
        """Test full episode through wrapper."""
        simple_env_config.horizon = 30

        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        total_reward = 0
        steps = 0

        for _ in range(simple_env_config.horizon + 10):
            action = wrapper.action_space.sample()
            obs, reward, terminated, truncated, info = wrapper.step(action)

            total_reward += reward
            steps += 1

            # Verify observation stays in space
            assert wrapper.observation_space.contains(obs)

            if terminated or truncated:
                break

        assert steps > 0


class TestStateConsistency:
    """Test state consistency throughout episodes."""

    def test_observation_shapes_stable(self, simple_env_config):
        """Test that observation shapes remain stable."""
        simple_env_config.horizon = 40

        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        # Track shapes
        shape_log = []

        for step in range(simple_env_config.horizon):
            if len(obs["node_ids"]) == 0:
                break

            node_id = obs["node_ids"][0]
            color = 0

            shapes = {
                'n_nodes': len(obs["node_ids"]),
                'n_edges': obs["edge_index"].shape[0],
                'node_features': obs["node_features"].shape,
                'globals': obs["globals"].shape,
            }
            shape_log.append(shapes)

            obs, reward, done, info = env.step((node_id, color))

            if done:
                break

        # Verify globals shape is always (4,)
        for shapes in shape_log:
            assert shapes['globals'] == (4,)

        # Verify node_features always has 4 columns
        for shapes in shape_log:
            assert shapes['node_features'][1] == 4

    def test_node_ids_match_graph(self, simple_env_config):
        """Test that node_ids in observation match actual graph nodes."""
        simple_env_config.horizon = 30

        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        for step in range(simple_env_config.horizon):
            # Verify node_ids match graph
            assert set(obs["node_ids"]) == set(env.G.nodes())

            if len(obs["node_ids"]) == 0:
                break

            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            if done:
                break

    def test_edge_count_consistency(self, simple_env_config):
        """Test that edge count in observation matches graph."""
        simple_env_config.horizon = 30

        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        for step in range(simple_env_config.horizon):
            # Verify edge count
            assert obs["edge_index"].shape[0] == env.G.number_of_edges()
            assert obs["globals"][1] == env.G.number_of_edges()

            if len(obs["node_ids"]) == 0:
                break

            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            if done:
                break

    def test_history_accumulation(self, simple_env_config):
        """Test that history accumulates correctly over time."""
        simple_env_config.history_window = 10
        simple_env_config.track_history = True

        env = GraphColorEnv(cfg=simple_env_config)
        obs = env.reset()

        for step in range(15):
            if len(obs["node_ids"]) == 0:
                break

            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            # History length should grow up to window size
            expected_len = min(step + 1, simple_env_config.history_window)
            assert len(env.hist_globals) == expected_len

            if done:
                break


class TestEdgeCaseScenarios:
    """Test edge cases and boundary conditions."""

    def test_graph_overflow_termination(self):
        """Test that episode terminates when graph exceeds max_nodes."""
        cfg = EnvConfig(
            initial_n=15,
            max_nodes=20,
            p_arrival=1.0,  # Always add nodes
            p_remove=0.0,   # Never remove
            horizon=100,
            seed=42
        )

        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        for step in range(50):
            if len(obs["node_ids"]) == 0:
                break

            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            if done:
                # Should terminate due to overflow
                assert env.G.number_of_nodes() > cfg.max_nodes or env.episode_steps >= cfg.horizon
                break

    def test_graph_depletion_recovery(self):
        """Test behavior when all nodes are removed."""
        cfg = EnvConfig(
            initial_n=5,
            p_arrival=0.0,
            p_remove=0.9,  # Very high removal rate
            horizon=50,
            seed=42
        )

        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        hit_empty = False

        for step in range(cfg.horizon):
            if len(obs["node_ids"]) == 0:
                hit_empty = True
                # Environment should handle empty graph gracefully
                assert obs["node_features"].shape == (0, 4)
                assert obs["edge_index"].shape == (0, 2)

            if len(obs["node_ids"]) > 0:
                node_id = obs["node_ids"][0]
            else:
                node_id = 0  # Dummy action for empty graph

            obs, reward, done, info = env.step((node_id, 0))

            if done:
                break

        # With high removal and no arrivals, should have hit empty graph
        assert hit_empty or env.G.number_of_nodes() == 0

    def test_single_node_stability(self):
        """Test environment with single node throughout episode."""
        cfg = EnvConfig(
            initial_n=1,
            p_arrival=0.0,
            p_remove=0.0,
            motion_sigma=0.0,
            horizon=20,
            seed=42
        )

        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        for step in range(cfg.horizon):
            assert len(obs["node_ids"]) == 1
            assert obs["edge_index"].shape[0] == 0  # No edges with single node

            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            # No conflicts possible with single node
            assert info["conflicts"] == 0

            if done:
                break

    def test_dense_graph_performance(self):
        """Test environment with dense graph (high connectivity)."""
        cfg = EnvConfig(
            initial_n=30,
            radius=0.8,  # Large radius = dense graph
            k_max=6,
            horizon=20,
            p_arrival=0.0,
            p_remove=0.0,
            motion_sigma=0.0,
            seed=42
        )

        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        # Should handle dense graphs without errors
        for step in range(cfg.horizon):
            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))

            # Verify observation is valid
            assert obs["edge_index"].shape[1] == 2

            if done:
                break


class TestDeterministicBehavior:
    """Test deterministic behavior with seeding."""

    def test_same_seed_same_trajectory(self, deterministic_seed):
        """Test that same seed produces same trajectory."""
        cfg1 = EnvConfig(initial_n=15, horizon=20, seed=deterministic_seed)
        cfg2 = EnvConfig(initial_n=15, horizon=20, seed=deterministic_seed)

        env1 = GraphColorEnv(cfg=cfg1)
        env2 = GraphColorEnv(cfg=cfg2)

        obs1 = env1.reset()
        obs2 = env2.reset()

        # Use same actions for both
        for step in range(20):
            if len(obs1["node_ids"]) == 0 or len(obs2["node_ids"]) == 0:
                break

            # Same action
            node_id = obs1["node_ids"][0]
            color = 0

            obs1, reward1, done1, info1 = env1.step((node_id, color))
            obs2, reward2, done2, info2 = env2.step((node_id, color))

            # Should have same results
            assert reward1 == reward2
            assert done1 == done2
            assert len(obs1["node_ids"]) == len(obs2["node_ids"])

            if done1:
                break

    def test_different_seeds_different_trajectories(self):
        """Test that different seeds produce different trajectories."""
        cfg1 = EnvConfig(initial_n=15, horizon=20, seed=111)
        cfg2 = EnvConfig(initial_n=15, horizon=20, seed=222)

        env1 = GraphColorEnv(cfg=cfg1)
        env2 = GraphColorEnv(cfg=cfg2)

        obs1 = env1.reset()
        obs2 = env2.reset()

        # Likely to be different (not guaranteed but very probable)
        different = False
        if env1.G.number_of_nodes() != env2.G.number_of_nodes():
            different = True
        elif env1.G.number_of_edges() != env2.G.number_of_edges():
            different = True
        else:
            # Check if node features differ
            if not np.array_equal(obs1["node_features"], obs2["node_features"]):
                different = True

        # With different seeds, should very likely be different
        # (Not strictly guaranteed but probability is extremely high)
        assert different or cfg1.seed == cfg2.seed


class TestDatasetIntegration:
    """Test dataset generation and replay fidelity."""

    def test_dataset_generation(self, tmp_path):
        """Test synthetic dataset generation completes successfully."""
        dataset_dir = tmp_path / "test_synth"
        cfg = SynthConfig(
            num_episodes=3,
            horizon=15,
            initial_n=8,
            radius=0.3,
            out_dir=str(dataset_dir),
            seed=999
        )

        generate_synthetic_dataset(cfg)

        # Check files were created
        meta_path = dataset_dir / "meta.json"
        assert meta_path.exists()

        # Check episode files
        for i in range(3):
            ep_path = dataset_dir / f"episode_{i:04d}.npz"
            assert ep_path.exists()

    def test_dataset_loading(self, temp_dataset):
        """Test that generated dataset can be loaded."""
        dataset = SynthDataset(temp_dataset["meta_path"])

        assert len(dataset) == temp_dataset["config"].num_episodes

        # Load first episode
        episode = dataset.episode(0)
        assert episode.horizon == temp_dataset["config"].horizon

        # Get first snapshot
        snap = episode.get_step(0)
        assert "node_ids" in snap
        assert "positions" in snap
        assert "edges" in snap

    def test_replay_fidelity(self, temp_dataset):
        """Test that replay mode exactly matches dataset snapshots."""
        env = GraphColorEnv(
            replay_meta_path=temp_dataset["meta_path"],
            replay_ep_idx=0
        )

        # Load episode directly
        episode = env.replay_episode

        # Reset environment
        obs = env.reset()

        # Check that t=0 matches first snapshot
        snap0 = episode.get_step(0)
        assert set(obs["node_ids"]) == set(snap0["node_ids"].tolist())

        # Take steps and verify graph matches snapshots
        for t in range(1, min(5, episode.horizon)):
            node_id = obs["node_ids"][0] if len(obs["node_ids"]) > 0 else 0
            obs, reward, done, info = env.step((node_id, 0))

            # Get corresponding snapshot
            snap = episode.get_step(t)

            # Verify node count matches
            assert len(obs["node_ids"]) == len(snap["node_ids"])

            if done:
                break

    def test_multiple_episodes_in_dataset(self, temp_dataset):
        """Test loading different episodes from dataset."""
        dataset = SynthDataset(temp_dataset["meta_path"])

        for ep_idx in range(len(dataset)):
            env = GraphColorEnv(
                replay_meta_path=temp_dataset["meta_path"],
                replay_ep_idx=ep_idx
            )

            obs = env.reset()

            # Should successfully load and initialize
            assert len(obs["node_ids"]) >= 0
            assert env.replay_ep_idx == ep_idx


class TestMultiEpisodeConsistency:
    """Test consistency across multiple episodes."""

    def test_reset_clears_state_properly(self, simple_env_config):
        """Test that reset properly clears state between episodes."""
        env = GraphColorEnv(cfg=simple_env_config)

        # Run first episode
        obs = env.reset()
        for _ in range(10):
            if len(obs["node_ids"]) == 0:
                break
            node_id = obs["node_ids"][0]
            obs, _, _, _ = env.step((node_id, 0))

        # Reset for second episode
        obs2 = env.reset()

        # State should be reset
        assert env.t == 0
        assert env.episode_steps == 0
        assert len(env.hist_globals) == 0
        assert len(env.hist_events) == 0

    def test_multiple_episodes_same_seed(self, deterministic_seed):
        """Test that resetting with same seed gives same initial state."""
        cfg = EnvConfig(initial_n=10, seed=deterministic_seed)
        env = GraphColorEnv(cfg=cfg)

        obs1 = env.reset()
        initial_nodes_1 = env.G.number_of_nodes()

        # Run episode
        for _ in range(5):
            if len(obs1["node_ids"]) == 0:
                break
            obs1, _, _, _ = env.step((obs1["node_ids"][0], 0))

        # Reset with same seed
        env.cfg.seed = deterministic_seed
        np.random.seed(deterministic_seed)
        obs2 = env.reset()
        initial_nodes_2 = env.G.number_of_nodes()

        # Should have same initial state
        assert initial_nodes_1 == initial_nodes_2

    def test_wrapper_multi_episode(self, simple_env_config):
        """Test wrapper across multiple episodes."""
        simple_env_config.horizon = 15
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        for episode in range(3):
            obs, info = wrapper.reset(seed=42 + episode)

            for step in range(simple_env_config.horizon):
                action = wrapper.action_space.sample()
                obs, reward, terminated, truncated, info = wrapper.step(action)

                assert wrapper.observation_space.contains(obs)

                if terminated or truncated:
                    break


class TestPerformanceAndScalability:
    """Test performance with various graph sizes."""

    def test_small_graph_performance(self):
        """Test with small graphs (< 10 nodes)."""
        cfg = EnvConfig(initial_n=5, horizon=20, seed=42)
        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        for _ in range(cfg.horizon):
            if len(obs["node_ids"]) == 0:
                break
            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))
            if done:
                break

        # Should complete without issues
        assert True

    def test_medium_graph_performance(self):
        """Test with medium graphs (20-50 nodes)."""
        cfg = EnvConfig(initial_n=35, horizon=30, seed=42)
        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        for _ in range(cfg.horizon):
            if len(obs["node_ids"]) == 0:
                break
            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))
            if done:
                break

        # Should complete without issues
        assert True

    def test_large_graph_performance(self):
        """Test with large graphs (50-100 nodes)."""
        cfg = EnvConfig(
            initial_n=70,
            max_nodes=150,
            horizon=20,
            radius=0.15,  # Sparser graph to keep edges manageable
            seed=42
        )
        env = GraphColorEnv(cfg=cfg)
        obs = env.reset()

        for _ in range(cfg.horizon):
            if len(obs["node_ids"]) == 0:
                break
            node_id = obs["node_ids"][0]
            obs, reward, done, info = env.step((node_id, 0))
            if done:
                break

        # Should complete without issues
        assert True

"""
Comprehensive tests for Gymnasium wrapper.

Tests cover:
- Observation and action space definitions
- Padding and fixed-shape conversions
- Action translation (index to node_id)
- Info dict and action masking
- Gymnasium API compliance
- Integration with RL libraries
"""
import pytest
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.env.gym_wrapper import Wrapper
from src.env.graph_env import EnvConfig
from tests.fixtures import simple_env_config, minimal_env_config, temp_dataset


class TestSpaceDefinitions:
    """Test observation and action space definitions."""

    def test_observation_space_structure(self, simple_env_config):
        """Test that observation space is properly defined."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100, max_edges=500)

        assert isinstance(wrapper.observation_space, spaces.Dict)

        # Check all required keys
        required_keys = [
            "node_features", "feasible_masks", "node_mask", "globals",
            "edge_index", "edge_features", "history_globals", "history_events"
        ]
        for key in required_keys:
            assert key in wrapper.observation_space.spaces, f"Missing space: {key}"

    def test_observation_space_shapes(self, simple_env_config):
        """Test observation space shapes match configuration."""
        max_nodes = 100
        max_edges = 500
        k_max = simple_env_config.k_max
        history_window = simple_env_config.history_window

        wrapper = Wrapper(
            env_config=simple_env_config,
            max_nodes=max_nodes,
            max_edges=max_edges
        )

        obs_space = wrapper.observation_space

        assert obs_space["node_features"].shape == (max_nodes, 4)
        assert obs_space["feasible_masks"].shape == (max_nodes, k_max)
        assert obs_space["node_mask"].shape == (max_nodes,)
        assert obs_space["globals"].shape == (4,)
        assert obs_space["edge_index"].shape == (max_edges, 2)
        assert obs_space["edge_features"].shape == (max_edges, 2)
        assert obs_space["history_globals"].shape == (history_window, 6)
        assert obs_space["history_events"].shape == (history_window, 3)

    def test_action_space_definition(self, simple_env_config):
        """Test action space is MultiDiscrete."""
        max_nodes = 100
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=max_nodes)

        assert isinstance(wrapper.action_space, spaces.MultiDiscrete)
        assert wrapper.action_space.nvec[0] == max_nodes
        assert wrapper.action_space.nvec[1] == simple_env_config.k_max

    def test_max_nodes_validation(self, simple_env_config):
        """Test that wrapper validates max_nodes against env config."""
        simple_env_config.max_nodes = 150

        # Should raise error if wrapper max_nodes < env max_nodes
        with pytest.raises(ValueError):
            Wrapper(env_config=simple_env_config, max_nodes=100)

        # Should succeed if wrapper max_nodes >= env max_nodes
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=200)
        assert wrapper.max_nodes == 200


class TestPaddingBehavior:
    """Test observation padding to fixed shapes."""

    def test_node_features_padding(self, simple_env_config):
        """Test that node features are padded correctly."""
        max_nodes = 100
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=max_nodes)

        obs, info = wrapper.reset(seed=42)

        # Check shape is padded
        assert obs["node_features"].shape == (max_nodes, 4)

        # Check that actual nodes have non-zero features
        n_valid = info["n_valid_nodes"]
        assert n_valid > 0

        # Padding should be zeros
        if n_valid < max_nodes:
            assert np.all(obs["node_features"][n_valid:] == 0)

    def test_node_mask_correctness(self, simple_env_config):
        """Test that node mask indicates valid vs padding nodes."""
        max_nodes = 100
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=max_nodes)

        obs, info = wrapper.reset(seed=42)

        n_valid = info["n_valid_nodes"]
        node_mask = obs["node_mask"]

        # First n_valid entries should be 1.0
        assert np.all(node_mask[:n_valid] == 1.0)

        # Remaining should be 0.0
        if n_valid < max_nodes:
            assert np.all(node_mask[n_valid:] == 0.0)

    def test_edge_index_padding(self, simple_env_config):
        """Test that edge index is padded with -1."""
        max_edges = 500
        wrapper = Wrapper(env_config=simple_env_config, max_edges=max_edges)

        obs, info = wrapper.reset(seed=42)

        edge_index = obs["edge_index"]
        assert edge_index.shape == (max_edges, 2)

        # Find first -1 entry (marks padding start)
        padding_start = None
        for i in range(max_edges):
            if edge_index[i, 0] == -1:
                padding_start = i
                break

        # All entries after padding_start should be -1
        if padding_start is not None and padding_start < max_edges - 1:
            assert np.all(edge_index[padding_start:] == -1)

    def test_edge_features_padding(self, simple_env_config):
        """Test that edge features are padded with zeros."""
        max_edges = 500
        wrapper = Wrapper(env_config=simple_env_config, max_edges=max_edges)

        obs, info = wrapper.reset(seed=42)

        edge_features = obs["edge_features"]
        assert edge_features.shape == (max_edges, 2)

        # Corresponding to padded edge_index, edge_features should be zero
        edge_index = obs["edge_index"]
        for i in range(max_edges):
            if edge_index[i, 0] == -1:
                assert np.all(edge_features[i] == 0.0)

    def test_feasible_masks_padding(self, simple_env_config):
        """Test that feasible color masks are padded."""
        max_nodes = 100
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=max_nodes)

        obs, info = wrapper.reset(seed=42)

        n_valid = info["n_valid_nodes"]
        feasible_masks = obs["feasible_masks"]

        # Padding rows should be all zeros
        if n_valid < max_nodes:
            assert np.all(feasible_masks[n_valid:] == 0.0)

    def test_zero_nodes_case(self):
        """Test padding behavior with empty graph."""
        cfg = EnvConfig(initial_n=0, seed=42)
        wrapper = Wrapper(env_config=cfg, max_nodes=50)

        # Manually set empty graph
        wrapper.env.G.clear()
        wrapper.env.pos = {}
        wrapper.env.colors = {}
        wrapper.env.last_recolor_step = {}

        raw_obs = wrapper.env._build_observation()
        obs = wrapper._pad_observation(raw_obs)

        # Everything should be padding
        assert np.all(obs["node_mask"] == 0.0)
        assert np.all(obs["node_features"] == 0.0)
        assert np.all(obs["edge_index"] == -1)

    def test_single_node_case(self, minimal_env_config):
        """Test padding with single node graph."""
        minimal_env_config.initial_n = 1
        wrapper = Wrapper(env_config=minimal_env_config, max_nodes=50)

        obs, info = wrapper.reset(seed=42)

        assert info["n_valid_nodes"] == 1
        assert obs["node_mask"][0] == 1.0
        assert np.all(obs["node_mask"][1:] == 0.0)


class TestActionTranslation:
    """Test action translation from index to node_id."""

    def test_valid_action_translation(self, simple_env_config):
        """Test that valid actions are translated correctly."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        node_ids = info["node_ids"]
        n_valid = len(node_ids)

        # Pick a valid node index and color
        node_idx = 0
        color = 1

        node_id, translated_color = wrapper._translate_action(np.array([node_idx, color]))

        assert node_id == node_ids[node_idx]
        assert translated_color == color

    def test_action_clamping_to_valid_range(self, simple_env_config):
        """Test that out-of-range node index is clamped."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        node_ids = info["node_ids"]
        n_valid = len(node_ids)

        # Request index beyond valid nodes
        node_idx = n_valid + 10
        color = 0

        node_id, translated_color = wrapper._translate_action(np.array([node_idx, color]))

        # Should clamp to last valid node
        assert node_id == node_ids[-1]
        assert translated_color == color

    def test_invalid_color_raises_error(self, simple_env_config):
        """Test that invalid color raises ValueError."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        # Invalid color (beyond k_max)
        invalid_color = wrapper.k_max + 5

        with pytest.raises(ValueError):
            wrapper._translate_action(np.array([0, invalid_color]))

    def test_negative_color_raises_error(self, simple_env_config):
        """Test that negative color raises ValueError."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        with pytest.raises(ValueError):
            wrapper._translate_action(np.array([0, -1]))

    def test_empty_graph_action_translation(self):
        """Test action translation with empty graph."""
        cfg = EnvConfig(initial_n=0, seed=42)
        wrapper = Wrapper(env_config=cfg, max_nodes=50)

        # Set empty graph
        wrapper._current_node_ids = []

        # Should return dummy action (0, 0)
        node_id, color = wrapper._translate_action(np.array([0, 0]))
        assert node_id == 0
        assert color == 0


class TestInfoDict:
    """Test info dictionary and action masking."""

    def test_info_contains_action_mask(self, simple_env_config):
        """Test that info dict contains action mask."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        assert "action_mask" in info
        assert info["action_mask"].shape == (wrapper.max_nodes, wrapper.k_max)

    def test_info_contains_metadata(self, simple_env_config):
        """Test that info dict contains useful metadata."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        assert "n_valid_nodes" in info
        assert "node_ids" in info
        assert isinstance(info["n_valid_nodes"], int)
        assert isinstance(info["node_ids"], list)

    def test_action_mask_matches_feasible_masks(self, simple_env_config):
        """Test that action mask equals feasible masks."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        # Action mask should match feasible masks from observation
        np.testing.assert_array_equal(
            info["action_mask"],
            obs["feasible_masks"]
        )

    def test_step_info_includes_rewards(self, simple_env_config):
        """Test that step info includes reward components."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, info = wrapper.reset(seed=42)

        # Take a step
        action = wrapper.action_space.sample()
        obs, reward, terminated, truncated, info = wrapper.step(action)

        # Info should contain reward components from base env
        reward_keys = ["conflicts", "colors_used", "churn", "reward"]
        for key in reward_keys:
            assert key in info


class TestGymnasiumAPICompliance:
    """Test compliance with Gymnasium API."""

    def test_reset_signature(self, simple_env_config):
        """Test reset returns (obs, info)."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        result = wrapper.reset(seed=42)

        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, dict)
        assert isinstance(info, dict)

    def test_step_signature(self, simple_env_config):
        """Test step returns (obs, reward, terminated, truncated, info)."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        action = wrapper.action_space.sample()
        result = wrapper.step(action)

        assert len(result) == 5
        obs, reward, terminated, truncated, info = result

        assert isinstance(obs, dict)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_seed_parameter(self, simple_env_config):
        """Test that seed parameter affects environment."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        obs1, _ = wrapper.reset(seed=123)
        obs2, _ = wrapper.reset(seed=123)

        # Same seed should produce same initial state
        np.testing.assert_array_equal(
            obs1["node_features"],
            obs2["node_features"]
        )

    def test_terminated_vs_truncated(self, minimal_env_config):
        """Test distinction between terminated and truncated."""
        minimal_env_config.horizon = 5
        minimal_env_config.max_nodes = 20

        wrapper = Wrapper(env_config=minimal_env_config, max_nodes=50)
        wrapper.reset(seed=42)

        # Run until episode ends
        for _ in range(20):
            action = wrapper.action_space.sample()
            obs, reward, terminated, truncated, info = wrapper.step(action)

            if terminated or truncated:
                break

        # Should be truncated (horizon) not terminated (overflow)
        # unless graph grew beyond max_nodes
        if wrapper.env.G.number_of_nodes() > minimal_env_config.max_nodes:
            assert terminated is True
        else:
            assert truncated is True

    def test_observation_in_space(self, simple_env_config):
        """Test that observations are within observation space."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        obs, _ = wrapper.reset(seed=42)

        # Check observation is in defined space
        assert wrapper.observation_space.contains(obs)

        # Take a step and check again
        action = wrapper.action_space.sample()
        obs, _, _, _, _ = wrapper.step(action)

        assert wrapper.observation_space.contains(obs)

    def test_action_space_sampling(self, simple_env_config):
        """Test that action space can be sampled."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        # Sample multiple actions
        for _ in range(10):
            action = wrapper.action_space.sample()
            assert wrapper.action_space.contains(action)

            # Action should be valid
            obs, reward, terminated, truncated, info = wrapper.step(action)

            if terminated or truncated:
                break

    def test_render_method(self, simple_env_config):
        """Test that render method exists and doesn't crash."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        # Should not raise error (even without matplotlib)
        try:
            wrapper.render()
        except ImportError:
            # Expected if matplotlib not installed
            pass

    def test_close_method(self, simple_env_config):
        """Test that close method exists."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.close()  # Should not raise error


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_action_returns_zero_reward(self, simple_env_config):
        """Test that invalid actions return zero reward and current state."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs_before, _ = wrapper.reset(seed=42)

        # Invalid action (color out of range, should be caught in translation)
        invalid_action = np.array([0, -5])

        obs_after, reward, terminated, truncated, info = wrapper.step(invalid_action)

        # Should return zero reward
        assert reward == 0.0
        assert "error" in info

    def test_action_as_list(self, simple_env_config):
        """Test that action can be provided as list."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        # Action as list instead of numpy array
        action = [0, 1]
        obs, reward, terminated, truncated, info = wrapper.step(action)

        # Should work without error
        assert isinstance(reward, (int, float))

    def test_action_as_tuple(self, simple_env_config):
        """Test that action can be provided as tuple."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        # Action as tuple
        action = (0, 1)
        obs, reward, terminated, truncated, info = wrapper.step(action)

        # Should work without error
        assert isinstance(reward, (int, float))

    def test_multiple_reset_calls(self, simple_env_config):
        """Test that environment can be reset multiple times."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        for _ in range(5):
            obs, info = wrapper.reset(seed=42)
            assert wrapper.observation_space.contains(obs)
            assert info["n_valid_nodes"] > 0

    def test_step_before_reset_fails_gracefully(self, simple_env_config):
        """Test that step before reset doesn't crash."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        # Environment is actually reset in __init__, so this should work
        # but let's ensure it doesn't crash
        action = wrapper.action_space.sample()
        obs, reward, terminated, truncated, info = wrapper.step(action)

        assert isinstance(obs, dict)

    def test_replay_mode_wrapper(self, temp_dataset):
        """Test wrapper with replay mode environment."""
        wrapper = Wrapper(
            env_config=None,
            max_nodes=50,
            max_edges=200,
            replay_meta_path=temp_dataset["meta_path"],
            replay_ep_idx=0
        )

        obs, info = wrapper.reset()

        assert wrapper.observation_space.contains(obs)
        assert info["n_valid_nodes"] > 0

        # Take a step in replay mode
        action = wrapper.action_space.sample()
        obs, reward, terminated, truncated, info = wrapper.step(action)

        assert isinstance(reward, (int, float))


class TestRLLibraryIntegration:
    """Test integration with RL libraries."""

    def test_stable_baselines3_compatibility(self, simple_env_config):
        """Test that wrapper is compatible with Stable-Baselines3."""
        try:
            from stable_baselines3.common.env_checker import check_env
        except ImportError:
            pytest.skip("stable-baselines3 not installed")

        simple_env_config.horizon = 10  # Short episodes for quick test
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        # SB3's environment checker validates Gymnasium API compliance
        try:
            check_env(wrapper, warn=True)
        except Exception as e:
            pytest.fail(f"SB3 env check failed: {e}")

    def test_ppo_agent_creation(self, simple_env_config):
        """Test creating a PPO agent with the wrapper."""
        try:
            from stable_baselines3 import PPO
        except ImportError:
            pytest.skip("stable-baselines3 not installed")

        simple_env_config.horizon = 10
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)

        # Should be able to create PPO agent without errors
        try:
            model = PPO("MultiInputPolicy", wrapper, verbose=0)
            assert model is not None
        except Exception as e:
            pytest.fail(f"PPO agent creation failed: {e}")

    def test_short_training_run(self, minimal_env_config):
        """Test a very short training run to verify everything works."""
        try:
            from stable_baselines3 import PPO
        except ImportError:
            pytest.skip("stable-baselines3 not installed")

        minimal_env_config.horizon = 5
        wrapper = Wrapper(env_config=minimal_env_config, max_nodes=50)

        try:
            model = PPO("MultiInputPolicy", wrapper, verbose=0)
            # Train for just a few steps
            model.learn(total_timesteps=20)
        except Exception as e:
            pytest.fail(f"Short training run failed: {e}")


class TestObservationConsistency:
    """Test observation consistency across episodes."""

    def test_observation_shape_stability(self, simple_env_config):
        """Test that observation shapes remain constant throughout episode."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        obs, _ = wrapper.reset(seed=42)

        initial_shapes = {k: v.shape for k, v in obs.items()}

        # Take multiple steps
        for _ in range(20):
            action = wrapper.action_space.sample()
            obs, _, terminated, truncated, _ = wrapper.step(action)

            # Check shapes haven't changed
            for key, expected_shape in initial_shapes.items():
                assert obs[key].shape == expected_shape, \
                    f"Shape mismatch for {key}: {obs[key].shape} != {expected_shape}"

            if terminated or truncated:
                break

    def test_node_mask_consistency(self, simple_env_config):
        """Test that node mask correctly tracks graph changes."""
        wrapper = Wrapper(env_config=simple_env_config, max_nodes=100)
        wrapper.reset(seed=42)

        for _ in range(10):
            action = wrapper.action_space.sample()
            obs, _, terminated, truncated, info = wrapper.step(action)

            # Node mask should match n_valid_nodes
            n_valid = info["n_valid_nodes"]
            node_mask = obs["node_mask"]

            assert node_mask[:n_valid].sum() == n_valid
            assert node_mask[n_valid:].sum() == 0

            if terminated or truncated:
                break

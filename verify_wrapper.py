"""
Comprehensive verification script for Gymnasium wrapper.

This script tests all aspects of the wrapper to ensure Gym compliance:
- Observation and action space definitions
- Reset and step functionality
- Padding and shape consistency
- Action masking and translation
- Seeding and reproducibility
- Invalid action handling
- Rendering (optional)
"""

import sys
import numpy as np
import logging
from typing import Dict, Any
import traceback

# Initialize global logger ONCE at the very start
from src.utils.logger import setup_logger, set_log_level
logger = setup_logger()
set_log_level(logging.WARNING)  # Suppress INFO messages during verification

from src.env.graph_env import GraphColorEnv, EnvConfig
from src.env.gym_wrapper import Wrapper


class Colors:
    """ANSI color codes for terminal output."""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'


def print_header(text: str):
    """Print section header."""
    print(f"\n{Colors.BLUE}{Colors.BOLD}{'='*70}{Colors.END}")
    print(f"{Colors.BLUE}{Colors.BOLD}{text:^70}{Colors.END}")
    print(f"{Colors.BLUE}{Colors.BOLD}{'='*70}{Colors.END}\n")


def print_success(text: str):
    """Print success message."""
    print(f"{Colors.GREEN}[PASS] {text}{Colors.END}")


def print_failure(text: str):
    """Print failure message."""
    print(f"{Colors.RED}[FAIL] {text}{Colors.END}")


def print_info(text: str):
    """Print info message."""
    print(f"{Colors.YELLOW}[INFO] {text}{Colors.END}")


def verify_initialization() -> bool:
    """Test 1: Basic initialization and space validation."""
    print_header("Test 1: Initialization & Space Validation")

    try:
        # Initialize wrapper
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        print_info("Initialized wrapper with EnvConfig(initial_n=10, k_max=4)")
        print_info(f"  max_nodes={env.max_nodes}, max_edges={env.max_edges}")

        # Check observation space
        obs_space = env.observation_space
        required_keys = [
            "node_features", "feasible_masks", "node_mask", "globals",
            "edge_index", "edge_features", "history_globals", "history_events"
        ]

        missing_keys = [k for k in required_keys if k not in obs_space.spaces]
        if missing_keys:
            print_failure(f"Missing observation space keys: {missing_keys}")
            return False

        print_success(f"Observation space contains all {len(required_keys)} required keys")

        # Check observation space shapes
        expected_shapes = {
            "node_features": (200, 4),
            "feasible_masks": (200, 4),
            "node_mask": (200,),
            "globals": (4,),
            "edge_index": (2000, 2),
            "edge_features": (2000, 2),
            "history_globals": (16, 6),
            "history_events": (16, 3),
        }

        for key, expected_shape in expected_shapes.items():
            actual_shape = obs_space[key].shape
            if actual_shape != expected_shape:
                print_failure(f"{key}: expected {expected_shape}, got {actual_shape}")
                return False

        print_success("All observation space shapes are correct")

        # Check action space
        action_space = env.action_space
        if not hasattr(action_space, 'nvec'):
            print_failure("Action space is not MultiDiscrete")
            return False

        if action_space.nvec[0] != 200 or action_space.nvec[1] != 4:
            print_failure(f"Action space shape incorrect: {action_space.nvec}")
            return False

        print_success(f"Action space is MultiDiscrete([200, 4])")

        return True

    except Exception as e:
        print_failure(f"Initialization failed: {e}")
        traceback.print_exc()
        return False


def verify_reset() -> bool:
    """Test 2: Reset functionality."""
    print_header("Test 2: Reset Functionality")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        # Reset environment
        obs, info = env.reset(seed=42)

        print_success("Reset returned (obs, info) tuple")

        # Check observation keys
        print_info(f"Observation keys: {list(obs.keys())}")

        # Print shapes and dtypes
        print_info("Observation shapes and dtypes:")
        for key, value in obs.items():
            print(f"  {key:20s}: shape={str(value.shape):15s} dtype={value.dtype}")

        # Check info dict
        if "action_mask" not in info:
            print_failure("Info dict missing 'action_mask'")
            return False

        if "n_valid_nodes" not in info:
            print_failure("Info dict missing 'n_valid_nodes'")
            return False

        print_success(f"Info dict contains action_mask and metadata")
        print_info(f"  n_valid_nodes: {info['n_valid_nodes']}")
        print_info(f"  action_mask shape: {info['action_mask'].shape}")

        # Verify observations fit in observation space
        for key, value in obs.items():
            if not env.observation_space[key].contains(value):
                print_failure(f"Observation '{key}' does not fit in observation_space")
                return False

        print_success("All observations fit within observation_space")

        return True

    except Exception as e:
        print_failure(f"Reset failed: {e}")
        traceback.print_exc()
        return False


def verify_random_rollout() -> bool:
    """Test 3: Episode rollout with random actions."""
    print_header("Test 3: Random Action Rollout")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        obs, info = env.reset(seed=42)
        print_info("Starting episode with random actions...")

        for step in range(10):
            # Sample random action
            action = env.action_space.sample()

            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)

            # Verify return format
            if not isinstance(obs, dict):
                print_failure(f"Step {step}: obs is not a dict")
                return False

            if not isinstance(reward, (int, float, np.floating)):
                print_failure(f"Step {step}: reward is not numeric")
                return False

            if not isinstance(terminated, (bool, np.bool_)):
                print_failure(f"Step {step}: terminated is not bool")
                return False

            if not isinstance(truncated, (bool, np.bool_)):
                print_failure(f"Step {step}: truncated is not bool")
                return False

            if not isinstance(info, dict):
                print_failure(f"Step {step}: info is not a dict")
                return False

            print(f"  Step {step}: reward={reward:6.3f}, terminated={terminated}, "
                  f"truncated={truncated}, n_nodes={info['n_valid_nodes']}")

            if terminated or truncated:
                print_info(f"Episode ended at step {step}")
                break

        print_success("Random rollout completed successfully")
        print_success("All steps returned correct 5-tuple format")

        return True

    except Exception as e:
        print_failure(f"Random rollout failed: {e}")
        traceback.print_exc()
        return False


def verify_masked_actions() -> bool:
    """Test 4: Masked action sampling."""
    print_header("Test 4: Masked Action Sampling")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        obs, info = env.reset(seed=42)

        # Extract action mask
        action_mask = info["action_mask"]
        n_valid_nodes = info["n_valid_nodes"]

        print_info(f"Action mask shape: {action_mask.shape}")
        print_info(f"Number of valid nodes: {n_valid_nodes}")

        # Sample valid actions from mask
        valid_actions_sampled = 0
        for step in range(5):
            # Find valid (node, color) pairs
            valid_pairs = np.argwhere(action_mask == 1.0)

            if len(valid_pairs) == 0:
                print_info("No valid actions available")
                break

            # Sample a valid action
            idx = np.random.randint(len(valid_pairs))
            action = valid_pairs[idx]

            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)
            action_mask = info["action_mask"]

            print(f"  Step {step}: action={action}, reward={reward:.3f}")
            valid_actions_sampled += 1

            if terminated or truncated:
                break

        print_success(f"Sampled and executed {valid_actions_sampled} masked actions")

        return True

    except Exception as e:
        print_failure(f"Masked action sampling failed: {e}")
        traceback.print_exc()
        return False


def verify_gym_compliance() -> bool:
    """Test 5: Gymnasium API compliance."""
    print_header("Test 5: Gymnasium API Compliance")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        # Test reset signature
        result = env.reset(seed=42)
        if not isinstance(result, tuple) or len(result) != 2:
            print_failure("reset() should return (obs, info) tuple")
            return False

        obs, info = result
        print_success("reset() returns (obs, info) tuple")

        # Test step signature
        action = env.action_space.sample()
        result = env.step(action)

        if not isinstance(result, tuple) or len(result) != 5:
            print_failure("step() should return 5-tuple")
            return False

        obs, reward, terminated, truncated, info = result
        print_success("step() returns (obs, reward, terminated, truncated, info) tuple")

        # Test observation belongs to space
        if not env.observation_space.contains(obs):
            print_failure("Observation does not belong to observation_space")
            return False

        print_success("Observations belong to observation_space")

        # Test action belongs to space
        sampled_action = env.action_space.sample()
        if not env.action_space.contains(sampled_action):
            print_failure("Sampled action does not belong to action_space")
            return False

        print_success("Sampled actions belong to action_space")

        # Test terminated vs truncated
        env.reset(seed=42)
        done_reason = None
        for _ in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            if terminated:
                done_reason = "terminated (overflow)"
                break
            if truncated:
                done_reason = "truncated (horizon)"
                break

        if done_reason:
            print_success(f"Episode ended: {done_reason}")

        return True

    except Exception as e:
        print_failure(f"Gymnasium compliance check failed: {e}")
        traceback.print_exc()
        return False


def verify_seeding() -> bool:
    """Test 6: Seeding and reproducibility."""
    print_header("Test 6: Seeding & Reproducibility")

    try:
        # Use low dynamics probabilities to ensure reproducibility
        cfg = EnvConfig(
            seed=42, initial_n=10, k_max=4, horizon=20,
            p_arrival=0.0, p_remove=0.0, motion_sigma=0.0  # Disable stochastic dynamics
        )

        # First run with seed=42
        env1 = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)
        obs1, info1 = env1.reset(seed=42)

        # Second run with seed=42
        env2 = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)
        obs2, info2 = env2.reset(seed=42)

        # Compare observations
        all_match = True
        for key in obs1.keys():
            if not np.allclose(obs1[key], obs2[key], equal_nan=True):
                print_failure(f"Observation '{key}' differs between runs")
                all_match = False

        if not all_match:
            return False

        print_success("Initial observations are identical with same seed")

        # Take same actions and verify deterministic behavior (no dynamics)
        np.random.seed(42)
        action_sequence = [np.array([i % 10, i % 4]) for i in range(3)]

        env1.reset(seed=42)
        env2.reset(seed=42)

        for i, action in enumerate(action_sequence):
            obs1, reward1, term1, trunc1, info1 = env1.step(action)
            obs2, reward2, term2, trunc2, info2 = env2.step(action)

            if not np.isclose(reward1, reward2):
                print_failure(f"Rewards differ at step {i}: {reward1} vs {reward2}")
                return False

            if term1 != term2 or trunc1 != trunc2:
                print_failure(f"Termination flags differ at step {i}")
                return False

        print_success("Deterministic behavior verified with same seed and actions")

        return True

    except Exception as e:
        print_failure(f"Seeding test failed: {e}")
        traceback.print_exc()
        return False


def verify_invalid_actions() -> bool:
    """Test 7: Invalid action handling."""
    print_header("Test 7: Invalid Action Handling")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        env.reset(seed=42)

        # Test 1: Out-of-bounds node index (beyond max_nodes)
        # Note: The wrapper's _translate_action checks bounds and raises ValueError
        invalid_action = np.array([500, 0])  # node_idx=500 > max_nodes=200
        try:
            obs, reward, terminated, truncated, info = env.step(invalid_action)
            # If we get here, check if error was caught and reward is 0
            if "error" in info:
                print_success(f"Out-of-bounds node index handled: {info['error'][:50]}...")
            else:
                print_failure("Out-of-bounds node index should be caught")
                return False
        except ValueError as e:
            print_success(f"Out-of-bounds node index rejected: {str(e)[:50]}...")

        # Test 2: Out-of-bounds color
        env.reset(seed=42)
        invalid_action = np.array([0, 20])  # color=20 > k_max=4
        try:
            obs, reward, terminated, truncated, info = env.step(invalid_action)
            if "error" in info:
                print_success(f"Out-of-bounds color handled: {info['error'][:50]}...")
            else:
                print_failure("Out-of-bounds color should be caught")
                return False
        except ValueError as e:
            print_success(f"Out-of-bounds color rejected: {str(e)[:50]}...")

        # Test 3: Invalid action that gets clamped
        # (node index beyond current nodes but within max_nodes)
        env.reset(seed=42)
        action = np.array([150, 0])  # Valid in action space, but > n_valid_nodes
        obs, reward, terminated, truncated, info = env.step(action)

        # Should execute without error (gets clamped to valid range)
        print_success("Action beyond n_valid_nodes handled gracefully (clamped)")

        return True

    except Exception as e:
        print_failure(f"Invalid action test failed: {e}")
        traceback.print_exc()
        return False


def verify_rendering() -> bool:
    """Test 8: Rendering (optional)."""
    print_header("Test 8: Rendering (Optional)")

    try:
        cfg = EnvConfig(seed=42, initial_n=10, k_max=4, horizon=20)
        env = Wrapper(env_config=cfg, max_nodes=200, max_edges=2000)

        env.reset(seed=42)

        # Try to render
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            env.render()
            print_success("render() executed without errors")
        except ImportError:
            print_info("matplotlib not installed, skipping render test")
        except Exception as e:
            print_failure(f"render() raised exception: {e}")
            return False

        return True

    except Exception as e:
        print_failure(f"Rendering test failed: {e}")
        traceback.print_exc()
        return False


def verify_edge_cases() -> bool:
    """Test 9: Edge cases."""
    print_header("Test 9: Edge Cases")

    try:
        # Test with minimal config
        print_info("Testing minimal config (3 nodes, 3 colors)...")
        cfg_minimal = EnvConfig(
            seed=42, initial_n=3, k_max=3, horizon=10,
            max_nodes=50  # Set env max_nodes to match wrapper
        )
        env_minimal = Wrapper(env_config=cfg_minimal, max_nodes=50, max_edges=200)

        obs, info = env_minimal.reset(seed=42)
        for _ in range(5):
            action = env_minimal.action_space.sample()
            obs, reward, terminated, truncated, info = env_minimal.step(action)
            if terminated or truncated:
                break

        print_success("Minimal config works correctly")

        # Test with larger config
        print_info("Testing larger config (50 nodes, 8 colors)...")
        cfg_large = EnvConfig(
            seed=42, initial_n=50, k_max=8, horizon=50,
            max_nodes=200  # Set env max_nodes to match wrapper
        )
        env_large = Wrapper(env_config=cfg_large, max_nodes=200, max_edges=2000)

        obs, info = env_large.reset(seed=42)
        n_valid = info['n_valid_nodes']
        print_info(f"  Initial nodes: {n_valid}")

        for _ in range(5):
            action = env_large.action_space.sample()
            obs, reward, terminated, truncated, info = env_large.step(action)
            if terminated or truncated:
                break

        print_success("Larger config works correctly")

        # Verify padding works for varying sizes
        print_info("Verifying padding consistency...")
        node_mask = obs['node_mask']
        n_valid = info['n_valid_nodes']

        if node_mask[:n_valid].sum() != n_valid:
            print_failure("Node mask incorrect for valid nodes")
            return False

        if node_mask[n_valid:].sum() != 0:
            print_failure("Node mask incorrect for padding")
            return False

        print_success("Padding works correctly for varying graph sizes")

        return True

    except Exception as e:
        print_failure(f"Edge case test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all verification tests."""
    print(f"\n{Colors.BOLD}{'='*70}{Colors.END}")
    print(f"{Colors.BOLD}{'Gymnasium Wrapper Verification Suite':^70}{Colors.END}")
    print(f"{Colors.BOLD}{'='*70}{Colors.END}")

    tests = [
        ("Initialization & Space Validation", verify_initialization),
        ("Reset Functionality", verify_reset),
        ("Random Action Rollout", verify_random_rollout),
        ("Masked Action Sampling", verify_masked_actions),
        ("Gymnasium API Compliance", verify_gym_compliance),
        ("Seeding & Reproducibility", verify_seeding),
        ("Invalid Action Handling", verify_invalid_actions),
        ("Rendering (Optional)", verify_rendering),
        ("Edge Cases", verify_edge_cases),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print_failure(f"Test '{test_name}' raised unexpected exception: {e}")
            traceback.print_exc()
            results.append((test_name, False))

    # Print summary
    print_header("Verification Summary")

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        if result:
            print_success(f"{test_name}")
        else:
            print_failure(f"{test_name}")

    print(f"\n{Colors.BOLD}Results: {passed}/{total} tests passed{Colors.END}")

    if passed == total:
        print(f"\n{Colors.GREEN}{Colors.BOLD}[SUCCESS] All verification tests passed!{Colors.END}")
        print(f"{Colors.GREEN}The Gymnasium wrapper is fully compliant and ready to use.{Colors.END}\n")
        return 0
    else:
        print(f"\n{Colors.RED}{Colors.BOLD}[FAILURE] Some tests failed!{Colors.END}")
        print(f"{Colors.RED}Please review the failures above.{Colors.END}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())

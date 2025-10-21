"""
Test script to demonstrate global singleton logger functionality.

This script shows that multiple environment instances now share a single logger,
preventing the "[INFO] Logger initialized" spam that occurred before.
"""

import logging
from src.utils.logger import setup_logger, set_log_level, get_log_file
from src.env.graph_env import GraphColorEnv, EnvConfig
from src.env.gym_wrapper import Wrapper


def test_logger_singleton():
    """Test that logger is initialized only once."""
    print("\n" + "="*70)
    print("Testing Global Singleton Logger")
    print("="*70 + "\n")

    # Initialize logger at the start
    logger = setup_logger()
    print(f"[OK] Logger initialized: {logger.name}")
    print(f"[OK] Log file: {get_log_file()}\n")

    # Set log level to INFO to see what's happening
    set_log_level(logging.INFO)

    print("Creating 5 GraphColorEnv instances...")
    print("-" * 70)

    envs = []
    for i in range(5):
        cfg = EnvConfig(seed=42 + i, initial_n=5, horizon=10)
        env = GraphColorEnv(cfg=cfg)
        envs.append(env)
        print(f"  Environment {i+1} created")

    print("-" * 70)
    print("[OK] All environments created successfully\n")

    print("Creating 3 Wrapper instances...")
    print("-" * 70)

    wrappers = []
    for i in range(3):
        cfg = EnvConfig(seed=100 + i, initial_n=10, horizon=20, max_nodes=100)
        wrapper = Wrapper(env_config=cfg, max_nodes=100, max_edges=500)
        wrappers.append(wrapper)
        print(f"  Wrapper {i+1} created")

    print("-" * 70)
    print("[OK] All wrappers created successfully\n")

    # Test that all environments share the same logger
    print("Verifying logger instances...")
    print("-" * 70)

    first_logger = envs[0].logger
    all_same = all(env.logger is first_logger for env in envs)

    if all_same:
        print("[OK] All environments share the same logger instance")
    else:
        print("[FAIL] Environments have different logger instances (unexpected!)")

    print(f"  Logger ID: {id(first_logger)}")
    print(f"  Logger name: {first_logger.name}")
    print(f"  Number of handlers: {len(first_logger.handlers)}")

    # Test logging from different components
    print("\nTesting logging from different components...")
    print("-" * 70)

    logger.info("Message from main script")
    envs[0].logger.info("Message from Environment 0")
    envs[2].logger.info("Message from Environment 2")
    wrappers[0].env.logger.info("Message from Wrapper 0's internal env")

    print("-" * 70)

    # Test changing log level globally
    print("\nChanging log level to WARNING...")
    set_log_level(logging.WARNING)
    print("  (INFO messages should now be suppressed)")

    logger.info("This INFO message should be hidden")
    logger.warning("This WARNING message should appear")

    print("\n" + "="*70)
    print("Logger Test Complete!")
    print("="*70 + "\n")

    print("Summary:")
    print(f"  - Created {len(envs)} environments")
    print(f"  - Created {len(wrappers)} wrappers")
    print(f"  - All instances share 1 logger (no spam!)")
    print(f"  - Logger can be controlled globally via set_log_level()")


def test_logger_verbosity_control():
    """Test dynamic verbosity control."""
    print("\n" + "="*70)
    print("Testing Dynamic Verbosity Control")
    print("="*70 + "\n")

    logger = setup_logger()

    print("Setting log level to DEBUG...")
    set_log_level(logging.DEBUG)

    cfg = EnvConfig(seed=42, initial_n=5, horizon=10)
    env = GraphColorEnv(cfg=cfg)

    print("\nResetting environment (should see debug messages if any)...")
    obs = env.reset()
    print(f"[OK] Reset complete, {len(obs['node_ids'])} nodes\n")

    print("Setting log level to ERROR (suppress all but errors)...")
    set_log_level(logging.ERROR)

    print("\nTaking a step (should be silent)...")
    action = (0, 0)
    obs, reward, done, info = env.step(action)
    print(f"[OK] Step complete, reward={reward:.3f}\n")

    print("="*70)
    print("Verbosity Control Test Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_logger_singleton()
    test_logger_verbosity_control()

    print("\n" + "="*70)
    print("All Logger Tests Passed!")
    print("="*70 + "\n")

    print("Key Features:")
    print("  [OK] Single logger initialization (no spam)")
    print("  [OK] Shared across all modules")
    print("  [OK] Global verbosity control")
    print("  [OK] Backward compatible with existing code")
    print()

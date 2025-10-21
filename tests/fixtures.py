"""
Shared test fixtures for environment testing.
"""
import os
import tempfile
import shutil
from typing import Dict, Any
import pytest
import numpy as np

from src.env.graph_env import EnvConfig
from src.data.synthetic import SynthConfig, generate_synthetic_dataset


@pytest.fixture
def simple_env_config() -> EnvConfig:
    """Basic environment configuration for quick tests."""
    return EnvConfig(
        initial_n=10,
        radius=0.3,
        k_max=4,
        horizon=20,
        p_arrival=0.1,
        p_remove=0.05,
        motion_sigma=0.01,
        max_nodes=50,
        seed=42,
        history_window=8,
        track_history=True,
    )


@pytest.fixture
def minimal_env_config() -> EnvConfig:
    """Minimal configuration for edge case testing."""
    return EnvConfig(
        initial_n=3,
        radius=0.5,
        k_max=3,
        horizon=5,
        p_arrival=0.0,
        p_remove=0.0,
        motion_sigma=0.0,
        max_nodes=10,
        seed=123,
    )


@pytest.fixture
def large_env_config() -> EnvConfig:
    """Configuration for stress testing."""
    return EnvConfig(
        initial_n=50,
        radius=0.2,
        k_max=8,
        horizon=100,
        p_arrival=0.15,
        p_remove=0.08,
        motion_sigma=0.02,
        max_nodes=150,
        seed=999,
    )


@pytest.fixture
def temp_config_file(tmp_path, simple_env_config):
    """Create a temporary YAML config file."""
    from src.utils.config import save_config

    config_path = tmp_path / "test_config.yaml"
    config_dict = {
        'initial_n': simple_env_config.initial_n,
        'radius': simple_env_config.radius,
        'k_max': simple_env_config.k_max,
        'horizon': simple_env_config.horizon,
        'seed': simple_env_config.seed,
    }
    save_config(config_dict, str(config_path))
    return str(config_path)


@pytest.fixture
def temp_dataset(tmp_path) -> Dict[str, Any]:
    """Generate a small synthetic dataset for replay testing."""
    dataset_dir = tmp_path / "test_dataset"
    dataset_dir.mkdir(exist_ok=True)

    cfg = SynthConfig(
        num_episodes=2,
        horizon=10,
        initial_n=5,
        radius=0.3,
        motion_sigma=0.01,
        p_arrival=0.2,
        p_remove=0.1,
        out_dir=str(dataset_dir),
        seed=777,
    )

    generate_synthetic_dataset(cfg)

    meta_path = dataset_dir / "meta.json"
    assert meta_path.exists(), "Dataset generation failed"

    return {
        "meta_path": str(meta_path),
        "dataset_dir": str(dataset_dir),
        "config": cfg,
    }


@pytest.fixture
def deterministic_seed() -> int:
    """Fixed seed for deterministic tests."""
    return 42


@pytest.fixture
def reward_weights() -> Dict[str, float]:
    """Custom reward weights for testing reward computation."""
    return {
        'w_conflict': 2.0,
        'w_colors': 0.5,
        'w_recolor': 0.3,
        'w_edit': 0.1,
        'edit_lambda': 1.5,
    }


@pytest.fixture(autouse=True)
def reset_random_state():
    """Ensure random state is reset before each test."""
    np.random.seed(None)  # Reset to unpredictable state
    yield
    np.random.seed(None)  # Clean up after test


@pytest.fixture
def sample_graph_state():
    """Pre-constructed graph state for testing observation building."""
    return {
        'node_ids': [0, 1, 2, 3],
        'edges': [(0, 1), (1, 2), (2, 3)],
        'positions': {
            0: (0.1, 0.1),
            1: (0.2, 0.2),
            2: (0.3, 0.3),
            3: (0.4, 0.4),
        },
        'colors': {0: 0, 1: 1, 2: 0, 3: 1},
    }

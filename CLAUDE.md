# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a reinforcement learning research project for dynamic frequency allocation using graph coloring. The project models the frequency assignment problem as a Markov Decision Process (MDP) over dynamic graphs, where nodes represent devices and edges represent interference constraints.

## Core Architecture

### Environment (`src/env/`)

**GraphColorEnv** (`graph_env.py`): The main MDP environment for dynamic frequency allocation.
- State space: graph topology, node features (degree, saturation, color, time-since-recolor), global stats, feasibility masks, and history window
- Action space: (node_id, color) tuples for recoloring decisions
- Dynamics: Supports both synthetic random geometric graphs (RGG) and replay from pre-generated datasets
- Reward: Multi-objective with weighted terms for conflicts, colors used, recolor churn, and edit cost
  - Formula: `r = -w_C*(C/|E|) - w_K*(K/K_max) - w_R*(R/|V|) - w_E*λ_E*|edit|`
  - Default weights: w_conflict=1.0, w_colors=0.3, w_recolor=0.2, w_edit=0.05
- History tracking: Maintains a sliding window (L=16 by default) of past states including global metrics and event counts (arrivals/removals/moves)

**Datasets** (`datasets.py`): Efficient npz-based dataset format for reproducible experiments.
- `SynthDataset`: Loads episode metadata from meta.json
- `SynthEpisode`: Lazy-loads graph snapshots from compressed npz files
- Each snapshot contains: node_ids, positions, edges arrays

**Gymnasium Wrapper** (`gym_wrapper.py`): Bridges GraphColorEnv to Gymnasium API for compatibility with standard RL libraries (Stable-Baselines3, Ray RLlib).
- Provides fixed-shape observations by padding variable-size graphs to `max_nodes` and `max_edges`
- Includes node masks (1=valid, 0=padding) to distinguish real nodes from padding
- Action space: `MultiDiscrete([max_nodes, k_max])` with automatic translation to actual node IDs
- Provides `action_mask` in info dict for constrained RL algorithms
- Handles Gymnasium API compliance (terminated vs. truncated, reset return signature)

### Models (`src/models/`)

Intended architecture for graph neural network policies:
- `tgnn.py`: Temporal Graph Neural Network encoder (planned)
- `tgt.py`: Temporal Graph Transformer encoder (planned)
- `heads.py`: Policy and value heads for RL (planned)

These files are currently empty placeholders - implementation needed.

### Training (`src/train/`)

- `train_ppo.py`: PPO training loop (planned)
- `evaluate.py`: Evaluation utilities and metrics (planned)
- `baselines.py`: Baseline policies (greedy, random, etc.) for comparison (planned)

All training files are empty placeholders - implementation needed.

### Data Generation (`src/data/`)

**Synthetic Dataset Generator** (`synthetic.py`):
- Generates episodes of dynamic graph evolution following RGG dynamics
- Configurable parameters: initial_n, radius, motion_sigma, p_arrival, p_remove
- Outputs: NPZ files per episode + meta.json with statistics
- Compatible with environment's replay mode for reproducible experiments

### Utilities (`src/utils/`)

- `config.py`: YAML-based configuration loading/saving
- `paths.py`: Project-root-relative path resolution via `get_path()`
- `logger.py`: Global singleton logger (prevents duplicate initialization spam)
- `visualization.py`: Plotting utilities (planned)

**Verification & Testing Scripts:**
- `verify_wrapper.py`: Comprehensive Gymnasium wrapper verification (9 test categories)
- `test_logger.py`: Logger singleton behavior demonstration
- `test_utils.py`: Utility setup verification

### Logging

**Global Singleton Logger** (`src/utils/logger.py`):
- Centralized logger shared across all modules to prevent duplicate "[INFO] Logger initialized" messages
- Initialize once at script/notebook start for clean output

```python
import logging
from src.utils.logger import setup_logger, set_log_level

# Initialize global logger once
logger = setup_logger()
set_log_level(logging.WARNING)  # Control verbosity globally

# All components now use this shared logger
from src.env.graph_env import GraphColorEnv
env = GraphColorEnv()  # Uses global logger instance
```

**Helper functions:**
- `get_logger()`: Get existing logger instance
- `set_log_level(level)`: Change verbosity globally (DEBUG, INFO, WARNING, ERROR)
- `get_log_file()`: Get current log file path

## Quick Start

### Interactive Notebook
Try the environment interactively in Jupyter:
```bash
jupyter notebook notebooks/tryout.ipynb
```

**The tryout notebook demonstrates:**
- Observation/action spaces inspection
- Reset and step mechanics
- Reward terms and info dict fields
- Masked action sampling
- Gymnasium API compliance (5-tuple)
- Seeding reproducibility
- Invalid action handling
- Rendering
- Replay mode (with auto-dataset generation)

### Verification Script
Verify the Gymnasium wrapper compliance:
```bash
python verify_wrapper.py  # Runs 9 comprehensive test categories
```

Expected output: `9/9 tests passed` with detailed verification of observation spaces, action spaces, reward computation, seeding, and error handling.

## Common Development Commands

### Environment Setup
```bash
# Activate conda environment (if using conda)
conda activate rl_env

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
python -c "from src.utils.paths import ensure_dirs; ensure_dirs()"

# Verify utilities work
python test_utils.py
```

### Testing

The project has comprehensive test coverage (1900+ lines across 3 test files).

```bash
# Run all tests
pytest tests/

# Run tests with coverage report
pytest tests/ --cov=src --cov-report=html

# Using the test script (recommended)
./test_all.sh                    # Run all tests
./test_all.sh --cov             # With coverage
./test_all.sh -v                # Verbose output
./test_all.sh -m unit           # Only unit tests
./test_all.sh -k test_reset     # Run specific test by name
./test_all.sh --cov -v -m unit  # Combined options

# Run specific test files
pytest tests/test_env.py                # Environment tests
pytest tests/test_wrapper.py            # Wrapper tests
pytest tests/test_integration.py        # Integration tests
```

**Test Structure:**
- `test_env.py`: Environment initialization, reset, step mechanics, dynamics, reward computation, history tracking
- `test_wrapper.py`: Padding behavior, action translation, Gymnasium API compliance, RL library integration
- `test_integration.py`: Full episode rollouts, edge cases, dataset generation/loading, replay fidelity
- `fixtures.py`: Reusable pytest fixtures (simple_env_config, minimal_env_config, large_env_config, temp_dataset)

### Generating Synthetic Data
```python
from src.data.synthetic import generate_synthetic_dataset, SynthConfig

cfg = SynthConfig(
    num_episodes=10,
    horizon=200,
    initial_n=20,
    radius=0.25,
    out_dir="data/raw/synth_v1"
)
generate_synthetic_dataset(cfg)
```

### Using the Environment

**Standard mode (random graph generation):**
```python
from src.env.graph_env import GraphColorEnv, EnvConfig

cfg = EnvConfig(
    initial_n=20,
    k_max=8,
    horizon=200,
    seed=42
)
env = GraphColorEnv(cfg=cfg)
state = env.reset()
state, reward, done, info = env.step((node_id, color))
```

**Replay mode (using pre-generated dataset):**
```python
env = GraphColorEnv(
    replay_meta_path="data/raw/synth_v1/meta.json",
    replay_ep_idx=0
)
state = env.reset()  # Loads episode 0 from dataset
```

### Configuration Files

Configurations are stored as YAML in `experiments/configs/`. Load with:
```python
from src.utils.config import load_config
cfg = load_config("experiments/configs/test.yaml")
```

## Key Design Patterns

### Path Resolution
Always use `get_path()` for file paths to ensure portability:
```python
from src.utils.paths import get_path
data_path = get_path("data", "raw", "dataset.npz")
```

### Environment Configuration
The environment supports three initialization modes:
1. Direct config object: `GraphColorEnv(cfg=EnvConfig(...))`
2. Config file: `GraphColorEnv(cfg_path="path/to/config.yaml")`
3. Replay mode: `GraphColorEnv(replay_meta_path="...", replay_ep_idx=0)`

### Observation Structure
The observation dict contains:
- `node_ids`: List of active node IDs
- `node_features`: (N, 4) array [degree, saturation, color, time_since_recolor]
- `feasible_color_masks`: (N, k_max) binary masks (1=feasible, 0=conflict)
- `globals`: [|V|, |E|, K, t]
- `edge_index`: (E, 2) edge list
- `edge_features`: (E, 2) [adjacency=1.0, distance]
- `history`: Dict with temporal windows (globals_window, events_window, deltas, cumulative counts)

### Reward Components
Reward is computed as: `r = -w_C*(C/|E|) - w_K*(K/K_max) - w_R*(R/|V|) - w_E*λ_E*|edit|`
- C = conflicts (edges with same-colored endpoints)
- K = number of colors used
- R = number of nodes whose color changed
- |edit| = number of nodes recolored this step
- All normalized by graph size + epsilon
- Default weights: w_conflict=1.0, w_colors=0.3, w_recolor=0.2, w_edit=0.05
- Tune these in EnvConfig to adjust optimization objectives

### Gymnasium Wrapper Integration

When using RL libraries (Stable-Baselines3, Ray RLlib):

```python
from src.env.gym_wrapper import Wrapper
from stable_baselines3 import PPO

# Create wrapped environment
wrapper = Wrapper(
    env_config=EnvConfig(initial_n=20, k_max=8, horizon=200),
    max_nodes=200,    # Fixed padding size for nodes
    max_edges=2000    # Fixed padding size for edges
)

# Train with PPO
model = PPO("MultiInputPolicy", wrapper, verbose=1)
model.learn(total_timesteps=100000)
```

**Important:** The wrapper provides `action_mask` in the info dict. Use this with action-masking algorithms to ensure only valid actions are sampled.

## Implementation Details

### Graph Dynamics Process

Each environment step follows this sequence:
1. **Action Application**: If the selected node_id exists and the color is feasible (per the mask), update the node's color
2. **Exogenous Dynamics**:
   - **Motion**: Apply Gaussian jitter (sigma=motion_sigma) to all node positions, clipped to [0,1]²
   - **Removals**: Each node removed independently with probability p_remove
   - **Arrivals**: With probability p_arrival, add one new node at a uniformly random position
   - **Edge Rebuild**: Reconstruct edges using radius graph on updated positions
3. **Reward Computation**: Calculate multi-objective reward with weighted components
4. **History Update**: Append new metrics to circular history buffers
5. **State Construction**: Build observation dict with node features, masks, edges, history

### Action Validity

- Invalid actions (node doesn't exist, color creates conflict) are silently ignored
- The environment provides `feasible_color_masks` in observations to indicate valid (node_id, color) pairs
- Feasible colors are computed by checking neighborhood: color c is feasible for node v if no neighbor of v has color c
- Initial coloring uses greedy algorithm: assign each node the smallest feasible color

### History Tracking

The environment maintains temporal context with:
- **Globals Window**: (L, 6) array tracking [|V|, |E|, K, conflicts, churn, timestep] for last L steps
- **Events Window**: (L, 3) array tracking [arrivals, removals, moves] for last L steps
- **Optional Deltas**: First-order differences of globals (enable with `track_deltas=True`)
- **Optional Cumulative**: Running totals of events (enable with `track_cumulative=True`)
- Default window size: L=16

This allows policies to consider trends (e.g., "graph growing rapidly" or "high conflict period").

### Dataset Replay vs. Synthetic Mode

**Replay Mode** loads pre-generated graph snapshots:
- Exact reproducibility for benchmarking
- No stochastic dynamics (positions, edges are deterministic)
- Agent actions still affect coloring, rewards, and history

**Synthetic Mode** generates graphs on-the-fly:
- Stochastic dynamics at each step
- Useful for training diversity
- Reproducible with fixed seed

Both modes share identical observation/action interfaces and reward computation.

## Project Status

This is an early-stage research codebase. The environment and data generation are fully implemented with comprehensive tests (1900+ lines). Model architectures and training loops need to be built. When implementing:
- Use PyTorch with torch-geometric for GNN models
- Integrate with Stable-Baselines3 or Ray RLlib via gym_wrapper
- Log experiments to TensorBoard (already in requirements)
- Store checkpoints in `results/checkpoints/`
- Save experiment logs to `experiments/logs/`

**Implemented:**
- GraphColorEnv with synthetic and replay modes
- Gymnasium wrapper with fixed-shape observations
- Dataset generation and loading system
- Comprehensive test suite (environment, wrapper, integration)
- Configuration management and utilities

**Planned (empty placeholders):**
- GNN model architectures (tgnn.py, tgt.py, heads.py)
- Training loops (train_ppo.py)
- Evaluation framework (evaluate.py)
- Baseline policies (baselines.py)
- Visualization utilities (visualization.py)

## Dependencies

Key libraries:
- **PyTorch ecosystem**: torch, torch-geometric for GNN models
- **RL frameworks**: gymnasium, stable-baselines3, ray[rllib]
- **Graph libraries**: networkx for graph operations
- **Scientific**: numpy, scipy, pandas, scikit-learn
- **Visualization**: matplotlib, seaborn
- **ML utilities**: transformers, tensorboard

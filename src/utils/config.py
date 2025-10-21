import yaml
from typing import Any, Dict
import os

def load_config(path: str = "experiments/configs/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)

def save_config(cfg: Dict[str, Any], path: str):
    """Save configuration dictionary as YAML."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))

def get_path(*relative):
    """Return absolute path relative to project root."""
    return os.path.join(PROJECT_ROOT, *relative)

def ensure_dirs():
    """Ensure key directories exist for data, results, and logs."""
    for folder in ["data/raw", "data/processed", "results/checkpoints", "experiments/logs"]:
        os.makedirs(get_path(folder), exist_ok=True)

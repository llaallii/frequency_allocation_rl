# test_utils.py
from src.utils.logger import setup_logger
from src.utils.paths import ensure_dirs, get_path
from src.utils.config import save_config, load_config

if __name__ == "__main__":
    ensure_dirs()
    logger = setup_logger()
    logger.info("Testing utils setup")

    cfg = {"env": "graph_rl", "gamma": 0.99}
    save_config(cfg, "experiments/configs/test.yaml")
    loaded = load_config("experiments/configs/test.yaml")
    logger.info(f"Loaded config: {loaded}")
    logger.info(f"Data dir: {get_path('data/raw')}")

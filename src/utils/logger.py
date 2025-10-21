import logging
import os
from datetime import datetime
from typing import Optional

# Module-level singleton instance
_GLOBAL_LOGGER: Optional[logging.Logger] = None
_LOG_FILE: Optional[str] = None


def setup_logger(
    name: str = "frequency_rl",
    log_dir: str = "experiments/logs",
    level: int = logging.INFO,
    force_new: bool = False
) -> logging.Logger:
    """
    Set up a global singleton logger shared across the project.

    This prevents duplicate logger initialization and repeated log messages.
    After the first call, subsequent calls return the same logger instance.

    Args:
        name: Logger name (only used on first initialization)
        log_dir: Directory for log files (only used on first initialization)
        level: Logging level (can be changed anytime with logger.setLevel())
        force_new: Force creation of new logger (use with caution)

    Returns:
        Global logger instance
    """
    global _GLOBAL_LOGGER, _LOG_FILE

    # Return existing logger if already initialized (unless forced)
    if _GLOBAL_LOGGER is not None and not force_new:
        return _GLOBAL_LOGGER

    # Create log directory and file
    os.makedirs(log_dir, exist_ok=True)
    _LOG_FILE = os.path.join(log_dir, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    # Basic formatter
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%H:%M:%S")

    # Get or create logger
    logger = logging.getLogger(name)

    # Clear any existing handlers (in case of force_new)
    if logger.hasHandlers():
        logger.handlers.clear()

    logger.setLevel(level)

    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.setLevel(level)
    logger.addHandler(console)

    # File handler
    file_handler = logging.FileHandler(_LOG_FILE)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    logger.addHandler(file_handler)

    # Prevent propagation to avoid duplicate messages
    logger.propagate = False

    # Store global reference
    _GLOBAL_LOGGER = logger

    # Only log initialization message once
    logger.info("Central logger initialized")

    return _GLOBAL_LOGGER


def get_logger() -> logging.Logger:
    """
    Get the global logger instance.

    If logger hasn't been initialized yet, initializes it with default settings.

    Returns:
        Global logger instance
    """
    if _GLOBAL_LOGGER is None:
        return setup_logger()
    return _GLOBAL_LOGGER


def set_log_level(level: int) -> None:
    """
    Set the logging level for the global logger.

    Args:
        level: Logging level (logging.DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logger = get_logger()
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)


def get_log_file() -> Optional[str]:
    """
    Get the current log file path.

    Returns:
        Path to log file, or None if logger not initialized
    """
    return _LOG_FILE

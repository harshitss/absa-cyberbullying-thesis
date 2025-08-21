import logging
from typing import Optional

def get_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """
    Return a simple console logger with a friendly format.
    """
    logger = logging.getLogger(name or __name__)
    if logger.handlers:  # Avoid duplicate handlers in notebooks
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    return logger

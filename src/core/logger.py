"""
Structured logger for the US Momentum Terminal.
Standardized timestamped format for high-throughput quantitative pipelines.
"""

from __future__ import annotations

import logging
import sys


def setup_logger(
    name: str = "us_momentum", level: int = logging.INFO
) -> logging.Logger:
    """Configures and returns a thread-safe structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] (%(name)s) %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger: logging.Logger = setup_logger()

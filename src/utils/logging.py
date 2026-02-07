"""Centralized logging configuration."""

from __future__ import annotations

import logging
import sys

from config.settings import get_settings


def configure_logging() -> None:
    """
    Configure the root logger with a consistent format and level.
    """
    settings = get_settings()
    log_level = settings.log_level.upper()
    numeric_level = getattr(logging, log_level, logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Remove existing handlers to avoid duplicates if re-configured
    if root_logger.handlers:
        root_logger.handlers.clear()
        
    root_logger.addHandler(handler)

    if settings.log_file:
        file_handler = logging.FileHandler(settings.log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Set levels for some noisy libraries if needed
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

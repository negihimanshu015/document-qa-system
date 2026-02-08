"""Centralized logging configuration."""

from __future__ import annotations

import logging
import logging.handlers
import sys

from config.settings import get_settings



import json
from typing import Any

class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record: dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)


def configure_logging() -> None:
    """
    Configure the root logger with a consistent format and level.
    """
    settings = get_settings()
    log_level = settings.log_level.upper()
    numeric_level = getattr(logging, log_level, logging.INFO)

    if settings.log_level == "DEBUG":
        # Human readable for debug
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        # Structured JSON for production/info
        formatter = JSONFormatter() # type: ignore

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter) # type: ignore

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Remove existing handlers to avoid duplicates if re-configured
    if root_logger.handlers:
        root_logger.handlers.clear()
        
    root_logger.addHandler(handler)

    if settings.log_file:
        file_handler = logging.handlers.RotatingFileHandler(
            settings.log_file,
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count
        )
        file_handler.setFormatter(formatter) # type: ignore
        root_logger.addHandler(file_handler)
    
    # Set levels for some noisy libraries if needed
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

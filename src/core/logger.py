"""
Structured logging for the Narrative-Driven Auto-Editor.

Uses the `rich` library for beautiful console output and standard
logging for file output. Every pipeline stage gets its own logger.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

try:
    from rich.console import Console
    from rich.logging import RichHandler
    from rich.theme import Theme

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


# Custom theme for wedding editor
_THEME = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "stage": "bold magenta",
}) if RICH_AVAILABLE else None

_console = Console(theme=_THEME) if RICH_AVAILABLE else None

_LOG_FORMAT = "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_initialized = False


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
) -> None:
    """
    Configure the root logger for the application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to a log file.
    """
    global _initialized
    if _initialized:
        return

    log_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("auto_editor")
    root_logger.setLevel(log_level)

    # Console handler — use Rich if available
    if RICH_AVAILABLE:
        console_handler = RichHandler(
            console=_console,
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        console_handler.setLevel(log_level)
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        console_handler.setLevel(log_level)

    root_logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path))
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        file_handler.setLevel(logging.DEBUG)  # always capture everything in file
        root_logger.addHandler(file_handler)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger for a pipeline component.

    Args:
        name: Component name (e.g., 'scene_detector', 'audio_analyzer').

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(f"auto_editor.{name}")


def log_stage(stage_name: str, status: str = "STARTING") -> None:
    """Log a pipeline stage transition with visual emphasis."""
    logger = get_logger("pipeline")
    separator = "═" * 50
    logger.info(f"\n{separator}")
    logger.info(f"  STAGE: {stage_name} [{status}]")
    logger.info(separator)


def log_progress(current: int, total: int, label: str = "") -> None:
    """Log progress for long-running operations."""
    logger = get_logger("pipeline")
    pct = (current / total * 100) if total > 0 else 0
    bar_len = 30
    filled = int(bar_len * current / total) if total > 0 else 0
    bar = "█" * filled + "░" * (bar_len - filled)
    logger.info(f"  [{bar}] {pct:.0f}% {label} ({current}/{total})")

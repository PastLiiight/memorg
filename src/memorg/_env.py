"""Read the MEMORG_* environment variables used by the CLIs.

These helpers are only called from the CLIs' ``main()`` functions, so that
importing memorg never reads the environment.
"""
import logging
import os

DEFAULT_DB_PATH = "memorg.db"
DEFAULT_LOG_LEVEL = "INFO"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def db_path_from_env() -> str:
    """Return ``MEMORG_DB_PATH``, or ``memorg.db`` when it is unset or empty."""
    return os.environ.get("MEMORG_DB_PATH") or DEFAULT_DB_PATH


def log_level_from_env() -> str:
    """Return ``MEMORG_LOG_LEVEL`` as an upper-case level name.

    An unset variable gives INFO. An unknown value also gives INFO, with a
    warning that names the value.
    """
    value = os.environ.get("MEMORG_LOG_LEVEL")
    if not value:
        return DEFAULT_LOG_LEVEL
    level = value.strip().upper()
    if level not in LOG_LEVELS:
        logging.getLogger(__name__).warning(
            "Ignoring MEMORG_LOG_LEVEL=%r: expected one of %s; using %s",
            value, ", ".join(LOG_LEVELS), DEFAULT_LOG_LEVEL,
        )
        return DEFAULT_LOG_LEVEL
    return level

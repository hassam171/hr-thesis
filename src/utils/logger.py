"""
Logging configuration for HR Multi-Agent System.

This module sets up a dual-level logging system:
- Files receive DEBUG level (everything) for detailed analysis
- Console receives INFO level (clean output) for user-friendly progress

Each module can get its own logger with separate log files.

Author: Hassam Kafeel
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from src.utils.config import Config


def get_logger(name: str, log_file: str = None):
    """
    Get or create a logger with dual-level output.

    Args:
        name: Logger name (usually __name__ from calling module)
        log_file: Optional specific log file path.
                 If None, uses default based on logger name.

    Returns:
        logging.Logger: Configured logger instance

    Usage:
        # In your module:
        from src.utils.logger import get_logger

        logger = get_logger(__name__)

        logger.debug("Detailed variable: x=5")     # Only to file
        logger.info("Processing started")          # To file AND console
        logger.error("Something failed")           # To file AND console

    Log Levels:
        DEBUG: Detailed diagnostic information (file only)
        INFO: General informational messages (file + console)
        WARNING: Warning messages (file + console)
        ERROR: Error messages (file + console)
        CRITICAL: Critical errors (file + console)
    """
    # Get or create logger
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times if logger already exists
    if logger.handlers:
        return logger

    # Set logger to DEBUG (lowest level)
    # Handlers will filter to their specific levels
    logger.setLevel(logging.DEBUG)

    # ========== FILE HANDLER (DEBUG LEVEL) ==========
    # Determine log file path
    if log_file is None:
        # Default: route to appropriate log file based on module name
        if "agent" in name.lower():
            log_file_path = Config.AGENTS_LOG_FILE
        elif "llm" in name.lower() or "ollama" in name.lower():
            log_file_path = Config.LLM_LOG_FILE
        elif "database" in name.lower() or "db" in name.lower():
            log_file_path = Config.DATABASE_LOG_FILE
        else:
            log_file_path = Config.APP_LOG_FILE
    else:
        log_file_path = Path(log_file)

    # Ensure log directory exists
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    # Create rotating file handler
    # When file reaches 10MB, it rotates to app.log.1, app.log.2, etc.
    # Keeps maximum of 5 backup files
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=Config.LOG_FILE_MAX_SIZE,
        backupCount=Config.LOG_BACKUP_COUNT,
        encoding='utf-8'
    )

    # File gets DEBUG level (everything)
    file_handler.setLevel(getattr(logging, Config.FILE_LOG_LEVEL))

    # File format: detailed with timestamp, level, module, line number
    file_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)

    # ========== CONSOLE HANDLER (INFO LEVEL) ==========
    console_handler = logging.StreamHandler()

    # Console gets INFO level (no DEBUG spam)
    console_handler.setLevel(getattr(logging, Config.CONSOLE_LOG_LEVEL))

    # Console format: cleaner, less verbose
    console_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)

    # ========== ADD HANDLERS TO LOGGER ==========
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def setup_module_logger(module_name: str, log_file: str = None):
    """
    Convenience function to setup logger for a module.

    Args:
        module_name: Name of the module (usually __name__)
        log_file: Optional specific log file

    Returns:
        logging.Logger: Configured logger

    Usage:
        # In weight_assign_agent.py:
        logger = setup_module_logger(__name__)

        # Or with specific file:
        logger = setup_module_logger(__name__, "logs/weight_agent.log")
    """
    return get_logger(module_name, log_file)


# ========== EXAMPLE USAGE (for testing) ==========
if __name__ == "__main__":
    # Test the logger
    logger = get_logger("test_logger")

    logger.debug("This is DEBUG - only in file")
    logger.info("This is INFO - in file and console")
    logger.warning("This is WARNING - in file and console")
    logger.error("This is ERROR - in file and console")

    print("\nCheck logs/ folder for log files!")
"""
Logging module
Configures and provides logging functionality throughout the application
"""

import logging
import sys
from pathlib import Path


class Logger:
    """Manages application logging"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        """Implement singleton pattern for logger"""
        if cls._instance is None:
            cls._instance = super(Logger, cls).__new__(cls)
        return cls._instance

    def __init__(self, log_file="unmet_need_analysis.log", level="INFO",
                 log_format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"):
        """
        Initialize logger

        Args:
            log_file: Path to log file
            level: Logging level
            log_format: Format string for log messages
        """
        if hasattr(self, '_initialized'):
            return

        self._initialized = True
        self.log_file = log_file
        self.level = getattr(logging, level.upper())
        self.log_format = log_format

        self._setup_logger()

    def _setup_logger(self):
        """Configure root logger with file and console handlers"""
        root_logger = logging.getLogger()
        root_logger.setLevel(self.level)

        if root_logger.handlers:
            root_logger.handlers.clear()

        formatter = logging.Formatter(self.log_format)

        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(self.level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    @staticmethod
    def get_logger(name):
        """
        Get logger instance for specific module

        Args:
            name: Logger name, typically __name__ of calling module

        Returns:
            Logger instance
        """
        return logging.getLogger(name)

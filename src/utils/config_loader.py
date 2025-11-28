"""
Configuration loader module
Loads and validates configuration from config.json
"""

import json
import os
from pathlib import Path


class ConfigLoader:
    """Loads and manages application configuration"""

    def __init__(self, config_path="config.json"):
        """
        Initialize configuration loader

        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        """Load configuration from JSON file"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            config = json.load(f)

        return config

    def get(self, key_path, default=None):
        """
        Get configuration value by dot-separated path

        Args:
            key_path: Dot-separated path to configuration value
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self.config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def get_ollama_config(self):
        """Get Ollama configuration"""
        return self.config.get('ollama', {})

    def get_api_limits(self, api_name):
        """
        Get API rate limits for specified API

        Args:
            api_name: Name of API

        Returns:
            Dictionary with rate limit configuration
        """
        return self.config.get('api_limits', {}).get(api_name, {})

    def get_data_sources(self):
        """Get data sources configuration"""
        return self.config.get('data_sources', {})

    def get_logging_config(self):
        """Get logging configuration"""
        return self.config.get('logging', {})

    def get_analysis_config(self):
        """Get analysis configuration"""
        return self.config.get('analysis', {})

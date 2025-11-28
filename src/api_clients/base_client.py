"""
Base API client module
Provides common functionality for API clients
"""

import requests
import logging
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

class BaseApiClient:
    """Base class for API clients"""

    def __init__(self, base_url, rate_limiter=None, requests_per_minute=60, requests_per_hour=3600):
        """
        Initialize base API client

        Args:
            base_url: Base URL for the API
            rate_limiter: RateLimiter instance, or None to create default
            requests_per_minute: Default requests per minute if creating new rate limiter
            requests_per_hour: Default requests per hour if creating new rate limiter
        """
        self.base_url = base_url
        self.rate_limiter = rate_limiter or RateLimiter(
            requests_per_minute=requests_per_minute,
            requests_per_hour=requests_per_hour
        )
        logger.info(f"Initialized {self.__class__.__name__}")

    def _make_request(self, endpoint, params=None, return_json=True):
        """
        Make rate-limited request to API

        Args:
            endpoint: API endpoint path
            params: Query parameters dictionary
            return_json: Whether to return JSON (True) or text (False)

        Returns:
            Response data (JSON or text)
        """
        self.rate_limiter.wait_if_needed()
        url = f"{self.base_url}/{endpoint}"

        logger.debug(f"{self.__class__.__name__} request: {url}")
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            if return_json:
                return response.json()
            else:
                return response.text
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {e}")
            raise

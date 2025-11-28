"""
Rate limiter module
Implements rate limiting for API requests
"""

import time
from collections import deque
import logging


logger = logging.getLogger(__name__)


class RateLimiter:
    """Rate limiter for API requests"""

    def __init__(self, requests_per_minute=60, requests_per_hour=3600):
        """
        Initialize rate limiter

        Args:
            requests_per_minute: Maximum requests allowed per minute
            requests_per_hour: Maximum requests allowed per hour
        """
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour

        self.minute_window = deque(maxlen=requests_per_minute)
        self.hour_window = deque(maxlen=requests_per_hour)

        logger.info(f"Initialized RateLimiter: {requests_per_minute}/min, {requests_per_hour}/hour")

    def wait_if_needed(self):
        """
        Wait if rate limits would be exceeded
        Blocks until request can proceed within rate limits
        """
        current_time = time.time()

        if len(self.minute_window) >= self.requests_per_minute:
            oldest_request = self.minute_window[0]
            time_since_oldest = current_time - oldest_request
            if time_since_oldest < 60:
                wait_time = 60 - time_since_oldest
                logger.info(f"Rate limit reached, waiting {wait_time:.2f} seconds")
                time.sleep(wait_time)
                current_time = time.time()

        if len(self.hour_window) >= self.requests_per_hour:
            oldest_request = self.hour_window[0]
            time_since_oldest = current_time - oldest_request
            if time_since_oldest < 3600:
                wait_time = 3600 - time_since_oldest
                logger.info(f"Hourly rate limit reached, waiting {wait_time:.2f} seconds")
                time.sleep(wait_time)
                current_time = time.time()

        self.minute_window.append(current_time)
        self.hour_window.append(current_time)

    def reset(self):
        """Reset rate limiter counters"""
        self.minute_window.clear()
        self.hour_window.clear()
        logger.info("Rate limiter reset")

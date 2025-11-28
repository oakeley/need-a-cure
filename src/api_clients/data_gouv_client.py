"""
Data.gouv.fr API client
Provides access to French government data on medication evaluations
"""

import logging
import requests
from .base_client import BaseApiClient

logger = logging.getLogger(__name__)


class DataGouvClient(BaseApiClient):
    """Client for data.gouv.fr API"""

    def __init__(self, rate_limiter=None):
        """
        Initialize data.gouv.fr API client

        Args:
            rate_limiter: RateLimiter instance, or None to create default
        """
        super().__init__(
            base_url="https://www.data.gouv.fr/api/1",
            rate_limiter=rate_limiter,
            requests_per_minute=30,
            requests_per_hour=1000
        )
        self.dataset_id = "evaluation-des-medicaments"

    def get_dataset(self, dataset_id=None):
        """
        Get dataset information

        Args:
            dataset_id: Dataset identifier, or None to use default medication evaluation dataset

        Returns:
            Dataset metadata
        """
        dataset = dataset_id or self.dataset_id
        logger.info(f"Fetching dataset: {dataset}")

        return self._make_request(f'datasets/{dataset}')

    def search_datasets(self, query, page_size=20):
        """
        Search for datasets

        Args:
            query: Search query string
            page_size: Number of results per page

        Returns:
            Search results
        """
        logger.info(f"Searching datasets: {query}")

        params = {'q': query, 'page_size': page_size}
        return self._make_request('datasets', params=params)

    def get_dataset_resources(self, dataset_id=None):
        """
        Get list of resources for dataset

        Args:
            dataset_id: Dataset identifier, or None to use default

        Returns:
            List of dataset resources
        """
        dataset = dataset_id or self.dataset_id
        logger.info(f"Fetching resources for dataset: {dataset}")

        dataset_data = self.get_dataset(dataset)
        return dataset_data.get('resources', [])

    def download_resource(self, resource_url, output_path):
        """
        Download resource file

        Args:
            resource_url: URL of resource to download
            output_path: Path to save downloaded file

        Returns:
            Path to downloaded file
        """
        logger.info(f"Downloading resource: {resource_url}")

        self.rate_limiter.wait_if_needed()
        response = requests.get(resource_url, stream=True, timeout=60)
        response.raise_for_status()

        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Downloaded to: {output_path}")
        return output_path

    def search_reuses(self, query, page_size=20):
        """
        Search for dataset reuses

        Args:
            query: Search query string
            page_size: Number of results per page

        Returns:
            Search results
        """
        logger.info(f"Searching reuses: {query}")

        params = {'q': query, 'page_size': page_size}
        return self._make_request('reuses', params=params)

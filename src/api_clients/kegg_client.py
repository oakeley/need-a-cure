"""
KEGG API client
Provides access to KEGG pathway database
"""

import logging
from .base_client import BaseApiClient

logger = logging.getLogger(__name__)


class KEGGClient(BaseApiClient):
    """Client for KEGG REST API"""

    def __init__(self, rate_limiter=None):
        """
        Initialize KEGG API client

        Args:
            rate_limiter: RateLimiter instance, or None to create default
        """
        super().__init__(
            base_url="https://rest.kegg.jp",
            rate_limiter=rate_limiter,
            requests_per_minute=10,
            requests_per_hour=600
        )

    def get_pathway(self, pathway_id):
        """
        Get pathway information

        Args:
            pathway_id: KEGG pathway identifier

        Returns:
            Pathway data as text
        """
        logger.info(f"Fetching pathway: {pathway_id}")
        return self._make_request(f"get/{pathway_id}", return_json=False)

    def find_pathways(self, query):
        """
        Search for pathways by keyword

        Args:
            query: Search query string

        Returns:
            Search results as text
        """
        logger.info(f"Searching pathways: {query}")
        return self._make_request(f"find/pathway/{query}", return_json=False)

    def list_pathways(self, organism="hsa"):
        """
        List all pathways for organism

        Args:
            organism: KEGG organism code, default 'hsa' for human

        Returns:
            List of pathways as text
        """
        logger.info(f"Listing pathways for organism: {organism}")
        return self._make_request(f"list/pathway/{organism}", return_json=False)

    def get_disease(self, disease_id):
        """
        Get disease information

        Args:
            disease_id: KEGG disease identifier

        Returns:
            Disease data as text
        """
        logger.info(f"Fetching disease: {disease_id}")
        return self._make_request(f"get/{disease_id}", return_json=False)

    def find_diseases(self, query):
        """
        Search for diseases by keyword

        Args:
            query: Search query string

        Returns:
            Search results as text
        """
        logger.info(f"Searching diseases: {query}")
        return self._make_request(f"find/disease/{query}", return_json=False)

    def get_drug(self, drug_id):
        """
        Get drug information

        Args:
            drug_id: KEGG drug identifier

        Returns:
            Drug data as text
        """
        logger.info(f"Fetching drug: {drug_id}")
        return self._make_request(f"get/{drug_id}", return_json=False)

    def link_pathways_to_disease(self, disease_id):
        """
        Get pathways linked to disease

        Args:
            disease_id: KEGG disease identifier

        Returns:
            Linked pathways as text
        """
        logger.info(f"Getting pathways for disease: {disease_id}")
        return self._make_request(f"link/pathway/{disease_id}", return_json=False)

    def link_drugs_to_pathway(self, pathway_id):
        """
        Get drugs linked to pathway

        Args:
            pathway_id: KEGG pathway identifier

        Returns:
            Linked drugs as text
        """
        logger.info(f"Getting drugs for pathway: {pathway_id}")
        return self._make_request(f"link/drug/{pathway_id}", return_json=False)

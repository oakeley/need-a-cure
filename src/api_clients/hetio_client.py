"""
Hetio API client
Provides access to Hetionet knowledge graph
"""

import logging
from .base_client import BaseApiClient

logger = logging.getLogger(__name__)


class HetioClient(BaseApiClient):
    """Client for Hetionet API"""

    def __init__(self, rate_limiter=None):
        """
        Initialize Hetionet API client

        Args:
            rate_limiter: RateLimiter instance, or None to create default
        """
        super().__init__(
            base_url="https://hetionet.fly.dev",
            rate_limiter=rate_limiter,
            requests_per_minute=60,
            requests_per_hour=3000
        )

    def search_nodes(self, query, node_type=None, limit=20):
        """
        Search for nodes in knowledge graph

        Args:
            query: Search query string
            node_type: Filter by node type (e.g., 'Disease', 'Compound')
            limit: Maximum number of results

        Returns:
            List of matching nodes
        """
        logger.info(f"Searching nodes: {query}, type: {node_type}")

        params = {'q': query, 'limit': limit}
        if node_type:
            params['type'] = node_type

        return self._make_request('api/v1/nodes/search', params=params)

    def get_node(self, node_id):
        """
        Get node details by identifier

        Args:
            node_id: Node identifier

        Returns:
            Node data
        """
        logger.info(f"Fetching node: {node_id}")
        return self._make_request(f'api/v1/nodes/{node_id}')

    def get_paths(self, source_id, target_id, metapaths=None, limit=100):
        """
        Find paths between two nodes

        Args:
            source_id: Source node identifier
            target_id: Target node identifier
            metapaths: List of metapath abbreviations to search
            limit: Maximum number of paths

        Returns:
            List of paths between nodes
        """
        logger.info(f"Finding paths: {source_id} -> {target_id}")

        params = {
            'source': source_id,
            'target': target_id,
            'limit': limit
        }
        if metapaths:
            params['metapaths'] = ','.join(metapaths)

        return self._make_request('api/v1/paths', params=params)

    def get_node_edges(self, node_id, edge_type=None):
        """
        Get edges connected to node

        Args:
            node_id: Node identifier
            edge_type: Filter by edge type (metaedge abbreviation)

        Returns:
            List of connected edges
        """
        logger.info(f"Fetching edges for node: {node_id}")

        params = {}
        if edge_type:
            params['metaedge'] = edge_type

        return self._make_request(f'api/v1/nodes/{node_id}/edges', params=params)

    def get_disease_compounds(self, disease_id):
        """
        Get compounds associated with disease

        Args:
            disease_id: Disease node identifier

        Returns:
            List of associated compounds
        """
        logger.info(f"Fetching compounds for disease: {disease_id}")
        edges = self.get_node_edges(disease_id)

        compounds = []
        for edge in edges:
            if edge.get('metaedge') in ['CtD', 'PtD']:
                compounds.append(edge)

        return compounds

    def get_disease_genes(self, disease_id):
        """
        Get genes associated with disease

        Args:
            disease_id: Disease node identifier

        Returns:
            List of associated genes
        """
        logger.info(f"Fetching genes for disease: {disease_id}")
        edges = self.get_node_edges(disease_id)

        genes = []
        for edge in edges:
            if edge.get('metaedge') in ['DaG', 'DuG']:
                genes.append(edge)

        return genes

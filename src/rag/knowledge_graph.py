"""
Knowledge graph module
Manages graph database for storing and querying biological relationships
"""

import networkx as nx
import pickle
import logging
from pathlib import Path


logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """Graph database for biological entities and relationships"""

    def __init__(self, db_path="rag_database.db"):
        """
        Initialize knowledge graph

        Args:
            db_path: Path to graph database file
        """
        self.db_path = Path(db_path)
        self.graph = nx.MultiDiGraph()

        if self.db_path.exists():
            self.load()
        else:
            logger.info(f"Creating new knowledge graph at {db_path}")

    def add_node(self, node_id, node_type, **attributes):
        """
        Add node to knowledge graph

        Args:
            node_id: Unique identifier for node
            node_type: Type of node (e.g., 'Disease', 'Drug', 'Gene', 'Pathway')
            **attributes: Additional node attributes
        """
        self.graph.add_node(node_id, node_type=node_type, **attributes)
        logger.debug(f"Added node: {node_id} ({node_type})")

    def add_edge(self, source_id, target_id, edge_type, **attributes):
        """
        Add edge between nodes in knowledge graph

        Args:
            source_id: Source node identifier
            target_id: Target node identifier
            edge_type: Type of relationship
            **attributes: Additional edge attributes
        """
        self.graph.add_edge(source_id, target_id, edge_type=edge_type, **attributes)
        logger.debug(f"Added edge: {source_id} --[{edge_type}]--> {target_id}")

    def get_node(self, node_id):
        """
        Get node attributes

        Args:
            node_id: Node identifier

        Returns:
            Dictionary of node attributes or None if not found
        """
        if self.graph.has_node(node_id):
            return dict(self.graph.nodes[node_id])
        return None

    def get_edges(self, source_id, target_id=None):
        """
        Get edges from source node

        Args:
            source_id: Source node identifier
            target_id: Target node identifier, or None for all edges from source

        Returns:
            List of edges with attributes
        """
        if target_id:
            return list(self.graph.get_edge_data(source_id, target_id, default={}).items())
        else:
            edges = []
            for target in self.graph.successors(source_id):
                edge_data = self.graph.get_edge_data(source_id, target)
                edges.append((source_id, target, edge_data))
            return edges

    def find_nodes_by_type(self, node_type):
        """
        Find all nodes of specified type

        Args:
            node_type: Type of nodes to find

        Returns:
            List of node identifiers
        """
        return [node for node, attr in self.graph.nodes(data=True)
                if attr.get('node_type') == node_type]

    def find_paths(self, source_id, target_id, max_length=5):
        """
        Find all paths between two nodes

        Args:
            source_id: Source node identifier
            target_id: Target node identifier
            max_length: Maximum path length

        Returns:
            List of paths, where each path is a list of node identifiers
        """
        if not self.graph.has_node(source_id) or not self.graph.has_node(target_id):
            return []

        paths = []
        for path in nx.all_simple_paths(self.graph, source_id, target_id, cutoff=max_length):
            paths.append(path)

        logger.debug(f"Found {len(paths)} paths from {source_id} to {target_id}")
        return paths

    def find_shortest_path(self, source_id, target_id):
        """
        Find shortest path between two nodes

        Args:
            source_id: Source node identifier
            target_id: Target node identifier

        Returns:
            Shortest path as list of node identifiers, or None if no path exists
        """
        if not self.graph.has_node(source_id) or not self.graph.has_node(target_id):
            return None

        if nx.has_path(self.graph, source_id, target_id):
            return nx.shortest_path(self.graph, source_id, target_id)
        return None

    def get_neighbors(self, node_id, edge_type=None):
        """
        Get neighboring nodes

        Args:
            node_id: Node identifier
            edge_type: Filter by edge type, or None for all neighbors

        Returns:
            List of neighbor node identifiers
        """
        neighbors = []

        for neighbor in self.graph.successors(node_id):
            if edge_type:
                edge_data = self.graph.get_edge_data(node_id, neighbor)
                if any(data.get('edge_type') == edge_type for data in edge_data.values()):
                    neighbors.append(neighbor)
            else:
                neighbors.append(neighbor)

        return neighbors

    def search_nodes(self, query, node_type=None):
        """
        Search for nodes by text query

        Args:
            query: Search query string
            node_type: Filter by node type, or None for all types

        Returns:
            List of matching node identifiers
        """
        query_lower = query.lower()
        results = []

        for node_id, attrs in self.graph.nodes(data=True):
            if node_type and attrs.get('node_type') != node_type:
                continue

            if query_lower in str(node_id).lower():
                results.append(node_id)
                continue

            for value in attrs.values():
                if isinstance(value, str) and query_lower in value.lower():
                    results.append(node_id)
                    break

        logger.debug(f"Found {len(results)} nodes matching '{query}'")
        return results

    def get_statistics(self):
        """
        Get graph statistics

        Returns:
            Dictionary of statistics
        """
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_connected_components': nx.number_weakly_connected_components(self.graph),
            'node_types': {}
        }

        for node, attrs in self.graph.nodes(data=True):
            node_type = attrs.get('node_type', 'unknown')
            stats['node_types'][node_type] = stats['node_types'].get(node_type, 0) + 1

        return stats

    def save(self):
        """Save knowledge graph to disk"""
        logger.info(f"Saving knowledge graph to {self.db_path}")

        with open(self.db_path, 'wb') as f:
            pickle.dump(self.graph, f)

        logger.info(f"Saved {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")

    def load(self):
        """Load knowledge graph from disk"""
        logger.info(f"Loading knowledge graph from {self.db_path}")

        with open(self.db_path, 'rb') as f:
            self.graph = pickle.load(f)

        logger.info(f"Loaded {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")

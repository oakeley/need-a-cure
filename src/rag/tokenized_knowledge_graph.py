"""
Tokenized knowledge graph module
Enhanced graph with word-level tokenization and TF-IDF scoring
"""

import networkx as nx
import pickle
import logging
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Set
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_tokenizer import TextTokenizer


logger = logging.getLogger(__name__)


class TokenizedKnowledgeGraph:
    """
    Enhanced knowledge graph with word-level tokenization

    Node types:
    - DataSource: Original data source (file, API, database)
    - Record: Individual record from a data source
    - DataField: Individual field within a record
    - Word: Canonical word form (lemma)
    - Domain entities: Disease, Drug, Gene, Protein, etc.

    Edge types:
    - HAS_RECORD: DataSource -> Record
    - HAS_FIELD: Record -> DataField
    - CONTAINS_WORD: DataField -> Word (with count, tfidf)
    - RELATED_TO: Word -> Word (with cooccurrence metrics)
    - Domain relationships: targets, treats, etc.
    """

    def __init__(self, db_path="rag_database.db"):
        """
        Initialize tokenized knowledge graph

        Args:
            db_path: Path to graph database file
        """
        self.db_path = Path(db_path)
        self.graph = nx.MultiDiGraph()
        self.tokenizer = TextTokenizer()

        # Track word occurrences for TF-IDF calculation
        self.field_word_counts = defaultdict(Counter)
        self.total_fields = 0
        self.document_frequencies = Counter()

        # Track node ID mappings
        self.word_to_id = {}
        self.id_to_word = {}
        
        # Track completed build stages
        self.completed_stages = set()

        if self.db_path.exists():
            self.load()
        else:
            logger.info(f"Creating new tokenized knowledge graph at {db_path}")

    def add_data_source(self, source_id: str, source_type: str, **attributes):
        """
        Add data source node

        Args:
            source_id: Unique identifier for data source
            source_type: Type of source (tsv, json, hdf5, api)
            **attributes: Additional source attributes
        """
        self.graph.add_node(
            source_id,
            node_type='DataSource',
            source_type=source_type,
            **attributes
        )
        logger.debug(f"Added DataSource: {source_id} ({source_type})")

    def add_record(self, record_id: str, source_id: str, **attributes):
        """
        Add record node and link to data source

        Args:
            record_id: Unique identifier for record
            source_id: Data source this record belongs to
            **attributes: Additional record attributes
        """
        self.graph.add_node(
            record_id,
            node_type='Record',
            source_id=source_id,
            **attributes
        )

        if self.graph.has_node(source_id):
            self.graph.add_edge(source_id, record_id, edge_type='HAS_RECORD')

        logger.debug(f"Added Record: {record_id}")

    def add_data_field(self, field_id: str, record_id: str, field_name: str,
                      raw_value, tokenize: bool = True, **attributes):
        """
        Add data field node with tokenization

        Args:
            field_id: Unique identifier for field
            record_id: Record this field belongs to
            field_name: Name of the field
            raw_value: Raw field value
            tokenize: Whether to tokenize field value
            **attributes: Additional field attributes
        """
        self.graph.add_node(
            field_id,
            node_type='DataField',
            record_id=record_id,
            field_name=field_name,
            raw_value=str(raw_value),
            **attributes
        )

        if self.graph.has_node(record_id):
            self.graph.add_edge(record_id, field_id, edge_type='HAS_FIELD')

        if tokenize:
            tokens = self.tokenizer.extract_tokens_from_field(raw_value)

            for token_info in tokens:
                lemma = token_info['lemma']
                count = token_info['count']

                word_node_id = self._get_or_create_word_node(lemma, token_info['hash'])

                self.graph.add_edge(
                    field_id,
                    word_node_id,
                    edge_type='CONTAINS_WORD',
                    count=count,
                    tfidf=0.0
                )

                self.field_word_counts[field_id][lemma] = count
                self.document_frequencies[lemma] += 1

            self.total_fields += 1

        logger.debug(f"Added DataField: {field_id} ({field_name})")

    def _get_or_create_word_node(self, lemma: str, word_hash: str) -> str:
        """
        Get existing word node ID or create new word node

        Args:
            lemma: Canonical word form
            word_hash: Hash of the word

        Returns:
            Word node ID
        """
        if lemma in self.word_to_id:
            return self.word_to_id[lemma]

        word_node_id = f"word_{word_hash}"

        self.graph.add_node(
            word_node_id,
            node_type='Word',
            lemma=lemma,
            hash=word_hash
        )

        self.word_to_id[lemma] = word_node_id
        self.id_to_word[word_node_id] = lemma

        return word_node_id

    def calculate_tfidf(self):
        """
        Calculate TF-IDF scores for all CONTAINS_WORD edges
        Updates edge weights with TF-IDF values
        """
        logger.info("Calculating TF-IDF scores...")

        if self.total_fields == 0:
            logger.warning("No fields to calculate TF-IDF")
            return

        updated_edges = 0

        for field_id, word_counts in self.field_word_counts.items():
            for word, term_freq in word_counts.items():
                word_node_id = self.word_to_id.get(word)
                if not word_node_id:
                    continue

                doc_freq = self.document_frequencies[word]
                idf = np.log((self.total_fields + 1) / (doc_freq + 1)) + 1
                tfidf = term_freq * idf

                edge_data = self.graph.get_edge_data(field_id, word_node_id)
                if edge_data:
                    for key in edge_data:
                        if edge_data[key].get('edge_type') == 'CONTAINS_WORD':
                            edge_data[key]['tfidf'] = tfidf
                            updated_edges += 1

        logger.info(f"Updated {updated_edges} edges with TF-IDF scores")

    def add_word_cooccurrence_edges(self, window_size: int = 5):
        """
        Add RELATED_TO edges between words that co-occur

        Args:
            window_size: Maximum distance between words to consider co-occurrence
        """
        logger.info("Building word co-occurrence relationships...")

        cooccurrence_counts = defaultdict(Counter)

        for field_id in self.field_word_counts:
            words = list(self.field_word_counts[field_id].keys())

            for i, word1 in enumerate(words):
                for j in range(i + 1, min(i + window_size, len(words))):
                    word2 = words[j]
                    cooccurrence_counts[word1][word2] += 1
                    cooccurrence_counts[word2][word1] += 1

        edges_added = 0
        for word1, related_words in cooccurrence_counts.items():
            word1_id = self.word_to_id.get(word1)
            if not word1_id:
                continue

            for word2, cooccur_count in related_words.items():
                word2_id = self.word_to_id.get(word2)
                if not word2_id:
                    continue

                self.graph.add_edge(
                    word1_id,
                    word2_id,
                    edge_type='RELATED_TO',
                    cooccur=cooccur_count
                )
                edges_added += 1

        logger.info(f"Added {edges_added} word co-occurrence edges")

    def add_node(self, node_id, node_type, **attributes):
        """
        Add generic node to knowledge graph (backwards compatibility)

        Args:
            node_id: Unique identifier for node
            node_type: Type of node
            **attributes: Additional node attributes
        """
        self.graph.add_node(node_id, node_type=node_type, **attributes)
        logger.debug(f"Added node: {node_id} ({node_type})")

    def add_edge(self, source_id, target_id, edge_type, **attributes):
        """
        Add edge between nodes (backwards compatibility)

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

    def search_words(self, query: str, top_k: int = 20) -> List[str]:
        """
        Search for words matching query

        Args:
            query: Search query
            top_k: Maximum number of results

        Returns:
            List of matching word node IDs
        """
        query_tokens = self.tokenizer.tokenize(query)

        results = []
        for token in query_tokens:
            if token in self.word_to_id:
                results.append(self.word_to_id[token])

        return results[:top_k]

    def find_fields_by_word(self, word: str) -> List[str]:
        """
        Find all data fields containing a specific word

        Args:
            word: Word to search for

        Returns:
            List of field IDs containing the word
        """
        word_node_id = self.word_to_id.get(word)
        if not word_node_id:
            return []

        field_ids = []
        for predecessor in self.graph.predecessors(word_node_id):
            node_data = self.graph.nodes[predecessor]
            if node_data.get('node_type') == 'DataField':
                field_ids.append(predecessor)

        return field_ids

    def search_nodes(self, query, node_type=None):
        """
        Search for nodes by text query (backwards compatibility)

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
            'num_words': len(self.word_to_id),
            'num_fields': self.total_fields,
            'node_types': {}
        }

        for node, attrs in self.graph.nodes(data=True):
            node_type = attrs.get('node_type', 'unknown')
            stats['node_types'][node_type] = stats['node_types'].get(node_type, 0) + 1

        return stats

    def save(self):
        """Save tokenized knowledge graph to disk"""
        logger.info(f"Saving tokenized knowledge graph to {self.db_path}")

        graph_data = {
            'graph': self.graph,
            'field_word_counts': dict(self.field_word_counts),
            'total_fields': self.total_fields,
            'document_frequencies': dict(self.document_frequencies),
            'word_to_id': self.word_to_id,
            'id_to_word': self.id_to_word,
            'completed_stages': self.completed_stages
        }

        with open(self.db_path, 'wb') as f:
            pickle.dump(graph_data, f)

        logger.info(f"Saved {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")

    def load(self):
        """Load tokenized knowledge graph from disk"""
        logger.info(f"Loading tokenized knowledge graph from {self.db_path}")

        with open(self.db_path, 'rb') as f:
            graph_data = pickle.load(f)

        self.graph = graph_data.get('graph', nx.MultiDiGraph())
        self.field_word_counts = defaultdict(Counter, graph_data.get('field_word_counts', {}))
        self.total_fields = graph_data.get('total_fields', 0)
        self.document_frequencies = Counter(graph_data.get('document_frequencies', {}))
        self.word_to_id = graph_data.get('word_to_id', {})
        self.id_to_word = graph_data.get('id_to_word', {})
        self.completed_stages = graph_data.get('completed_stages', set())

        if self.word_to_id:
            logger.info(f"Loaded {len(self.word_to_id)} unique words")

        logger.info(f"Loaded {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
        if self.completed_stages:
            logger.info(f"Completed stages: {', '.join(self.completed_stages)}")

    def get_all_field_texts(self) -> Dict[str, str]:
        """
        Reconstruct field texts from graph nodes
        
        Returns:
            Dictionary mapping field_id to raw text content
        """
        field_texts = {}
        for node_id, attrs in self.graph.nodes(data=True):
            if attrs.get('node_type') == 'DataField':
                # Only include fields that were tokenized (have raw_value)
                if 'raw_value' in attrs and attrs.get('tokenize', False):
                    field_texts[node_id] = attrs['raw_value']
        
        logger.info(f"Reconstructed {len(field_texts)} field texts from graph")
        return field_texts

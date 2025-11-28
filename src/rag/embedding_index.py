"""
Embedding index module
Manages vector embeddings and FAISS index for semantic search
"""

import numpy as np
import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("FAISS not available, using fallback cosine similarity")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)


class EmbeddingIndex:
    """
    Manages embeddings and vector search for knowledge graph

    Supports:
    - Word embeddings
    - Field embeddings (aggregated from words)
    - Record embeddings (aggregated from fields)
    - Domain embeddings (cluster centroids)
    """

    def __init__(self, embedding_dim: int = 300, use_faiss: bool = True):
        """
        Initialize embedding index

        Args:
            embedding_dim: Dimension of embedding vectors
            use_faiss: Whether to use FAISS if available
        """
        self.embedding_dim = embedding_dim
        self.use_faiss = use_faiss and FAISS_AVAILABLE

        self.field_embeddings = {}
        self.field_id_to_idx = {}
        self.idx_to_field_id = {}

        self.word_embeddings = {}
        self.record_embeddings = {}

        self.faiss_index = None
        self.embedding_matrix = None
        self.vectorizer = None

        logger.info(f"Initialized EmbeddingIndex (dim={embedding_dim}, faiss={self.use_faiss})")

    def build_tfidf_embeddings(self, field_texts: Dict[str, str]):
        """
        Build TF-IDF based embeddings for data fields

        Args:
            field_texts: Dictionary mapping field_id to text content
        """
        logger.info(f"Building TF-IDF embeddings for {len(field_texts)} fields...")

        if not field_texts:
            logger.warning("No field texts provided")
            return

        field_ids = list(field_texts.keys())
        texts = [field_texts[fid] for fid in field_ids]

        self.vectorizer = TfidfVectorizer(
            max_features=self.embedding_dim,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )

        tfidf_matrix = self.vectorizer.fit_transform(texts)

        self.embedding_matrix = tfidf_matrix.toarray().astype('float32')

        for idx, field_id in enumerate(field_ids):
            self.field_embeddings[field_id] = self.embedding_matrix[idx]
            self.field_id_to_idx[field_id] = idx
            self.idx_to_field_id[idx] = field_id

        logger.info(f"Built embeddings with shape {self.embedding_matrix.shape}")

        if self.use_faiss:
            self._build_faiss_index()

    def _build_faiss_index(self):
        """Build FAISS index from embedding matrix"""
        if self.embedding_matrix is None or len(self.embedding_matrix) == 0:
            logger.warning("No embeddings to index")
            return

        logger.info("Building FAISS index...")

        d = self.embedding_matrix.shape[1]

        if self.embedding_matrix.shape[0] < 10000:
            self.faiss_index = faiss.IndexFlatL2(d)
        else:
            nlist = min(100, self.embedding_matrix.shape[0] // 100)
            quantizer = faiss.IndexFlatL2(d)
            self.faiss_index = faiss.IndexIVFFlat(quantizer, d, nlist)
            self.faiss_index.train(self.embedding_matrix)

        self.faiss_index.add(self.embedding_matrix)

        logger.info(f"FAISS index built with {self.faiss_index.ntotal} vectors")

        # Try to move to GPU if index is small enough (e.g. < 4GB)
        # 38M vectors * 300 dim * 4 bytes = ~45GB, which causes OOM/crash on most GPUs
        index_size_bytes = self.faiss_index.ntotal * self.embedding_dim * 4
        max_gpu_size_bytes = 4 * 1024 * 1024 * 1024  # 4GB limit for safety
        
        if index_size_bytes < max_gpu_size_bytes:
            try:
                if hasattr(faiss, 'StandardGpuResources'):
                    res = faiss.StandardGpuResources()
                    self.faiss_index = faiss.index_cpu_to_all_gpus(self.faiss_index)
                    logger.info("Moved FAISS index to GPU(s)")
            except Exception as e:
                logger.warning(f"Could not move FAISS index to GPU: {e}")
        else:
            logger.info(f"Index size ({index_size_bytes / 1024**3:.2f} GB) too large for GPU, keeping on CPU")

    def search(self, query_text: str, top_k: int = 20, tokenizer=None) -> List[Tuple[str, float]]:
        """
        Search for most similar fields to query

        Args:
            query_text: Query text
            top_k: Number of results to return
            tokenizer: Text tokenizer for query processing

        Returns:
            List of (field_id, similarity_score) tuples
        """
        if self.embedding_matrix is None or len(self.embedding_matrix) == 0:
            logger.warning("No embeddings available for search")
            return []

        if self.vectorizer is None:
            logger.warning("Vectorizer not initialized")
            return []

        if tokenizer:
            tokens = tokenizer.tokenize(query_text)
            query_text = ' '.join(tokens)

        try:
            query_vec = self.vectorizer.transform([query_text]).toarray().astype('float32')
        except:
            query_vec = np.zeros((1, self.embedding_matrix.shape[1]), dtype='float32')

        if self.use_faiss and self.faiss_index is not None:
            distances, indices = self.faiss_index.search(query_vec, min(top_k, self.faiss_index.ntotal))

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx >= 0:
                    field_id = self.idx_to_field_id.get(idx)
                    if field_id:
                        similarity = 1.0 / (1.0 + dist)
                        results.append((field_id, similarity))

            return results

        else:
            similarities = cosine_similarity(query_vec, self.embedding_matrix)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                field_id = self.idx_to_field_id.get(idx)
                if field_id:
                    results.append((field_id, float(similarities[idx])))

            return results

    def get_field_embedding(self, field_id: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for a field

        Args:
            field_id: Field identifier

        Returns:
            Embedding vector or None
        """
        return self.field_embeddings.get(field_id)

    def aggregate_record_embeddings(self, record_to_fields: Dict[str, List[str]]):
        """
        Aggregate field embeddings to create record embeddings

        Args:
            record_to_fields: Dictionary mapping record_id to list of field_ids
        """
        logger.info(f"Aggregating embeddings for {len(record_to_fields)} records...")

        for record_id, field_ids in record_to_fields.items():
            field_vecs = []
            for field_id in field_ids:
                vec = self.field_embeddings.get(field_id)
                if vec is not None:
                    field_vecs.append(vec)

            if field_vecs:
                self.record_embeddings[record_id] = np.mean(field_vecs, axis=0)

        logger.info(f"Created {len(self.record_embeddings)} record embeddings")

    def save(self, path: str):
        """
        Save embedding index to disk

        Args:
            path: Path to save index
        """
        logger.info(f"Saving embedding index to {path}")

        save_path = Path(path)

        data = {
            'embedding_dim': self.embedding_dim,
            'field_embeddings': self.field_embeddings,
            'field_id_to_idx': self.field_id_to_idx,
            'idx_to_field_id': self.idx_to_field_id,
            'word_embeddings': self.word_embeddings,
            'record_embeddings': self.record_embeddings,
            'embedding_matrix': self.embedding_matrix,
            'vectorizer': self.vectorizer
        }

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

        if self.use_faiss and self.faiss_index is not None:
            faiss_path = save_path.with_suffix('.faiss')
            
            # Convert to CPU index for saving if it's on GPU
            index_to_save = self.faiss_index
            try:
                if hasattr(faiss, 'index_gpu_to_cpu'):
                    index_to_save = faiss.index_gpu_to_cpu(self.faiss_index)
            except Exception as e:
                logger.warning(f"Error converting index to CPU: {e}")
                
            faiss.write_index(index_to_save, str(faiss_path))
            logger.info(f"Saved FAISS index to {faiss_path}")

        logger.info("Embedding index saved")

    def load(self, path: str):
        """
        Load embedding index from disk

        Args:
            path: Path to load index from
        """
        logger.info(f"Loading embedding index from {path}")

        load_path = Path(path)

        if not load_path.exists():
            logger.warning(f"Index file not found: {path}")
            return

        try:
            with open(load_path, 'rb') as f:
                data = pickle.load(f)

            self.embedding_dim = data['embedding_dim']
            self.field_embeddings = data['field_embeddings']
            self.field_id_to_idx = data['field_id_to_idx']
            self.idx_to_field_id = data['idx_to_field_id']
            self.word_embeddings = data['word_embeddings']
            self.record_embeddings = data['record_embeddings']
            self.embedding_matrix = data['embedding_matrix']
            self.vectorizer = data.get('vectorizer')

            if self.use_faiss:
                faiss_path = load_path.with_suffix('.faiss')
                if faiss_path.exists():
                    self.faiss_index = faiss.read_index(str(faiss_path))
                    logger.info(f"Loaded FAISS index from {faiss_path}")

            logger.info(f"Loaded {len(self.field_embeddings)} field embeddings")
            
        except (EOFError, pickle.UnpicklingError) as e:
            logger.error(f"Failed to load embedding index (file might be corrupt or truncated): {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading embedding index: {e}")
            raise

    def get_statistics(self) -> Dict:
        """
        Get embedding index statistics

        Returns:
            Dictionary of statistics
        """
        stats = {
            'embedding_dim': self.embedding_dim,
            'num_field_embeddings': len(self.field_embeddings),
            'num_word_embeddings': len(self.word_embeddings),
            'num_record_embeddings': len(self.record_embeddings),
            'faiss_enabled': self.use_faiss,
            'faiss_index_size': self.faiss_index.ntotal if self.faiss_index else 0
        }

        return stats

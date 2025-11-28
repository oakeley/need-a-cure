"""
Tokenized data importer module
Imports data into tokenized knowledge graph with word-level indexing
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
from collections import Counter

from ..rag.tokenized_knowledge_graph import TokenizedKnowledgeGraph
from ..rag.embedding_index import EmbeddingIndex
from .local_data_loader import LocalDataLoader


from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

logger = logging.getLogger(__name__)

def process_trials_chunk(trials_chunk):
    """
    Worker function to process a chunk of clinical trials.
    Returns lists of nodes, edges, and field_texts.
    """
    nodes = []
    edges = []
    field_word_counts = {}
    field_texts = {}
    doc_freqs = Counter()
    
    tokenizer = get_tokenizer()
    source_id = "source_clinical_trials"
    
    for trial in trials_chunk:
        nct_id = trial.get('nct_id')
        if not nct_id:
            continue

        record_id = f"trial_{nct_id}"
        
        # Record Node
        nodes.append((record_id, 'Record', {'source_id': source_id}))
        edges.append((source_id, record_id, 'HAS_RECORD', {}))

        # ClinicalTrial Node
        nodes.append((nct_id, 'ClinicalTrial', {
            'title': trial.get('brief_title', ''),
            'status': trial.get('overall_status', ''),
            'phase': trial.get('phase', '')
        }))
        
        # Link Record to ClinicalTrial
        edges.append((record_id, nct_id, 'REPRESENTS', {}))

        # Fields
        for field_name in ['brief_title', 'official_title', 'brief_summary']:
            value = trial.get(field_name)
            if value:
                field_id = f"{record_id}_field_{field_name}"
                nodes.append((field_id, 'DataField', {
                    'record_id': record_id,
                    'field_name': field_name,
                    'raw_value': str(value),
                    'tokenize': True
                }))
                edges.append((record_id, field_id, 'HAS_FIELD', {}))
                field_texts[field_id] = str(value)
                
                # Tokenize
                tokens = tokenizer.extract_tokens_from_field(value)
                field_counts = Counter()
                
                for token_info in tokens:
                    lemma = token_info['lemma']
                    count = token_info['count']
                    word_hash = token_info['hash']
                    word_node_id = f"word_{word_hash}"
                    
                    # Word Node
                    nodes.append((word_node_id, 'Word', {
                        'lemma': lemma,
                        'hash': word_hash
                    }))
                    
                    # Edge
                    edges.append((field_id, word_node_id, 'CONTAINS_WORD', {
                        'count': count,
                        'tfidf': 0.0
                    }))
                    
                    field_counts[lemma] = count
                    doc_freqs[lemma] += 1
                    
                field_word_counts[field_id] = field_counts

        # Conditions
        conditions = trial.get('conditions', [])
        if isinstance(conditions, list):
            for condition in conditions:
                condition_normalized = condition.strip().lower()
                nodes.append((condition_normalized, 'Disease', {'name': condition}))
                edges.append((nct_id, condition_normalized, 'studies', {}))
                edges.append((condition_normalized, nct_id, 'studied_in', {}))

        # Interventions
        interventions = trial.get('interventions', [])
        if isinstance(interventions, list):
            for intervention in interventions:
                if isinstance(intervention, dict):
                    int_name = intervention.get('name', '')
                    int_type = intervention.get('type', '')
                    if int_name:
                        int_id = f"intervention_{int_name}"
                        nodes.append((int_id, 'Intervention', {
                            'name': int_name,
                            'type': int_type
                        }))
                        edges.append((nct_id, int_id, 'uses_intervention', {}))
                        edges.append((int_id, nct_id, 'used_in_trial', {}))
                        
    return nodes, edges, field_texts, field_word_counts, doc_freqs, field_word_counts, doc_freqs


_tokenizer = None

def get_tokenizer():
    """Get or create tokenizer instance for worker process"""
    global _tokenizer
    if _tokenizer is None:
        from ..rag.text_tokenizer import TextTokenizer
        _tokenizer = TextTokenizer()
    return _tokenizer


def infer_node_type(dataset_name: str, position: str) -> str:
    """Infer node type from dataset name"""
    if 'drug' in dataset_name.lower():
        if position == 'start':
            return 'Drug'
        elif 'target' in dataset_name.lower():
            return 'Gene'
        elif 'protein' in dataset_name.lower():
            return 'Protein'
        elif 'disease' in dataset_name.lower() or 'indication' in dataset_name.lower():
            return 'Disease'
        elif 'side_effect' in dataset_name.lower():
            return 'SideEffect'
        elif 'publication' in dataset_name.lower():
            return 'Publication'
    return 'Entity'


def infer_edge_type(dataset_name: str) -> str:
    """Infer edge type from dataset name"""
    if 'target' in dataset_name.lower():
        return 'targets'
    elif 'indication' in dataset_name.lower():
        return 'indicates'
    elif 'interaction' in dataset_name.lower():
        return 'interacts_with'
    elif 'side_effect' in dataset_name.lower():
        return 'causes'
    elif 'association' in dataset_name.lower() or 'associated' in dataset_name.lower():
        return 'associated_with'
    elif 'publication' in dataset_name.lower():
        return 'mentioned_in'
    return 'related_to'


def process_drug_data_chunk(chunk_data):
    """
    Worker function to process a chunk of drug data.
    chunk_data is (records_list, dataset_name, source_id)
    records_list contains dicts with '__index__' key for original index
    """
    records, dataset_name, source_id = chunk_data
    
    nodes = []
    edges = []
    field_texts = {}
    field_word_counts = {}
    field_texts = {}
    doc_freqs = Counter()
    
    tokenizer = get_tokenizer()
    
    for row in records:
        idx = row.get('__index__')
        record_id = f"drug_{dataset_name}_{idx}"
        
        # Record Node
        nodes.append((record_id, 'Record', {'source_id': source_id}))
        edges.append((source_id, record_id, 'HAS_RECORD', {}))
        
        if 'START_ID' in row and 'END_ID' in row:
            start_id = str(row['START_ID'])
            end_id = str(row['END_ID'])
            
            start_type = infer_node_type(dataset_name, 'start')
            end_type = infer_node_type(dataset_name, 'end')
            
            nodes.append((start_id, start_type, {'name': start_id, 'source': dataset_name}))
            nodes.append((end_id, end_type, {'name': end_id, 'source': dataset_name}))
            
            edge_type = infer_edge_type(dataset_name)
            edges.append((start_id, end_id, edge_type, {'source': dataset_name}))
            
            # Link Record to Entities
            edges.append((record_id, start_id, 'REPRESENTS', {}))
            edges.append((record_id, end_id, 'REPRESENTS', {}))
            
        for col, value in row.items():
            if col in ['__index__', 'START_ID', 'END_ID']:
                continue
                
            if pd.isna(value):
                continue
                
            field_id = f"{record_id}_field_{col}"
            should_tokenize = True
            
            nodes.append((field_id, 'DataField', {
                'record_id': record_id,
                'field_name': col,
                'raw_value': str(value),
                'tokenize': should_tokenize
            }))
            edges.append((record_id, field_id, 'HAS_FIELD', {}))
            
            if should_tokenize:
                field_texts[field_id] = str(value)
                
                # Tokenize
                tokens = tokenizer.extract_tokens_from_field(value)
                field_counts = Counter()
                
                for token_info in tokens:
                    lemma = token_info['lemma']
                    count = token_info['count']
                    word_hash = token_info['hash']
                    word_node_id = f"word_{word_hash}"
                    
                    # Word Node
                    nodes.append((word_node_id, 'Word', {
                        'lemma': lemma,
                        'hash': word_hash
                    }))
                    
                    # Edge
                    edges.append((field_id, word_node_id, 'CONTAINS_WORD', {
                        'count': count,
                        'tfidf': 0.0
                    }))
                    
                    field_counts[lemma] = count
                    doc_freqs[lemma] += 1
                    
                field_word_counts[field_id] = field_counts
                
    return nodes, edges, field_texts, field_word_counts, doc_freqs


class TokenizedDataImporter:
    """
    Imports data into tokenized knowledge graph structure

    Creates:
    - DataSource nodes for each data file
    - Record nodes for each row/record
    - DataField nodes for each field with tokenization
    - Word nodes with TF-IDF relationships
    """

    def __init__(self, knowledge_graph: TokenizedKnowledgeGraph,
                 embedding_index: Optional[EmbeddingIndex] = None,
                 num_workers: int = None):
        """
        Initialize tokenized data importer

        Args:
            knowledge_graph: Tokenized knowledge graph to populate
            embedding_index: Optional embedding index for vector search
            num_workers: Number of worker processes (default: CPU count)
        """
        self.kg = knowledge_graph
        self.embedding_index = embedding_index
        self.loader = LocalDataLoader()
        self.num_workers = num_workers or multiprocessing.cpu_count()

        logger.info("Initialized TokenizedDataImporter")

    def load_drug_datasets(self, data_dir: str = "data") -> Dict[str, pd.DataFrame]:
        """Load all drug datasets"""
        self.loader = LocalDataLoader(data_dir)
        return self.loader.load_drug_data()

    def import_tsv_dataset(self, file_path: str, source_name: str,
                          tokenize_columns: Optional[List[str]] = None,
                          max_records: Optional[int] = None):
        """
        Import TSV dataset with tokenization

        Args:
            file_path: Path to TSV file
            source_name: Name for data source
            tokenize_columns: Columns to tokenize (None = all text columns)
            max_records: Maximum records to import (None = all)
        """
        logger.info(f"Importing TSV dataset: {source_name} from {file_path}")

        df = self.loader.load_tsv(file_path)

        if df.empty:
            logger.warning(f"Empty dataset: {source_name}")
            return

        if max_records:
            df = df.head(max_records)

        source_id = f"source_{source_name}"
        self.kg.add_data_source(source_id, 'tsv', path=file_path, name=source_name)

        if tokenize_columns is None:
            tokenize_columns = df.select_dtypes(include=['object']).columns.tolist()

        field_texts = {}

        for idx, row in df.iterrows():
            record_id = f"{source_name}_record_{idx}"
            self.kg.add_record(record_id, source_id)

            for col in df.columns:
                value = row[col]

                if pd.isna(value):
                    continue

                field_id = f"{record_id}_field_{col}"
                should_tokenize = col in tokenize_columns

                self.kg.add_data_field(
                    field_id=field_id,
                    record_id=record_id,
                    field_name=col,
                    raw_value=value,
                    tokenize=should_tokenize
                )

                if should_tokenize:
                    field_texts[field_id] = str(value)

        logger.info(f"Imported {len(df)} records from {source_name}")

        return field_texts

    def import_drug_data(self, data_dir: str = "data", max_records_per_dataset: Optional[int] = None):
        """
        Import drug-related datasets with tokenization

        Args:
            data_dir: Root data directory
            max_records_per_dataset: Maximum records per dataset (None = all)

        Returns:
            Dictionary of field texts for embedding creation
        """
        logger.info("Importing drug datasets...")

        self.loader = LocalDataLoader(data_dir)
        drug_data = self.loader.load_drug_data()

        all_field_texts = {}

        for dataset_name, df in drug_data.items():
            field_texts = self.import_drug_dataset(dataset_name, df, max_records_per_dataset)
            all_field_texts.update(field_texts)

        logger.info(f"Imported {len(drug_data)} drug datasets")
        return all_field_texts

    def import_drug_dataset(self, dataset_name: str, df: pd.DataFrame, 
                          max_records_per_dataset: Optional[int] = None) -> Dict[str, str]:
        """
        Import a single drug dataset
        
        Args:
            dataset_name: Name of the dataset
            df: DataFrame containing the data
            max_records_per_dataset: Maximum records to import
            
        Returns:
            Dictionary of field texts
        """
        if df.empty:
            return {}

        logger.info(f"Processing {dataset_name}: {len(df)} records")

        if max_records_per_dataset:
            df = df.head(max_records_per_dataset)

        source_id = f"source_drug_{dataset_name}"
        self.kg.add_data_source(source_id, 'tsv',
                               name=dataset_name,
                               category='drug_data')

        # Prepare chunks
        # Add index to rows so we can reconstruct record_id
        df_reset = df.reset_index()
        df_reset = df_reset.rename(columns={'index': '__index__'})
        records = df_reset.to_dict('records')
        
        chunk_size = max(1, len(records) // (self.num_workers * 2))
        chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
        
        chunk_payloads = [(chunk, dataset_name, source_id) for chunk in chunks]
        
        dataset_field_texts = {}
        
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(process_drug_data_chunk, payload) for payload in chunk_payloads]
            
            for future in as_completed(futures):
                try:
                    nodes, edges, chunk_field_texts, chunk_word_counts, chunk_doc_freqs = future.result()
                    
                    # Batch update graph
                    for node_id, node_type, attrs in nodes:
                        self.kg.add_node(node_id, node_type, **attrs)
                        # Update word mapping if it's a word node
                        if node_type == 'Word':
                            self.kg.word_to_id[attrs['lemma']] = node_id
                            self.kg.id_to_word[node_id] = attrs['lemma']
                        
                    for source, target, edge_type, attrs in edges:
                        self.kg.add_edge(source, target, edge_type, **attrs)
                        
                    dataset_field_texts.update(chunk_field_texts)
                    self.kg.field_word_counts.update(chunk_word_counts)
                    self.kg.document_frequencies.update(chunk_doc_freqs)
                    self.kg.total_fields += len(chunk_word_counts)
                    
                except Exception as e:
                    logger.error(f"Error in worker process for {dataset_name}: {e}")
                    
        return dataset_field_texts

    def import_clinical_trials(self, trials_json_path: str = "trials.json",
                              max_trials: Optional[int] = None):
        """
        Import clinical trials with tokenization

        Args:
            trials_json_path: Path to trials.json file
            max_trials: Maximum trials to import (None = all)

        Returns:
            Dictionary of field texts for embedding creation
        """
        logger.info("Importing clinical trials...")

        trials_data = self.loader.load_clinical_trials(trials_json_path)

        if not trials_data or 'all_trials' not in trials_data:
            logger.warning("No clinical trials data loaded")
            return {}

        all_trials = trials_data['all_trials']

        if max_trials:
            all_trials = all_trials[:max_trials]

        source_id = "source_clinical_trials"
        self.kg.add_data_source(source_id, 'json',
                               path=trials_json_path,
                               name='ClinicalTrials.gov')

        field_texts = {}

        logger.info(f"Importing {len(all_trials)} clinical trials with {self.num_workers} workers...")
        
        # Chunk trials for parallel processing
        chunk_size = max(1, len(all_trials) // (self.num_workers * 4))
        chunks = [all_trials[i:i + chunk_size] for i in range(0, len(all_trials), chunk_size)]
        
        field_texts = {}
        
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(process_trials_chunk, chunk) for chunk in chunks]
            
            for future in as_completed(futures):
                try:
                    nodes, edges, chunk_field_texts, chunk_word_counts, chunk_doc_freqs = future.result()
                    
                    # Batch update graph
                    for node_id, node_type, attrs in nodes:
                        self.kg.add_node(node_id, node_type, **attrs)
                        # Update word mapping if it's a word node
                        if node_type == 'Word':
                            self.kg.word_to_id[attrs['lemma']] = node_id
                            self.kg.id_to_word[node_id] = attrs['lemma']
                        
                    for source, target, edge_type, attrs in edges:
                        self.kg.add_edge(source, target, edge_type, **attrs)
                        
                    field_texts.update(chunk_field_texts)
                    self.kg.field_word_counts.update(chunk_word_counts)
                    self.kg.document_frequencies.update(chunk_doc_freqs)
                    self.kg.total_fields += len(chunk_word_counts)
                    
                except Exception as e:
                    logger.error(f"Error in worker process: {e}")

        logger.info(f"Imported {len(all_trials)} clinical trials")
        return field_texts

    def finalize_import(self, field_texts: Dict[str, str]):
        """
        Finalize import by calculating TF-IDF and building embeddings

        Args:
            field_texts: Dictionary mapping field_id to text content
        """
        logger.info("Finalizing import...")

        logger.info("Calculating TF-IDF scores...")
        self.kg.calculate_tfidf()

        logger.info("Building word co-occurrence edges...")
        self.kg.add_word_cooccurrence_edges()

        if self.embedding_index and field_texts:
            logger.info(f"Building embeddings for {len(field_texts)} fields...")
            self.embedding_index.build_tfidf_embeddings(field_texts)

            record_to_fields = {}
            for field_id in field_texts:
                field_node = self.kg.get_node(field_id)
                if field_node:
                    record_id = field_node.get('record_id')
                    if record_id:
                        if record_id not in record_to_fields:
                            record_to_fields[record_id] = []
                        record_to_fields[record_id].append(field_id)

            self.embedding_index.aggregate_record_embeddings(record_to_fields)

        logger.info("Import finalization complete")



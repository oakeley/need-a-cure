"""
Computational prioritization engine
Prioritizes therapeutic avenues using signature matching and knowledge graph mining
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import logging


logger = logging.getLogger(__name__)


class PrioritizationEngine:
    """Prioritizes therapeutic opportunities using computational methods"""

    def __init__(self, knowledge_graph, config):
        """
        Initialize prioritization engine

        Args:
            knowledge_graph: KnowledgeGraph instance
            config: Configuration dictionary
        """
        self.kg = knowledge_graph
        self.config = config

        self.min_correlation = config.get('min_correlation_threshold', 0.7)
        self.max_path_length = config.get('max_graph_path_length', 5)
        self.min_evidence = config.get('min_evidence_count', 2)

        logger.info(f"Initialized PrioritizationEngine with correlation>={self.min_correlation}, max_path_length={self.max_path_length}")

    def signature_matching(self, disease_signature, drug_signatures):
        """
        Match disease gene expression signature with drug signatures

        Args:
            disease_signature: Dict or Series with gene expression values for disease
            drug_signatures: DataFrame with drug signatures (genes as rows, drugs as columns)

        Returns:
            DataFrame with correlation scores for each drug
        """
        logger.info("Performing signature matching analysis")

        if not isinstance(disease_signature, (dict, pd.Series)):
            logger.error("Disease signature must be dict or Series")
            return pd.DataFrame()

        if isinstance(disease_signature, dict):
            disease_signature = pd.Series(disease_signature)

        if drug_signatures.empty:
            logger.warning("No drug signatures provided")
            return pd.DataFrame()

        results = []

        for drug_col in drug_signatures.columns:
            drug_sig = drug_signatures[drug_col]

            common_genes = disease_signature.index.intersection(drug_sig.index)

            if len(common_genes) < 10:
                logger.debug(f"Insufficient overlap for {drug_col}: {len(common_genes)} genes")
                continue

            disease_vals = disease_signature.loc[common_genes]
            drug_vals = drug_sig.loc[common_genes]

            correlation, p_value = spearmanr(disease_vals, drug_vals)

            inverse_correlation = -correlation

            results.append({
                'drug_id': drug_col,
                'correlation': correlation,
                'inverse_correlation': inverse_correlation,
                'p_value': p_value,
                'num_overlapping_genes': len(common_genes),
                'priority_score': inverse_correlation if inverse_correlation > 0 else 0
            })

        df = pd.DataFrame(results)

        if not df.empty:
            df = df[df['inverse_correlation'] >= self.min_correlation]
            df = df.sort_values('priority_score', ascending=False)

        logger.info(f"Found {len(df)} drugs with inverse correlation >= {self.min_correlation}")
        return df

    def target_based_repositioning(self, disease_id, disease_targets, drug_target_data):
        """
        Identify repositioning opportunities based on target overlap

        Args:
            disease_id: Disease identifier
            disease_targets: List of proteins/genes implicated in disease
            drug_target_data: DataFrame with drug-target interactions

        Returns:
            DataFrame with repositioning candidates
        """
        logger.info(f"Performing target-based repositioning for {disease_id}")

        if not disease_targets:
            logger.warning(f"No disease targets provided for {disease_id}")
            return pd.DataFrame()

        if drug_target_data.empty:
            logger.warning("No drug target data provided")
            return pd.DataFrame()

        target_cols = [c for c in drug_target_data.columns if 'target' in c.lower() or 'gene' in c.lower()]
        drug_cols = [c for c in drug_target_data.columns if 'drug' in c.lower() or 'compound' in c.lower()]

        if not target_cols or not drug_cols:
            logger.warning("Could not identify target or drug columns")
            return pd.DataFrame()

        disease_targets_set = set(disease_targets)

        results = []

        for _, row in drug_target_data.iterrows():
            target = row[target_cols[0]]
            drug = row[drug_cols[0]]

            if target in disease_targets_set:
                affinity = row.get('affinity', 1.0)
                evidence = row.get('evidence', 1)

                results.append({
                    'disease_id': disease_id,
                    'drug_id': drug,
                    'target': target,
                    'affinity': affinity,
                    'evidence_count': evidence,
                    'priority_score': float(affinity) * float(evidence)
                })

        df = pd.DataFrame(results)

        if not df.empty:
            df = df[df['evidence_count'] >= self.min_evidence]
            df = df.sort_values('priority_score', ascending=False)

        logger.info(f"Found {len(df)} repositioning candidates for {disease_id}")
        return df

    def knowledge_graph_mining(self, source_disease_id, target_drug_id=None):
        """
        Mine knowledge graph for disease-drug connections

        Args:
            source_disease_id: Disease identifier
            target_drug_id: Specific drug identifier, or None to search all drugs

        Returns:
            List of paths with scores
        """
        logger.info(f"Mining knowledge graph for {source_disease_id}")

        if not self.kg.graph.has_node(source_disease_id):
            logger.warning(f"Disease not found in knowledge graph: {source_disease_id}")
            return []

        if target_drug_id:
            target_ids = [target_drug_id] if self.kg.graph.has_node(target_drug_id) else []
        else:
            target_ids = self.kg.find_nodes_by_type('Drug')

        all_paths = []

        for target_id in target_ids:
            paths = self.kg.find_paths(source_disease_id, target_id, max_length=self.max_path_length)

            for path in paths:
                path_score = self._score_path(path)

                all_paths.append({
                    'source': source_disease_id,
                    'target': target_id,
                    'path': path,
                    'path_length': len(path) - 1,
                    'path_score': path_score
                })

        all_paths.sort(key=lambda x: (-x['path_score'], x['path_length']))

        logger.info(f"Found {len(all_paths)} paths from {source_disease_id}")
        return all_paths

    def _score_path(self, path):
        """
        Score quality of path in knowledge graph

        Args:
            path: List of node identifiers

        Returns:
            Path quality score
        """
        if len(path) < 2:
            return 0.0

        score = 10.0 / len(path)

        for i in range(len(path) - 1):
            edges = self.kg.get_edges(path[i], path[i + 1])

            if edges:
                edge_weight = len(edges)
                score += edge_weight * 0.5

        return score

    def combine_evidence(self, signature_results, target_results, graph_results):
        """
        Combine evidence from multiple prioritization methods

        Args:
            signature_results: Results from signature matching
            target_results: Results from target-based repositioning
            graph_results: Results from knowledge graph mining

        Returns:
            DataFrame with combined prioritization scores
        """
        logger.info("Combining evidence from multiple methods")

        all_drugs = set()

        if not signature_results.empty and 'drug_id' in signature_results.columns:
            all_drugs.update(signature_results['drug_id'].values)

        if not target_results.empty and 'drug_id' in target_results.columns:
            all_drugs.update(target_results['drug_id'].values)

        if graph_results:
            all_drugs.update([r['target'] for r in graph_results if self.kg.get_node(r['target']) and self.kg.get_node(r['target']).get('node_type') == 'Drug'])

        combined = []

        for drug_id in all_drugs:
            sig_score = 0.0
            target_score = 0.0
            graph_score = 0.0

            if not signature_results.empty:
                sig_match = signature_results[signature_results['drug_id'] == drug_id]
                if not sig_match.empty:
                    sig_score = sig_match['priority_score'].values[0]

            if not target_results.empty:
                target_match = target_results[target_results['drug_id'] == drug_id]
                if not target_match.empty:
                    target_score = target_match['priority_score'].values[0]

            if graph_results:
                graph_matches = [r for r in graph_results if r['target'] == drug_id]
                if graph_matches:
                    graph_score = max(r['path_score'] for r in graph_matches)

            sig_score_norm = sig_score / (1.0 + sig_score)
            target_score_norm = target_score / (1.0 + target_score)
            graph_score_norm = graph_score / (10.0 + graph_score)

            combined_score = sig_score_norm * 0.4 + target_score_norm * 0.4 + graph_score_norm * 0.2

            combined.append({
                'drug_id': drug_id,
                'signature_score': sig_score,
                'target_score': target_score,
                'graph_score': graph_score,
                'combined_score': combined_score
            })

        df = pd.DataFrame(combined)

        if not df.empty:
            df = df.sort_values('combined_score', ascending=False)

        logger.info(f"Combined evidence for {len(df)} drugs")
        return df

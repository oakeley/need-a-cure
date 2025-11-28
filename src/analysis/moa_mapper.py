"""
Mode of Action (MoA) mapper module
Maps diseases to their molecular mechanisms and identifies targetable pathways
"""

import pandas as pd
import numpy as np
import logging
from collections import defaultdict


logger = logging.getLogger(__name__)


class MoAMapper:
    """Maps diseases to modes of action and identifies therapeutic targets"""

    def __init__(self, knowledge_graph):
        """
        Initialize MoA mapper

        Args:
            knowledge_graph: KnowledgeGraph instance
        """
        self.kg = knowledge_graph
        logger.info("Initialized MoAMapper")

    def build_disease_moa_map(self, disease_data, pathway_data, gene_data):
        """
        Build comprehensive map of diseases to their modes of action

        Args:
            disease_data: DataFrame with disease information
            pathway_data: DataFrame with pathway information
            gene_data: DataFrame with gene-disease associations

        Returns:
            Dictionary mapping disease IDs to MoA information
        """
        logger.info("Building disease-MoA map")

        moa_map = defaultdict(lambda: {
            'pathways': [],
            'genes': [],
            'proteins': [],
            'mechanisms': []
        })

        if not disease_data.empty and 'disease_id' in disease_data.columns:
            for _, disease in disease_data.iterrows():
                disease_id = disease.get('disease_id')
                if disease_id:
                    neighbors = self.kg.get_neighbors(disease_id)
                    moa_map[disease_id]['connected_nodes'] = neighbors

        if not gene_data.empty:
            gene_cols = [c for c in gene_data.columns if 'gene' in c.lower()]
            disease_cols = [c for c in gene_data.columns if 'disease' in c.lower()]

            if gene_cols and disease_cols:
                for _, row in gene_data.iterrows():
                    disease_id = row[disease_cols[0]]
                    gene_id = row[gene_cols[0]]
                    moa_map[disease_id]['genes'].append(gene_id)

        if not pathway_data.empty:
            pathway_cols = [c for c in pathway_data.columns if 'pathway' in c.lower()]
            disease_cols = [c for c in pathway_data.columns if 'disease' in c.lower()]

            if pathway_cols and disease_cols:
                for _, row in pathway_data.iterrows():
                    disease_id = row[disease_cols[0]]
                    pathway_id = row[pathway_cols[0]]
                    moa_map[disease_id]['pathways'].append(pathway_id)

        logger.info(f"Built MoA map for {len(moa_map)} diseases")
        return dict(moa_map)

    def identify_targetable_moas(self, moa_map, drug_data):
        """
        Identify MoAs that are targetable with existing drugs

        Args:
            moa_map: Disease-MoA mapping
            drug_data: DataFrame with drug target information

        Returns:
            Dictionary of targetable MoAs with associated drugs
        """
        logger.info("Identifying targetable MoAs")

        targetable_moas = defaultdict(list)

        if drug_data.empty:
            logger.warning("No drug data provided")
            return dict(targetable_moas)

        target_cols = [c for c in drug_data.columns if 'target' in c.lower() or 'gene' in c.lower()]
        drug_cols = [c for c in drug_data.columns if 'drug' in c.lower() or 'compound' in c.lower()]

        if not target_cols or not drug_cols:
            logger.warning("Could not identify target or drug columns")
            return dict(targetable_moas)

        for _, row in drug_data.iterrows():
            target = row[target_cols[0]]
            drug = row[drug_cols[0]]

            for disease_id, moa_info in moa_map.items():
                if target in moa_info.get('genes', []) or target in moa_info.get('proteins', []):
                    targetable_moas[disease_id].append({
                        'target': target,
                        'drug': drug,
                        'disease': disease_id
                    })

        logger.info(f"Found targetable MoAs for {len(targetable_moas)} diseases")
        return dict(targetable_moas)

    def find_shared_moas(self, moa_map, min_diseases=2):
        """
        Find MoAs shared across multiple diseases

        Args:
            moa_map: Disease-MoA mapping
            min_diseases: Minimum number of diseases sharing MoA

        Returns:
            Dictionary of shared MoAs
        """
        logger.info(f"Finding shared MoAs (min {min_diseases} diseases)")

        pathway_diseases = defaultdict(set)
        gene_diseases = defaultdict(set)

        for disease_id, moa_info in moa_map.items():
            for pathway in moa_info.get('pathways', []):
                pathway_diseases[pathway].add(disease_id)

            for gene in moa_info.get('genes', []):
                gene_diseases[gene].add(disease_id)

        shared_pathways = {
            pathway: list(diseases)
            for pathway, diseases in pathway_diseases.items()
            if len(diseases) >= min_diseases
        }

        shared_genes = {
            gene: list(diseases)
            for gene, diseases in gene_diseases.items()
            if len(diseases) >= min_diseases
        }

        result = {
            'shared_pathways': shared_pathways,
            'shared_genes': shared_genes,
            'num_shared_pathways': len(shared_pathways),
            'num_shared_genes': len(shared_genes)
        }

        logger.info(f"Found {result['num_shared_pathways']} shared pathways and {result['num_shared_genes']} shared genes")
        return result

    def compute_moa_similarity(self, disease_id1, disease_id2, moa_map):
        """
        Compute MoA similarity between two diseases

        Args:
            disease_id1: First disease identifier
            disease_id2: Second disease identifier
            moa_map: Disease-MoA mapping

        Returns:
            Similarity score between 0 and 1
        """
        if disease_id1 not in moa_map or disease_id2 not in moa_map:
            return 0.0

        moa1 = moa_map[disease_id1]
        moa2 = moa_map[disease_id2]

        pathways1 = set(moa1.get('pathways', []))
        pathways2 = set(moa2.get('pathways', []))

        genes1 = set(moa1.get('genes', []))
        genes2 = set(moa2.get('genes', []))

        if not pathways1 and not genes1:
            return 0.0
        if not pathways2 and not genes2:
            return 0.0

        pathway_jaccard = len(pathways1 & pathways2) / len(pathways1 | pathways2) if pathways1 or pathways2 else 0
        gene_jaccard = len(genes1 & genes2) / len(genes1 | genes2) if genes1 or genes2 else 0

        similarity = (pathway_jaccard + gene_jaccard) / 2

        logger.debug(f"MoA similarity between {disease_id1} and {disease_id2}: {similarity:.3f}")
        return similarity

    def rank_diseases_by_moa_druggability(self, moa_map, targetable_moas):
        """
        Rank diseases by their MoA druggability score

        Args:
            moa_map: Disease-MoA mapping
            targetable_moas: Targetable MoAs with drugs

        Returns:
            DataFrame with diseases ranked by druggability
        """
        logger.info("Ranking diseases by MoA druggability")

        rankings = []

        for disease_id, moa_info in moa_map.items():
            num_pathways = len(moa_info.get('pathways', []))
            num_genes = len(moa_info.get('genes', []))
            num_targetable = len(targetable_moas.get(disease_id, []))

            druggability_score = num_targetable / (num_pathways + num_genes + 1)

            rankings.append({
                'disease_id': disease_id,
                'num_pathways': num_pathways,
                'num_genes': num_genes,
                'num_targetable_moas': num_targetable,
                'druggability_score': druggability_score
            })

        df = pd.DataFrame(rankings)
        df = df.sort_values('druggability_score', ascending=False)

        logger.info(f"Ranked {len(df)} diseases by druggability")
        return df

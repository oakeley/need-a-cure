"""
Map disease synonyms using ontology file and create graph connections

Expected ontology file format (TSV):
disease_name    canonical_name    ontology_id
diabetes mellitus, type 2    type 2 diabetes mellitus    DOID:9352
diabetes    type 2 diabetes mellitus    DOID:9352
type ii diabetes    type 2 diabetes mellitus    DOID:9352

This script will create bidirectional 'synonym_of' edges between all diseases
that share the same canonical_name or ontology_id.
"""

import argparse
import pandas as pd
from src.rag.knowledge_graph import KnowledgeGraph
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_ontology(ontology_file, format='tsv'):
    """
    Load disease ontology mapping file

    Args:
        ontology_file: Path to ontology file
        format: File format ('tsv', 'csv', 'json')

    Returns:
        DataFrame with columns: disease_name, canonical_name, ontology_id (optional)
    """
    if format == 'tsv':
        df = pd.read_csv(ontology_file, sep='\t')
    elif format == 'csv':
        df = pd.read_csv(ontology_file)
    elif format == 'json':
        df = pd.read_json(ontology_file)
    else:
        raise ValueError(f"Unsupported format: {format}")

    logger.info(f"Loaded {len(df)} ontology mappings")
    return df


def build_synonym_groups(ontology_df):
    """
    Build groups of synonymous disease names

    Returns:
        Dictionary mapping canonical_name -> list of synonyms
    """
    synonym_groups = defaultdict(list)

    if 'canonical_name' in ontology_df.columns:
        for _, row in ontology_df.iterrows():
            disease_name = row['disease_name'].strip().lower()
            canonical_name = row['canonical_name'].strip().lower()
            synonym_groups[canonical_name].append(disease_name)

    elif 'ontology_id' in ontology_df.columns:
        for _, row in ontology_df.iterrows():
            disease_name = row['disease_name'].strip().lower()
            ontology_id = row['ontology_id']
            synonym_groups[ontology_id].append(disease_name)

    else:
        raise ValueError("Ontology file must have 'canonical_name' or 'ontology_id' column")

    logger.info(f"Built {len(synonym_groups)} synonym groups")
    return synonym_groups


def create_synonym_edges(kg, synonym_groups, edge_type='synonym_of'):
    """
    Create bidirectional synonym edges between disease nodes

    Args:
        kg: KnowledgeGraph instance
        synonym_groups: Dictionary of canonical_name -> list of synonyms
        edge_type: Type of edge to create (default: 'synonym_of')

    Returns:
        Statistics dictionary
    """
    stats = {
        'groups_processed': 0,
        'edges_created': 0,
        'diseases_not_found': 0,
        'diseases_found': 0
    }

    disease_nodes = set(kg.find_nodes_by_type('Disease'))

    for canonical, synonyms in synonym_groups.items():
        if len(synonyms) < 2:
            continue

        stats['groups_processed'] += 1

        existing_synonyms = [s for s in synonyms if s in disease_nodes]

        if len(existing_synonyms) < 2:
            stats['diseases_not_found'] += len(synonyms) - len(existing_synonyms)
            continue

        stats['diseases_found'] += len(existing_synonyms)

        for i, disease1 in enumerate(existing_synonyms):
            for disease2 in existing_synonyms[i+1:]:
                kg.add_edge(disease1, disease2, edge_type,
                           source='ontology', canonical=canonical)
                kg.add_edge(disease2, disease1, edge_type,
                           source='ontology', canonical=canonical)
                stats['edges_created'] += 2

        if stats['groups_processed'] % 100 == 0:
            logger.info(f"Processed {stats['groups_processed']} groups, "
                       f"created {stats['edges_created']} edges")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Map disease ontology to create synonym connections in knowledge graph'
    )
    parser.add_argument('ontology_file',
                       help='Path to ontology mapping file')
    parser.add_argument('--db', default='rag_database.db',
                       help='Path to knowledge graph database')
    parser.add_argument('--format', default='tsv', choices=['tsv', 'csv', 'json'],
                       help='Ontology file format')
    parser.add_argument('--edge-type', default='synonym_of',
                       help='Edge type for synonym connections')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be done without modifying graph')

    args = parser.parse_args()

    logger.info(f"Loading knowledge graph from {args.db}")
    kg = KnowledgeGraph(args.db)

    logger.info(f"Loading ontology from {args.ontology_file}")
    ontology_df = load_ontology(args.ontology_file, args.format)

    logger.info("Building synonym groups")
    synonym_groups = build_synonym_groups(ontology_df)

    logger.info(f"Creating synonym edges (edge_type: {args.edge_type})")
    stats = create_synonym_edges(kg, synonym_groups, args.edge_type)

    logger.info("\n=== SYNONYM MAPPING STATISTICS ===")
    logger.info(f"Synonym groups processed: {stats['groups_processed']}")
    logger.info(f"Diseases found in graph: {stats['diseases_found']}")
    logger.info(f"Diseases not found in graph: {stats['diseases_not_found']}")
    logger.info(f"Synonym edges created: {stats['edges_created']}")

    if not args.dry_run:
        logger.info(f"Saving updated knowledge graph to {args.db}")
        kg.save()
        logger.info("Done!")
    else:
        logger.info("Dry run - no changes saved")

    final_stats = kg.get_statistics()
    logger.info(f"\nFinal graph statistics:")
    logger.info(f"  Total nodes: {final_stats['num_nodes']}")
    logger.info(f"  Total edges: {final_stats['num_edges']}")


if __name__ == '__main__':
    main()

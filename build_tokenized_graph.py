"""
Build tokenized knowledge graph using Neo4j + FAISS
"""

import click
import logging
import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.utils.config_loader import ConfigLoader
from src.utils.logger import Logger
from src.rag.neo4j_etl import Neo4jETL, process_record_to_field_obj
from src.rag.embedder import get_model, embed_texts, build_faiss_index, save_vectors
from src.rag.reconciliation import Reconciler
from src.data_loaders.local_data_loader import LocalDataLoader

# Neo4j config
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def process_chunk(chunk, dataset_name, source_id):
    """
    Worker function to process a chunk of records into field objects.
    """
    field_objs = []
    for record in chunk:
        # Normalize record structure if needed
        # LocalDataLoader returns dicts, we need to ensure they have 'id', 'source_id', 'fields'
        
        # If it's a trial
        if 'nct_id' in record:
            rec_id = f"trial_{record['nct_id']}"
            fields = {
                'brief_title': record.get('brief_title', ''),
                'official_title': record.get('official_title', ''),
                'brief_summary': record.get('brief_summary', ''),
            }
            # Add conditions as a field? Or separate nodes? 
            # Design doc says: "DataField + tokens". 
            # Let's treat conditions as a text field for now to ensure they are indexed.
            if 'conditions' in record and isinstance(record['conditions'], list):
                fields['conditions'] = ", ".join(record['conditions'])
                
            norm_record = {
                "id": rec_id,
                "source_id": source_id,
                "fields": fields
            }
        # If it's drug data (TSV usually)
        elif '__index__' in record: # Added by our loader logic below
             rec_id = f"drug_{dataset_name}_{record['__index__']}"
             # Use all columns as fields
             fields = {k: v for k, v in record.items() if k not in ['__index__', 'START_ID', 'END_ID']}
             norm_record = {
                 "id": rec_id,
                 "source_id": source_id,
                 "fields": fields
             }
        else:
            continue
            
        objs = process_record_to_field_obj(norm_record)
        field_objs.extend(objs)
        
    return field_objs

@click.command()
@click.option('--max-records', default=0, type=int, help='Maximum records per dataset (0=all)')
@click.option('--workers', default=None, type=int, help='Number of worker processes')
@click.option('--skip-etl', is_flag=True, help='Skip ETL step')
@click.option('--skip-embeddings', is_flag=True, help='Skip embedding generation')
@click.option('--skip-reconciliation', is_flag=True, help='Skip reconciliation step')
def main(max_records, workers, skip_etl, skip_embeddings, skip_reconciliation):
    
    Logger(log_file='neo4j_build.log', level='INFO')
    logger = Logger.get_logger(__name__)
    
    workers = workers or os.cpu_count()
    
    if not skip_etl:
        logger.info("Starting ETL to Neo4j...")
        etl = Neo4jETL(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        loader = LocalDataLoader("data")
        
        # 1. Clinical Trials
        logger.info("Loading clinical trials...")
        trials_data = loader.load_clinical_trials("trials.json")
        if trials_data and 'all_trials' in trials_data:
            all_trials = trials_data['all_trials']
            if max_records > 0:
                all_trials = all_trials[:max_records]
                
            chunk_size = 1000
            chunks = [all_trials[i:i + chunk_size] for i in range(0, len(all_trials), chunk_size)]
            
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_chunk, chunk, "clinical_trials", "source_clinical_trials") for chunk in chunks]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        field_objs = future.result()
                        etl.ingest_field_batch(field_objs)
                        if i % 10 == 0:
                            logger.info(f"Processed chunk {i+1}/{len(chunks)}")
                    except Exception as e:
                        logger.error(f"Error processing chunk: {e}")

        # 2. Drug Data
        logger.info("Loading drug data...")
        drug_data = loader.load_drug_data()
        for name, df in drug_data.items():
            if max_records > 0:
                df = df.head(max_records)
            
            # Reset index to keep track
            df = df.reset_index().rename(columns={'index': '__index__'})
            records = df.to_dict('records')
            
            chunk_size = 1000
            chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
            
            source_id = f"source_drug_{name}"
            
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_chunk, chunk, name, source_id) for chunk in chunks]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        field_objs = future.result()
                        etl.ingest_field_batch(field_objs)
                    except Exception as e:
                        logger.error(f"Error processing chunk for {name}: {e}")
                        
                        logger.error(f"Error processing chunk for {name}: {e}")
                        
        # 3. Target Data (External)
        logger.info("Loading external target data...")
        
        # Load Open Targets
        ot_df = loader.load_opentargets_data()
        if not ot_df.empty:
            if max_records > 0:
                ot_df = ot_df.head(max_records)
            
            # Reset index
            ot_df = ot_df.reset_index().rename(columns={'index': '__index__'})
            records = ot_df.to_dict('records')
            
            chunk_size = 1000
            chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
            
            source_id = "source_opentargets"
            
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_chunk, chunk, "opentargets", source_id) for chunk in chunks]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        field_objs = future.result()
                        etl.ingest_field_batch(field_objs)
                    except Exception as e:
                        logger.error(f"Error processing chunk for Open Targets: {e}")

        # Load ChEMBL
        chembl_data = loader.load_chembl_data()
        if 'targets' in chembl_data:
            df = chembl_data['targets']
            if max_records > 0:
                df = df.head(max_records)
            
            # Reset index
            df = df.reset_index().rename(columns={'index': '__index__'})
            records = df.to_dict('records')
            
            chunk_size = 1000
            chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
            
            source_id = "source_chembl"
            
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_chunk, chunk, "chembl_targets", source_id) for chunk in chunks]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        field_objs = future.result()
                        etl.ingest_field_batch(field_objs)
                    except Exception as e:
                        logger.error(f"Error processing chunk for ChEMBL: {e}")

        # Load other target data (PDB, UniProt)
        target_data = loader.load_target_data()
        for name, df in target_data.items():
            if max_records > 0:
                df = df.head(max_records)
            
            # Reset index
            df = df.reset_index().rename(columns={'index': '__index__'})
            records = df.to_dict('records')
            
            chunk_size = 1000
            chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
            
            source_id = f"source_target_{name}"
            
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process_chunk, chunk, name, source_id) for chunk in chunks]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        field_objs = future.result()
                        etl.ingest_field_batch(field_objs)
                    except Exception as e:
                        logger.error(f"Error processing chunk for {name}: {e}")

        etl.close()
        logger.info("ETL Complete.")

    if not skip_embeddings:
        logger.info("Starting embedding generation...")
        # We need to fetch all unique words/fields to embed?
        # The design says: "store field embeddings (one vector per DataField) and maybe word embeddings for vocabulary."
        # Let's do Word embeddings first for reconciliation.
        
        driver = Neo4jETL(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD).driver
        
        # Fetch all words
        logger.info("Fetching all words from Neo4j...")
        with driver.session() as session:
            result = session.run("MATCH (w:Word) RETURN w.lemma as lemma")
            words = [r["lemma"] for r in result]
            
        logger.info(f"Found {len(words)} words.")
        
        if words:
            model, device = get_model()
            
            # Batch embed
            all_embeddings = []
            batch_size = 1000 # larger batch for main loop, internal embedder handles GPU batching
            
            for i in range(0, len(words), batch_size):
                batch = words[i:i+batch_size]
                emb, _ = embed_texts(batch, model, device)
                all_embeddings.append(emb)
                if i % 10000 == 0:
                    logger.info(f"Embedded {i}/{len(words)} words")
                    
            all_embeddings = np.vstack(all_embeddings)
            
            # Save
            save_vectors(words, all_embeddings, "artifacts", prefix="word_embeddings")
            
            # Build FAISS
            build_faiss_index(all_embeddings, all_embeddings.shape[1], "artifacts/word_embeddings.faiss")
            
        driver.close()
        logger.info("Embedding generation complete.")

    if not skip_reconciliation:
        logger.info("Starting reconciliation...")
        import faiss
        
        # Load index and mappings
        if not os.path.exists("artifacts/word_embeddings.faiss"):
            logger.error("FAISS index not found. Run embeddings step first.")
            return

        index = faiss.read_index("artifacts/word_embeddings.faiss")
        
        # Load mapping
        import json
        with open("artifacts/word_embeddings_node_id_to_offset.json") as f:
            mapping = json.load(f)
            # invert or just use keys as list? mapping is lemma -> index
            # We need list of lemmas in order of index
            id_to_lemma = {v: k for k, v in mapping.items()}
            lemmas = [id_to_lemma[i] for i in range(len(id_to_lemma))]
            
        # Load embeddings (optional, if we need them for something else, but index has them if we used IndexFlat)
        # But we need to pass embeddings to find_similar_words if we want to query? 
        # Actually find_similar_words takes embeddings to query. 
        # We can query the index with the embeddings we just generated.
        # Or we can reconstruct them.
        # Let's just reload them.
        
        if os.path.exists("artifacts/word_embeddings.safetensors"):
            from safetensors.numpy import load_file
            emb_data = load_file("artifacts/word_embeddings.safetensors")
            embeddings = emb_data["emb"]
        else:
            import torch
            data = torch.load("artifacts/word_embeddings.pt")
            embeddings = data["embeddings"]
            
        reconciler = Reconciler(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        pairs = reconciler.find_similar_words(embeddings, lemmas, index)
        logger.info(f"Found {len(pairs)} similar pairs.")
        
        reconciler.create_similarity_edges(pairs)
        reconciler.close()
        logger.info("Reconciliation complete.")

if __name__ == '__main__':
    main()

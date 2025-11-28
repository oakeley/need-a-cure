import os
import faiss
import json
import numpy as np
from src.rag.reconciliation import Reconciler
from src.rag.embedder import get_model, embed_texts

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def dry_run():
    print("Starting Reconciliation Dry Run...")
    
    if not os.path.exists("artifacts/word_embeddings.faiss"):
        print("Error: FAISS index not found. Please run build_tokenized_graph.py first.")
        return

    # Load resources
    print("Loading FAISS index and mappings...")
    index = faiss.read_index("artifacts/word_embeddings.faiss")
    
    with open("artifacts/word_embeddings_node_id_to_offset.json") as f:
        mapping = json.load(f)
        id_to_lemma = {v: k for k, v in mapping.items()}
        lemmas = [id_to_lemma[i] for i in range(len(id_to_lemma))]
        
    # Load embeddings
    if os.path.exists("artifacts/word_embeddings.safetensors"):
        from safetensors.numpy import load_file
        emb_data = load_file("artifacts/word_embeddings.safetensors")
        embeddings = emb_data["emb"]
    else:
        import torch
        data = torch.load("artifacts/word_embeddings.pt")
        embeddings = data["embeddings"]

    reconciler = Reconciler(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    
    # Run finding logic
    print(f"Analyzing {len(lemmas)} words for similarities...")
    pairs = reconciler.find_similar_words(embeddings, lemmas, index, threshold_sim=0.88, threshold_lev=2)
    
    print(f"\nFound {len(pairs)} potential similarity edges.")
    print("\nSample proposed edges:")
    for p in pairs[:20]:
        print(f"  {p['w1']} <--> {p['w2']} (score={p['score']:.4f}, method={p['method']})")
        
    # Check for potential merges
    merge_candidates = [p for p in pairs if p['score'] >= 0.96 or (p['method'].endswith('+lev') and p['score'] > 0.9)]
    print(f"\nPotential Merge Candidates (High Similarity): {len(merge_candidates)}")
    for p in merge_candidates[:10]:
         print(f"  MERGE? {p['w1']} <--> {p['w2']} (score={p['score']:.4f})")

    reconciler.close()

if __name__ == "__main__":
    dry_run()

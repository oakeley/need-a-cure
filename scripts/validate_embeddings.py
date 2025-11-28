import faiss
import json
import numpy as np
import os

def validate():
    if not os.path.exists("artifacts/word_embeddings.faiss"):
        print("No FAISS index found.")
        return

    print("Loading index...")
    index = faiss.read_index("artifacts/word_embeddings.faiss")
    print(f"Index size: {index.ntotal}")
    
    print("Loading mapping...")
    with open("artifacts/word_embeddings_node_id_to_offset.json") as f:
        mapping = json.load(f)
        
    if len(mapping) != index.ntotal:
        print(f"WARNING: Mapping size ({len(mapping)}) != Index size ({index.ntotal})")
    else:
        print("Sizes match.")
        
    # Test search
    print("Testing search with random vector...")
    dim = index.d
    vec = np.random.rand(1, dim).astype('float32')
    faiss.normalize_L2(vec)
    
    D, I = index.search(vec, 5)
    print(f"Top 5 neighbors: {I[0]}")
    print(f"Distances: {D[0]}")

if __name__ == "__main__":
    validate()

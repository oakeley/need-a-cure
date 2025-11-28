from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import torch
import os
import json
try:
    from safetensors.numpy import save_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

MODEL_NAME = "all-mpnet-base-v2"  # example; choose based on memory/accuracy

def get_model(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model {MODEL_NAME} on {device}...")
    try:
        model = SentenceTransformer(MODEL_NAME, device=device)
        return model, device
    except Exception as e:
        print(f"Failed to load on {device}: {e}")
        # fallback to cpu
        print("Falling back to CPU...")
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        return model, "cpu"

def embed_texts(texts, model, device="cuda"):
    # batch_size adjustment
    batch_size = 64 if device == "cuda" else 32
    
    try:
        emb = model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
        return emb, device
    except RuntimeError as e:
        print(f"RuntimeError during embedding (likely OOM): {e}")
        # GPU OOM or other runtime; fallback to CPU
        if device != "cpu":
            print("Falling back to CPU for this batch...")
            # We need a CPU model instance if the passed one is GPU. 
            # Ideally we'd pass the model in, but for fallback we might need to reload or move it.
            # SentenceTransformers models can be moved.
            model.cpu()
            emb = model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
            # Move back to GPU if possible? Or just stay on CPU? 
            # For safety in this script, let's just return cpu result and let caller decide.
            return emb, "cpu"
        else:
            raise e

def build_faiss_index(embeddings, dim, index_path):
    print(f"Building FAISS index with dim={dim}...")
    # Use Flat or IVF index depending on scale.
    # For < 1M vectors, FlatIP (inner product) is fine and exact.
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexFlatIP(dim) 
    index.add(embeddings)
    
    print(f"Writing index to {index_path}...")
    faiss.write_index(index, index_path)
    return index

def save_vectors(node_ids, embeddings, output_dir, prefix="concepts"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Save mapping
    mapping_path = os.path.join(output_dir, f"{prefix}_node_id_to_offset.json")
    mapping = {nid: i for i, nid in enumerate(node_ids)}
    with open(mapping_path, "w") as f:
        json.dump(mapping, f)
        
    # Save vectors
    if HAS_SAFETENSORS:
        path = os.path.join(output_dir, f"{prefix}.safetensors")
        print(f"Saving vectors to {path}...")
        save_file({"emb": embeddings}, path)
    else:
        path = os.path.join(output_dir, f"{prefix}.pt")
        print(f"Saving vectors to {path}...")
        torch.save({"node_ids": node_ids, "embeddings": embeddings}, path)

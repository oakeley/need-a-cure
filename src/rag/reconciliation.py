import Levenshtein
import numpy as np
from neo4j import GraphDatabase

class Reconciler:
    def __init__(self, uri, user, pwd):
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd))

    def close(self):
        self.driver.close()

    def find_similar_words(self, word_embeddings, node_ids, faiss_index, threshold_sim=0.88, threshold_lev=2):
        # word_embeddings: numpy array of shape (N, dim)
        # node_ids: list of lemmas corresponding to rows
        # faiss_index: pre-built index
        
        print("Searching for similar words...")
        # Search for top matches (e.g., 50)
        D, I = faiss_index.search(word_embeddings, 50)
        
        similar_pairs = []
        
        for i in range(len(node_ids)):
            w1 = node_ids[i]
            # neighbors
            indices = I[i]
            distances = D[i] # these are cosine similarities if normalized
            
            for j, idx in enumerate(indices):
                if idx == i or idx == -1:
                    continue
                
                w2 = node_ids[idx]
                score = float(distances[j])
                
                if score < threshold_sim:
                    continue
                    
                # Check Levenshtein
                lev = Levenshtein.distance(w1, w2)
                
                if lev <= threshold_lev or score >= 0.96:
                    # Found a match
                    method = "embed"
                    if lev <= threshold_lev:
                        method += "+lev"
                    
                    similar_pairs.append({
                        "w1": w1,
                        "w2": w2,
                        "score": score,
                        "method": method
                    })
                    
        return similar_pairs

    def create_similarity_edges(self, pairs, batch_size=1000):
        if not pairs:
            return
            
        print(f"Creating {len(pairs)} similarity edges in Neo4j...")
        
        query = """
        UNWIND $pairs AS p
        MATCH (w1:Word {lemma: p.w1}), (w2:Word {lemma: p.w2})
        MERGE (w1)-[r:SIMILAR_TO]->(w2)
        SET r.score = p.score, r.method = p.method
        """
        
        with self.driver.session() as session:
            # batch it
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i:i+batch_size]
                session.run(query, pairs=batch)

    def merge_duplicates(self, pairs):
        # This is a dangerous operation, so we'll just log for now or implement a very safe version
        # The design doc suggests: If cosine_sim >= 0.96 and levenshtein <= 1, consider merging
        pass

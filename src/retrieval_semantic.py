import fasttext
import pandas as pd
import numpy as np
import config
import json
from logger_utils import AuditLogger

class SemanticRetriever:
    """
    Handles semantic retrieval using:
    - FastText embeddings for query over Geovectors-Tags
    - Cosine similarity search
    """

    def __init__(self, logger:AuditLogger):
        self.logger = logger
        self.logger.log({
            "stage": "semantic_retriever_init"
        })
        
        # Load FastText model
        self.ft_model = fasttext.load_model(f"{config.MODEL_DIR}/fasttext/cc.en.300.bin")

        # Load Berlin tag Geovectors
        print("Loading GeoVectors-tags TSV...")
        self.df = pd.read_csv(f"{config.DATA_DIR}/geovectors_berlin_tags.tsv", sep="\t")
        self.df.rename(columns={'0': 'type', '1': 'osm_id'}, inplace=True) # rename the first two columns for clarity

        # Explicit, schema-correct split
        self.metadata = self.df.iloc[:, :3]     # columns 0,1,2

        vectors = self.df.iloc[:, 3:].to_numpy(dtype=np.float32)

        # Normalize vector
        self.vectors_norm = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


    def embed_query(self, text):
        v = self.ft_model.get_sentence_vector(text)
        v = v.astype(np.float32)
        return v / np.linalg.norm(v)

    def cosine_search(self, query_vec, top_k):
        scores = self.vectors_norm @ query_vec
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return top_idx, scores[top_idx]
    
    def retrieve(self, query, top_k=10): # previously named cosine_search()
        query_vec = self.embed_query(query)
        idx, scores = self.cosine_search(query_vec, top_k=top_k)
        print("Semantic Retrieval Result:\n", self.metadata.iloc[idx])

        entities = []
        for i, score in zip(idx, scores):
            row = self.metadata.iloc[i]

            entities.append({
                "candidate_osm_id": int(row["osm_id"]),
                "parent_osm_id": None,
                "lat": None,
                "lon": None,
                "source": "semantic",
                "semantic_sim": float(score),
                "spatial_sim": None,
                "combined_score": None
            })

        semantic_retrieval_result = {
            "entities": entities
        }

        self.logger.log({
            "stage": "retrieval_semantic",
            "status": "success",
            "num_results": len(entities),
            "semantic_retrieval_result": semantic_retrieval_result
        })
        
        with open("semantic_retrieval_result.json", "w") as f:
            json.dump(semantic_retrieval_result, f, indent=2)
            
        return semantic_retrieval_result
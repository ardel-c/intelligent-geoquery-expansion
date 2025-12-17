import pandas as pd
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity

class SpatialEmbeddingIndex:
  def __init__(self, tsv_path):
    print("Loading GeoVectors-location TSV...")
    df = pd.read_csv(tsv_path, sep="\t")

    df.rename(columns={'0': 'type', '1': 'osm_id'}, inplace=True)

    embedding_cols = [str(i) for i in range(2, 102)]
    df.rename(columns={str(i): f"emb_{i-2}" for i in range(2, 102)}, inplace=True)

    emb_cols = [f"emb_{i}" for i in range(100)]
    df[emb_cols] = df[emb_cols].astype(float)

    if 'Unnamed: 0' in df.columns:
      df.drop(columns=['Unnamed: 0'], inplace=True)

    self.osm_ids = df["osm_id"].tolist()
    self.embeddings = df[emb_cols].to_numpy()

    self.osm_to_idx = {
      osm_id: i for i, osm_id in enumerate(self.osm_ids)
    }

  def get_embedding(self, osm_id):
    idx = self.osm_to_idx.get(osm_id)
    if idx is None:
      return None
    return self.embeddings[idx]


def compute_spatial_neighbors(overpass_result, spatial_embedding, N_per_osm_id):
  """
  Compute spatial neighbors per node from Overpass Result
  N = number of top similar candidates per parent
  """

  # Get Overpass nodes. TBC if we need ways/relations
  overpass_nodes = overpass_result["nodes"]
  print("Number of Overpass nodes:", len(overpass_nodes))

  # Get embeddings for nodes that exist in TSV
  print("Matching Overpass nodes to location-embeddings...")
  overpass_embeddings = []
  for node in overpass_nodes:
      emb = spatial_embedding.get_embedding(node["id"])
      if emb is None:
          continue

      overpass_embeddings.append({
          "osm_id": node["id"],
          "embedding": emb,
          "info": node
      })

  all_embeddings = spatial_embedding.embeddings
  all_osm_ids_candidate = spatial_embedding.osm_ids

  entities = []

  for parent in overpass_embeddings:
    query_osm_id = parent["osm_id"]
    query_info = parent["info"]
    query_emb = parent["embedding"].reshape(1, -1)

    # Compute cosine similarity with all embeddings
    sims = cosine_similarity(query_emb, all_embeddings).flatten()

    # Sort top N, excluding the parent itself
    sorted_idx = sims.argsort()[::-1] # sort sims in ascending order.
    neighbors = []
    
    for idx in sorted_idx:
      candidate_id = all_osm_ids_candidate[idx]
      if candidate_id == query_osm_id:
        continue  # skip self-match
      neighbors.append({
        "candidate_osm_id": candidate_id,
        "parent_osm_id": query_osm_id,
        "source": "spatial",
        "spatial_sim": float(sims[idx]),
        "semantic_sim": None,   # to be filled if semantic available
        "combined_score": None,  # to be filled after scoring
      })
      if len(neighbors) >= N_per_osm_id:
        break

    entities.extend(neighbors)

  return entities


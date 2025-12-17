import math
from geopy.geocoders import Nominatim
import retrieval_spatial
import numpy as np
from logger_utils import AuditLogger

# helper functions to combine semantic and spatial retrieval results

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Compute Haversine distance in meters between two points (lat/lon in decimal degrees)
    """
    R = 6371000  # Earth radius in meters

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c

def spatial_similarity(entity_lat, entity_lon, center_lat, center_lon, max_distance=10000):
    """
    Returns a spatial similarity in [0,1], where:
    - 1 = exactly at center
    - 0 = at or beyond max_distance meters
    """
    if entity_lat is None or entity_lon is None:
        return None  # no spatial info

    dist = haversine_distance(entity_lat, entity_lon, center_lat, center_lon)
    sim = max(0.0, 1 - dist / max_distance) # max_distance is the distance at which similarity drops to 0 (e.g., 10 km)
    return sim

def cosine_similarity(vec1, vec2):
    if vec1 is None or vec2 is None:
        return 0.0
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)
    return float(np.dot(vec1, vec2))

def get_embedding_by_osm(semantic_retriever, osm_id):
    """Return normalized embedding for a given OSM ID, or None if not found."""
    matches = semantic_retriever.metadata.index[semantic_retriever.metadata["osm_id"] == osm_id]
    if len(matches) == 0:
        return None
    idx = matches[0]
    return semantic_retriever.vectors_norm[idx]

def combine_semantic_spatial(semantic: dict, spatial: dict, user_query:str, semantic_retriever, logger: AuditLogger):
    """
    Union semantic and spatial results.
    If an OSM ID appears in both, set source = ["semantic, spatial"].
    """
    merged = {}

    # Helper to insert entities
    def upsert(entity, source_label):
        osm_id = entity["candidate_osm_id"]
        if osm_id not in merged:
            merged[osm_id] = entity.copy()  # shallow copy
            merged[osm_id]["source"] = [source_label]  # as list
        else:
            # already exists: append source
            existing_sources = set(merged[osm_id]["source"])
            
            if source_label not in merged[osm_id]["source"]:
                merged[osm_id]["source"].append(source_label)
    
    # Insert semantic entities
    for entity in semantic.get("entities", []):
        upsert(entity, "semantic")

    # Insert spatial entities
    for entity in spatial.get("entities", []):
        source_label = entity.get("source", "spatial") # default to "spatial" if not specified
        upsert(entity, source_label) # Could be "overpass" or "spatial"



    # Query to Overpass get location info by OSM ID
 
    # OSM ID to query: where source is semantic or spatial embedding (they don't have OSM info yet)
    osm_ids_to_query = [
        entity["candidate_osm_id"]
        for entity in merged.values()
        if any(src in ["semantic", "spatial"] for src in entity["source"])
    ]
    
    if osm_ids_to_query:
        osm_id_filters = []
        for osm_id in osm_ids_to_query:
            # OSM IDs could be nodes/ways/relations — here we assume nodes for simplicity
            osm_id_filters.append(f"node({osm_id});")
        overpass_query = "[out:json];(" + "\n".join(osm_id_filters) + ");out center;"
        
        # Run query
        result = retrieval_spatial.query_overpass(overpass_query, logger=logger, stage="combine_semantic_spatial")
        if result is None:
            print("Overpass query failed, returning empty result")
            return {"nodes": [], "ways": [], "relations": []}
        # Convert to JSON
        overpass_json_result = retrieval_spatial.overpass_result_to_json(result)

    # Replace lat, lon, name in merged entities
    # Create a lookup by OSM ID
    osm_lookup = {node["id"]: node for node in overpass_json_result["nodes"]}

    for entity in merged.values():
        osm_id = entity["candidate_osm_id"]
        if osm_id in osm_lookup:
            node = osm_lookup[osm_id]
            entity["lat"] = node["lat"]
            entity["lon"] = node["lon"]
            entity["name"] = node["name"]



    # Compute spatial similarity for all entities
    named_location_center_lat = spatial.get("named_location_center_lat")
    named_location_center_lon = spatial.get("named_location_center_lon")
    bounding_box = spatial.get("bounding_box")
    print("named_location_center_lat:", named_location_center_lat)
    print("named_location_center_lon:", named_location_center_lon)
    
    for entity in merged.values():
        entity["spatial_sim"] = spatial_similarity(
            entity.get("lat"),
            entity.get("lon"),
            named_location_center_lat,
            named_location_center_lon,
            max_distance=10000  # 10 km
        )

    # Compute semantic similarity if missing (for spatial-only entities)
    query_vec = semantic_retriever.embed_query(user_query)
    for entity in merged.values():
        sources = entity.get("source", [])
        
        # Only compute if it's from spatial / overpass and missing semantic_sim
        if entity.get("semantic_sim") is None and any(src in ["spatial", "overpass"] for src in sources):
            entity_embedding = get_embedding_by_osm(semantic_retriever, entity["candidate_osm_id"])  # may exist if precomputed
            if entity_embedding is not None:
                entity["semantic_sim"] = cosine_similarity(query_vec, entity_embedding)
            else:
                entity["semantic_sim"] = 0.0  # fallback if no embedding available


            

    combined_result = {
        "named_location_center_lat": named_location_center_lat,
        "named_location_center_lon": named_location_center_lon,
        "bounding_box": bounding_box,
        "entities": list(merged.values())
    }

    return combined_result
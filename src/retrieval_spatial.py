import overpy
from geopy.geocoders import Nominatim
import json
from logger_utils import AuditLogger
import pandas as pd
import numpy as np
import spatial_embedding
from spatial_embedding import SpatialEmbeddingIndex
import config
import time

def query_nominatim(named_location, logger: AuditLogger):
    """
    Query Nominatim to get bounding box and lat/lon for a named location.
    """
    # Initialize Nominatim geocoder
    geolocator = Nominatim(user_agent="my_geocoder_app")
    # Get location info
    location = geolocator.geocode(named_location, exactly_one=True)

    if location:
        # location.raw contains the full OSM response
        bbox = location.raw.get('boundingbox')  # [south, north, west, east] as strings
        bbox = [float(coord) for coord in bbox]  # convert to floats
        center_lat = location.latitude
        center_lon = location.longitude
        # Example bounding box: [52.5477176, 52.5478176, 13.428181, 13.428281]
        return {
            "bounding_box": bbox,
            "center_lat": center_lat,
            "center_lon": center_lon
        }
    else:
        print("Location not found")
        logger.log({
            "event": "nominatim_error",
            "message": f"Location '{named_location}' not found"
        })
        return None

def query_overpass(overpass_query, logger: AuditLogger, stage):
    # Initialize API
    api = overpy.Overpass()
    try:
        result = api.query(overpass_query)
    except overpy.exception.OverpassTooManyRequests:
        logger.log({
            "stage": stage,
            "status": "error",
            "event": "overpass_too_many_requests",
            "message": "Overpass API returned 'Too Many Requests'"
        })
        return None
    except overpy.exception.OverpassGatewayTimeout:
        logger.log({
            "stage": stage,
            "status": "error",
            "event": "overpass_error",
            "message": "Overpass server timeout"
        })
        return None
    except Exception as e:
        print(f"Unexpected Overpass error: {e}")
        logger.log({
            "stage": stage,
            "status": "error",
            "event": "overpass_error",
            "message": str(e)
        })
        return None

    return result

# currently only utilize nodes
def overpass_result_to_json(result):
    """
    Convert Overpass API result (overpy.Result) to a JSON-serializable dict.
    Handles missing values gracefully.
    """
    output = {
        "nodes": [],
        "ways": [],
        "relations": []
    }

    # Process nodes
    for node in result.nodes:
        try:
            output["nodes"].append({
                "id": node.id,
                "lat": float(node.lat),
                "lon": float(node.lon),
                "tags": dict(node.tags) if node.tags else {},
                "name": node.tags.get("name", "") if node.tags else ""
            })
        except Exception as e:
            print(f"Skipping node {node.id} due to error: {e}")

    # Process ways
    for way in result.ways:
        try:
            center = None
            if getattr(way, "center_lat", None) is not None and getattr(way, "center_lon", None) is not None:
                center = {
                    "lat": float(way.center_lat),
                    "lon": float(way.center_lon)
                }

            output["ways"].append({
                "id": way.id,
                "center": center,
                "nodes": [nd.id for nd in way.nodes] if way.nodes else [],
                "tags": dict(way.tags) if way.tags else {}
            })
        except Exception as e:
            print(f"Skipping way {way.id} due to error: {e}")

    # Process relations
    for rel in result.relations:
        try:
            members = []
            if rel.members:
                members = [{"type": m.type, "ref": m.ref, "role": m.role} for m in rel.members]

            output["relations"].append({
                "id": rel.id,
                "members": members,
                "tags": dict(rel.tags) if rel.tags else {}
            })
        except Exception as e:
            print(f"Skipping relation {rel.id} due to error: {e}")

    return output

        
class SpatialRetriever:
    """
    Handles spatial retrieval using:
    - Nominatim (location → bbox + lat/lon)
    - Overpass API (tags, radius or bbox)
    """

    def __init__(self, logger: AuditLogger):
        self.logger = logger
        self.logger.log({
            "stage": "spatial_retriever_init"
        })
        
        # Load GeoVector Spatial Embedding on init
        self.embedding_index = SpatialEmbeddingIndex(
            f"{config.DATA_DIR}/geovectors_berlin_location.tsv"
        )
        

    def retrieve(self, structured_query, N_per_osm_id=3):      
        # Convert radius to meters (Overpass uses meters)
        def to_meters(value: str | None, unit: str | None) -> float:
            """
            Convert a distance to meters.
            If value or unit is None, defaults to 1000 meters.
            """
            if not value or not unit:
                return None
            val = float(value)
            unit = unit.lower()
            if unit in ["m", "meter", "meters"]:
                return val
            elif unit in ["km", "kilometer", "kilometers"]:
                return val * 1000
            elif unit in ["ft", "foot", "feet"]:
                return val * 0.3048
            elif unit in ["mi", "mile", "miles"]:
                return val * 1609.34
            else:
                raise ValueError(f"Unknown unit: {unit}")


        # Extract parsed query
        target_type = structured_query.get("target_type")            # "node", "way", "relation"
        tags = structured_query.get("tags", [])                      # list of "key=value"
        named_location = structured_query.get("named_location")      # e.g., "Berlin"
        # Optional
        radius = structured_query.get("constraint_radius")           # may be None. e.g., "500"
        radius_unit = structured_query.get("constraint_radius_unit") # e.g., "meter"


        # Query to Nominatim
        print("Querying Nominatim for location info...")
        nominatim_result = query_nominatim(named_location, logger=self.logger)
        # result: {"bounding_box": bbox, "center_lat": center_lat, "center_lon": center_lon}
        print("Nominatim center_lat:", nominatim_result["center_lat"])
        print("Nominatim center_lon:", nominatim_result["center_lon"])

        """
        Overpass Query
        """
        # Build Overpass Query
        tag_filters = []
        for t in tags:
            try:
                k, v = t.split("=", 1)
                tag_filters.append(f'{target_type}["{k}"="{v}"]')
            except ValueError: # handling tags that are not in key=value format
                self.logger.log({
                    "stage": "retrieval_spatial",
                    "status": "warning",
                    "message": f"Skipping invalid tag '{t}', {ValueError}"
                })
        if not tag_filters:
            return {"entities": []}
        # print("Tag Filters: ", tag_filters)

        # Choose query type: radius or bounding box
        if radius and radius_unit:
            radius_m = to_meters(radius, radius_unit)
            selector = "\n  ".join([f'{f}(around:{radius_m},{nominatim_result["center_lat"]},{nominatim_result["center_lon"]});' for f in tag_filters])
        else:
            south, north, west, east = nominatim_result["bounding_box"]
            selector = "\n  ".join([f'{f}({south},{west},{north},{east});' for f in tag_filters])
            
            
        overpass_query = f"""
        [out:json];
        (
        {selector}
        );
        out 200;
        """

        result = query_overpass(overpass_query, self.logger, stage="retrieval_spatial")
        time.sleep(1)  # to avoid rate limiting
        if result is None:
            print("Overpass query failed, returning empty result")
            return {
                "entities": [],
                "named_location_center_lat": nominatim_result["center_lat"],
                "named_location_center_lon": nominatim_result["center_lon"],
                "bounding_box": nominatim_result["bounding_box"]
            }
        
        # Convert to JSON string
        overpass_json_result = json.dumps(overpass_result_to_json(result), indent=2)
        
        
        # Embedding Similarity
        overpass_dict_result = json.loads(overpass_json_result)
        entities = spatial_embedding.compute_spatial_neighbors(
            overpass_result=overpass_dict_result, 
            spatial_embedding=self.embedding_index, 
            N_per_osm_id=N_per_osm_id
            )
        
        overpass_entities = []
        for node in overpass_dict_result["nodes"]:
            osm_id = node["id"]
            overpass_entities.append({
                "candidate_osm_id": osm_id,   # self
                "parent_osm_id": osm_id,      # self
                "name": node["name"],
                "tags": node["tags"],
                "lat": node["lat"],
                "lon": node["lon"],
                "source": "overpass",
                "spatial_sim": 1.0,           # self-similarity
                "semantic_sim": None,
                "combined_score": None
            })

        # Combine Overpass Entities and Similar Embedding
        spatial_retrieval_result = {
            "entities": overpass_entities + entities,  # entities from embeddings
            "named_location_center_lat": nominatim_result["center_lat"],
            "named_location_center_lon": nominatim_result["center_lon"],
            "bounding_box": nominatim_result["bounding_box"]
        }

        with open("spatial_retrieval_result.json", "w") as f:
            json.dump(spatial_retrieval_result, f, indent=2)
        
        self.logger.log({
            "stage": "retrieval_spatial",
            "status": "success",
            "structured_query": structured_query,
            "overpass_query": overpass_query,
            "num_nodes": len(result.nodes),
            "num_ways": len(result.ways),
            "num_relations": len(result.relations),
            # "overpass_results": overpass_json_result,
            "spatial_retrieval_result": spatial_retrieval_result
            })
        return spatial_retrieval_result


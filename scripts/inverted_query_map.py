import json
from collections import defaultdict
import os
from config import OSM_MASTER_MAP_PATH, OSM_INVERTED_OUTPUT_PATH

def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved inverted query map to {path}")

def invert_and_normalize_map(input_path):
    """
    Loads the master map (Key -> [Values]) and inverts it to a query map
    (Query Term -> [Key=Value Tags]), normalizing the values for lookup.
    """
    # Load the raw map from the file
    with open(input_path, "r", encoding="utf-8") as f:
        master_key_value_map = json.load(f)

    inverted_map = defaultdict(set)
    
    # Iterate through the original map: {'amenity': ['restaurant', 'school', ...]}
    for key, values in master_key_value_map.items():
        
        # 1. Map the original KEY itself (e.g., 'amenity') to all its key=value pairs.
        # This allows a query like "amenity near me" to search all amenities.
        inverted_map[key].update(f"{key}={v}" for v in values)
        
        # 2. Map the VALUE itself (e.g., 'restaurant') to the key=value tag.
        for value in values:
            
            # Normalize the value: convert to lowercase and replace separators
            # E.g., 'parking_space' -> 'parking space', 'archaeological_site' -> 'archaeological site'
            normalized_values = value.lower().replace('_', ' ').replace('-', ' ').split()
            
            # The core mapping: restaurant -> [amenity=restaurant]
            # Map both the full value (e.g., 'archaeological site') and single words (e.g., 'site')
            full_tag = f"{key}={value}"
            
            # Use the full value string (e.g., "archaeological site")
            inverted_map[value.lower()].add(full_tag)

            # Use individual words from the normalized value (e.g., "archaeological" and "site")
            for word in normalized_values:
                # We skip very common, less specific words if they appear alone
                if len(word) > 2:
                    inverted_map[word].add(full_tag)

    # Convert sets to lists for JSON serialization
    return {k: list(v) for k, v in inverted_map.items()}

if __name__ == "__main__":

    if not os.path.exists(OSM_MASTER_MAP_PATH):
        print(f"Error: Raw master map not found at {OSM_MASTER_MAP_PATH}.")
    else:
        print(f"Loading raw map from {OSM_MASTER_MAP_PATH}...")
        
        # 1. Transform the map into the query-ready format
        inverted_query_map = invert_and_normalize_map(OSM_MASTER_MAP_PATH)
        
        # 2. Save the query-ready map
        save_json(inverted_query_map, path=OSM_INVERTED_OUTPUT_PATH)
        print("Transformation complete.")
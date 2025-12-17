import requests
import json
import time
from collections import defaultdict
import os
from config import OSM_MASTER_MAP_PATH

# TagInfo endpoint
TAGINFO_API = "https://taginfo.openstreetmap.org/api/4/tags/popular"

def fetch_all_tags(rp=100):
    """
    Fetch all OSM key=value pairs from TagInfo (popular endpoint).
    Returns a dict: { key: [values] }
    """
    master = defaultdict(list)
    page = 1

    while True:
        print(f"Fetching page {page} ...")

        params = {
            "page": page,
            "rp": rp,
            "sortname": "count_all",
            "sortorder": "desc"
        }

        r = requests.get(TAGINFO_API, params=params)
        if r.status_code != 200:
            print("API error:", r.status_code)
            break

        data = r.json().get("data", [])
        if not data:
            print("Done. No more pages.")
            break

        for row in data:
            key = row.get("key")
            value = row.get("value")
            if not key or not value:
                continue

            if value not in master[key]:
                master[key].append(value)

        if len(data) < rp:
            break

        page += 1
        time.sleep(0.5)

    return dict(master)

def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved OSM master map  {path}")


if __name__ == "__main__":
    master_map = fetch_all_tags()
    save_json(master_map, OSM_MASTER_MAP_PATH)

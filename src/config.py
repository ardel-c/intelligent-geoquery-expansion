import os

# --- BASE DIRECTORIES ---
current_dir = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(current_dir)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# --- OSM DATA FILE PATHS ---
OSM_MASTER_MAP_PATH = os.path.join(DATA_DIR, "osm_master_map.json")
OSM_INVERTED_OUTPUT_PATH = os.path.join(DATA_DIR, "osm_inverted_query_map.json")

# --- WORDNET DATA FILE PATHS ---
WORDNET_NLTK_DATA_PATH = os.path.join(DATA_DIR, "nltk_data")
WORDNET_CORPORA_PATH = os.path.join(WORDNET_NLTK_DATA_PATH, "corpora")

# ---- WORDNET PREFIX AND TAGS ----
NOISE_PREFIXES = ('addr:', 'is_in:', 'tiger:', 'name:prefix', 'name:suffix', 'residential=', 'denotation=')
IRRELEVANT_TAGS = ('historic=yes', 'building=yes')
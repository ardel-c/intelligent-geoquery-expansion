import os
import json
import numpy as np
import nltk
from nltk.corpus import wordnet
from nltk.wsd import lesk
from nltk.stem import WordNetLemmatizer
from config import WORDNET_NLTK_DATA_PATH, WORDNET_CORPORA_PATH, OSM_INVERTED_OUTPUT_PATH, NOISE_PREFIXES, IRRELEVANT_TAGS
from logger_utils import AuditLogger

class QueryExpander:

    def __init__(self, logger: AuditLogger, include_hypernyms=False, include_hyponyms=False, quiet_download=True):

        self.include_hypernyms = include_hypernyms
        self.include_hyponyms = include_hyponyms

        self.osm_map = self.load_osm_map(OSM_INVERTED_OUTPUT_PATH)

        self.data_dir = WORDNET_NLTK_DATA_PATH
        os.makedirs(self.data_dir, exist_ok=True)

        if self.data_dir not in nltk.data.path:
            nltk.data.path.insert(0, self.data_dir)

        # Ensure corpora folder exists
        corpora_dir = WORDNET_CORPORA_PATH
        os.makedirs(corpora_dir, exist_ok=True)

        # Download WordNet into data/nltk_data
        nltk.download(
            "wordnet",
            download_dir=self.data_dir,
            quiet=quiet_download
        )

        nltk.download('averaged_perceptron_tagger', download_dir=self.data_dir, quiet=True)

        self.lemmatizer = WordNetLemmatizer()
        
        self.logger = logger
        self.logger.log({
            "stage": "query_expansion_synonym_init"
        })
    
    def load_osm_map(self, path):
        print(f"Loading OSM inverted map from {path}...")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            print("OSM map loaded successfully.")
            return data
        except FileNotFoundError:
            print(f"Error: OSM map file not found at {path}. Expansion will be limited.")
            # Return an empty dict if the file is missing to prevent errors
            return {}
        except json.JSONDecodeError:
            print(f"Error: Failed to decode JSON from {path}. Check file format.")
            return {}

    def expand_word(self, word, context_sentence):
        synonyms = set()
        
        best_synset = lesk(context_sentence, word, pos=wordnet.NOUN)
        
        synsets_to_use = []
        if best_synset:
            synsets_to_use.append(best_synset)
            print(f"WSD selected Synset for '{word}': {best_synset.name()} - {best_synset.definition()}")
        else:
            # Fallback to using all noun senses if WSD fails
            synsets_to_use = wordnet.synsets(word, pos=wordnet.NOUN)
            if not synsets_to_use:
                synsets_to_use = []

        for syn in synsets_to_use:    
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
                
            if self.include_hypernyms:
                for h in syn.hypernyms():
                    for lemma in h.lemmas():
                        synonyms.add(lemma.name().replace('_', ' '))
                        
            if self.include_hyponyms:
                for h in syn.hyponyms():
                    for lemma in h.lemmas():
                        synonyms.add(lemma.name().replace('_', ' '))

        synonyms.add(word)
        return list(synonyms)

    def get_osm_entities_lookup(self, query_tag, expanded_words):

        final_osm_terms = set()
        
        lookup_terms = set(expanded_words)
        
        #  Lookup all terms (original and synonyms) in the inverted map
        for term in lookup_terms:
            if term in self.osm_map:
                # Add all associated key=value tags (e.g., amenity=restaurant)
                final_osm_terms.update(self.osm_map[term])
                
                # Add the synonym itself back to the final expansion
                final_osm_terms.add(term) 

        return list(final_osm_terms)
    
    def build_synonym_expansion(self, intent_json):
        tags = intent_json.get('tags', [])
        location = intent_json.get('named_location', None)

        #  Prepare Full Context
        clean_context_words = []
        for tag in tags:
            if '=' in tag:
                # Add both the key and the value to the context
                key, value = tag.split('=', 1)
                clean_context_words.extend([key, value])
            else:
                clean_context_words.append(tag)
                
        context_words = clean_context_words + ([location] if location else [])
        print("context words:",context_words)

        expanded_query = []
        for tag in tags:
            if '=' in tag:
                # If it's key=value (e.g., amenity=park), use only the value for synonyms
                word_to_expand = self.lemmatizer.lemmatize(tag.split('=', 1)[-1])
            else:
                # If it's a simple word (e.g., 'monuments'), use the word itself
                word_to_expand = self.lemmatizer.lemmatize(tag)

            expanded = self.expand_word(word_to_expand, context_words)
            expanded_query.extend(expanded)

            # OSM Entity Injection
            osm_terms = self.get_osm_entities_lookup(word_to_expand, expanded)
            expanded_query.extend(osm_terms)

            # Preserve Original Tag
            expanded_query.append(tag)

        if location:
            expanded_query.append(location)

        cleaned_terms = set()
        
        for term in expanded_query:
            # Skip administrative noise tags
            if any(term.startswith(prefix) for prefix in NOISE_PREFIXES):
                continue
            
            # Skip low-value general tags
            if term.lower() in IRRELEVANT_TAGS:
                continue
            
            normalized_term = term.lower()          
            normalized_term = normalized_term.replace(' ', '_')
            normalized_term = normalized_term.replace('=', '_')
   
            cleaned_terms.add(normalized_term)

        query_for_fasttext = " ".join(list(cleaned_terms))
        
        self.logger.log({
            "stage": "Query_expansion",
            "status": "success",
            "query_expansion_method": "expansion-synonym",
            "synonym_result": query_for_fasttext
        })
        return query_for_fasttext

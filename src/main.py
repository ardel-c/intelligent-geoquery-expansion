from intent_parser import IntentParser
from llm_client import LLMClient
from logger_utils import AuditLogger
from query_expansion import QueryExpander
from query_expansion_llm import LLMQueryExpander
from retrieval_spatial import SpatialRetriever
from retrieval_semantic import SemanticRetriever
from retrieval import combine_semantic_spatial
import config
import json
import time

# Example usage
if __name__ == "__main__":
    # Initialize audit logger
    logger = AuditLogger(filename_prefix="geoquery_run")
    print("geoquery_run")

    with open(f"{config.DATA_DIR}/user_geoqueries_berlin_groupedgeojson.sec", "r") as f:
        query_dataset = json.load(f)
    
    # Load local model
    llm = LLMClient("mistralai/Mistral-7B-Instruct-v0.3") 
    
    # Init reusable components 
    parser = IntentParser(llm, logger)
    expander = QueryExpander(logger=logger)
    llm_query_expander = LLMQueryExpander(llm_client=llm, logger=logger, num_paraphrases=5)
    spatial_retriever = SpatialRetriever(logger)
    semantic_retriever = SemanticRetriever(logger)

    all_results = []
    features = query_dataset.get("features", [])
    
    for i, feature in enumerate(features):
        props = feature.get("properties", {})
        query = props.get("query")
        area = props.get("area")  # optional, currently not used
        gold_entities = props.get("entities", [])

        if not query:
            continue

        print(f"\n[{i}] Processing query: {query}")
        
        # --- A. Baseline ---
        print("-----Performing baseline retrieval-----")
        structured_query = parser.parse_intent(query)
        baseline_spatial_result = spatial_retriever.retrieve(structured_query, N_per_osm_id=3)
        baseline_semantic_result = semantic_retriever.retrieve(query, top_k=10)
        baseline_results = combine_semantic_spatial(
            semantic=baseline_semantic_result, 
            spatial=baseline_spatial_result, 
            user_query=query, 
            semantic_retriever=semantic_retriever,
            logger=logger
            )
        
        # --- B. Expansion - Synonym ---
        print("-----Performing synonym-based query expansion-----")
        synonym_query = expander.build_synonym_expansion(structured_query)
        print("Expanded Synonym query:", synonym_query)
        structured_synonym_query = parser.parse_intent(user_query=query, synonym=synonym_query, expand=True)
        print("Structured synonym query:", structured_synonym_query)
        synonym_spatial_result = spatial_retriever.retrieve(structured_synonym_query)
        
        # Semantic Retrieval
        # TO DO . . .
        # synonym_semantic_result = semantic_retriever.retrieve(synonym_query, top_k=10) # flatten the query and retrieve similar osm ids       
        # synonym_results = combine_semantic_spatial(semantic=synonym_semantic_result, spatial=synonym_spatial_result, user_query=query)
        # TBC: compare to original query or synonym query?

        # --- C. Expansion - LLM Paraphrase ---
        print("-----Performing LLM-based paraphrase query expansion-----")
        paraphrases = llm_query_expander.expand_paraphrases(query, structured_query)
        print("LLM-expanded Paraphrases:", paraphrases)
        structured_paraphrase_query = parser.parse_intent(user_query=query, paraphrases=paraphrases, expand=True)
        print("Structured paraphrase query:", structured_paraphrase_query)
        paraphrase_spatial_result = spatial_retriever.retrieve(structured_paraphrase_query)

        # Semantic Retrieval
        # TO DO . . .
        # paraphrase_semantic_result = semantic_retriever.retrieve(paraphrases, top_k=10) # flatten the query and retrieve similar osm ids
        # paraphrase_results = combine_semantic_spatial(semantic=paraphrase_semantic_result, spatial=paraphrase_spatial_result, user_query=query)

        # --- D. Expansion - LLM Pseudo-document ---
        print("-----Performing LLM-based pseudo-document query expansion-----")
        pseudo_doc = llm_query_expander.expand_query2doc(query, structured_query)
        print("LLM-expanded Pseudo-document:", pseudo_doc)
        structured_pseudo_query = parser.parse_intent(user_query=query, pseudo_docs=pseudo_doc, expand=True)
        print("Structured pseudo-document query:", structured_pseudo_query)
        pseudo_doc_spatial_result = spatial_retriever.retrieve(structured_pseudo_query)
        
        # Semantic Retrieval
        # TO DO . . .
        # pseudo_doc_semantic_result = semantic_retriever.retrieve(pseudo_doc, top_k=10) # flatten the query and retrieve similar osm ids
        # pseudo_doc_results = combine_semantic_spatial(semantic=pseudo_doc_semantic_result, spatial=pseudo_doc_spatial_result, user_query=query)

        # --- Collect all results ---
        all_results.append({
            "query": query,
            "area": area,
            "gold_entities": gold_entities,
            "baseline": {
                "structured_query": structured_query,
                "results": baseline_results
            },
            "expansion_synonym": {
                "query": synonym_query,
                "structured_query": structured_synonym_query,
                "synonym_spatial_result": synonym_spatial_result,
                # "results": synonym_results
            },
            "expansion_paraphrase": {
                "paraphrases": paraphrases,
                "structured_query": structured_paraphrase_query,
                "paraphrase_spatial_result": paraphrase_spatial_result,
                # "results": paraphrase_results
            },
            "expansion_pseudo_doc": {
                "pseudo_doc": pseudo_doc,
                "structured_query": structured_pseudo_query,
                "pseudo_doc_spatial_result": pseudo_doc_spatial_result,
                # "results": pseudo_doc_results
            }
        })
        time.sleep(1)  # to avoid rate limiting

        with open("experiment_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

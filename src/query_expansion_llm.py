from typing import List, Dict
import json
import re
from logger_utils import AuditLogger

class LLMQueryExpander:
    """
    Expands a user query using:
    1) Paraphrase generation (Q2Q)
    2) Query-to-document pseudo-document generation (Q2D)
    """

    def __init__(self, llm_client, logger: AuditLogger, num_paraphrases: int = 5):
        self.llm = llm_client
        self.num = num_paraphrases
        self.logger = logger
        self.logger.log({
            "stage": "LLM_query_expansion_init"
        })

    # ---------------------------
    # Prompt Templates
    # ---------------------------

    PARAPHRASE_PROMPT = (
        "You are assisting a geographic search system.Your output must be optimized for retrieval against a structured OpenStreetMap (OSM) index.\n"
        "User Query:\n\"{user_query}\"\n"
        "Parsed Intent (JSON):\n{intent_json}\n\n"
        "Rewrite the query into {n} diverse paraphrases.\n"
        "Preserve meaning, target objects, and location.\n"
        "The output must consist **ONLY** of the numbered paraphrases. DO NOT include any labels, parentheses, target object descriptions, or OSM tag lists/metadata.\n"
        "Paraphrases:"
    )

    QUERY2DOC_PROMPT = (
        "You are an expert Geo-Query generator. Your task is to write ONE highly contextual, objective summary paragraph for semantic retrieval.\n"
        "User Query:\n\"{user_query}\"\n"
        "Parsed Intent (JSON): {intent_json}\n\n"
        
        "INSTRUCTIONS:\n"
        "1. Write ONE concise paragraph (MAXIMUM 3 sentences) describing the general **TYPE and FUNCTION** of the objects.\n"
        "2. **START THE PARAGRAPH WITH THE PRIMARY OBJECT AND LOCATION.** For example: 'Bars located in Berlin are typically mapped as...'\n"
        "3. YOU MUST INFER AND INTEGRATE AT LEAST FIVE (5) highly relevant, technical OSM tags (e.g., 'amenity=pub', 'leisure=garden', 'historic=ruins', 'cuisine=italian') that accurately describe the object's *type*."        
        "4. **STRICTLY FORBIDDEN:** DO NOT use any tokens related to general context, nearby amenities, or common attributes, including 'shop', 'restaurant', 'building', 'name', 'architecture', 'wifi', 'smoking', 'seating', or 'opening_hours'.\n"        
        "5. **STRICTLY FORBIDDEN:** DO NOT list specific named entities (e.g., 'Berlin Wall Memorial'). Focus only on abstract categories and tags."
        "6. Return ONLY the paragraph.\n"
        
        "\nOUTPUT START\n"
    )


    def expand_paraphrases(self, user_query: str, intent_json: Dict) -> List[str]:
        prompt = self.PARAPHRASE_PROMPT.format(
            user_query=user_query,
            intent_json=intent_json,
            n=self.num
        )
        response = self.llm.generate(prompt)

        paraphrases = []
        for line in response.splitlines():
            line = line.strip()
            if line and (line[0].isdigit() and '.' in line):
                paraphrases.append(line.split('.', 1)[1].strip())
        # print("LLM Expanded paraphrases: ",paraphrases)
        self.logger.log({
            "stage": "LLM_Query_expansion",
            "status": "success",
            "query_expansion_method": "llm-paraphrases",
            "paraphrases": paraphrases
        })
        return paraphrases

    def expand_query2doc(self, user_query: str, intent_json: Dict) -> str:
        prompt = self.QUERY2DOC_PROMPT.format(
        	user_query=user_query,
        	intent_json=intent_json
    	)
        response = self.llm.generate(prompt)

        start_tag = "OUTPUT START"
        end_tag = "OUTPUT END"

        if start_tag in response:
            content_after_start = response.split(start_tag, 1)[-1]
        else:
            content_after_start = response
            
        if end_tag in content_after_start:
            final_content = content_after_start.split(end_tag, 1)[0]
        else:
            final_content = content_after_start
            
        pseudo_doc = final_content.strip()
        self.logger.log({
            "stage": "LLM_Query_expansion",
            "status": "success",
            "query_expansion_method": "llm-pseudo-doc",
            "pseudo_doc" : pseudo_doc
            })
        return pseudo_doc

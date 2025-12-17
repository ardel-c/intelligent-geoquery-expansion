import json
from llm_client import LLMClient
from logger_utils import AuditLogger

class IntentParser:
    """
    Parses natural language geoqueries into structured JSON using LLM.
    """

    
    def __init__(self, llm: LLMClient, logger: AuditLogger):
        self.llm = llm
        self.logger = logger
        self.logger.log({
            "stage": "intent_parser_init"
        })

    def parse_intent(self, user_query: str, synonym: str = "", paraphrases: str = "", pseudo_docs: str = "", expand: bool = False) -> dict:
        intro = "You are a geoquery parser. Convert the following user query into strictly valid JSON.\n"
        outro = f"User query: {user_query}"
        
        if expand:
            if synonym:
                intro = "You are a geoquery parser. Convert the following user query with synonyms into strictly valid JSON. \n"
                outro = f"User query: {user_query}\nsynonyms: {synonym}"
            if paraphrases:
                intro = "You are a geoquery parser. Convert the following user query with paraphrases into strictly valid JSON. \n"
                outro = f"User query: {user_query}\nparaphrases: {paraphrases}"
            if pseudo_docs:
                intro = "You are a geoquery parser. Convert the following user query with pseudo_docs into strictly valid JSON. \n"
                outro = f"User query: {user_query}\npseudo_docs: {pseudo_docs}"
        
        output_rules = """
        - Only output valid JSON, nothing else.
        - The JSON must contain exactly these keys:
        - target_object: string (e.g., "restaurants", "parks")
        - target_type: string ("node", "way", or "relation")
        - named_location: string
        - constraint_radius: string or null
        - constraint_radius_unit: string or null
        - tags: array of strings
        """
        
        location_rule = """
        named_location rule: 
        - define specific location when possible. Example: "Bonn, Germany" , "Bertha von Suttner Platz, Bonn", "Altstadt, Bonn"
        - add country in case of ambiguous location or city names.
        """
        
        tag_rules = """
        - All tags must follow OSM's key=value format.
        - MUST NOT be empty
        - Each tag must have exactly one value for its key.
        - Multiple key=value tags are allowed.
        - Do NOT list bare words as tags; always convert to key=value.
        - If a concept has a specific OSM value, use it. For example:
            - "historic=monument"
            - "amenity=bar"
            - "amenity=post_office"
            - "building=sports_hall"
            - "shop=bakery"
        - Choose maximum 3 tags that best represents the target_object.
        """
        
        prompt = f"""
        {intro}
        Output rules:
        {output_rules}
        {location_rule}
        Tag rules:
        {tag_rules}
        {outro}
        """
        
        # print("Intent Parser Prompt:", prompt)
        
        raw_output = self.llm.generate(prompt, max_new_tokens=200)
        
        # Post-processing to extract valid JSON
        try:
            # Find first { ... } block in output
            start = raw_output.find("{")
            end = raw_output.rfind("}") + 1
            json_str = raw_output[start:end]
            print("Intent Parser Output:", json_str) 
            structured_query = json.loads(json_str)
            
            self.logger.log({
                "stage": "intent_parsing",
                "status": "success",
                "user_query": user_query,
                "structured_query": structured_query,
                "model": self.llm.model_name,
                # "prompt": prompt  # This may be large; consider truncating in production
            })
        except Exception as e:
            structured_query = {}
            self.logger.log({
                "stage": "intent_parsing",
                "status": "error",
                "message": str(e),
                "user_query": user_query,
                "structured_query": structured_query,
                "model": self.llm.model_name,
                # "prompt": prompt # This may be large; consider truncating in production
            })
        return structured_query

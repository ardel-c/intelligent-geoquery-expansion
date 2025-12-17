from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import os

class LLMClient:
    """
    Unified LLM client supporting Hugging Face local models.
    """
    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # move up three levels to reach user root
        parent_dir = os.path.abspath(os.path.join(base_dir, os.pardir, os.pardir, os.pardir))

        # for running in lab server
        # example hf_dir = '/home/iailab42/christinaa1/pip-environment/huggingface'
        # make it dynamic for different users
        # build target directory
        hf_dir = os.path.join(parent_dir, "pip-environment", "huggingface")

        # create folder if it doesn't exist
        os.makedirs(hf_dir, exist_ok=True)
        
        os.environ['HF_HOME'] = hf_dir
        
        # Load tokenizer and model
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=hf_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
            cache_dir=hf_dir
        )
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer
        )

    def generate(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.3) -> str:
        output = self.generator(prompt, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature)
        return output[0]["generated_text"]

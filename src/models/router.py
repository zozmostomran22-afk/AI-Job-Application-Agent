from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

ADAPTER_MODEL = "EngAbdelrahmanMohsen/job-application-router-lora"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_router_model():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_MODEL)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype="auto",
        device_map="auto"
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_MODEL
    )

    model.eval()
    return model, tokenizer

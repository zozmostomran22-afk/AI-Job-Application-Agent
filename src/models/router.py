```python
"""Model loader for the fine-tuned job-application request router."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# Hugging Face model identifiers
ADAPTER_MODEL = "EngAbdelrahmanMohsen/job-application-router-lora"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_router_model():
    """Load the base model and apply the fine-tuned LoRA adapter."""

    # Load tokenizer from the fine-tuned adapter repository
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_MODEL)

    # Load the original base model
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype="auto",
        device_map="auto"
    )

    # Apply the trained LoRA adapter
    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_MODEL
    )

    # Set model to evaluation mode
    model.eval()

    return model, tokenizer
```

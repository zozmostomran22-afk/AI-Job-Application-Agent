
import json
import torch

from .router import load_router_model


VALID_LABELS = {
    "completed",
    "missing_cv",
    "missing_job_description",
    "out_of_scope",
    "insufficient_information",
}


def predict_route(text, model=None, tokenizer=None):
    """Classify a user request using the fine-tuned LoRA router."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    if model is None or tokenizer is None:
        model, tokenizer = load_router_model()

    prompt = f"""
Classify the following user request into exactly one category:
{", ".join(sorted(VALID_LABELS))}

Return only a JSON object:
{{"route": "category_name"}}

User request:
{text.strip()}
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    try:
        result = json.loads(response)

        if not isinstance(result, dict):
            raise ValueError("Model output must be a JSON object.")

        route = result.get("route")

        if route not in VALID_LABELS:
            raise ValueError("Invalid route returned by model.")

        return {"route": route}

    except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
        return {
            "route": "insufficient_information",
            "raw_response": response,
        }

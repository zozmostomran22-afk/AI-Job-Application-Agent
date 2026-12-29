"""Inference adapter for the fine-tuned job-application request router.

The fine-tuned model was trained to generate one canonical label, not JSON.
This module parses that label and wraps it in the shared JSON integration
contract expected by downstream agents.
"""

import re
import time
import torch

from .router import load_router_model


VALID_LABELS = {
    "completed",
    "missing_cv",
    "missing_job_description",
    "out_of_scope",
    "insufficient_information",
}

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct+LoRA"
PROMPT_VERSION = "router_classification_prompt.txt"


def _extract_label(raw_output: str) -> str:
    """Extract one supported label from the model's generated text."""
    if not isinstance(raw_output, str):
        return "insufficient_information"

    candidate = raw_output.strip().lower()
    # Accept the canonical label even if the model adds surrounding whitespace
    # or punctuation. Do not use json.loads(): the model was trained on labels.
    match = re.search(
        r"\b(completed|missing_cv|missing_job_description|out_of_scope|insufficient_information)\b",
        candidate,
    )
    return match.group(1) if match else "insufficient_information"


def _build_prompt(text: str) -> str:
    """Build a label-only prompt consistent with the fine-tuning target."""
    return f"""You are the request classification component of an AI Job Application Tailoring Assistant.

Classify the user's request into exactly one of these labels:
completed
missing_cv
missing_job_description
out_of_scope
insufficient_information

Return exactly one label and nothing else.

User request:
{text}
"""


def route_request_with_tuned_model(request_text, model=None, tokenizer=None):
    """Return the validated JSON-compatible router contract.

    Output keys:
      route, model, latency_seconds, raw_output
    """
    if not isinstance(request_text, str) or not request_text.strip():
        result = {
            "route": "insufficient_information",
            "model": MODEL_ID,
            "latency_seconds": 0.0,
            "raw_output": "",
        }
        validate_router_output(result)
        return result

    if model is None or tokenizer is None:
        model, tokenizer = load_router_model()

    prompt = _build_prompt(request_text.strip())
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - start

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    raw_output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    route = _extract_label(raw_output)
    result = {
        "route": route,
        "model": MODEL_ID,
        "latency_seconds": round(float(latency), 4),
        "raw_output": raw_output,
    }
    validate_router_output(result)
    return result


def predict_route(text, model=None, tokenizer=None):
    """Backward-compatible alias returning the shared router JSON object."""
    return route_request_with_tuned_model(text, model=model, tokenizer=tokenizer)


def validate_router_output(payload):
    """Validate the exact output contract shared with downstream agents."""
    if not isinstance(payload, dict):
        raise TypeError("Router output must be a dictionary / JSON object.")

    required = {"route", "model", "latency_seconds", "raw_output"}
    if set(payload) != required:
        raise ValueError(
            f"Router output keys must be exactly {sorted(required)}; "
            f"received {sorted(payload)}."
        )
    if payload["route"] not in VALID_LABELS:
        raise ValueError(f"Unsupported route label: {payload['route']!r}")
    if not isinstance(payload["model"], str) or not payload["model"].strip():
        raise ValueError("model must be a non-empty string.")
    if (
        isinstance(payload["latency_seconds"], bool)
        or not isinstance(payload["latency_seconds"], (int, float))
        or payload["latency_seconds"] < 0
    ):
        raise ValueError("latency_seconds must be a non-negative number.")
    if not isinstance(payload["raw_output"], str):
        raise TypeError("raw_output must be a string.")

    return True

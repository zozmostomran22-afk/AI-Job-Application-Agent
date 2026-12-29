
"""Inference adapter for the fine-tuned job-application request router.

Loads the external classification prompt, performs model inference,
and returns the predicted route using the shared JSON contract.
"""

import time
from pathlib import Path

import torch

from .router import ADAPTER_MODEL, load_router_model


# Supported classification labels
VALID_LABELS = {
    "completed",
    "missing_cv",
    "missing_job_description",
    "out_of_scope",
    "insufficient_information",
}

# Model and prompt configuration
MODEL_ID = ADAPTER_MODEL
PROMPT_VERSION = "router_classification_prompt.txt"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = PROJECT_ROOT / "prompts" / PROMPT_VERSION


def load_router_prompt():
    """Load the classification prompt from the prompts directory."""

    if not PROMPT_PATH.is_file():
        raise FileNotFoundError(
            f"Router prompt file not found: {PROMPT_PATH}"
        )

    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def extract_label(raw_output: str) -> str:
    """Return a valid classification label from model output."""

    if not isinstance(raw_output, str):
        return "insufficient_information"

    label = raw_output.strip().lower()

    if label in VALID_LABELS:
        return label

    return "insufficient_information"


def validate_router_output(payload: dict) -> bool:
    """Validate the router's JSON-compatible output contract."""

    if not isinstance(payload, dict):
        raise TypeError("Router output must be a dictionary.")

    required_keys = {
        "route",
        "model",
        "latency_seconds",
        "raw_output",
    }

    if set(payload) != required_keys:
        raise ValueError(
            f"Expected keys: {sorted(required_keys)}, "
            f"received: {sorted(payload)}"
        )

    if payload["route"] not in VALID_LABELS:
        raise ValueError(
            f"Unsupported route label: {payload['route']!r}"
        )

    if not isinstance(payload["model"], str) or not payload["model"].strip():
        raise ValueError("model must be a non-empty string.")

    latency = payload["latency_seconds"]

    if (
        isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or latency < 0
    ):
        raise ValueError(
            "latency_seconds must be a non-negative number."
        )

    if not isinstance(payload["raw_output"], str):
        raise TypeError("raw_output must be a string.")

    return True


def route_request_with_tuned_model(
    request_text: str,
    model=None,
    tokenizer=None,
) -> dict:
    """Classify a user request using the fine-tuned router model."""

    # Handle empty or invalid input
    if not isinstance(request_text, str) or not request_text.strip():
        result = {
            "route": "insufficient_information",
            "model": MODEL_ID,
            "latency_seconds": 0.0,
            "raw_output": "",
        }

        validate_router_output(result)
        return result

    # Load model and tokenizer if not provided
    if model is None or tokenizer is None:
        model, tokenizer = load_router_model()

    # Load the external prompt
    system_prompt = load_router_prompt()

    # Combine prompt with user request
    prompt = (
        f"{system_prompt}\n\n"
        f"User request:\n{request_text.strip()}"
    )

    # Tokenize input
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    # Generate model prediction and measure latency
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    latency = time.perf_counter() - start_time

    # Decode generated tokens only
    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    raw_output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    # Extract predicted route
    predicted_route = extract_label(raw_output)

    # Build shared JSON integration contract
    result = {
        "route": predicted_route,
        "model": MODEL_ID,
        "latency_seconds": round(float(latency), 4),
        "raw_output": raw_output,
    }

    # Validate output before returning
    validate_router_output(result)

    return result


def predict_route(
    text: str,
    model=None,
    tokenizer=None,
) -> dict:
    """Backward-compatible interface for route prediction."""

    return route_request_with_tuned_model(
        request_text=text,
        model=model,
        tokenizer=tokenizer,
    )

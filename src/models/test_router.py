
import pytest

from src.models.router_inference import (
    predict_route,
    extract_label,
    validate_router_output,
    MODEL_ID,
)


def test_empty_input():
    result = predict_route("")

    assert result["route"] == "insufficient_information"
    assert result["latency_seconds"] == 0.0
    assert validate_router_output(result)


def test_whitespace_input():
    result = predict_route("   ")

    assert result["route"] == "insufficient_information"
    assert result["raw_output"] == ""


def test_none_input():
    result = predict_route(None)

    assert result["route"] == "insufficient_information"


def test_numeric_input():
    result = predict_route(123)

    assert result["route"] == "insufficient_information"


def test_extract_valid_labels():
    labels = [
        "completed",
        "missing_cv",
        "missing_job_description",
        "out_of_scope",
        "insufficient_information",
    ]

    for label in labels:
        assert extract_label(label) == label


def test_extract_invalid_label():
    assert extract_label("unknown_label") == "insufficient_information"


def test_extract_non_string_output():
    assert extract_label(None) == "insufficient_information"


def test_validate_router_output():
    payload = {
        "route": "completed",
        "model": MODEL_ID,
        "latency_seconds": 0.25,
        "raw_output": "completed",
    }

    assert validate_router_output(payload) is True


def test_validate_invalid_route():
    payload = {
        "route": "invalid",
        "model": MODEL_ID,
        "latency_seconds": 0.25,
        "raw_output": "invalid",
    }

    with pytest.raises(ValueError):
        validate_router_output(payload)


def test_validate_missing_key():
    payload = {
        "route": "completed",
        "model": MODEL_ID,
        "latency_seconds": 0.25,
    }

    with pytest.raises(ValueError):
        validate_router_output(payload)


import pytest

from src.models.router_inference import predict_route


def test_empty_input():
    with pytest.raises(ValueError):
        predict_route("")


def test_whitespace_input():
    with pytest.raises(ValueError):
        predict_route("   ")


def test_none_input():
    with pytest.raises(ValueError):
        predict_route(None)


def test_numeric_input():
    with pytest.raises(ValueError):
        predict_route(123)

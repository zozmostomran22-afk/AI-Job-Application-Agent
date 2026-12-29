
import pytest

from src.tools.calculator import calculate_requirement_coverage


# Valid calculations

def test_valid_calculation():
    result = calculate_requirement_coverage(7, 10)

    assert result["matched"] == 7
    assert result["total"] == 10
    assert result["coverage_percentage"] == 70.0
    assert result["missing_requirements"] == 3


def test_full_coverage():
    result = calculate_requirement_coverage(10, 10)

    assert result["coverage_percentage"] == 100.0
    assert result["missing_requirements"] == 0


def test_zero_matched_requirements():
    result = calculate_requirement_coverage(0, 10)

    assert result["coverage_percentage"] == 0.0
    assert result["missing_requirements"] == 10


# Invalid numerical values

def test_zero_total():
    with pytest.raises(ValueError):
        calculate_requirement_coverage(5, 0)


def test_negative_matched():
    with pytest.raises(ValueError):
        calculate_requirement_coverage(-1, 10)


def test_matched_exceeds_total():
    with pytest.raises(ValueError):
        calculate_requirement_coverage(11, 10)


def test_negative_total():
    with pytest.raises(ValueError):
        calculate_requirement_coverage(5, -10)


# Invalid input types

def test_float_matched():
    with pytest.raises(TypeError):
        calculate_requirement_coverage(5.5, 10)


def test_float_total():
    with pytest.raises(TypeError):
        calculate_requirement_coverage(5, 10.5)


def test_string_input():
    with pytest.raises(TypeError):
        calculate_requirement_coverage("5", 10)


# Boolean input validation

def test_boolean_matched():
    with pytest.raises(TypeError):
        calculate_requirement_coverage(True, 10)


def test_boolean_total():
    with pytest.raises(TypeError):
        calculate_requirement_coverage(5, False)

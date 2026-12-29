def calculate_requirement_coverage(matched, total):
    """Calculate the percentage of matched job requirements."""

    # Validate input types
    if (
        not isinstance(matched, int)
        or isinstance(matched, bool)
        or not isinstance(total, int)
        or isinstance(total, bool)
    ):
        raise TypeError("matched and total must be integers.")

    # Validate total requirements
    if total <= 0:
        raise ValueError("total must be greater than zero.")

    # Validate matched requirements
    if matched < 0 or matched > total:
        raise ValueError("matched must be between 0 and total.")

    # Calculate coverage and missing requirements
    coverage = (matched / total) * 100
    missing = total - matched

    # Return the calculation results
    return {
        "matched": matched,
        "total": total,
        "coverage_percentage": round(coverage, 2),
        "missing_requirements": missing
    }

def calculate_requirement_coverage(matched, total):
    if not isinstance(matched, int) or not isinstance(total, int):
        raise TypeError("matched and total must be integers.")

    if total <= 0:
        raise ValueError("total must be greater than zero.")

    if matched < 0 or matched > total:
        raise ValueError("matched must be between 0 and total.")

    coverage = (matched / total) * 100
    missing = total - matched

    return {
        "matched": matched,
        "total": total,
        "coverage_percentage": round(coverage, 2),
        "missing_requirements": missing
    }

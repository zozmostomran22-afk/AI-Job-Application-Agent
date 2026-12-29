# Prompt Changelog

## Request Classification Prompt

**File:** `router_classification_prompt.txt`

### Version 1 — Initial Version
- Used a JSON-based output format.
- Defined the five request classification categories.
- Included instructions for identifying missing CVs and job descriptions.

### Version 2 — Label-Based Output
- Changed the output format from JSON to a single classification label.
- Preserved the five supported categories:
  - `completed`
  - `missing_cv`
  - `missing_job_description`
  - `out_of_scope`
  - `insufficient_information`
- Added clearer classification rules to prevent unsupported assumptions.
- Required the model to return exactly one valid label without explanations or additional text.

### Reason for the Change
The output format was simplified to match the fine-tuned model's expected generation format and the inference implementation in `src/models/router_inference.py`.

### Expected Benefit
- Consistent model outputs.
- Easier label extraction and validation.
- Better compatibility with the router inference pipeline.

### Maintenance
Future prompt changes should be documented and evaluated against the classification test set before adoption.

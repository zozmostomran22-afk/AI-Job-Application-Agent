# Prompt Documentation

## Request Classification Prompt

**File:** `router_classification_prompt.txt`

**Purpose:** Classify incoming user requests for the AI Job Application Tailoring Assistant into one of five predefined categories.

### Classification Categories
- `completed`
- `missing_cv`
- `missing_job_description`
- `out_of_scope`
- `insufficient_information`

### Prompt Design
The classification prompt defines clear decision boundaries for each category, prevents unsupported assumptions about uploaded documents, and requires a structured JSON response.

### Output Contract
```json
{
  "route": "category_name"
}
```

### Integration
The prompt is used by the request classification component and is aligned with the output validation implemented in `src/models/router_inference.py`.

### Maintenance
The classification prompt is maintained as the project's canonical version. Any future changes should preserve the five-label taxonomy and JSON output contract, and should be evaluated against the classification test set before adoption.

# Prompt Documentation

## Request Classification Prompt

**File:** `router_classification_prompt.txt`

**Purpose:**  
Classify incoming user requests for the AI Job Application Tailoring Assistant into one of five predefined categories.

### Classification Categories

- `completed`
- `missing_cv`
- `missing_job_description`
- `out_of_scope`
- `insufficient_information`

### Prompt Design

The classification prompt defines clear decision boundaries for each category, prevents unsupported assumptions about uploaded documents, and instructs the model to return exactly one canonical classification label.

### Model Output Format

The model returns only one exact label from the five supported categories.

The model does not generate a JSON object.

### Integration

The prompt is used by the request classification component in `src/models/router_inference.py`.

The inference adapter extracts the generated label, validates it, and wraps it in the shared JSON-compatible output contract.

### Output Contract

The inference function returns:

```json
{
  "route": "completed",
  "model": "EngAbdelrahmanMohsen/job-application-router-lora",
  "latency_seconds": 0.18,
  "raw_output": "completed"
}
```

The matching JSON Schema is maintained in:

`src/schemas/router_output_schema.json`

### Maintenance

The classification prompt is maintained as an external, version-controlled project file.

Future changes should preserve the five-label taxonomy and remain compatible with the fine-tuned model's expected output format. Prompt changes should be documented and evaluated against the classification test set before adoption.

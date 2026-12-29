
# Person 2 — Router Integration Contract

## 1. Model Behavior

The fine-tuned router classifies user requests into one of five
predefined categories.

The model is trained to generate one canonical classification label,
not a JSON object. Therefore, inference does not use `json.loads()`
to parse the model's raw generation.

The base model is:

`Qwen/Qwen2.5-1.5B-Instruct`

The fine-tuned LoRA adapter is:

`EngAbdelrahmanMohsen/job-application-router-lora`

## 2. Classification Labels

The router supports the following labels:

- `completed`
- `missing_cv`
- `missing_job_description`
- `out_of_scope`
- `insufficient_information`

Each request is assigned one classification label.

## 3. Prompt

The classification prompt is maintained in:

`prompts/router_classification_prompt.txt`

The inference adapter loads the prompt from this external file
and appends the user's request before generating a prediction.

The model is instructed to return exactly one supported label.

## 4. Callable Interface

```python
from src.models.router_inference import route_request_with_tuned_model

result = route_request_with_tuned_model(
    "I uploaded my CV and the job description. Tailor my application."
)

print(result)
```

## 5. Output Contract

The function returns a Python dictionary that is directly
JSON-serializable.

Example:

```json
{
  "route": "completed",
  "model": "EngAbdelrahmanMohsen/job-application-router-lora",
  "latency_seconds": 0.18,
  "raw_output": "completed"
}
```

The exact required keys are:

- `route`: one of the five supported classification labels.
- `model`: the LoRA adapter identifier.
- `latency_seconds`: non-negative inference duration in seconds.
- `raw_output`: raw generated text returned by the model.

The matching JSON Schema is:

`src/schemas/router_output_schema.json`

## 6. Input and Output Validation

Empty or non-string input is safely mapped to:

`insufficient_information`

If the model generates an output that does not exactly match
one of the supported labels, the adapter also returns:

`insufficient_information`

The output dictionary is validated before being returned.

## 7. Model Loading

The model and tokenizer are loaded through:

`src/models/router.py`

The loader loads the base model and applies the fine-tuned
PEFT LoRA adapter.

When model and tokenizer arguments are not supplied,
the inference function loads them automatically.

For repeated requests, load the model once and reuse the
same model and tokenizer:

```python
from src.models.router import load_router_model
from src.models.router_inference import route_request_with_tuned_model

model, tokenizer = load_router_model()

result = route_request_with_tuned_model(
    "I uploaded my CV and job description.",
    model=model,
    tokenizer=tokenizer
)
```

## 8. Downstream Integration

Downstream agents should consume the four-key JSON-compatible
contract defined above.

Do not expect a `prompt_version` field in the returned dictionary.

Do not parse the model's raw generation as JSON.

If a serialized JSON string is required, use:

```python
import json

json_result = json.dumps(result)
```

# Person 2 — Router Integration Contract

## Model behavior
The fine-tuned router is trained to generate **one canonical label**. It is
not trained to generate a JSON object. Therefore, inference must not call
`json.loads()` on the model's raw generation.

## Prompt
Use `prompts/router_classification_prompt.txt` as the project classification
reference. The inference adapter requests one label and extracts a supported
label from the generated text.

## Callable interface
```python
from src.models.router_inference import route_request_with_tuned_model

result = route_request_with_tuned_model(
    "I uploaded my CV and the job description. Tailor my application."
)
```

## Output contract
The function returns a Python dictionary that is directly JSON-serializable:

```json
{
  "route": "completed",
  "model": "Qwen/Qwen2.5-1.5B-Instruct+LoRA",
  "latency_seconds": 0.18,
  "raw_output": "completed"
}
```

The exact required keys are:
- `route`: one of the five agreed labels.
- `model`: model and adapter identifier.
- `latency_seconds`: non-negative inference duration in seconds.
- `raw_output`: raw generated text from the model.

The matching JSON Schema is
`src/schemas/router_output_schema.json`.

## Invalid or empty input
Empty or non-string input is safely mapped to `insufficient_information`.
If the model output does not contain a supported label, the adapter also uses
`insufficient_information`.

## Loading
`route_request_with_tuned_model` loads the base model and PEFT adapter through
`src/models/router.py` when model/tokenizer arguments are not supplied.
For repeated requests, load once and pass the same `model` and `tokenizer`
to avoid reloading the model each time.

## Downstream integration
Person 3 and all downstream agents should consume the four-key contract above.
Do not expect `prompt_version`; do not parse the model's raw output as JSON.
If a serialized JSON string is needed, use `json.dumps(result)`.

---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
tags:
  - qwen
  - peft
  - lora
  - fine-tuning
  - job-application
  - classification
  - router
  - transformers
---

# Job Application Router LoRA

A fine-tuned LoRA adapter based on **Qwen2.5-1.5B-Instruct**, developed for the routing component of an AI-powered Job Application Tailoring Agent.

The model classifies incoming user requests into five predefined categories to determine whether the application workflow can proceed or whether additional information is required.

## Model Details

- **Model name:** Job Application Router LoRA
- **Base model:** Qwen/Qwen2.5-1.5B-Instruct
- **Model architecture:** Qwen2.5 causal language model
- **Fine-tuning method:** Low-Rank Adaptation (LoRA)
- **Framework:** Hugging Face Transformers and PEFT
- **Model type:** Instruction-following text classification through structured generation
- **Language:** English
- **License:** Apache 2.0 (subject to applicable base-model and dataset terms)
- **Model repository:** [Hugging Face Model Repository](https://huggingface.co/EngAbdelrahmanMohsen/job-application-router-lora)

## Intended Use

### Primary Task

The model acts as an initial request router for an AI Job Application Tailoring Agent. It examines the available CV and job-description information and assigns the request to one of five categories.

### Classification Labels

| Label | Description |
|---|---|
| `completed` | Sufficient information is available to proceed with the application-tailoring workflow. |
| `missing_cv` | The user's CV or resume is missing. |
| `missing_job_description` | The job description is missing. |
| `out_of_scope` | The request is outside the supported application-tailoring workflow. |
| `insufficient_information` | The available information is insufficient to make a reliable routing decision. |

### Downstream Use

The model is intended to be integrated into a larger multi-agent workflow. Its output can be used to determine the next action, request missing information, or reject unsupported requests.

It is not intended to make final recruitment decisions or evaluate candidates' suitability for employment.

### Out-of-Scope Use

- Automated hiring or candidate rejection decisions.
- Candidate ranking or employment eligibility decisions.
- Legal, financial, or professional advice.
- Requests outside the defined routing categories.
- High-stakes decisions without human review.

## Training Details

### Training Dataset

The router dataset contains **480 examples**, distributed across five classification categories.

| Split | Examples |
|---|---:|
| Training | 300 |
| Validation | 90 |
| Test | 90 |
| **Total** | **480** |

The dataset was constructed using synthetic/template-generated examples.

The classes were balanced:

- Training: 60 examples per class.
- Validation: 18 examples per class.
- Test: 18 examples per class.

The held-out test set was kept separate from model training and validation.

### Manual Data Review

A sample of 30 examples was manually reviewed.

- Examples reviewed: 30
- Identified incorrect examples: 0
- Corrections applied: 0

This review provides a basic quality check but does not establish that the dataset represents the full diversity of real-world user requests.

### Fine-Tuning Method

The model was adapted using Parameter-Efficient Fine-Tuning (PEFT) with LoRA.

The training process updates a small number of additional adapter parameters instead of all parameters in the original base model.

### Training Hyperparameters

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Fine-tuning method | LoRA |
| LoRA rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Number of epochs | 5 |
| Learning rate | 2e-4 |
| Per-device batch size | 2 |
| Gradient accumulation steps | 4 |
| Maximum sequence length | 512 |
| Trainable parameters | 9,232,384 |
| Trainable parameter percentage | Approximately 0.5945% |

The best checkpoint was selected using validation loss.

## Evaluation

The model was evaluated on a held-out test set of 90 examples.

Three approaches were compared:

1. **Base Prompt-Only:** The original Qwen2.5-1.5B-Instruct model without fine-tuning.
2. **LoRA Fine-Tuned:** The same base model with the trained LoRA adapter.
3. **Large API Model:** A larger externally hosted instruction-following model used as a comparison baseline.

### Evaluation Metrics

- **Accuracy:** The proportion of correctly classified examples.
- **Macro-F1:** The unweighted average of the F1 scores across all five classes, giving equal importance to each category.

### Results

| Approach | Accuracy | Macro-F1 |
|---|---:|---:|
| Base Prompt-Only | 24.44% | 20.88% |
| LoRA Fine-Tuned | **88.89%** | **88.22%** |
| Large API Model | 44.44% | 36.19% |

### Summary

The LoRA fine-tuned model achieved the strongest results among the three evaluated approaches on the current held-out test set.

Compared with the prompt-only base model, fine-tuning substantially improved both accuracy and Macro-F1.

The results suggest that task-specific fine-tuning can improve the consistency of routing decisions for the defined classification task.

However, the evaluation dataset is relatively small and synthetically generated. Further testing on diverse, independently collected real-world requests is necessary before drawing conclusions about generalization.

## How to Use the Model

The repository contains the LoRA adapter and tokenizer files. The original base model must also be loaded.

### Installation

```bash
pip install torch transformers peft accelerate
```

### Load the Fine-Tuned Model

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

ADAPTER_MODEL = (
    "EngAbdelrahmanMohsen/job-application-router-lora"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_MODEL)

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype="auto",
    device_map="auto"
)

# Load LoRA adapter
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_MODEL
)

model.eval()

print("Fine-tuned router loaded successfully.")
```

### Inference Example

```python
messages = [
    {
        "role": "system",
        "content": (
            "You are a job application request router. "
            "Classify the request into exactly one of these labels: "
            "completed, missing_cv, missing_job_description, "
            "out_of_scope, insufficient_information."
        )
    },
    {
        "role": "user",
        "content": (
            "I want to tailor my resume for a software "
            "engineering position, but I have not uploaded my CV."
        )
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False
    )

generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print(response)
```

The generated response should be interpreted and validated against the five supported labels before it is passed to downstream components.

## Hardware and Software

### Hardware

- GPU: 2 × NVIDIA Tesla T4
- Environment: Kaggle GPU environment

### Software

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- Tokenizers

PEFT version used for the exported model: **0.21.2**.

## Limitations and Risks

1. **Dataset size:** The training dataset contains only 480 examples.
2. **Synthetic data:** Template-generated examples may not represent the complexity of real-world conversations.
3. **Domain limitation:** The model is specialized for the five defined routing categories.
4. **Classification errors:** Ambiguous or incomplete requests may be incorrectly classified.
5. **Language limitation:** The current evaluation focuses on English requests.
6. **Base-model dependency:** The adapter requires the original Qwen2.5-1.5B-Instruct model.

### Recommendations

- Validate model outputs before using them in downstream agents.
- Request clarification when the model returns an uncertain or insufficient-information category.
- Keep human oversight for important decisions.
- Evaluate on additional real-world examples before production deployment.
- Do not use this model as an automated hiring or candidate-selection system.

## Model Architecture

The model uses the Qwen2.5-1.5B-Instruct architecture with LoRA adapter layers.

LoRA introduces trainable low-rank matrices into selected transformer modules, allowing task-specific adaptation while keeping the original model weights frozen.

This reduces the number of trainable parameters and the storage requirements of the fine-tuned component.

## Repository Structure

The Hugging Face repository contains:

- `adapter_config.json` — LoRA configuration.
- `adapter_model.safetensors` — Trained adapter weights.
- `tokenizer.json` — Tokenizer vocabulary and configuration.
- `tokenizer_config.json` — Tokenizer settings.
- `chat_template.jinja` — Chat formatting template.
- `README.md` — Model documentation.

## Acknowledgements

This model was developed as part of the Generative AI Course Project — Fall 2026.

**Project:** AI Job Application Tailoring Agent

**Contributor:** Abdelrahman Mohsen

**Base model:** Qwen/Qwen2.5-1.5B-Instruct

## Citation

If you use this model, please cite the model repository:

```bibtex
@misc{job_application_router_lora_2026,
  author = {Mohsen, Abdelrahman},
  title = {Job Application Router LoRA},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/EngAbdelrahmanMohsen/job-application-router-lora}
}
```

## Contact

For questions about the adapter, its training procedure, or integration into the project, please contact the model contributor through the Hugging Face repository.

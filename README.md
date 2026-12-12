# AI-Job-Application-Agent

Generative AI Course Project — Fall 2026

An agentic system for tailoring job applications using retrieval-augmented generation (RAG), fine-tuning and multi-agent orchestration. Given a CV, a job description and a user request, the intended system produces a requirement-level gap analysis, a tailored cover letter and a list of claims the candidate must verify, grounded in the supplied documents.

## Project status

The data preparation, retrieval experiments, single-LLM baseline and final validation of **Person 1's contribution** are complete (Notebooks 01–09). Fine-tuning, agent orchestration, tools, the final verifier and end-to-end evaluation are subsequent team tasks; they are not claimed as implemented here.

## 1. Data sources

| Dataset | Source | Documents used | Declared source license |
| --- | --- | ---: | --- |
| Jobs-Dataset-v2 | [Hugging Face](https://huggingface.co/datasets/scholarweave/Jobs-Dataset-v2) | 100,000 English job descriptions | Apache-2.0 |
| Candidate Matching Synthetic | [Hugging Face](https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic) | 9,989 English synthetic CVs | MIT |
| **Total** | | **109,989** | |

The corpus manifest (`data/corpus_manifest.csv`) records sources, dates, revisions, declared licenses, split assignments and quality/privacy information. See [`DATA_LICENSES.md`](DATA_LICENSES.md) for dataset licensing notes. Source-reported 2026 records account for 54.55% of the corpus; excluding flagged job dates gives a conservative estimate of 48.98%. These dates have not been independently verified. Both estimates exceed the course's 30% threshold on the available metadata.

## 2. Person 1 — Implementation steps

| Notebook | Work completed |
| --- | --- |
| 01 — English Jobs Collection | Collected and documented 100,000 English job descriptions. |
| 02 — English CVs Collection | Collected and documented 9,989 synthetic English CVs. |
| 03 — Data Preprocessing | Cleaned text, created stable document IDs, recorded quality/privacy flags and produced the corpus manifest. |
| 04 — Data Splitting | Group-aware train/dev/model-test/workflow-test splits, exact/approximate duplicate checks and evaluation reference preparation. |
| 05 — Chunking | Compared fixed-size and section-based chunking using a 192-token limit and 32-token overlap. |
| 06 — RAG Retrieval | Built dense FAISS and lexical BM25 indexes; implemented hybrid retrieval using reciprocal rank fusion (RRF). |
| 07 — Retrieval Evaluation | Compared chunking and retrieval variants in two scopes; selected runtime settings on development data and evaluated on held-out data. |
| 08 — Baseline LLM | Evaluated a single prompted LLM using full supplied documents without ranked retrieval, fine-tuning or agents; implemented structured output validation, citations, retries and checkpoints. |
| 09 — Final Validation | Verified saved configurations, data splits, outputs and reports; consolidated metrics, tables and figures. |

See the [`notebooks/`](notebooks/) directory for the numbered notebooks and [`results/`](results/) for the saved outputs.

## 3. Models, APIs and tools

| Component | Technology |
| --- | --- |
| Embeddings and tokenizer | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), 384-dimensional normalized embeddings |
| Reference annotation and baseline generation | [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b), API model ID `openai/gpt-oss-120b` |
| API provider | [Groq API](https://console.groq.com/docs), free-tier execution with no paid fallback |
| Dense retrieval | FAISS, exact inner-product search (`IndexFlatIP`) |
| Sparse and hybrid retrieval | BM25, SQLite FTS5 for corpus search, RRF |
| Structured outputs | Pydantic, JSON Schema, deterministic source-span resolution |
| Implementation and analysis | Python 3.11, Jupyter, VS Code, PyTorch, Transformers, pandas, NumPy, PyArrow, Matplotlib, OpenAI Python SDK |
| Version control | Git and GitHub |

The completed retrieval experiments were run on CPU. Fine-tuning and final agent model choices will be documented when those components are implemented.

## 4. Data splits and evaluation

| Split | Job descriptions | CVs | Total |
| --- | ---: | ---: | ---: |
| Train | 70,000 | 6,992 | 76,992 |
| Development | 10,000 | 999 | 10,999 |
| Model test | 10,000 | 999 | 10,999 |
| Workflow test | 10,000 | 999 | 10,999 |
| **Total** | **100,000** | **9,989** | **109,989** |

The grouping checks found no cross-split overlap in the recorded exact and approximate duplicate groups; approximate grouping cannot rule out every semantic duplicate. Evaluation contains 24 development retrieval queries, 24 held-out retrieval queries and 40 workflow test cases (24 normal, 8 role mismatch, 2 short job descriptions, 1 missing CV, 1 missing job description and 4 out-of-scope). The workflow reference set contains 267 annotated requirements. References are AI-assisted and have not undergone human review; final human grading and semantic judging remain pending.

## 5. Retrieval experiments

| Chunking strategy | Total chunks |
| --- | ---: |
| Fixed-size | 469,373 |
| Section-based | 562,932 |
| **Total across both strategies** | **1,032,305** |

Dense, BM25 and hybrid retrieval were compared for both chunking strategies and two scopes (current CV/JD pair and corpus split), for 576 recorded development/test runs. The runtime configuration was selected on development results before held-out evaluation.

| Selected configuration | Split | Recall@5 | MRR@20 | nDCG@10 |
| --- | --- | ---: | ---: | ---: |
| Current pair — fixed-size dense | Dev | 1.0000 | 0.8938 | 0.9149 |
| Current pair — fixed-size dense | Test | 1.0000 | 0.8160 | 0.8632 |
| Corpus split — section-based hybrid | Dev | 0.3333 | 0.2576 | 0.2854 |
| Corpus split — section-based hybrid | Test | 0.1875 | 0.1453 | 0.1546 |

**Runtime decision:** use fixed-size dense retrieval restricted to the current user's CV and job description. Corpus-wide retrieval is a research comparison, not a mechanism for exposing other candidates' CVs. The selected corpus-wide hybrid method did not generalize as well on the held-out queries. Recall is measured against annotated evidence and does not imply answer correctness.

Full comparison: [`results/final_validation/retrieval_comparison.csv`](results/final_validation/retrieval_comparison.csv). Selected settings: [`results/retrieval_evaluation/selected_retrieval_configuration.json`](results/retrieval_evaluation/selected_retrieval_configuration.json).

## 6. Single-LLM baseline and prompt design

The baseline processes the full supplied CV and job description, without ranked retrieval or multi-agent orchestration. Prompts are versioned in [`prompts/baseline/`](prompts/baseline/). V1 and V2 used model-generated citation quotations; V3 uses source-span IDs resolved deterministically to exact source text. Schema and source-membership checks reject invalid outputs. The execution also uses bounded retries, compact input representations, adaptive completion budgets and checkpoints.

| Development prompt | Accepted cases | Logged attempts | Logged total tokens |
| --- | ---: | ---: | ---: |
| V1 | 1/2 | 9 | 43,253 |
| V2 | 1/2 | 8 | 43,100 |
| V3 | 2/2 | 2 | 10,047 |

These are small development experiments, including failed attempts, not estimates of general model performance.

| Held-out baseline metric | Result |
| --- | ---: |
| Test cases | 40 |
| Accepted on first attempt | 29/40 (72.5%) |
| Final structurally valid outputs | 39/40 (97.5%) |
| End-to-end routing accuracy | 37/40 (92.5%) |
| Routing accuracy among valid outputs | 37/39 (94.87%) |

One out-of-scope case (`WF_039`) correctly identified the request's scope in a diagnostic response but failed validation because the disclaimer was empty. It is retained as a failed output in all-case metrics. Request representation and completion budgets were amended during execution to handle technical failures; settings were not identical for every case. Structural validity and exact citation checks do not establish semantic correctness or claim completeness.

Saved baseline reports include per-case metrics, prompt comparisons, token usage, API latency, recovery policies and failure details. See [`results/baseline/`](results/baseline/).

## 7. Repository layout

```text
AI-Job-Application-Agent/
├── data/                  # Corpus manifest, datasets, splits, chunks, evaluation inputs
├── notebooks/             # Numbered experiments 01–09
├── prompts/               # Version-controlled prompts
├── results/               # Metrics, reports, figures and saved outputs
│   ├── retrieval/
│   ├── retrieval_evaluation/
│   ├── baseline/
│   └── final_validation/
├── src/                   # Reusable preprocessing, retrieval and schema modules
├── DATA_LICENSES.md
├── requirements.txt
└── README.md
```

Reusable retrieval code is located in `src/rag/`, and structured-output definitions in `src/schemas/` (including `baseline.py` and `baseline_spans.py`).

## 8. Setup and reproduction of Person 1 results

Clone the repository using an account with access. Run these commands from PowerShell:

```powershell
git clone https://github.com/zozmostomran22-afk/AI-Job-Application-Agent.git
cd AI-Job-Application-Agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the project in VS Code or Jupyter and select the `.venv` Python kernel. If necessary, install `ipykernel` in that environment.

**To inspect the completed experiments, do not rerun Notebooks 01–08.** Their outputs and reports are already saved. Notebook `09_Final_Validation.ipynb` reads existing artifacts and consolidates results without calling an API, loading model weights or recomputing embeddings. The recorded run passed 194 validation checks.

The large local artifacts (embedding cache, FAISS and BM25 indexes, checkpoints, ranking files and intermediate data) are kept outside Git in a separate private archive named `Person1_Complete_Backup.tar.gz`. The team will receive its download link separately. Extract it from the project root to restore the original relative paths:

```powershell
# Set this path to the downloaded archive's actual location.
$backup = 'C:\path\to\Person1_Complete_Backup.tar.gz'
Get-FileHash $backup -Algorithm SHA256
tar.exe -xzf $backup -C .
```

Expected SHA-256: `A80662850ECE4669F3BC552C10FA31FD0C2740B695AAE663CFD27DC6F01921FD`. Check the hash before extraction. The archive is for authorized team use only; verify portability of cached indexes and dependencies on the receiving machine. It contains held-out evaluation materials, which must never be used for training or prompt tuning. No API key is needed to inspect the saved results. New API generation runs require separately authorized credentials; never commit keys or `.env` files.

## 9. Results and reproducibility

| Artifact | Description |
| --- | --- |
| [Person 1 summary](results/final_validation/person1_results_summary.md) | Consolidated technical results |
| [Final summary JSON](results/final_validation/person1_final_summary.json) | Machine-readable summary |
| [Report metrics](results/final_validation/report_metrics.csv) | Main report-ready metrics |
| [Validation checks](results/final_validation/validation_checks.csv) | Recorded integrity checks |
| [Figure inventory](results/final_validation/existing_figure_inventory.csv) | Inventory of earlier figures (18) |
| [Baseline report](results/baseline/baseline_report.json) | Baseline outcomes, usage and limitations |

There are 21 saved figures in total (18 earlier figures and 3 consolidated plots). The completed experimental snapshot is commit `7482108`. The recorded baseline used free-tier API access with no paid fallback; billing was not independently verified. API latency excludes quota waiting and pacing; failed requests without returned usage may have unrecorded token counts.

## 10. Safety, limitations and data handling

- Use only the current user's supplied documents as runtime evidence. Do not fabricate experience, qualifications or citations.
- Detected privacy-flagged job descriptions were excluded from the evaluation sampling sent to the API; 8,412 job descriptions were flagged in the corpus. Automated flags are not a comprehensive privacy audit.
- Dataset licenses are source-declared; redistribution rights for third-party job text and privacy must be reviewed before any public release. Keep the repository and backup restricted to authorized users until that review is complete.
- The baseline does not provide a semantic verifier, and its structural checks are not a substitute for factual correctness or human review. The final system must include a visible disclaimer, safeguards against prompt injection, and explicit confirmation for side-effecting tool actions.

## 11. Remaining team work

| Contribution | Status |
| --- | --- |
| Person 1 — Corpus, retrieval, baseline and recorded validation | Complete |
| Person 2 — PEFT/fine-tuning, agent workflow and computational tool | Pending integration |
| Person 3 — Verifier, artifact tool, safety testing, interface and final evaluation | Pending integration |

The final README will be extended with the actual agent architecture, tuned model and training details, tool interfaces, application launch commands, final evaluation and ablations, LLM-judge/human agreement, red-team results and workflow cost/latency. These are outstanding team deliverables, not results of the completed baseline.

# AI-Job-Application-Agent

Generative AI Course Project — Fall 2026

A document-grounded AI system for job application tailoring. The project aims to compare a candidate's CV with a job description, identify qualification and skill gaps, generate a tailored cover letter, and flag claims that the candidate should verify.

The current implementation includes data preparation, retrieval, structured single-LLM generation, and experimental validation. Fine-tuning and multi-agent orchestration are planned extensions.

## 1. Setup

### Prerequisites

- Python 3.11
- Git
- VS Code with the Python and Jupyter extensions, or Jupyter Notebook
- An authorized Groq API key only when running new LLM generation or annotation requests

### Installation (Windows / PowerShell)

```powershell
git clone https://github.com/zozmostomran22-afk/AI-Job-Application-Agent.git
cd AI-Job-Application-Agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install ipykernel
```

Open the project in VS Code and select the `.venv` Python environment as the notebook kernel. Access to the repository is required for cloning.

### Restore saved artifacts

The large embedding caches, retrieval indexes, checkpoints, and intermediate artifacts are stored in a separate restricted `.tar.gz` archive rather than in Git. Obtain the archive through the authorized project sharing location.

From the repository root, run:

```powershell
$backup = Read-Host 'Enter the full path to the downloaded .tar.gz archive'
$expected = 'A80662850ECE4669F3BC552C10FA31FD0C2740B695AAE663CFD27DC6F01921FD'
if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $expected) {
    throw 'Backup checksum mismatch.'
}
tar.exe -xzf $backup -C .
if ($LASTEXITCODE -ne 0) { throw 'Backup extraction failed.' }
```

The archive restores files to their original relative directories automatically. Do not move individual files manually. Keep the archive outside Git and allow sufficient disk space for extraction. Cached artifacts may require compatible library versions on another machine.

### API configuration

The LLM notebooks use the Groq OpenAI-compatible API. Supply your own authorized API key through the notebook's secure input prompt or the `GROQ_API_KEY` environment variable. Never commit API keys or `.env` files. No API key is needed to inspect saved results or run the offline final validation. The existing experiments used free-tier access without a paid fallback.

## 2. Data sources

| Dataset | Description | Source |
| --- | --- | --- |
| Jobs-Dataset-v2 | English job descriptions | [Hugging Face](https://huggingface.co/datasets/scholarweave/Jobs-Dataset-v2) |
| Candidate Matching Synthetic | English synthetic candidate CVs | [Hugging Face](https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic) |

The corpus manifest is stored in [`data/corpus_manifest.csv`](data/corpus_manifest.csv). It records source information, dates, revisions, declared licenses and quality/privacy metadata. See [`DATA_LICENSES.md`](DATA_LICENSES.md) for licensing and redistribution considerations.

## 3. Models and technologies

| Component | Technology |
| --- | --- |
| Text embeddings and tokenizer | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Baseline generation and reference annotation | [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) (`openai/gpt-oss-120b`) |
| LLM API | [Groq API](https://console.groq.com/docs), OpenAI Python SDK |
| Dense retrieval | FAISS |
| Lexical and hybrid retrieval | BM25, SQLite FTS5, Reciprocal Rank Fusion (RRF) |
| Structured output validation | Pydantic, JSON Schema |
| Data processing and visualization | pandas, NumPy, PyArrow, Matplotlib |
| Model inference | PyTorch, Transformers |
| Development environment | Python, Jupyter, VS Code, Git |

## 4. Implementation workflow

| Step | Description |
| --- | --- |
| 01. Job Description Collection | Collect and document English job descriptions. |
| 02. CV Collection | Collect and document synthetic English CVs. |
| 03. Data Preprocessing | Clean text, assign document IDs, record quality and privacy flags, and build the corpus manifest. |
| 04. Data Splitting | Create train, development, model-test and workflow-test splits; check duplicate groups and prepare evaluation references. |
| 05. Chunking | Implement fixed-size and section-based chunking. |
| 06. RAG Retrieval | Generate embeddings and build dense, lexical and hybrid retrieval pipelines. |
| 07. Retrieval Evaluation | Compare retrieval configurations and select runtime settings using development data. |
| 08. Baseline LLM | Generate structured outputs from full supplied documents without ranked retrieval or agents; validate citations and handle failures with retries and checkpoints. |
| 09. Final Validation | Verify existing artifacts and consolidate experimental records. |

The numbered notebooks are available in [`notebooks/`](notebooks/). The selected runtime retrieval configuration uses fixed-size dense retrieval restricted to the current CV and job description. Corpus-wide retrieval is used for research comparisons, not for exposing other candidates' documents to a user.

## 5. Repository structure

```text
AI-Job-Application-Agent/
├── data/                  # Datasets, manifest, splits, chunks and evaluation inputs
├── notebooks/             # Numbered implementation and evaluation notebooks
├── prompts/               # Version-controlled LLM prompts
├── results/               # Saved experiment artifacts and reports
├── src/
│   ├── data_processing/   # Data preparation modules
│   ├── rag/               # Chunking and retrieval modules
│   └── schemas/           # Structured outputs and validation
├── DATA_LICENSES.md
├── requirements.txt
└── README.md
```

## 6. Running the notebooks

- To inspect completed experiments, use the saved notebook outputs and artifacts in [`results/`](results/). There is no need to rerun data collection, embedding generation or API experiments.
- To verify the restored project, open [`09_Final_Validation.ipynb`](notebooks/09_Final_Validation.ipynb) and execute its cells in order. This notebook works with existing artifacts without loading model weights or calling an API.
- To reproduce experiments from scratch, run the numbered notebooks in order, following their setup and checkpoint instructions. New annotation and baseline generation requests require API credentials; rebuilding the full corpus indexes can be computationally expensive.

The end-to-end application launch instructions will be documented once the remaining components are integrated.

## 7. Data handling and safety

- Keep held-out evaluation references separate from training and prompt tuning.
- Restrict runtime evidence to the documents supplied for the current application.
- Do not invent candidate qualifications, experience or citations.
- Review dataset privacy and redistribution rights before public release. Keep the repository and backup restricted until that review is complete.

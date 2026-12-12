# Person 1 — Consolidated Experimental Results

This is a results summary for the final team report, not a complete system evaluation or a handover document.

Validated checks: 194. Additional API requests: 0. Recomputed corpus embeddings: 0.

## Key results

| Section | Metric | Value | Source |
|---|---|---:|---|
| Corpus | Total documents | 109,989 | `data/corpus_manifest.csv` |
| Corpus | Job descriptions | 100,000 | `data/corpus_manifest.csv` |
| Corpus | Synthetic CVs | 9,989 | `data/corpus_manifest.csv` |
| Corpus | Source-reported 2026 share | 54.55% | `data/corpus_manifest.csv` |
| Corpus | Conservative 2026 share | 48.98% | `data/corpus_manifest.csv` |
| Corpus | Privacy-flagged documents | 8,412 | `data/corpus_manifest.csv` |
| Splits | Duplicate groups | 99,854 | `data/splits/document_split_assignments.csv` |
| Chunking | fixed_size | 469,373 | `results/chunking/chunking_report.json` |
| Chunking | section_based | 562,932 | `results/chunking/chunking_report.json` |
| Indexing | Total indexed chunks | 1,032,305 | `results/retrieval/full_corpus_index_statistics.csv` |
| Indexing | Reused embeddings | 208,821 | `results/retrieval/full_corpus_index_statistics.csv` |
| Indexing | Recorded embedding time | 32,629.43 | `results/retrieval/full_corpus_index_statistics.csv` |
| Retrieval | dev/current_pair/recall_at_5 | 100.00% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/current_pair/span_recall_at_5 | 100.00% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/current_pair/mrr_at_20 | 89.38% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/current_pair/ndcg_at_10 | 91.49% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/corpus_split/recall_at_5 | 33.33% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/corpus_split/span_recall_at_5 | 33.33% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/corpus_split/mrr_at_20 | 25.76% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | dev/corpus_split/ndcg_at_10 | 28.54% | `results/retrieval_evaluation/development_metrics.csv` |
| Retrieval | test/current_pair/recall_at_5 | 100.00% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/current_pair/span_recall_at_5 | 100.00% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/current_pair/mrr_at_20 | 81.60% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/current_pair/ndcg_at_10 | 86.32% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/corpus_split/recall_at_5 | 18.75% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/corpus_split/span_recall_at_5 | 18.75% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/corpus_split/mrr_at_20 | 14.53% | `results/retrieval_evaluation/test_metrics.csv` |
| Retrieval | test/corpus_split/ndcg_at_10 | 15.46% | `results/retrieval_evaluation/test_metrics.csv` |
| Baseline | test_cases | 40 | `results/baseline/baseline_report.json` |
| Baseline | valid_outputs | 39 | `results/baseline/baseline_report.json` |
| Baseline | failed_outputs | 1 | `results/baseline/baseline_report.json` |
| Baseline | route_accuracy | 92.50% | `results/baseline/baseline_report.json` |
| Baseline | route_accuracy_valid_outputs_only | 94.87% | `results/baseline/baseline_report.json` |
| Baseline | first_attempt_structural_acceptance | 72.50% | `results/baseline/baseline_report.json` |
| Baseline | final_structural_acceptance | 97.50% | `results/baseline/baseline_report.json` |
| Baseline | logged_test_total_tokens | 210,787 | `results/baseline/baseline_report.json` |
| Baseline | total_logged_test_api_latency_seconds | 254.08 | `results/baseline/baseline_report.json` |

## Interpretation

Runtime retrieval is fixed-size dense retrieval over only the current CV/JD. Corpus-wide section-based hybrid retrieval is a separate research configuration, frozen using development data. Held-out results are descriptive and must not be used to reselect the configuration.

The single-LLM baseline produced 39 valid outputs from 40 inputs. WF_039 was retained as a failure: the diagnostic route was out_of_scope, but the disclaimer was empty. End-to-end routing accuracy counts that failure. Semantic evaluation remains pending.

## Limitations

- Source-reported dates and conservative date-flag screening are not independent date verification.
- Privacy detection is heuristic; public redistribution and repository history require separate review.
- Duplicate grouping is approximate; split checks do not prove absence of every semantic duplicate.
- Retrieval references are AI-annotated and exact-span checked; optional human reference review was deferred.
- Current-pair retrieval and corpus-wide research retrieval have different candidate pools; the corpus winner is not used for runtime candidate matching.
- The baseline used full supplied documents without ranked retrieval or agents. It retained one structural failure (WF_039).
- Baseline request format, output budgets and repair instructions changed during test execution; do not interpret first/final acceptance as a controlled causal ablation.
- The baseline routing and exact-citation checks do not establish semantic correctness or requirement coverage.
- Logged API usage omits requests without returned usage; billed costs have not been independently verified.
- The existing Notebook 08 includes recovery cells; this audit uses committed result artifacts rather than re-running that notebook.
- Raw rankings and full index caches are not required for this audit; local availability is recorded, not full index revalidation.

## Remaining full-project work

- Small-model PEFT training and held-out comparison with the same base model and a large prompted API model; manually review a sample of training labels.
- Three-role orchestration, computation and artifact tools, verifier and bounded revision, trace logging.
- Final semantic evaluation on all 40 workflow cases, LLM judge rubric, 15 human-graded outputs and agreement.
- Controlled no-RAG, no-verifier and base-versus-tuned ablations; adversarial testing and safety checks; live demo.
- Final integrated report and presentation after the team finishes.

## Figures and supporting evidence

See `existing_figure_inventory.csv`, `artifact_inventory.csv`, `report_metrics.csv` and the three new PNG figures in this directory.

# Redrob Ranker - Senior AI Engineer Candidate Discovery

Redrob Ranker selects the top 100 candidates from a 100,000-profile pool for the
Redrob Senior AI Engineer job description. The system is designed to behave like
a careful recruiter: it reads career evidence, role fit, seniority, skill depth,
location, and availability instead of rewarding keyword stuffing.

The challenge sample submission intentionally ranks candidates by AI-keyword
count. This repository is built to avoid that failure mode: an off-role profile
with a long AI buzzword list should not outrank a genuine ML/retrieval engineer.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python audit_submission.py
```

On macOS/Linux, use `source .venv/bin/activate` instead of the Windows
activation command.

Run the full ranking pipeline:

```bash
python rank.py \
  --candidates /path/to/candidates.jsonl \
  --out ./submission.csv
```

The submitted ranked output is also provided as `submission.xlsx`.

Optional one-time artifact rebuild:

```bash
python precompute_embeddings.py \
  --candidates /path/to/candidates.jsonl \
  --artifacts ./artifacts
```

Validate with the official challenge validator:

```bash
python /path/to/validate_submission.py submission.csv
```

## System Architecture

```mermaid
flowchart TB
  subgraph Inputs
    JD[Job description config]
    Profiles[Candidate profiles JSONL]
    Artifacts[Precomputed artifacts]
  end

  subgraph Preprocessing
    Loader[ranker/loader.py]
    Text[ranker/text.py]
    Config[ranker/config.py]
  end

  subgraph Retrieval
    Dense[BGE dense embeddings]
    Sparse[BM25 lexical retrieval]
    Fusion[Reciprocal Rank Fusion]
  end

  subgraph Scoring
    Fit[Structured fit score]
    Behavior[Behavioral availability]
    Risk[Disqualifiers and honeypot checks]
  end

  subgraph Reranking
    Shortlist[High-recall shortlist]
    CE[MiniLM cross-encoder]
  end

  subgraph Outputs
    Pipeline[ranker/pipeline.py]
    Reasoning[Evidence-backed reasoning]
    CSV[submission.csv]
    App[Streamlit review app]
    Audit[audit_submission.py]
  end

  JD --> Config
  Profiles --> Loader --> Text
  Artifacts --> Dense
  Text --> Dense
  Text --> Sparse
  Config --> Fit
  Dense --> Fusion
  Sparse --> Fusion
  Fusion --> Fit
  Fit --> Behavior --> Risk --> Shortlist --> CE --> Pipeline
  Pipeline --> Reasoning
  Pipeline --> CSV
  Reasoning --> CSV
  CSV --> App
  CSV --> Audit
  Artifacts --> Audit
```

## End-to-End Workflow

```mermaid
flowchart LR
  A[Candidate JSONL + JD config] --> B[Build candidate documents]
  B --> C[Load precomputed embeddings]
  C --> D[Dense + BM25 retrieval]
  D --> E[RRF fusion]
  E --> F[Structured fit scoring]
  F --> G[Behavior and risk controls]
  G --> H[Cross-encoder shortlist rerank]
  H --> I[Top-100 ranked candidates]
  I --> J[Reasoning column]
  J --> K[submission.csv]
  K --> L[Local audit]
```

## Ranking Method

The ranker combines retrieval, structured scoring, risk controls, and shortlist
reranking:

```text
base_fit =
    semantic_retrieval
  + role_fit
  + career_evidence
  + experience_fit
  + skill_genuineness
  + location_fit
  + education_signal

final_score =
    base_fit
  * keyword_stuffer_penalty
  * disqualifier_penalty
  * behavioral_multiplier
```

The most important design choices are:

- Hybrid retrieval: BGE dense embeddings capture meaning, while BM25 preserves
  exact discriminative terms such as FAISS, NDCG, ranking, recommendation, and
  learning-to-rank.
- Structured fit: role, career evidence, experience, skills, location, and
  education are scored separately so the final ranking is inspectable.
- Risk controls: disqualifiers, keyword-stuffer checks, and honeypot detection
  reduce false positives from suspicious or off-role profiles.
- Shortlist reranking: the cross-encoder is used only on a shortlist, keeping
  the full ranking step CPU-friendly.
- Grounded explanations: `reasoning.py` writes the reasoning column only from
  recorded scoring facts.

## Evaluation Summary

Self-evaluation uses a transparent expert-rubric proxy, not hidden leaderboard
labels. The numbers are useful for comparing components, not for claiming a
guaranteed challenge score.

| Variant | NDCG@10 | NDCG@50 | MAP | Composite | Honeypots@100 |
|---|---:|---:|---:|---:|---:|
| Dense only | 0.786 | 0.731 | 0.406 | 0.708 | 0 |
| Dense + BM25 | 0.786 | 0.746 | 0.414 | 0.714 | 0 |
| + structured rules | 0.953 | 0.940 | 0.754 | 0.917 | 0 |
| + behavioral | 0.963 | 0.951 | 0.740 | 0.923 | 0 |
| + cross-encoder | 1.000 | 0.929 | 0.715 | 0.936 | 0 |

Full report: [`eval_report.md`](eval_report.md).

Objective checks on the final top 100:

- 0 honeypots
- 0 keyword-stuffers
- 0 consulting-only profiles
- 0 off-domain/no-NLP profiles
- 0 research-only profiles
- 81/100 candidates in the 5-9 year band
- 89/100 candidates India-based

## Repository Layout

```text
rank.py                    ranking entrypoint; writes submission.csv
evaluate.py                ablation, proxy metrics, bootstrap CI
validate_offline.py        optional development validation with LLM labels
precompute_embeddings.py   offline embedding artifact builder
audit_submission.py        local pre-submit package audit
app.py                     Streamlit review and explainability app
submission.csv             final top-100 ranked output in CSV form
submission.xlsx            final top-100 ranked output in XLSX form
submission_metadata.yaml   challenge metadata
eval_report.md             evaluation report
docs/FINAL_AUDIT.md        final checklist and risk assessment

ranker/
  behavioral.py            availability and engagement multiplier
  config.py                JD weights, facets, vocabularies, assumptions
  disqualifiers.py         JD "do not want" penalties
  embeddings.py            dense and cross-encoder model utilities
  honeypot.py              impossible-profile checks
  loader.py                candidate loading
  pipeline.py              retrieval, scoring, reranking orchestration
  reasoning.py             grounded reasoning generation
  scoring.py               structured fit scoring
  sparse.py                BM25 and reciprocal rank fusion
  text.py                  candidate document construction

artifacts/
  candidate_ids.json
  jd_embedding.npy
  facet_embeddings.npy
  facet_names.json
  ce_model/
```

## Reproducibility Notes

- `rank.py` makes no network calls when `artifacts/` is present.
- If artifacts are missing, the ranker can encode candidates on the fly, but a
  full 100K run may exceed the challenge time budget.
- `validate_offline.py` is development-only and requires an Anthropic API key.
  It is not used by the ranking path.

## Streamlit Review App

```bash
streamlit run app.py
```

The app accepts a small JSONL/JSON candidate sample, runs the ranking pipeline
on CPU, shows score decomposition, and exports a ranked CSV. If no sample file
is bundled, the app starts in upload-only mode.

## Submission Audit

```bash
python audit_submission.py
```

The audit checks:

- required source and submission files
- `submission.csv` shape, rank order, score order, and reasoning coverage
- `submission.xlsx` workbook structure and row/header shape
- metadata template values
- required fast-path artifacts
- Git LFS configuration for large artifacts
- generated Python cache files
- important untracked files

## Troubleshooting

- If full-pool ranking is slow, rebuild the local embedding matrix with
  `python precompute_embeddings.py --candidates /path/to/candidates.jsonl`.
- If the cross-encoder cannot load, ranking falls back to the hybrid dense/BM25
  score and still writes a valid CSV.

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).

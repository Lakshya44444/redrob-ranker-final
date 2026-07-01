# Final Pre-Submission Audit

Date: 2026-07-01

## Executive Summary

The project is submission-ready from a repository/package perspective. Required
source files, metadata, `submission.csv`, and `submission.xlsx` are present, and
the local submission audit passes. The ranking architecture is credible for the
challenge constraints: hybrid dense/sparse retrieval, structured recruiter-style
scoring, conservative trap defenses, behavioral availability, and shortlist
cross-encoder reranking.

The main credibility risk is not code quality; it is evidence. Hidden
leaderboard performance cannot be proven from the repo, and the proxy evaluation
is partly circular because its rubric uses signals similar to the ranker. The
latest evaluation adds top-k stability checks to make the hand-tuned-weight risk
more measurable.

## Technical Audit

- Python syntax/bytecode compilation: passed.
- Local package audit: passed.
- Main entrypoint: `rank.py` cleanly loads candidates, artifacts, scores, and
  writes the required CSV schema.
- Module usage: all `ranker/` modules are used by either the ranking path,
  evaluation harness, app, or precomputation scripts.
- Dead code: no obvious unused modules found. Optional `validate_offline.py` is
  development-only by design.
- Maintainability: assumptions are centralized in `ranker/config.py`; scoring
  modules are readable and fact logging for explanations is consistent.
- Edge cases fixed during audit: Streamlit app no longer crashes when the
  bundled sample file is absent; CSV export now uses `csv.writer`.

## Machine Learning Audit

- Preprocessing: candidate text is compact and field-aware enough for CPU
  retrieval/reranking; full career text is preserved for lexical scans.
- Train/test separation: no supervised training is performed in the submitted
  ranker, so conventional train/test leakage is not applicable.
- Data leakage: no hosted LLM/API call is used during ranking. Precomputed
  embeddings are candidate/JD representations, not labels.
- Evaluation metrics: NDCG@10, NDCG@50, MAP, MRR, P@10, objective trap checks,
  offline-to-online correlation proxy, bootstrap intervals, and top-k stability
  checks are appropriate.
- Uncertainty: bootstrap confidence intervals are reported for proxy metrics.
- Conformal prediction: not implemented and should not be claimed; this is a
  deterministic ranking task, not calibrated prediction with coverage claims.
- Explainability: reasoning strings are generated from recorded score facts.
- Baselines: dense-only and dense+sparse ablations are fair enough for a local
  proxy comparison, but not a substitute for hidden labels.
- Limitations: proxy-label circularity and remaining top-10 sensitivity under
  weight perturbation are documented; avoid overstating leaderboard certainty.

## Product Audit

- First screen: Streamlit title and caption communicate the product value
  immediately: ranking a candidate sample for the Senior AI Engineer JD.
- Navigation: upload/sidebar + primary action is simple and understandable.
- Charts: app has metric cards/tables rather than complex charts; readability is
  acceptable for a compact sandbox.
- Recommendations: every row has reasoning and score decomposition.
- Purpose: features are focused on ranking, explanation, and CSV export.
- Remaining product gap: no deployed sandbox URL is present in metadata.

## Documentation Audit

- README includes setup, reproduction, architecture diagrams, ranking method,
  evaluation summary, sandbox usage, audit steps, and license.
- Metadata no longer contains template values.
- Deck/PDF is maintained outside the repository for manual portal upload.
- Evaluation report is present and appropriately caveated as proxy-based.
- Links are local or standard external references; no screenshots are required.

## Repository Audit

- `requirements.txt`: includes runtime and app dependencies only.
- `.gitignore`: excludes caches/data outputs while allowing `submission.csv`.
- `.gitattributes`: marks `submission.xlsx` as binary.
- `LICENSE`: present (MIT).
- Folder organization: clean and conventional for a small Python project.
- Reproducibility: the GitHub repo excludes the 153 MB candidate embedding
  matrix to avoid push/LFS friction; full 100K fast-path reproduction requires
  rebuilding it with `precompute_embeddings.py` or keeping the local artifact.
- Confidential files: no real secret found; API key in docs is an example only.


## Judge Audit

Likely criticisms:

- "Your evaluation is circular." True in part. Use the objective checks and
  independent-validation harness as the defense; do not claim proxy metrics are
  hidden leaderboard estimates.
- "Weights are hand-tuned." True. The added stability analysis shows CE blend
  changes are stable at the top, while broad weight changes preserve most of
  the top-100 but can move the top-10; this is now measured rather than hidden.
- "Honeypot rules may be reverse-engineered." Fair concern. The defense is that
  rules use internal contradictions, not candidate IDs or hidden labels.
- "Behavioral signals could dominate merit." The multiplier is bounded; it
  adjusts availability but does not fully override fit.
- "No public app link." Honest metadata says local Streamlit only. A deployed
  link would improve product polish.

## Final Submission Checklist

- [x] Required repo files present: README, ranker code, requirements, metadata,
      submission CSV, and submission XLSX.
- [x] Python syntax/compile checks pass.
- [x] `python audit_submission.py` passes.
- [x] `submission.csv` has 100 rows, unique IDs, contiguous ranks, non-increasing
      scores, and nonblank reasoning.
- [x] Fast-path artifacts present locally; the large embedding matrix is not
      committed to GitHub.
- [x] Presentation PDF is maintained outside the repository for portal upload.
- [x] App import/server startup verified; full browser interaction not tested.
- [x] Evaluation report present and caveated.
- [x] README architecture diagrams match implementation.
- [x] Limitations are stated honestly.
- [x] License present.
- [x] No `__pycache__` directories left after cleanup.
- [x] Add/stage all submission-critical files.
- [x] Avoid committing the 153 MB embedding artifact to GitHub.
- [ ] Replace metadata repo/sandbox strings with final public URLs if available.
- [ ] Run the official `validate_submission.py` if the challenge validator is
      available locally.

## If This Does Not Win First Place

1. The hidden labels may disagree with the hand-built rubric.
   - Why it matters: the ranker is strongly optimized to a plausible reading of
     the JD, but the final metric uses hidden recruiter judgments.
   - Realistic improvement: run independent labeled validation on a larger
     stratified sample, tune only on a held-out subset, and add top-10 pairwise
     review for borderline candidates.

2. The submission may look less production-complete than competitors with a
   deployed app and richer governance story.
   - Why it matters: the core CSV is strong, but enterprise reviewers also care
     about auditability, fairness, deployment, and human workflow.
   - Realistic improvement: deploy the Streamlit sandbox, add a compact fairness
     and protected-attribute guardrail section, and include an audit-log export.

3. Top-10 ranking may still be sensitive to broad hand-weight changes.
   - Why it matters: judges may ask why `role=0.24` or `CE_BLEND=0.5` is the
     right value; the stability report shows CE blend is robust, but top-10
     membership can move under wider component-weight perturbations.
   - Realistic improvement: add independent labels for borderline top-20
     candidates, tune weights only on a held-out split, and report pairwise
     agreement with recruiter review.

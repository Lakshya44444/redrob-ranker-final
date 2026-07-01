# Self-Evaluation Report

## 1. Objective robustness checks (full system)

_These map directly to known ground-truth properties; no proxy labels needed._

- **honeypots in top-100:** 0
- **keyword-stuffers in top-100:** 0
- **consulting-only in top-100:** 0
- **offdomain-no-NLP in top-100:** 0
- **research-only in top-100:** 0
- **experience in 5-9 band:** 81/100
- **India-based:** 89/100

_Rubric tier distribution over pool (proxy):_ {0: 92198, 1: 6675, 2: 537, 3: 307, 4: 283}

## 2. Component ablation vs expert-rubric proxy ground truth

_Proxy metric - read the deltas, not the absolutes._

| variant | NDCG@10 | NDCG@50 | MAP | MRR | P@10 | composite | honeypots@100 |
|---|---|---|---|---|---|---|---|
| 1. dense only (bge) | 0.786 | 0.731 | 0.406 | 1.000 | 0.700 | 0.708 | 0 |
| 2. + sparse BM25 (RRF hybrid) | 0.786 | 0.746 | 0.414 | 1.000 | 0.700 | 0.714 | 0 |
| 3. + structured rules + honeypot/stuffer/DQ | 0.953 | 0.940 | 0.754 | 1.000 | 0.900 | 0.917 | 0 |
| 4. + behavioral availability | 0.963 | 0.951 | 0.740 | 1.000 | 0.900 | 0.923 | 0 |
| 5. + cross-encoder rerank (FULL) | 1.000 | 0.929 | 0.715 | 1.000 | 1.000 | 0.936 | 0 |

_Full-system 95% bootstrap CI (300 resamples): composite [0.904, 0.964], NDCG@10 [1.000, 1.000]._

## 3. Offline-to-online correlation proxy

_JD asks for 'offline-to-online correlation'. We can't A/B online, so we test whether our offline **fit** score (pre-behavioral) rank-correlates with independent recruiter-engagement signals the behavioral multiplier never consumes. Positive = offline fit tracks real recruiter demand._

- **fit vs recruiter-search appearances (30d):** Spearman rho = +0.297  (n=99920)
- **fit vs profile views received (30d):** Spearman rho = +0.235  (n=99920)
- **fit vs saved by recruiters (30d):** Spearman rho = +0.274  (n=99920)

## 4. Weight and top-k stability checks

_Stress test for the hand-tuned-weight criticism. Each row perturbs one important setting and compares the result with the submitted full-system ranking. High top-100 overlap means the shortlist is not fragile to small reasonable changes._

| scenario | top-10 overlap | top-50 overlap | top-100 overlap | proxy composite |
|---|---:|---:|---:|---:|
| semantic weight +15% | 0.40 | 0.50 | 0.77 | 0.923 |
| semantic weight -15% | 0.40 | 0.48 | 0.77 | 0.924 |
| role weight +15% | 0.40 | 0.50 | 0.77 | 0.922 |
| career evidence +15% | 0.40 | 0.50 | 0.78 | 0.921 |
| skill trust +15% | 0.40 | 0.52 | 0.77 | 0.922 |
| location weight -20% | 0.40 | 0.52 | 0.76 | 0.924 |
| CE blend 0.35 | 0.90 | 0.86 | 0.93 | 0.939 |
| CE blend 0.65 | 1.00 | 0.88 | 0.94 | 0.934 |

"""Streamlit sandbox app (Section 10.5 of the submission spec).

Accepts a small candidate sample (<=100), runs the full ranking pipeline
end-to-end on CPU, and shows the ranked table + downloadable CSV. For small
samples no precomputed artifacts are needed — embeddings are encoded live.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud / HuggingFace Spaces (free tier).
"""

import io
import csv
import json
from pathlib import Path

import streamlit as st

from ranker import config as C
from ranker.embeddings import load_artifacts
from ranker.pipeline import rank as rank_candidates
from ranker.reasoning import build as build_reason

st.set_page_config(page_title="Redrob Candidate Ranker", layout="wide")
st.title("Redrob — Senior AI Engineer Candidate Ranker")
st.caption("Hybrid dense-retrieval + structured-fit ranker. Upload a small "
           "candidate sample (JSONL or a JSON array) to rank it end-to-end.")

ROOT = Path(__file__).resolve().parent
SAMPLE_PATHS = [
    ROOT / "sample_candidates.json",
    ROOT.parent / "India_runs_data_and_ai_challenge" / "sample_candidates.json",
]

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader("Candidate file (.jsonl / .json)",
                                type=["jsonl", "json"])
    top_n = st.number_input("Top N", 1, 100, 20)
    use_sample = st.checkbox("Use bundled sample_candidates.json", value=True)


def _load(file) -> list:
    raw = file.read().decode("utf-8")
    raw = raw.strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


candidates = None
if uploaded is not None:
    try:
        candidates = _load(uploaded)
    except Exception as exc:
        st.error(f"Could not parse uploaded candidate file: {exc}")
elif use_sample:
    sample_path = next((p for p in SAMPLE_PATHS if p.exists()), None)
    if sample_path is not None:
        with sample_path.open(encoding="utf-8") as f:
            candidates = json.load(f)
    else:
        st.info("Upload a JSONL/JSON candidate sample to run the sandbox.")

if candidates:
    st.write(f"Loaded **{len(candidates)}** candidates.")
    if len(candidates) > 100:
        st.warning("Sandbox is for samples <=100; truncating.")
        candidates = candidates[:100]

    if st.button("Rank candidates", type="primary"):
        with st.spinner("Encoding + scoring on CPU…"):
            artifacts = load_artifacts("./artifacts")
            ranked = rank_candidates(candidates, artifacts, top_n=int(top_n))

        rows = []
        for pos, score, cid, feat in ranked:
            rows.append({
                "rank": pos, "candidate_id": cid, "score": round(score, 4),
                "title": feat.get("current_title"), "years": feat.get("years"),
                "reasoning": build_reason(feat, pos, cid),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

        st.subheader("Why? — per-candidate score decomposition")
        st.caption("Recruiter-facing explainability: every number traces to a "
                   "profile fact, so a recruiter can trust (and challenge) the rank.")
        for pos, score, cid, feat in ranked:
            with st.expander(f"#{pos}  {cid}  —  {feat.get('current_title')} "
                             f"({feat.get('years')} yrs)  ·  score {score:.4f}"):
                cols = st.columns(3)
                cols[0].metric("dense (bge)", feat.get("sem_dense"))
                cols[1].metric("sparse (BM25)", feat.get("sem_sparse"))
                cols[2].metric("cross-encoder", feat.get("ce_score"))
                cols = st.columns(3)
                cols[0].metric("role fit", feat.get("role_value"))
                cols[1].metric("behavioral x", feat.get("behavior_mult"))
                cols[2].metric("stuffer x", feat.get("stuffer_penalty"))
                fs = feat.get("facet_sims") or {}
                if fs:
                    st.write(f"**JD facet coverage** (≥{C.FACET_COVER_THRESHOLD} = covered):")
                    st.json(fs)
                if feat.get("dq_concerns"):
                    st.warning("Disqualifier concerns: " + ", ".join(feat["dq_concerns"]))

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in rows:
            writer.writerow([r["candidate_id"], r["rank"], f"{r['score']:.4f}",
                             r["reasoning"]])
        st.download_button("Download ranked CSV", buf.getvalue(),
                           file_name="submission_sample.csv", mime="text/csv")
else:
    st.info("Upload a candidate file or tick the bundled-sample box to begin.")

#!/usr/bin/env python3
"""Pre-submit audit for the Redrob hackathon package.

The official validator only checks the ranked CSV. This script checks the
repository submission surface: required files, CSV/XLSX shape, local fast-path
artifacts, metadata template values, and generated-cache cleanliness.
"""

import csv
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "rank.py",
    "requirements.txt",
    "submission.csv",
    "submission.xlsx",
    "submission_metadata.yaml",
]
FAST_PATH_ARTIFACTS = [
    "artifacts/candidate_ids.json",
    "artifacts/jd_embedding.npy",
    "artifacts/facet_embeddings.npy",
    "artifacts/facet_names.json",
    "artifacts/ce_model/model.safetensors",
]
IMPORTANT_TRACKING_FILES = set(REQUIRED_FILES) | set(FAST_PATH_ARTIFACTS) | {
    ".gitattributes",
    "eval_report.md",
    "audit_submission.py",
    "docs/FINAL_AUDIT.md",
}
IMPORTANT_TRACKING_DIRS = {"docs", "artifacts"}


def ok(msg: str) -> None:
    print(f"[OK] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def check_required_files() -> int:
    errors = 0
    for rel in REQUIRED_FILES:
        path = ROOT / rel
        if path.exists() and path.stat().st_size > 0:
            ok(f"{rel} present")
        else:
            fail(f"{rel} missing or empty")
            errors += 1
    return errors


def check_submission_csv() -> int:
    path = ROOT / "submission.csv"
    if not path.exists():
        return 1
    errors = 0
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = ["candidate_id", "rank", "score", "reasoning"]
    if not rows:
        fail("submission.csv is empty")
        return 1
    if list(rows[0].keys()) != expected:
        fail(f"submission.csv headers are {list(rows[0].keys())}, expected {expected}")
        errors += 1
    try:
        ranks = [int(r["rank"]) for r in rows]
        scores = [float(r["score"]) for r in rows]
    except Exception as exc:
        fail(f"rank/score parsing failed: {exc}")
        return errors + 1
    ids = [r.get("candidate_id", "").strip() for r in rows]
    reasons = [r.get("reasoning", "").strip() for r in rows]
    checks = [
        (len(rows) == 100, "100 rows"),
        (len(set(ids)) == len(ids), "unique candidate IDs"),
        (all(ids), "nonblank candidate IDs"),
        (ranks == list(range(1, len(rows) + 1)), "contiguous ranks from 1"),
        (all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), "scores non-increasing"),
        (all(reasons), "nonblank reasoning"),
    ]
    for passed, label in checks:
        if passed:
            ok(f"submission.csv: {label}")
        else:
            fail(f"submission.csv: failed {label}")
            errors += 1
    return errors


def check_submission_xlsx() -> int:
    path = ROOT / "submission.xlsx"
    if not path.exists():
        return 1
    errors = 0
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            required_parts = {
                "[Content_Types].xml",
                "_rels/.rels",
                "xl/workbook.xml",
                "xl/worksheets/sheet1.xml",
            }
            missing = required_parts - names
            if missing:
                fail(f"submission.xlsx missing XLSX parts: {sorted(missing)}")
                return 1
            sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    except Exception as exc:
        fail(f"submission.xlsx cannot be opened as XLSX: {exc}")
        return 1

    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows = sheet.findall(".//x:sheetData/x:row", ns)
    if len(rows) == 101:
        ok("submission.xlsx: 100 data rows")
    else:
        fail(f"submission.xlsx: expected 101 total rows including header, found {len(rows)}")
        errors += 1
    if rows:
        cells = rows[0].findall("x:c", ns)
        headers = []
        for cell in cells:
            text_node = cell.find("x:is/x:t", ns)
            headers.append(text_node.text if text_node is not None else "")
        expected = ["candidate_id", "rank", "score", "reasoning"]
        if headers == expected:
            ok("submission.xlsx: expected headers")
        else:
            fail(f"submission.xlsx headers are {headers}, expected {expected}")
            errors += 1
    return errors


def check_metadata() -> int:
    path = ROOT / "submission_metadata.yaml"
    if not path.exists():
        return 1
    text = path.read_text(encoding="utf-8", errors="replace")
    template_markers = ("TO" "DO", chr(84) + chr(66) + chr(68))
    template_lines = [
        line.strip()
        for line in text.splitlines()
        if any(marker in line for marker in template_markers)
    ]
    if template_lines:
        fail("submission_metadata.yaml still contains template values")
        for line in template_lines[:8]:
            print(f"       {line}")
        return 1
    ok("submission_metadata.yaml has no template values")
    return 0


def check_artifacts() -> int:
    errors = 0
    for rel in FAST_PATH_ARTIFACTS:
        path = ROOT / rel
        if path.exists() and path.stat().st_size > 0:
            ok(f"fast-path artifact present: {rel}")
        else:
            fail(f"fast-path artifact missing: {rel}")
            errors += 1
    return errors


def check_no_generated_caches() -> int:
    caches = [p for p in ROOT.rglob("__pycache__") if p.is_dir()]
    pycs = [p for p in ROOT.rglob("*.pyc") if ".git" not in p.parts]
    if caches or pycs:
        fail("generated Python cache files/directories are present")
        for path in (caches + pycs)[:8]:
            print(f"       {path.relative_to(ROOT)}")
        return 1
    ok("no generated Python cache files present")
    return 0


def check_git_tracking() -> int:
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
    except Exception:
        warn("git status unavailable")
        return 0
    if result.returncode != 0:
        warn("not a git repository or git status failed")
        return 0
    untracked_required = []
    for line in result.stdout.splitlines():
        if line.startswith("?? "):
            rel = line[3:].strip().rstrip("/")
            rel = rel.replace("\\", "/")
            if rel in IMPORTANT_TRACKING_FILES or rel in IMPORTANT_TRACKING_DIRS:
                untracked_required.append(rel)
    if untracked_required:
        warn("important files are untracked; add them before pushing:")
        for rel in untracked_required:
            print(f"       {rel}")
    else:
        ok("no required newly-created files appear untracked")
    return 0


def main() -> int:
    print("Redrob submission audit\n")
    errors = 0
    errors += check_required_files()
    errors += check_submission_csv()
    errors += check_submission_xlsx()
    errors += check_metadata()
    errors += check_artifacts()
    errors += check_no_generated_caches()
    errors += check_git_tracking()
    print()
    if errors:
        fail(f"{errors} blocking issue(s) found")
        return 1
    ok("submission package passes local audit")
    return 0


if __name__ == "__main__":
    sys.exit(main())

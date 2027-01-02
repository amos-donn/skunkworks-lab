"""Experiment 30 — OpenNeuro wide participant-table scan (metadata only).

For every dataset in the OpenNeuro catalog (see exp30_openneuro_catalog.py),
fetch participants.tsv from the public S3 bucket and record:
  rows, number of columns, columns (kept for datasets with >= 150 rows),
  columns that look like an intelligence total or full-scale IQ and how many
  rows have a non-empty value in each.
No subject IDs, no imaging data. Writes
experiments/results/exp30_openneuro_participants.json.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
ROOT = Path(__file__).resolve().parent.parent.parent
CAT = ROOT / "experiments" / "results" / "exp30_openneuro_catalog.json"
OUT = ROOT / "experiments" / "results" / "exp30_openneuro_participants.json"
UA = {"User-Agent": "skunkworks-lab/exp30-audit"}

IQ_RE = re.compile(
    r"(?:^|[^a-z])(?:iq|fsiq|raven|wasi|wais|wisc|kbit|kbit2|stanford|binet|toni|cattell|"
    r"intelligence|full[_-]?scale|fullscale|fluid|gf|gca|woodcock|shipley|"
    r"matrix|matrices|mental|nih[_-]?toolbox|cog(?:nition|nitive)?|neuropsych)(?:$|[^a-z])",
    re.IGNORECASE,
)
# Columns that are just "assessment done?" flags, not scores, in ds005752-style tables.
FLAG_COLS = {"kbit2_vas", "nih_toolbox", "mental_health_questions"}


def fetch(ds: str) -> dict:
    url = S3 + ds + "/participants.tsv"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        return {"id": ds, "participants_tsv": False, "error": f"HTTP {exc.code}"}
    except Exception as exc:  # noqa: BLE001
        return {"id": ds, "participants_tsv": False, "error": str(exc)[:80]}
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    except Exception as exc:  # noqa: BLE001
        return {"id": ds, "participants_tsv": True, "error": "csv " + str(exc)[:60], "bytes": len(raw)}
    cols = [c for c in (rows[0].keys() if rows else []) if c]
    matches = [c for c in cols if IQ_RE.search(c)]
    iq_counts = {}
    for c in matches:
        n = 0
        for row in rows:
            v = (row.get(c) or "").strip()
            if v and v.lower() not in ("n/a", "na", "nan", "none", "."):
                if c.lower() in FLAG_COLS:
                    # keep count of present values but mark as flag later
                    pass
                n += 1
        iq_counts[c] = n
    return {
        "id": ds,
        "participants_tsv": True,
        "n_rows": len(rows),
        "n_cols": len(cols),
        "columns": cols if len(rows) >= 150 else cols[:25],
        "columns_truncated": len(rows) < 150 and len(cols) > 25,
        "iq_like_columns": matches,
        "iq_like_present_counts": iq_counts,
        "bytes": len(raw),
    }


def main() -> None:
    t0 = time.time()
    cat = json.loads(CAT.read_text())
    datasets = cat["datasets"]
    ids = [d["id"] for d in datasets]
    print(f"scanning participants.tsv for {len(ids)} OpenNeuro datasets...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(fetch, ids))
    by_id = {d["id"]: d for d in datasets}
    out_rows = []
    for r in results:
        d = by_id.get(r["id"], {})
        rec = {
            "id": r["id"],
            "name": d.get("name"),
            "license": d.get("license"),
            "summary_tasks": d.get("tasks") or [],
            "summary_subjects": d.get("n_subjects_listed"),
            "modalities": d.get("modalities") or [],
            "size_bytes": d.get("size_bytes"),
            **{k: v for k, v in r.items() if k != "id"},
        }
        out_rows.append(rec)
    out_rows.sort(key=lambda x: x["id"])
    n_ok = sum(1 for r in out_rows if r.get("participants_tsv") and "n_rows" in r)
    ge200 = [r for r in out_rows if r.get("n_rows", 0) >= 200]
    iq_any = [r for r in out_rows if r.get("iq_like_columns")]
    iq_ge200 = [r for r in ge200 if r.get("iq_like_columns")]
    print(f"fetched {n_ok} participant tables in {time.time()-t0:.1f}s; rows>=200: {len(ge200)}; "
          f"any IQ-like column: {len(iq_any)}; rows>=200 & IQ-like: {len(iq_ge200)}")
    print("\n--- datasets with >=200 rows and an IQ-like column ---")
    for r in sorted(iq_ge200, key=lambda x: -x["n_rows"]):
        print(f"{r['id']} rows={r['n_rows']} summary_n={r['summary_subjects']} "
              f"tasks={len(r['summary_tasks'])} lic={str(r['license'])[:25]!r} "
              f"iq={r['iq_like_present_counts']} | {str(r['name'])[:55]}")
    print("\n--- datasets with >=200 rows, NO IQ-like participants.tsv column ---")
    for r in sorted(ge200, key=lambda x: -x["n_rows"]):
        if r.get("iq_like_columns"):
            continue
        print(f"{r['id']} rows={r['n_rows']} summary_n={r['summary_subjects']} "
              f"tasks={len(r['summary_tasks'])} lic={str(r['license'])[:20]!r} | {str(r['name'])[:55]}")
    print("\n--- datasets <200 rows with an IQ-like column ---")
    for r in sorted(iq_any, key=lambda x: -x["n_rows"]):
        if r["n_rows"] >= 200:
            continue
        print(f"{r['id']} rows={r['n_rows']} tasks={len(r['summary_tasks'])} "
              f"iq={r['iq_like_present_counts']} | {str(r['name'])[:55]}")
    out = {
        "experiment": "exp30_audit",
        "source": "OpenNeuro public S3 participants.tsv (metadata only, no imaging data)",
        "n_datasets": len(out_rows),
        "n_participants_tsv_fetched": n_ok,
        "n_rows_ge_200": len(ge200),
        "n_iq_like_any": len(iq_any),
        "n_rows_ge_200_iq_like": len(iq_ge200),
        "iq_regex": IQ_RE.pattern,
        "datasets": out_rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT, f"({OUT.stat().st_size} bytes) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

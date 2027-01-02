"""Experiment 30 — OpenNeuro catalog scan (metadata only, HTTP).

Stage A: pull every public OpenNeuro dataset from the public GraphQL API:
  id, name, license, task list, subject count, dataProcessed, modalities, size.
Stage B: for datasets with >= 2 tasks and >= 200 subjects, fetch the
  participants.tsv header + row count from the public S3 bucket and flag
  columns that look like an intelligence total or full-scale IQ.
Writes aggregate metadata only (no subject IDs, no image data) to
experiments/results/exp30_openneuro_catalog.json.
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

API = "https://openneuro.org/crn/graphql"
S3 = "https://s3.amazonaws.com/openneuro.org/"
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "experiments" / "results" / "exp30_openneuro_catalog.json"
UA = {"User-Agent": "skunkworks-lab/exp30-audit"}

IQ_RE = re.compile(
    r"(?:^|[^a-z])(?:iq|fsiq|raven|wasi|wais|wisc|kbit|stanford|binet|toni|cattell|"
    r"intelligence|full[_-]?scale|fullscale|fluid|gf|gca|woodcock|shipley|"
    r"matrix|matrices|mental|nih[_-]?toolbox|cog(?:nition|nitive)?)(?:$|[^a-z])",
    re.IGNORECASE,
)


GQL_ERRORS: list[str] = []


def gql(query: str, variables: dict | None = None) -> dict:
    data = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(API, data=data, headers={**UA, "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    for err in out.get("errors") or []:
        GQL_ERRORS.append((err.get("message") or str(err))[:160])
    return out.get("data") or {}


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_participants(ds: str) -> dict:
    """Fetch participants.tsv (metadata table, not imaging data)."""
    try:
        raw = http_get(S3 + ds + "/participants.tsv")
    except urllib.error.HTTPError as exc:
        return {"participants_tsv": False, "error": f"HTTP {exc.code}"}
    text = raw.decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    cols = list(rows[0].keys()) if rows else []
    matches = [c for c in cols if c and IQ_RE.search(c)]
    iq_present = {}
    for c in matches:
        n = 0
        for row in rows:
            v = (row.get(c) or "").strip()
            if v and v.lower() not in ("n/a", "na", "nan", "none", "."):
                try:
                    float(v)
                    n += 1
                except ValueError:
                    n += 1
        iq_present[c] = n
    return {
        "participants_tsv": True,
        "n_rows": len(rows),
        "n_cols": len(cols),
        "columns": cols,
        "iq_like_columns": matches,
        "iq_like_present_counts": iq_present,
        "bytes": len(raw),
    }


def main() -> None:
    t0 = time.time()
    catalog: list[dict] = []
    after = None
    while True:
        q = """query($after: String) {
          datasets(first: 100, after: $after) {
            pageInfo { hasNextPage endCursor }
            edges { node { id name latestSnapshot { tag description { Name License }
              summary { tasks dataProcessed modalities size totalFiles subjects } } } }
          }
        }"""
        d = gql(q, {"after": after}).get("datasets")
        if not d:
            print("page failed at after=", after, "errors so far:", GQL_ERRORS[-2:])
            break
        for e in d["edges"]:
            if not e or not e.get("node"):
                continue
            n = e["node"]
            if not n.get("latestSnapshot"):
                # snapshot metadata failed for this dataset; keep a minimal record
                catalog.append({
                    "id": n["id"], "name": n.get("name"), "license": "", "tag": None,
                    "tasks": [], "n_subjects_listed": 0, "dataProcessed": None,
                    "modalities": [], "size_bytes": None, "totalFiles": None,
                })
                continue
            snap = n.get("latestSnapshot") or {}
            desc = snap.get("description") or {}
            summ = snap.get("summary") or {}
            catalog.append({
                "id": n["id"],
                "name": desc.get("Name") or n.get("name"),
                "license": (desc.get("License") or "").strip(),
                "tag": snap.get("tag"),
                "tasks": summ.get("tasks") or [],
                "n_subjects_listed": len(summ.get("subjects") or []),
                "dataProcessed": summ.get("dataProcessed"),
                "modalities": summ.get("modalities") or [],
                "size_bytes": summ.get("size"),
                "totalFiles": summ.get("totalFiles"),
            })
        if not d["pageInfo"]["hasNextPage"]:
            break
        after = d["pageInfo"]["endCursor"]
    print(f"catalog datasets: {len(catalog)} in {time.time()-t0:.1f}s")

    def open_license(lic: str) -> bool:
        l = lic.lower()
        return any(k in l for k in ("cc0", "cc-by", "cc by", "attribution", "public domain", "pddl", "odc-by", "open"))

    # Shortlist: >= 2 tasks, >= 200 subjects (listed), MRI
    short = []
    for d in catalog:
        if len(d["tasks"]) < 2 or d["n_subjects_listed"] < 200:
            continue
        if "mri" not in [m.lower() for m in d["modalities"]]:
            continue
        short.append(d)
    print(f"shortlist (>=2 tasks, >=200 subjects, MRI): {len(short)}")
    for d in sorted(short, key=lambda x: x["id"]):
        print(f"  {d['id']} n={d['n_subjects_listed']} tasks={len(d['tasks'])} "
              f"proc={d['dataProcessed']} lic={d['license'][:40]!r} {d['name']}")

    print("fetching participants headers for shortlist...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda d: fetch_participants(d["id"]), short))
    by_id = {d["id"]: d for d in short}
    for d, r in zip(short, results):
        d["participants"] = r
        d["open_license"] = open_license(d["license"])
        if r.get("participants_tsv"):
            print(f"  {d['id']} rows={r['n_rows']} cols={r['n_cols']} iq_like={r['iq_like_columns']} "
                  f"counts={r['iq_like_present_counts']}")

    # Full catalog with only aggregate info; no subject IDs.
    out = {
        "experiment": "exp30_audit",
        "source": "OpenNeuro public GraphQL + S3 metadata (no image data)",
        "n_datasets": len(catalog),
        "gql_errors": GQL_ERRORS,
        "license_open_keywords": "cc0|cc-by|attribution|public domain|pddl|odc-by|open",
        "shortlist_rule": ">=2 tasks in snapshot summary, >=200 subjects listed, MRI modality",
        "n_shortlist": len(short),
        "n_shortlist_open_license": sum(1 for d in short if d["open_license"]),
        "datasets": catalog,
        "shortlist": [
            {k: v for k, v in d.items() if k not in ("tasks",)}
            | {"tasks": d["tasks"]}
            for d in short
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT, f"({OUT.stat().st_size} bytes) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

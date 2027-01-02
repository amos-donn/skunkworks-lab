"""Experiment 30 — OpenNeuro finalist checks (metadata only, HTTP).

For OpenNeuro datasets with >= 200 participants rows and >= 2 summary tasks
(plus a few special cases), fetch README / dataset_description / participants.json
and scan the S3 tree for phenotype tables whose names hint at an intelligence
total or IQ, and for a derivatives/fmriprep folder.
No subject IDs, no imaging data. Writes
experiments/results/exp30_openneuro_finalists.json.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ROOT = Path(__file__).resolve().parent.parent.parent
PART = ROOT / "experiments" / "results" / "exp30_openneuro_participants.json"
OUT = ROOT / "experiments" / "results" / "exp30_openneuro_finalists.json"
UA = {"User-Agent": "skunkworks-lab/exp30-audit"}

SKIP = {"ds007286", "ds005237", "ds004796", "ds000030", "ds003097", "ds002790", "ds002785"}
IQ_WORDS = re.compile(
    r"(?:^|[^a-z])(iq|fsiq|raven|wasi|wais|wisc|kbit|stanford[- ]binet|toni|cattell|"
    r"intelligence|full[- ]?scale|shipley|matrix reasoning)(?:$|[^a-z])",
    re.IGNORECASE,
)
FILE_WORDS = re.compile(
    r"(iq|raven|wasi|wais|wisc|kbit|cattell|intelligence|shipley|neuropsych|cognit|"
    r"matrix|wais|was i|penncnp| penn|cnb|behav)",
    re.IGNORECASE,
)


def get(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_text(url: str) -> str | None:
    try:
        return get(url).decode("utf-8", errors="replace")
    except urllib.error.HTTPError:
        return None
    except Exception:  # noqa: BLE001
        return None


def s3_list(prefix: str, delimiter: str | None = None, max_keys: int = 2000) -> list[tuple[str, str]]:
    """Return (kind, name) where kind P=prefix, K=key."""
    out: list[tuple[str, str]] = []
    token = None
    while True:
        url = S3 + "?list-type=2&prefix=" + urllib.parse.quote(prefix) + "&max-keys=1000"
        if delimiter:
            url += "&delimiter=" + urllib.parse.quote(delimiter)
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        try:
            x = ET.fromstring(get(url, timeout=60))
        except Exception:  # noqa: BLE001
            break
        for p in x.findall("s3:CommonPrefixes", NS):
            out.append(("P", p.find("s3:Prefix", NS).text))
        for c in x.findall("s3:Contents", NS):
            out.append(("K", c.find("s3:Key", NS).text))
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true" and len(out) < max_keys:
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def scan(ds: str) -> dict:
    readme = get_text(S3 + ds + "/README") or get_text(S3 + ds + "/README.md") or ""
    desc_txt = get_text(S3 + ds + "/dataset_description.json") or ""
    try:
        desc = json.loads(desc_txt)
    except Exception:  # noqa: BLE001
        desc = {}
    pj = get_text(S3 + ds + "/participants.json") or ""
    # README / description keyword hits with short snippets
    hits = []
    for line in readme.splitlines():
        if IQ_WORDS.search(line):
            hits.append(line.strip()[:180])
    hits = hits[:12]
    preproc_hits = []
    for line in readme.splitlines():
        if re.search(r"preprocess|derivative|fmriprep|mni|freesurfer|surface", line, re.IGNORECASE):
            preproc_hits.append(line.strip()[:160])
    preproc_hits = preproc_hits[:6]
    # S3 top level
    root = s3_list(ds + "/", delimiter="/")
    prefixes = [n for k, n in root if k == "P"]
    root_keys = [n for k, n in root if k == "K"]
    meta_dirs = []
    for p in prefixes:
        rel = p[len(ds) + 1:].strip("/")
        if re.search(r"pheno|behav|beh|cognit|neuropsych|assess|question|data|code|extra|sourcedata", rel, re.IGNORECASE):
            meta_dirs.append(rel)
    pheno_files: list[str] = []
    for rel in meta_dirs:
        for k, n in s3_list(ds + "/" + rel + "/", max_keys=1500):
            if k == "K" and n.lower().endswith((".tsv", ".csv", ".json", ".txt")):
                pheno_files.append(n[len(ds) + 1:])
    pheno_hits = sorted({f for f in pheno_files if FILE_WORDS.search(f) and "_events" not in f and "channels" not in f})
    all_pheno_tsv = sorted({f for f in pheno_files if f.lower().endswith((".tsv", ".csv")) and "_events" not in f and "channels" not in f})
    # derivatives
    der_prefixes = []
    if any(p == ds + "/derivatives/" for p in prefixes):
        der_prefixes = [n for k, n in s3_list(ds + "/derivatives/", delimiter="/") if k == "P"]
    has_fmriprep = any("/fmriprep/" in p for p in der_prefixes)
    # fMRIPrep outputs: list one level below fmriprep for space dirs / count data files cheaply
    fmriprep_info = {}
    if has_fmriprep:
        fpre = [n for k, n in s3_list(ds + "/derivatives/fmriprep/", delimiter="/") if k == "P"]
        fmriprep_info["top_prefixes"] = [p[len(ds) + 1:] for p in fpre[:20]]
    return {
        "id": ds,
        "license": desc.get("License"),
        "dataset_type": desc.get("DatasetType"),
        "root_prefixes": [p[len(ds) + 1:] for p in prefixes if not p[len(ds) + 1:].startswith("sub-")][:15],
        "n_sub_prefixes": sum(1 for p in prefixes if p[len(ds) + 1:].startswith("sub-")),
        "root_keys": [n[len(ds) + 1:] for n in root_keys][:25],
        "meta_dirs": meta_dirs,
        "pheno_iq_hits": pheno_hits[:30],
        "pheno_tsv_files": all_pheno_tsv[:30],
        "readme_iq_hits": hits,
        "readme_preproc_hits": preproc_hits,
        "participants_json_iq": bool(IQ_WORDS.search(pj)),
        "derivatives_prefixes": [p[len(ds) + 1:] for p in der_prefixes][:15],
        "has_fmriprep": has_fmriprep,
        "fmriprep_info": fmriprep_info,
    }


def main() -> None:
    t0 = time.time()
    part = json.loads(PART.read_text())
    rows = {r["id"]: r for r in part["datasets"] if r.get("n_rows", 0) >= 200}
    cand_ids = []
    for ds, r in rows.items():
        if ds in SKIP:
            continue
        if len(r.get("summary_tasks") or []) >= 2:
            cand_ids.append(ds)
    # special cases: KBIT in participants, 200+ rows, any task count
    for ds in ("ds006169", "ds009191", "ds004856"):
        if ds in rows and ds not in cand_ids:
            cand_ids.append(ds)
    cand_ids = sorted(set(cand_ids))
    print(f"finalist metadata scan for {len(cand_ids)} datasets...")
    results = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(scan, cand_ids):
            results[res["id"]] = res
    out = {
        "experiment": "exp30_audit",
        "source": "OpenNeuro public S3 metadata (no imaging data)",
        "skip": sorted(SKIP),
        "candidates": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for ds in cand_ids:
        r = results[ds]
        p = rows[ds]
        print(f"\n== {ds} {str(p['name'])[:60]} rows={p['n_rows']} ntask_summary={len(p['summary_tasks'])} lic={r['license']!r} fmriprep={r['has_fmriprep']}")
        print("   meta_dirs:", r["meta_dirs"], "derivs:", r["derivatives_prefixes"])
        if r["pheno_iq_hits"]:
            print("   PHENO IQ HITS:", r["pheno_iq_hits"])
        if r["pheno_tsv_files"]:
            print("   pheno tsv:", r["pheno_tsv_files"][:12])
        if r["readme_iq_hits"]:
            print("   README IQ:", r["readme_iq_hits"][:4])
        if r["readme_preproc_hits"]:
            print("   README preproc:", r["readme_preproc_hits"][:3])
    print(f"\nwrote {OUT} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

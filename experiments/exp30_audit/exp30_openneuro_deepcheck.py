"""Experiment 30 — OpenNeuro finalist deep check (metadata only, HTTP).

For the near-miss / candidate OpenNeuro datasets, count from the public S3
bucket:
  - raw BOLD subjects and raw events subjects per task
  - subjects with >= 2 tasks that have both BOLD and events
  - fMRIPrep-style derivatives (MNI preproc BOLD / fsaverage5 gifti / confounds)
    per task and subjects with >= 2 usable tasks, with and without events
  - target columns in participants.tsv or phenotype tables (non-empty count)
  - dataset total size and a lean download size estimate (gifti + confounds +
    raw events + participants.tsv) where relevant
No subject IDs and no image data are written. Saves aggregate counts to
experiments/results/exp30_openneuro_deepcheck.json.
"""
from __future__ import annotations

import collections
import csv
import io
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
CAT = ROOT / "experiments" / "results" / "exp30_openneuro_catalog.json"
PART = ROOT / "experiments" / "results" / "exp30_openneuro_participants.json"
OUT = ROOT / "experiments" / "results" / "exp30_openneuro_deepcheck.json"
UA = {"User-Agent": "skunkworks-lab/exp30-audit"}


def get(url: str, timeout: int = 60) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def get_text(url: str) -> str | None:
    try:
        return get(url).decode("utf-8-sig", errors="replace")
    except Exception:  # noqa: BLE001
        return None


def s3_keys(prefix: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    token = None
    while True:
        url = S3 + "?list-type=2&prefix=" + urllib.parse.quote(prefix) + "&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        try:
            x = ET.fromstring(get(url, timeout=90))
        except Exception:  # noqa: BLE001
            break
        for c in x.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true":
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def read_tsv(url: str) -> list[dict] | None:
    t = get_text(url)
    if t is None:
        return None
    try:
        return list(csv.DictReader(io.StringIO(t), delimiter="\t"))
    except Exception:  # noqa: BLE001
        return None


def present(rows: list[dict], col: str) -> int:
    n = 0
    for r in rows:
        v = (r.get(col) or "").strip()
        if v and v.lower() not in ("na", "n/a", "nan", "none", "."):
            n += 1
    return n


def analyze(ds: str) -> dict:
    keys = s3_keys(ds + "/")
    raw_bold = collections.defaultdict(set)
    raw_ev = collections.defaultdict(set)
    der_mni = collections.defaultdict(set)
    der_gifti = collections.defaultdict(set)
    der_conf = collections.defaultdict(set)
    gifti_sizes = 0
    conf_sizes = 0
    event_sizes = 0
    mni_sizes = 0
    fmriprep_like = []
    for k, s in keys:
        m = re.search(r"/(sub-[^/]+)/", k)
        if not m:
            continue
        sub = m.group(1)
        fn = k.split("/")[-1]
        tk = re.findall(r"task-([A-Za-z0-9]+)", fn)
        if k.startswith(ds + "/derivatives/"):
            if "/fmriprep" in k and fn.endswith("_events.tsv") is False:
                pass
            if "/fmriprep" in k:
                if fn.endswith("_desc-preproc_bold.nii.gz") and "space-MNI" in fn and tk:
                    for t in tk:
                        der_mni[t].add(sub)
                    mni_sizes += s
                if fn.endswith("desc-confounds_regressors.tsv") and tk:
                    for t in tk:
                        der_conf[t].add(sub)
                    conf_sizes += s
                if fn.endswith("space-fsaverage5_hemi-R.func.gii") and tk:
                    for t in tk:
                        der_gifti[t].add(sub)
                    gifti_sizes += s
                if fn.endswith("space-fsaverage5_hemi-L.func.gii") and tk:
                    gifti_sizes += s
        else:
            if fn.endswith("_bold.nii.gz") and tk:
                for t in tk:
                    raw_bold[t].add(sub)
            elif fn.endswith("_events.tsv") and tk:
                for t in tk:
                    raw_ev[t].add(sub)
                event_sizes += s
        for q in re.findall(r"derivatives/([^/]+)/", k):
            fmriprep_like.append(q)
    deriv_dirs = sorted(set(fmriprep_like))
    raw_tasks = sorted(set(raw_bold) | set(raw_ev))
    raw_ge2_ev = 0
    subs_raw = set().union(*raw_bold.values()) if raw_bold else set()
    for s in subs_raw:
        n = sum(1 for t in raw_tasks if s in raw_bold.get(t, set()) and s in raw_ev.get(t, set()))
        if n >= 2:
            raw_ge2_ev += 1
    usable = {}
    for t in sorted(set(der_mni) | set(der_gifti) | set(der_conf)):
        bold = der_mni.get(t, set()) | der_gifti.get(t, set())
        usable[t] = bold & der_conf.get(t, set())
    usable_ge2 = 0
    usable_ge2_ev = 0
    all_der_subs = set().union(*usable.values()) if usable else set()
    for s in all_der_subs:
        ts = {t for t in usable if s in usable[t]}
        if len(ts) >= 2:
            usable_ge2 += 1
            if sum(1 for t in ts if s in raw_ev.get(t, set())) >= 2:
                usable_ge2_ev += 1
    return {
        "raw_bold_subjects": {t: len(v) for t, v in sorted(raw_bold.items())},
        "raw_events_subjects": {t: len(v) for t, v in sorted(raw_ev.items())},
        "raw_subjects_ge2_tasks_with_events": raw_ge2_ev,
        "derivatives_dirs": deriv_dirs,
        "deriv_mni_subjects": {t: len(v) for t, v in sorted(der_mni.items())},
        "deriv_gifti_subjects": {t: len(v) for t, v in sorted(der_gifti.items())},
        "deriv_confounds_subjects": {t: len(v) for t, v in sorted(der_conf.items())},
        "deriv_usable_subjects": {t: len(v) for t, v in sorted(usable.items())},
        "deriv_subjects_ge2_usable_tasks": usable_ge2,
        "deriv_subjects_ge2_usable_tasks_with_events": usable_ge2_ev,
        "sizes_gb": {
            "gifti": round(gifti_sizes / 1e9, 2),
            "confounds": round(conf_sizes / 1e9, 2),
            "raw_events": round(event_sizes / 1e9, 3),
            "mni_preproc_bold": round(mni_sizes / 1e9, 2),
        },
        "_internal": {"raw_bold": raw_bold, "raw_ev": raw_ev, "usable": usable},
    }


def main() -> None:
    t0 = time.time()
    cat = {d["id"]: d for d in json.loads(CAT.read_text())["datasets"]}
    part = {d["id"]: d for d in json.loads(PART.read_text())["datasets"]}
    targets = {
        "ds002785": {  # AOMIC-PIOP1 (on skip list by name; counts for the note)
            "phenotype": [("participants.tsv", "raven_score")],
        },
        "ds003604": {
            "phenotype": [
                ("phenotype/kbit.tsv", "KBIT_Nonverbal_StS"),
                ("phenotype/ses-5/kbit.tsv", "KBIT_Nonverbal_StS"),
                ("phenotype/ses-7/kbit.tsv", "KBIT_Nonverbal_StS"),
                ("phenotype/ses-9/kbit.tsv", "KBIT_Nonverbal_StS"),
            ],
        },
        "ds007111": {
            "phenotype": [
                ("derivatives/phenotype/participants.tsv", "KBIT.composite"),
                ("derivatives/phenotype/participants.tsv", "KBIT.matrices"),
            ],
        },
        "ds006169": {"phenotype": [("participants.tsv", "kbit2_standard")]},
        "ds006148": {"phenotype": [("QNLD_cognitive_scores_logfile.csv", "WTAR_score")]},
    }
    out = {}
    for ds, cfg in targets.items():
        print("analyzing", ds, "...", flush=True)
        a = analyze(ds)
        sets = a.pop("_internal")
        tgt = {}
        tgt_sets: dict[str, set] = {}
        for rel, col in cfg["phenotype"]:
            if rel.endswith(".csv"):
                t = get_text(S3 + ds + "/" + rel)
                rows = list(csv.DictReader(io.StringIO(t))) if t else []
                idcol = "ID"
            else:
                rows = read_tsv(S3 + ds + "/" + rel) or []
                idcol = "participant_id"
            tgt[f"{rel}:{col}"] = present(rows, col) if rows else None
            s = set()
            for r in rows:
                v = (r.get(col) or "").strip()
                if not v or v.lower() in ("na", "n/a", "nan", "none", "."):
                    continue
                pid = (r.get(idcol) or "").strip()
                if not pid:
                    continue
                s.add(pid if pid.startswith("sub-") else "sub-" + pid)
            tgt_sets[f"{rel}:{col}"] = s
        # overlap of target with usable-derivative/raw-task gate sets (counts only)
        usable = sets["usable"]
        raw_ev = sets["raw_ev"]
        raw_bold = sets["raw_bold"]
        ge2_subj = set()
        ge2_ev_subj = set()
        for sub in set().union(*usable.values()) if usable else set():
            ts = {t for t in usable if sub in usable[t]}
            if len(ts) >= 2:
                ge2_subj.add(sub)
                if sum(1 for t in ts if sub in raw_ev.get(t, set())) >= 2:
                    ge2_ev_subj.add(sub)
        raw_ge2_ev = set()
        for sub in set().union(*raw_bold.values()) if raw_bold else set():
            n = sum(1 for t in raw_bold if sub in raw_bold[t] and sub in raw_ev.get(t, set()))
            if n >= 2:
                raw_ge2_ev.add(sub)
        overlaps = {}
        for k, s in tgt_sets.items():
            overlaps[k] = {
                "target_n": len(s),
                "target_and_deriv_ge2": len(s & ge2_subj),
                "target_and_deriv_ge2_with_events": len(s & ge2_ev_subj),
                "target_and_raw_ge2_with_events": len(s & raw_ge2_ev),
            }
        p = part.get(ds, {})
        c = cat.get(ds, {})
        out[ds] = {
            "name": c.get("name"),
            "license": c.get("license"),
            "n_rows": p.get("n_rows"),
            "summary_subjects": c.get("n_subjects_listed"),
            "summary_tasks": c.get("tasks"),
            "size_gb": round((c.get("size_bytes") or 0) / 1e9, 2),
            "target_present": tgt,
            "target_overlaps": overlaps,
            **a,
        }
        print(json.dumps(out[ds], indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"experiment": "exp30_audit", "datasets": out}, indent=2))
    print("wrote", OUT, f"in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

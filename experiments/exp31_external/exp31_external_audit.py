"""Experiment 31 audit: ds002785 (AOMIC-PIOP1) metadata gate and cheapest task pair.

Reads only public metadata from the OpenNeuro S3 bucket (participants.tsv and
key listings). No image data is downloaded. For each non-rest task it records
the count of subjects with gifti L+R + confounds + events, the per-task
download size, and for every task pair the overlap with a Raven score and the
download size. Aggregate counts only; no subject IDs are written.

Writes experiments/results/exp31_external_audit.json.
"""
from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
DS = "ds002785"
TASKS = ["anticipation", "emomatching", "faces", "gstroop", "workingmemory"]
REST = "restingstate"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "experiments" / "results" / "exp31_external_audit.json"
UA = {"User-Agent": "skunkworks-lab/exp31"}


def fetch(url: str, timeout: int = 90) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def s3_list(prefix: str) -> list[tuple[str, int]]:
    out = []
    token = None
    while True:
        url = S3 + "?list-type=2&prefix=" + urllib.parse.quote(prefix) + "&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        x = ET.fromstring(fetch(url, timeout=90))
        for c in x.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true":
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def num(v: str):
    try:
        x = float(v)
        return x if x == x else None
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    p = fetch(S3 + DS + "/participants.tsv").decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(p), delimiter="\t"))
    part = {}
    for r in rows:
        pid = (r.get("participant_id") or "").strip()
        raven = num(r.get("raven_score", ""))
        age = num(r.get("age", ""))
        sx = str(r.get("sex", "")).strip().lower()
        sex = 1 if sx in ("m", "male", "1") else (0 if sx in ("f", "female", "0") else None)
        part[pid] = {"raven": raven, "age": age, "sex": sex}
    raven_subj = {s for s, v in part.items() if v["raven"] is not None}
    demo_raven = {s for s, v in part.items() if v["raven"] is not None and v["age"] is not None and v["sex"] is not None}

    keys = s3_list(DS + "/")
    # subject -> task -> dict(l, r, conf, events) sizes
    have: dict[str, dict[str, dict[str, int]]] = {}
    for k, size in keys:
        m = re.match(rf"^{DS}/(sub-[^/]+)/func/([^/]+)$", k)
        if m:
            sub, fn = m.groups()
            mt = re.search(r"_task-([A-Za-z0-9]+)_", fn)
            if mt and fn.endswith("_events.tsv"):
                t = mt.group(1)
                have.setdefault(sub, {}).setdefault(t, {})["events"] = size
            continue
        m = re.match(rf"^{DS}/derivatives/fmriprep/(sub-[^/]+)/func/([^/]+)$", k)
        if m:
            sub, fn = m.groups()
            mt = re.search(r"_task-([A-Za-z0-9]+)_", fn)
            if not mt:
                continue
            t = mt.group(1)
            if fn.endswith("_space-fsaverage5_hemi-L.func.gii"):
                have.setdefault(sub, {}).setdefault(t, {})["gifti_l"] = size
            elif fn.endswith("_space-fsaverage5_hemi-R.func.gii"):
                have.setdefault(sub, {}).setdefault(t, {})["gifti_r"] = size
            elif fn.endswith("_desc-confounds_regressors.tsv"):
                have.setdefault(sub, {}).setdefault(t, {})["confounds"] = size

    def usable(sub: str, task: str) -> bool:
        d = have.get(sub, {}).get(task, {})
        return all(d.get(x) for x in ("gifti_l", "gifti_r", "confounds", "events"))

    def cost(sub: str, task: str) -> int:
        d = have.get(sub, {}).get(task, {})
        return sum(int(d.get(x, 0)) for x in ("gifti_l", "gifti_r", "confounds", "events"))

    subjects = sorted(part)
    per_task = {}
    for t in TASKS + [REST]:
        n_usable = sum(1 for s in subjects if usable(s, t))
        n_usable_r = sum(1 for s in subjects if usable(s, t) and s in raven_subj)
        n_usable_dr = sum(1 for s in subjects if usable(s, t) and s in demo_raven)
        n_events = sum(1 for s in subjects if have.get(s, {}).get(t, {}).get("events"))
        n_gifti = sum(1 for s in subjects if have.get(s, {}).get(t, {}).get("gifti_l") and have.get(s, {}).get(t, {}).get("gifti_r"))
        n_conf = sum(1 for s in subjects if have.get(s, {}).get(t, {}).get("confounds"))
        all_bytes = sum(cost(s, t) for s in subjects)
        r_bytes = sum(cost(s, t) for s in subjects if s in raven_subj)
        per_task[t] = {
            "subjects_gifti_both": n_gifti,
            "subjects_confounds": n_conf,
            "subjects_events": n_events,
            "subjects_usable_all4": n_usable,
            "subjects_usable_with_raven": n_usable_r,
            "subjects_usable_with_raven_demo": n_usable_dr,
            "download_gb_all_subjects": round(all_bytes / 1e9, 3),
            "download_gb_with_raven": round(r_bytes / 1e9, 3),
        }

    gate_subjects = [
        s for s in subjects
        if s in raven_subj and sum(1 for t in TASKS if usable(s, t)) >= 2
    ]
    pairs = {}
    for i, a in enumerate(TASKS):
        for b in TASKS[i + 1:]:
            subs = [s for s in subjects if s in raven_subj and usable(s, a) and usable(s, b)]
            subs_cov = [s for s in subs if s in demo_raven]
            gb = sum(cost(s, a) + cost(s, b) for s in subs) / 1e9
            pairs[f"{a}+{b}"] = {
                "n_with_raven_and_both_tasks": len(subs),
                "n_with_raven_demo_and_both_tasks": len(subs_cov),
                "download_gb": round(gb, 3),
                "clears_gate": bool(len(subs) >= 200),
            }
    eligible_pairs = {k: v for k, v in pairs.items() if v["clears_gate"]}
    best = min(eligible_pairs, key=lambda k: eligible_pairs[k]["download_gb"]) if eligible_pairs else None
    all_gb = sum(cost(s, t) for s in subjects for t in TASKS if s in raven_subj) / 1e9

    out = {
        "experiment": "exp31_audit",
        "dataset": DS,
        "name": "AOMIC-PIOP1",
        "license": "CC0",
        "target": "raven_score",
        "n_participants_rows": len(rows),
        "n_with_raven": len(raven_subj),
        "n_with_raven_demo": len(demo_raven),
        "n_gate_subjects_ge2_usable_tasks_events_and_raven": len(gate_subjects),
        "gate_pass": bool(len(gate_subjects) >= 200),
        "rest_note": "rest is excluded from this task-only test",
        "per_task": per_task,
        "pairs": pairs,
        "cheapest_gate_pair": best,
        "cheapest_gate_pair_download_gb": eligible_pairs[best]["download_gb"] if best else None,
        "cheapest_gate_pair_n": eligible_pairs[best]["n_with_raven_and_both_tasks"] if best else None,
        "cheapest_gate_pair_n_complete_covariates": eligible_pairs[best]["n_with_raven_demo_and_both_tasks"] if best else None,
        "all_five_tasks_download_gb_with_raven": round(all_gb, 3),
        "notes": "Sizes are S3 object sums for fsaverage5 gifti L+R + confounds TSV + raw events TSV. Gate requires Raven + 2 usable task runs with events; age/sex completeness is reported separately (missing covariates handled by the pre-specified HCP-mean covariate rule). No image data downloaded.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("pairs",)}, indent=2))
    for k in sorted(pairs, key=lambda x: (not pairs[x]["clears_gate"], pairs[x]["download_gb"])):
        print("PAIR", k, pairs[k])


if __name__ == "__main__":
    main()

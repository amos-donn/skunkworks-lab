"""Experiment 29 gate audit of ds003097 (AOMIC-ID1000) via OpenNeuro S3 listing.

HTTP only; no BOLD download. Counts, per task, subjects that have usable
fMRIPrep derivatives (fsaverage5 hemi-L + hemi-R .func.gii and
desc-confounds_regressors.tsv), and counts subjects with >= 2 usable tasks.
Checks the exp29 kill rule gate: >= 700 subjects with >= 2 usable tasks.
Writes experiments/results/exp29_external_audit.json (aggregate counts only,
no subject IDs).
"""
from __future__ import annotations

import collections
import csv
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
DS = "ds003097"
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "experiments" / "results" / "exp29_external_audit.json"
GATE_MIN_SUBJECTS = 700
GATE_MIN_TASKS = 2


def get(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp29"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def all_keys(prefix: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    token = None
    while True:
        url = S3 + "?list-type=2&prefix=" + urllib.parse.quote(prefix) + "&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        x = ET.fromstring(get(url))
        for c in x.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true":
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def main() -> None:
    keys = all_keys(f"{DS}/derivatives/fmriprep/sub-")
    per_task: dict[str, dict[str, set]] = collections.defaultdict(
        lambda: {"gifti_both": set(), "confounds": set(), "both": set()}
    )
    sub_tasks: dict[str, set] = collections.defaultdict(set)
    subs_with_any_func = set()
    lsubs_by_task: dict[str, set] = collections.defaultdict(set)
    rsubs_by_task: dict[str, set] = collections.defaultdict(set)
    csubs_by_task: dict[str, set] = collections.defaultdict(set)
    for k, _ in keys:
        m = re.search(r"/(sub-\d+)/(?:.*/)?func/([^/]+)$", k)
        if not m:
            continue
        sub, fn = m.group(1), m.group(2)
        tk = re.findall(r"task-([A-Za-z0-9]+)", fn)
        if not tk:
            continue
        t = tk[0]
        subs_with_any_func.add(sub)
        if fn.endswith("space-fsaverage5_hemi-L.func.gii"):
            lsubs_by_task[t].add(sub)
        elif fn.endswith("space-fsaverage5_hemi-R.func.gii"):
            rsubs_by_task[t].add(sub)
        elif fn.endswith("desc-confounds_regressors.tsv"):
            csubs_by_task[t].add(sub)

    for t in sorted(set(lsubs_by_task) | set(rsubs_by_task) | set(csubs_by_task)):
        per_task[t]["gifti_both"] = lsubs_by_task[t] & rsubs_by_task[t]
        per_task[t]["confounds"] = csubs_by_task[t]
        per_task[t]["both"] = lsubs_by_task[t] & rsubs_by_task[t] & csubs_by_task[t]

    for t, d in per_task.items():
        for s in d["both"]:
            sub_tasks[s].add(t)

    # raw (non-derivatives) files under the dataset
    raw_keys = [(k, s) for k, s in all_keys(f"{DS}/")
                if not k.startswith(f"{DS}/derivatives/") and not k.startswith(f"{DS}/.datalad/")]
    events_keys = [k for k, _ in raw_keys if re.search(r"/func/.*_events\.tsv$", k)]
    other_event_keys = [k for k, _ in raw_keys if "events" in k and k not in events_keys]
    raw_bold_files = collections.Counter()
    raw_bold_subs: dict[str, set] = collections.defaultdict(set)
    for k, _ in raw_keys:
        m = re.search(r"/(sub-\d+)/(?:.*/)?func/([^/]+)$", k)
        if not m or not m.group(2).endswith("_bold.nii.gz"):
            continue
        tk = re.findall(r"task-([A-Za-z0-9]+)", m.group(2))
        for t in tk:
            raw_bold_files[t] += 1
            raw_bold_subs[t].add(m.group(1))

    rows = list(csv.DictReader(io.StringIO(get(S3 + DS + "/participants.tsv").decode()), delimiter="\t"))

    def num(x):
        try:
            return float(x)
        except Exception:  # noqa: BLE001
            return None

    ist = [num(r.get("IST_intelligence_total", "")) for r in rows]
    ist_ok = [v for v in ist if v is not None]
    n_tasks_per_sub = collections.Counter(len(v) for v in sub_tasks.values())
    n_ge2 = sum(1 for v in sub_tasks.values() if len(v) >= GATE_MIN_TASKS)
    gate_pass = n_ge2 >= GATE_MIN_SUBJECTS
    tasks = sorted(per_task)
    out = {
        "experiment": "exp29_external",
        "dataset": DS,
        "dataset_name": "AOMIC-ID1000",
        "license": "CC0",
        "target": "IST_intelligence_total (IST total intelligence score; named intelligence total, not full-scale IQ)",
        "claim_type": "external transfer test on a named intelligence total; not an IQ record",
        "bar_r": 0.68,
        "record_line": 0.6802,
        "gate": {
            "rule": f"at least {GATE_MIN_SUBJECTS} subjects with usable derivatives for at least {GATE_MIN_TASKS} tasks",
            "min_subjects": GATE_MIN_SUBJECTS,
            "min_tasks": GATE_MIN_TASKS,
            "subjects_with_ge2_usable_tasks": n_ge2,
            "passed": gate_pass,
        },
        "derivatives_bold_subjects": {
            "n_derivative_subject_dirs": len({re.search(r"/(sub-\d+)/", k).group(1) for k, _ in keys if re.search(r"/(sub-\d+)/", k)}),
            "n_subjects_with_any_func_files": len(subs_with_any_func),
            "per_task": {
                t: {
                    "gifti_both_hemis": len(per_task[t]["gifti_both"]),
                    "confounds_tsv": len(per_task[t]["confounds"]),
                    "usable_gifti_both_and_confounds": len(per_task[t]["both"]),
                }
                for t in tasks
            },
            "raw_bold_subjects_per_task": {t: len(v) for t, v in sorted(raw_bold_subs.items())},
            "raw_bold_files_per_task": dict(sorted(raw_bold_files.items())),
            "raw_func_events_files": len(events_keys),
            "other_raw_keys_containing_events": [k.split("/")[-1] for k in other_event_keys][:5],
            "raw_tasks": sorted(raw_bold_files),
        },
        "tasks_per_subject_usable": {str(k): v for k, v in sorted(n_tasks_per_sub.items())},
        "tasks_available_in_derivatives": tasks,
        "participants": {
            "n_rows": len(rows),
            "ist_present": len(ist_ok),
            "ist_mean": round(sum(ist_ok) / len(ist_ok), 2) if ist_ok else None,
            "ist_min": min(ist_ok) if ist_ok else None,
            "ist_max": max(ist_ok) if ist_ok else None,
            "age_present": sum(num(r.get("age", "")) is not None for r in rows),
        },
        "decision": "gate_failed_stop" if not gate_pass else "gate_passed_continue",
        "plain_statement": (
            f"The exp29 gate needs at least {GATE_MIN_SUBJECTS} subjects with usable derivatives for at least "
            f"{GATE_MIN_TASKS} tasks. ds003097 (AOMIC-ID1000) has usable fMRIPrep fsaverage5 derivatives for "
            f"{len(tasks)} task(s) only ({', '.join(tasks)}) and {n_ge2} subjects with at least two usable tasks, "
            f"so the task-only transfer test cannot run. No BOLD was downloaded."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

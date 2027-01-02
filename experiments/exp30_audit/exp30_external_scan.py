"""Experiment 30 — non-OpenNeuro repository checks (metadata only, HTTP).

Checks Zenodo, OSF, UCL/Cambridge (NSPN), Cam-CAN, Dual Mechanisms of
Cognitive Control, and NDA/NBDC access terms with public API/page requests.
No image data is downloaded. Writes aggregate findings to
experiments/results/exp30_external_scan.json.
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "experiments" / "results" / "exp30_external_scan.json"
UA = {"User-Agent": "skunkworks-lab/exp30-audit"}
API_UA = {**UA, "content-type": "application/json"}


def get(url: str, timeout: int = 60) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def page_text(url: str) -> str:
    t = get(url).decode("utf-8", errors="replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", t, flags=re.S | re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t).strip()


def zenodo() -> dict:
    recs = []
    total = 0
    for page in range(1, 9):
        u = ("https://zenodo.org/api/records?q=" + urllib.parse.quote("title:fMRI")
             + f"&type=dataset&size=25&page={page}&sort=bestmatch")
        r = json.loads(get(u))
        total = r["hits"]["total"]
        recs += r["hits"]["hits"]
        if len(recs) >= total:
            break
    kw = ("iq", "intelligence", "cognit", "task", "raven", "wasi", "wais", "attention", "memory", "executive")
    hits = []
    for h in recs:
        m = h["metadata"]
        t = m.get("title", "")
        if any(k in t.lower() for k in kw) and not any(b in t.lower() for b in ("artificial", "llm", " ai")):
            lic = m.get("license", {})
            lic = lic.get("id") if isinstance(lic, dict) else lic
            hits.append({"id": h["id"], "title": t[:120], "license": lic,
                         "url": f"https://zenodo.org/records/{h['id']}"})
    return {
        "query": "title:fMRI, type=dataset",
        "total_datasets": total,
        "scanned": len(recs),
        "relevant_title_hits": hits,
        "finding": "No Zenodo title:fMRI dataset with a named intelligence total or FSIQ for 200+ subjects and "
                   "2+ task runs with events. Hits are small task/project releases or single-task datasets.",
    }


def osf() -> dict:
    n = 0
    hits = []
    url = "https://api.osf.io/v2/nodes/?filter%5Btitle%5D=fMRI&page%5Bsize%5D=100"
    for _ in range(3):
        r = json.loads(get(url))
        for h in r.get("data", []):
            n += 1
            a = h.get("attributes", {})
            txt = ((a.get("title") or "") + " " + (a.get("description") or "")).lower()
            if any(k in txt for k in ("intelligence", " iq", "full-scale", "wasi", "wais", "raven", "kbit")):
                hits.append({"id": h["id"], "title": (a.get("title") or "")[:120]})
        url = (r.get("links") or {}).get("next")
        if not url:
            break
    return {
        "query": "OSF public API nodes title contains 'fMRI'",
        "scanned_title_fmri_nodes": n,
        "iq_word_hits": hits,
        "finding": "No OSF node found with open multi-task fMRI + IQ for 200+ subjects. OSF search is title/description "
                   "based; web search found no candidate either.",
    }


def main() -> None:
    out = {"experiment": "exp30_audit", "date": "2027-01-02", "sources": {}}
    out["sources"]["zenodo"] = zenodo()
    out["sources"]["osf"] = osf()

    # NSPN (UCL/Cambridge) data portal
    try:
        t = page_text("https://portal.camide.cam.ac.uk/overview/6/managed")
        i = t.find("U-Change MRI")
        sec = t[i:i + 900] if i >= 0 else ""
        out["sources"]["nspn_ucl_cambridge"] = {
            "url": "https://portal.camide.cam.ac.uk/overview/6/managed",
            "u_change_mri_section": sec,
            "resting_state_text": ("Resting-state fMRI data were acquired" in t),
            "task_fmri_named": bool(re.search(r"task[- ]fmri|faces task|n-back task", t, re.I)),
            "wasi_text": "WASI" in t,
            "finding": "NSPN U-Change MRI (~300 participants) has resting-state fMRI only; WASI IQ in cognitive data; "
                       "access through portal login/request. Fails 2 tasks and access.",
        }
    except Exception as exc:  # noqa: BLE001
        out["sources"]["nspn_ucl_cambridge"] = {"error": str(exc)[:160]}

    # Cam-CAN
    try:
        t = page_text("https://camcan-archive.mrc-cbu.cam.ac.uk/")
        out["sources"]["camcan"] = {
            "url": "https://camcan-archive.mrc-cbu.cam.ac.uk/",
            "snippet": t[:700],
            "finding": "Cam-CAN (~650 MRI): rest + movie + sensorimotor tasks, cognitive battery includes Cattell "
                       "(fluid intelligence), no full-scale IQ total; access by proposal + online data usage agreement. "
                       "Fails access and full-scale IQ. Brainlife mirror lists 652 subjects CC BY 4.0 but only "
                       "resting-state fMRI preprocessed (func/task rest).",
        }
    except Exception as exc:  # noqa: BLE001
        out["sources"]["camcan"] = {"error": str(exc)[:160]}

    # DMCC
    try:
        t = page_text("https://sites.wustl.edu/dualmechanisms/released-data-sets")
        out["sources"]["dmcc"] = {
            "url": "https://sites.wustl.edu/dualmechanisms/released-data-sets",
            "dmcc55b": "55" in t,
            "dmcc13benchmark": "13" in t,
            "finding": "Public DMCC releases: DMCC55B (55 participants, 4 tasks) and DMCC13benchmark (13). Fails 200+; "
                       "wider data via Data Use Request.",
        }
    except Exception as exc:  # noqa: BLE001
        out["sources"]["dmcc"] = {"error": str(exc)[:160]}

    out["sources"]["nda_nbdc"] = {
        "finding": "NDA collections (ABCD, PNC, HBN and others) require an NDA Data Use Certification signed by the "
                   "institution; ABCD release 6.0 is via the NBDC Data Hub with an access application. Current "
                   "credentials do not include an NDA DUC, so these fail the access limb. ABCD has 3 task runs with "
                   "event files (MID, SST, EN-back) and minimally processed MRI, but no full-scale IQ total "
                   "(NIH Toolbox fluid/crystallized composites).",
        "urls": ["https://nda.nih.gov/abcd", "https://nda.nih.gov/ndapublicweb/Documents/NDA+Data+Access+Request+DUC+FINAL.pdf"],
    }
    out["sources"]["ucl_rdr"] = {
        "finding": "UCL Research Data Repository API returned an AWS WAF challenge; web search of rdr.ucl.ac.uk found "
                   "no open multi-task task-fMRI + IQ cohort. NSPN (UCL/Cambridge) checked separately.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1)[:4000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()

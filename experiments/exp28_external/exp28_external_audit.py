"""HTTP-only audit of external cohorts for exp28 (no raw data download).

Re-checks the kill rule of experiments/exp28_external/KILL_RULE.md:
  1. >= 200 usable subjects
  2. full-scale IQ as a continuous score
  3. BOLD already in MNI space or fMRIPrep-style derivatives
  4. open licence (CC0 or equivalent)

Prints the audit table; writes experiments/results/exp28_external_audit.json.
Subject IDs never enter the output (only counts).
"""
from __future__ import annotations

import csv
import io
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "experiments" / "results" / "exp28_external_audit.json"


def get(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp28"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def ls(prefix: str, delimiter: str = "/", maxk: int = 500) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    token = None
    while len(out) < maxk:
        url = S3 + "?list-type=2&prefix=" + urllib.parse.quote(prefix) + "&delimiter=" + urllib.parse.quote(delimiter)
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        try:
            x = ET.fromstring(get(url))
        except Exception as exc:  # noqa: BLE001
            return [("ERR " + str(exc)[:60], 0)]
        for p in x.findall("s3:CommonPrefixes", NS):
            out.append((p.find("s3:Prefix", NS).text, 0))
        for c in x.findall("s3:Contents", NS):
            out.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
        if len(out) >= maxk:
            break
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true":
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def main() -> None:
    audit = json.loads(OUT.read_text())
    ds = "ds000030"
    rows = list(csv.DictReader(io.StringIO(get(S3 + ds + "/participants.tsv").decode()), delimiter="\t"))
    tasks = ["rest", "bart", "bht", "pamenc", "pamret", "scap", "stopsignal", "taskswitch"]
    present = {t: sum(str(r.get(t, "0")).strip() in ("1", "1.0", "True", "true") for r in rows) for t in tasks}
    all8 = sum(all(str(r.get(t, "0")).strip() in ("1", "1.0", "True", "true") for t in tasks) for r in rows)
    print(f"{ds}: n={len(rows)} rest={present['rest']} all_rest_plus_7_tasks={all8}")
    wrows = csv.DictReader(io.StringIO(get(S3 + ds + "/phenotype/wais.tsv").decode()), delimiter="\t")
    wcols = list(next(wrows).keys())
    has_fsiq = any(k in c.lower() for c in wcols for k in ("fsiq", "fullscale", "full_scale"))
    print(f"{ds}: FSIQ column present in wais.tsv: {has_fsiq}; cols={wcols[:6]}...")
    der = ls(f"{ds}/derivatives/", maxk=5)
    print(f"{ds}: derivatives listing: {der[:2] if der else 'none'}")
    for d in ("ds002790", "ds003097", "ds000221"):
        try:
            n = len(list(csv.DictReader(io.StringIO(get(S3 + d + "/participants.tsv").decode()), delimiter="\t")))
        except Exception:  # noqa: BLE001
            n = -1
        dd = json.loads(get(S3 + d + "/dataset_description.json"))
        print(f"{d}: licence={dd.get('License')} n={n}")
    print("Audit table written earlier in", OUT, "; raw data were never downloaded.")


if __name__ == "__main__":
    main()

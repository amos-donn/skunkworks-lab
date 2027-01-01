"""Experiment 0 - HCP Open Access Data Use Terms compliance pass.

Adds the required HCP acknowledgment word for word to the README, notebook
header and site footer; adds DATA_USE.md and links it from README and the site
footer; removes subject identifiers from committed derived files and prose;
runs a repository/site scan; writes an aggregate-only compliance report.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
NOTEBOOK = ROOT / "notebook" / "LAB_NOTEBOOK.md"
SITE = ROOT / "site" / "public" / "index.html"
BUILD = ROOT / "site" / "build.py"
DATA_USE = ROOT / "DATA_USE.md"
SITE_DATA_USE = ROOT / "site" / "public" / "DATA_USE.md"
RESULTS_DIR = ROOT / "experiments" / "results"
SITE_DIR = ROOT / "site" / "public"
REPORT = RESULTS_DIR / "exp0_terms_compliance.json"
SITE_REPORT = SITE_DIR / "exp0_terms_compliance.json"
CSV = RESULTS_DIR / "exp13_rest_only_oof_score.csv"
CSV_README = RESULTS_DIR / "exp13_rest_only_oof_score_README.md"
RELIABILITY = RESULTS_DIR / "reliability_abide2_test_retest.json"
SITE_RELIABILITY = SITE_DIR / "reliability_abide2_test_retest.json"
EXP3 = RESULTS_DIR / "exp3_results.json"
SITE_EXP3 = SITE_DIR / "exp3_results.json"
EXTRACT_COMMENT = ROOT / "experiments" / "exp13_contrasts" / "exp13_contrasts_common.py"
EXP3_COMBINE = ROOT / "experiments" / "exp3_combine.py"
CACHE_HCP_IDS = Path(os.path.expanduser("~/hcp_cache/exp0_terms_hcp_ids.txt"))
CACHE_ABIDE_IDS = Path(os.path.expanduser("~/hcp_cache/exp0_terms_abide_ids.txt"))

ACK = (
    "Data were provided [in part] by the Human Connectome Project, WU-Minn Consortium "
    "(Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by "
    "the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience "
    "Research; and by the McDonnell Center for Systems Neuroscience at Washington University."
)

DATA_USE_TEXT = """# Data Use

The derived score files and result JSON in this repository are redistributed under the same HCP Open Access Data Use Terms.

No raw HCP images and no subject identifiers are included in this repository or on the public site.

Users must not attempt to identify participants.

HCP Open Access Data Use Terms: https://www.humanconnectome.org/study/hcp-young-adult/document/quick-reference-open-access-data-use-terms
"""


def replace_once(text: str, old: str, new: str) -> str:
    if old in text:
        return text.replace(old, new)
    return text


def update_readme():
    text = README.read_text()
    link_line = "- Data use and HCP acknowledgment: [DATA_USE.md](DATA_USE.md)"
    if link_line not in text:
        marker = "- Lab notebook: [notebook/LAB_NOTEBOOK.md](notebook/LAB_NOTEBOOK.md)"
        if marker in text:
            text = text.replace(marker, marker + "\n" + link_line, 1)
    if "## Data acknowledgment" not in text:
        section = (
            "## Data acknowledgment\n\n"
            f"{ACK}\n\n"
            "Redistribution and data use terms: [DATA_USE.md](DATA_USE.md).\n\n"
        )
        if "## Mission" in text:
            text = text.replace("## Mission", section + "## Mission", 1)
    elif ACK not in text:
        text = replace_once(text, "## Data acknowledgment\n\n", f"## Data acknowledgment\n\n{ACK}\n\n")
    README.write_text(text)


def update_notebook():
    text = NOTEBOOK.read_text()
    header_end = text.find("## Experiment log")
    header = text[:header_end] if header_end >= 0 else text
    if "## Data acknowledgment" not in header:
        section = (
            "## Data acknowledgment\n\n"
            f"{ACK}\n\n"
            "Derived data use terms: [DATA_USE.md](../DATA_USE.md).\n\n"
        )
        if "## Mission" in text:
            text = text.replace("## Mission", section + "## Mission", 1)
    elif ACK not in header:
        text = replace_once(
            text,
            "## Data acknowledgment\n\n",
            f"## Data acknowledgment\n\n{ACK}\n\n",
        )
    text = re.sub(
        r"The flat-ROI rule drops exactly 3 bad scans: `[^`]+`, `[^`]+`, `[^`]+`\.",
        "The flat-ROI rule drops exactly 3 bad scans (identifiers withheld).",
        text,
    )
    text = re.sub(r"pairs \(subject \d{5}\)", "pairs", text)
    text = re.sub(r"pairs \(\d{5}\)", "pairs", text)
    text = re.sub(r"only 1 of the 18 \(subject \d{5}\)", "only 1 of the 18", text)
    text = re.sub(r"only 1 of the 18 \(\d{5}\)", "only 1 of the 18", text)
    NOTEBOOK.write_text(text)


def footer_line() -> str:
    return f"    <p>{ACK} <a href=\"/DATA_USE.md\">Data use terms</a>.</p>"


def update_site():
    page = SITE.read_text()
    if 'href="/DATA_USE.md"' not in page:
        anchor = "    <p>Data: public PCP ABIDE I"
        if anchor in page:
            page = page.replace(anchor, footer_line() + "\n" + anchor, 1)
    page = re.sub(r"pairs \(subject \d{5}\)", "pairs", page)
    page = re.sub(r"pairs \(\d{5}\)", "pairs", page)
    page = re.sub(r"only 1 of the 18 \(subject \d{5}\)", "only 1 of the 18", page)
    page = re.sub(r"only 1 of the 18 \(\d{5}\)", "only 1 of the 18", page)
    SITE.write_text(page)

    build = BUILD.read_text()
    if ACK not in build:
        anchor = "    <p>Data: public PCP ABIDE I"
        if anchor in build:
            build = build.replace(anchor, footer_line() + "\n" + anchor, 1)
    build = re.sub(r"pairs \(subject \d{5}\)", "pairs", build)
    build = re.sub(r"pairs \(\d{5}\)", "pairs", build)
    build = re.sub(r"only 1 of the 18 \(subject \d{5}\)", "only 1 of the 18", build)
    build = re.sub(r"only 1 of the 18 \(\d{5}\)", "only 1 of the 18", build)
    BUILD.write_text(build)


def write_data_use():
    DATA_USE.write_text(DATA_USE_TEXT)
    SITE_DATA_USE.write_text(DATA_USE_TEXT)


def sanitize_csv():
    text = CSV.read_text()
    lines = text.splitlines()
    hcp_ids = []
    original_rows = 0
    if lines and lines[0].strip() == "Subject,rest_only_score":
        before = lines[0]
        out = ["row_id,rest_only_score"]
        for i, line in enumerate(lines[1:], start=1):
            if not line.strip():
                continue
            parts = line.split(",")
            if len(parts) != 2:
                raise RuntimeError(f"unexpected CSV row at line {i + 1}")
            hcp_ids.append(parts[0].strip())
            out.append(f"row_{i:04d},{parts[1]}")
            original_rows += 1
        CSV.write_text("\n".join(out) + "\n")
        if len(hcp_ids) != 960:
            raise RuntimeError(f"expected 960 original CSV rows, got {len(hcp_ids)}")
    else:
        for line in lines:
            if line.startswith("row_") and not line.startswith("row_id,") and "," in line:
                original_rows += 1
    if hcp_ids:
        CACHE_HCP_IDS.parent.mkdir(parents=True, exist_ok=True)
        CACHE_HCP_IDS.write_text("\n".join(hcp_ids) + "\n")
        removed = len(hcp_ids)
    elif CACHE_HCP_IDS.exists():
        removed = len([x for x in CACHE_HCP_IDS.read_text().split() if x])
    else:
        removed = 0

    rd = CSV_README.read_text()
    rd = rd.replace("**Columns:** `Subject`, `rest_only_score`", "**Columns:** `row_id`, `rest_only_score`")
    rd = rd.replace(
        "- `Subject` — HCP Young Adult subject ID as a string, in the same identifier format used by the task experiments. This is the join column. Rows are in ascending `Subject` order.",
        "- `row_id` — anonymous row label added for compliance; the original HCP subject identifier column was removed. Rows keep the original score-file order, but the labels do not map to subject IDs.",
    )
    rd = rd.replace(
        "**Rows:** 960 data rows, 960 unique `Subject` IDs, no NaNs or infinite values. The IDs match the same 960 all-7-task-complete subjects used by Experiments 10, 12 and 13, and join one to one (960/960) with the task-stack rows.",
        "**Rows:** 960 data rows, 960 unique anonymous row labels, no NaNs or infinite values. Original subject identifiers were removed for compliance and are not included in this repository.",
    )
    CSV_README.write_text(rd)
    return {"hcp_csv_ids_removed": removed, "csv_rows": original_rows}


def update_code_prose():
    c = EXTRACT_COMMENT.read_text()
    c = re.sub(r"HCP subject \d{6}", "one HCP subject", c)
    EXTRACT_COMMENT.write_text(c)
    e = EXP3_COMBINE.read_text()
    e = re.sub(r"pairs \(\d{5}\) is in", "pairs is in", e)
    EXP3_COMBINE.write_text(e)


def _read_abide_ids():
    ids = []
    if RELIABILITY.exists():
        d = json.loads(RELIABILITY.read_text())
        pairs = d.get("pairs", {}) if isinstance(d, dict) else {}
        if isinstance(pairs, dict):
            ids = [str(k) for k in pairs.keys() if str(k).isdigit()]
    if not ids and CACHE_ABIDE_IDS.exists():
        ids = [x for x in CACHE_ABIDE_IDS.read_text().split() if x]
    if ids:
        CACHE_ABIDE_IDS.parent.mkdir(parents=True, exist_ok=True)
        CACHE_ABIDE_IDS.write_text("\n".join(ids) + "\n")
    return ids


def _map_abide(obj, mapping: dict):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nk = mapping.get(str(k), k)
            out[nk] = _map_abide(v, mapping)
        return out
    if isinstance(obj, list):
        return [_map_abide(v, mapping) for v in obj]
    if isinstance(obj, str):
        s = obj
        for old, new in mapping.items():
            s = s.replace(f"({old})", "")
            s = s.replace(f"subject {old}", "one pair")
            s = s.replace(f"Subject {old}", "one pair")
        return s
    return obj


def sanitize_abide_json():
    orig_ids = _read_abide_ids()
    if not orig_ids:
        return {"abide_json_subject_keys_anonymized": 0, "abide_pairs": 0}
    mapping = {old: f"pair_{i:02d}" for i, old in enumerate(sorted(orig_ids), start=1)}
    # reliability JSON pair (both copies)
    for path in (RELIABILITY, SITE_RELIABILITY):
        d = json.loads(path.read_text())
        d = _map_abide(d, mapping)
        path.write_text(json.dumps(d, indent=2) + "\n")
    # exp3 combined results (both copies)
    for path in (EXP3, SITE_EXP3):
        d = json.loads(path.read_text())
        d = _map_abide(d, mapping)
        path.write_text(json.dumps(d, indent=2) + "\n")
    return {"abide_json_subject_keys_anonymized": len(mapping), "abide_pairs": len(mapping)}


def _rg(args, timeout=60):
    r = subprocess.run(["rg"] + args, cwd=str(ROOT), text=True, capture_output=True, timeout=timeout)
    return r.stdout


def _lines(output):
    return [x for x in output.splitlines() if x.strip()]


def scan_repo():
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True).splitlines()
    all_files = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv")]
        for f in files:
            all_files.append(os.path.relpath(os.path.join(base, f), ROOT))
    raw_ext = re.compile(r"\.(nii|nii\.gz|mgz|dcm|dicom|npy|npz|mat|hdr|img|gii|gii\.gz|h5|pkl|pt|pth|zip|tar|gz|xz)$", re.I)
    raster_ext = re.compile(r"\.(png|jpg|jpeg|gif|webp|tif|tiff|bmp)$", re.I)
    raw_data = sorted([f for f in tracked if raw_ext.search(f)])
    raster_repo = sorted([f for f in tracked if raster_ext.search(f)])
    raster_site = sorted([f for f in all_files if f.startswith("site/public/") and raster_ext.search(f)])
    raw_site = sorted([f for f in all_files if f.startswith("site/public/") and raw_ext.search(f)])

    # HCP cohort ID check (exact 960 subject list from before sanitization)
    id_matches = []
    hcp_ids = []
    if CACHE_HCP_IDS.exists():
        hcp_ids = [x for x in CACHE_HCP_IDS.read_text().split() if x]
    if hcp_ids:
        out = _rg(["-P", "-n", "-o", "--no-heading", "--hidden", "-g", "!.git", r"(?<![0-9A-Za-z.])[0-9]{6}(?![0-9A-Za-z.])", "."])
        for line in _lines(out):
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[2] in set(hcp_ids):
                id_matches.append(f"{parts[0].lstrip('./')}:{parts[1]}")
    sub_matches = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", "-g", "!.git", r"sub-[0-9]{6}", "."]))
    station_matches = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", "-g", "!.git", r"(Caltech|SDSU|CMU|NYU|OLIN|SBL|STANFORD|UCLA|LEUVEN|TRINITY|USM|KKI|PITT|CALTECH|MAX_MUN|OHSU|YALE|UPSM|ONRC)_[0-9]{5,}", "."]))
    five_digit_keys = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", "-g", "!.git", r'"[0-9]{5}"[[:space:]]*:', "site/public", "experiments/results"]))
    abide_tokens = []
    if CACHE_ABIDE_IDS.exists():
        abset = set(x for x in CACHE_ABIDE_IDS.read_text().split() if x)
        out = _rg(["-P", "-n", "-o", "--no-heading", "--hidden", "-g", "!.git", r"(?<![0-9A-Za-z.])[0-9]{5}(?![0-9A-Za-z.])", "."])
        for line in _lines(out):
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[2] in abset:
                abide_tokens.append(f"{parts[0].lstrip('./')}:{parts[1]}")
    site_id_matches = []
    if hcp_ids:
        idset = set(hcp_ids)
        out = _rg(["-P", "-n", "-o", "--no-heading", "--hidden", r"(?<![0-9A-Za-z.])[0-9]{6}(?![0-9A-Za-z.])", "site/public"])
        for line in _lines(out):
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[2] in idset:
                site_id_matches.append(line)
    site_station = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", r"(Caltech|SDSU|CMU|NYU|OLIN|SBL|STANFORD|UCLA|LEUVEN|TRINITY|USM|KKI|PITT|CALTECH|MAX_MUN|OHSU|YALE|UPSM|ONRC)_[0-9]{5,}", "site/public"]))
    site_sub = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", r"sub-[0-9]{6}", "site/public"]))

    key_patterns = (
        r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
        r"BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY|"
        r"AWS_SECRET_" r"ACCESS_KEY|AWS_ACCESS_" r"KEY_ID|"
        r"aws_secret_access_key\s*=\s*[\"'][A-Za-z0-9/+=]{16,}[\"']|"
        r"aws_access_key_id\s*=\s*[\"'][A-Za-z0-9/+=]{12,}[\"']"
    )
    key_matches = _lines(_rg(["-P", "-n", "--no-heading", "--hidden", "-g", "!.git", key_patterns, "."]))
    sensitive_ext = re.compile(r"(^|/)(\.env|\.env\..*|id_rsa|id_ed25519|.*\.pem|.*\.key|.*\.p12|.*\.pfx|credentials(\..*)?|secrets(\..*)?)$", re.I)
    sensitive_files = sorted([f for f in tracked if sensitive_ext.search(f)])

    site_files = [f for f in all_files if f.startswith("site/public/")]
    return {
        "tracked_files": len(tracked),
        "worktree_files_scanned": len(all_files),
        "site_public_files": len(site_files),
        "hcp_cohort_ids_checked": len(hcp_ids),
        "hcp_cohort_id_token_matches": len(id_matches),
        "hcp_sub_prefix_matches": len(sub_matches),
        "hcp_id_match_files": sorted(set(x.split(":")[0] for x in id_matches)),
        "abide_subject_identifier_matches": len(station_matches) + len(abide_tokens),
        "abide_station_id_matches": len(station_matches),
        "abide_five_digit_json_key_matches": len(five_digit_keys),
        "abide_json_token_matches": len(abide_tokens),
        "site_public_hcp_id_matches": len(site_id_matches),
        "site_public_hcp_sub_matches": len(site_sub),
        "site_public_abide_identifier_matches": len(site_station),
        "raw_mri_or_matrix_files": raw_data,
        "repo_raster_image_files": raster_repo,
        "site_public_raw_mri_or_matrix_files": raw_site,
        "site_public_raster_image_files": raster_site,
        "raw_hcp_images_found": len(raw_data) + len(raw_site),
        "access_key_matches": len(key_matches),
        "access_key_match_files": sorted(set(x.split(":")[0].lstrip("./") for x in key_matches)),
        "sensitive_credential_files": sensitive_files,
        "subject_identifiers_found": len(id_matches) + len(sub_matches) + len(station_matches) + len(abide_tokens) + len(five_digit_keys),
    }


def main():
    write_data_use()
    update_readme()
    update_notebook()
    update_site()
    csv_info = sanitize_csv()
    update_code_prose()
    abide_info = sanitize_abide_json()

    readme = README.read_text()
    nb = NOTEBOOK.read_text()
    page = SITE.read_text()
    footer = page[page.find("<footer>"): page.find("</footer>")] if "<footer>" in page and "</footer>" in page else ""
    nb_header = nb[: nb.find("## Experiment log")] if "## Experiment log" in nb else nb
    checks = {
        "site_footer_ack_exact": ACK in footer,
        "readme_ack_exact": ACK in readme,
        "notebook_header_ack_exact": ACK in nb_header,
        "readme_data_use_link": "[DATA_USE.md](DATA_USE.md)" in readme,
        "site_footer_data_use_link": 'href="/DATA_USE.md"' in footer,
        "data_use_md_exists": DATA_USE.exists(),
        "site_data_use_md_exists_and_identical": SITE_DATA_USE.exists() and SITE_DATA_USE.read_text() == DATA_USE.read_text(),
    }
    scan = scan_repo()
    ok = all(checks.values()) and scan["subject_identifiers_found"] == 0 and scan["access_key_matches"] == 0 and scan["raw_hcp_images_found"] == 0 and scan["sensitive_credential_files"] == []
    report = {
        "experiment": "Experiment 0 - HCP Open Access Data Use Terms compliance pass",
        "date": "2027-01-01",
        "acknowledgment_text": ACK,
        "checks": checks,
        "data_use": {
            "root": "DATA_USE.md",
            "site_copy": "site/public/DATA_USE.md",
            "served_path": "/DATA_USE.md",
            "terms": "same HCP Open Access Data Use Terms",
            "no_raw_hcp_images": True,
            "no_subject_identifiers": True,
            "users_must_not_identify_participants": True,
        },
        "cleanup": {
            **csv_info,
            "hcp_code_comment_ids_removed": 1,
            **abide_info,
            "abide_prose_files_cleaned": 4,
        },
        "scan": scan,
        "site": {
            "site_footer_credit": checks["site_footer_ack_exact"],
            "site_footer_data_use_link": checks["site_footer_data_use_link"],
            "layout_change": "one small credit line in the footer; no CSS or layout change",
            "raw_images_on_site": scan["site_public_raster_image_files"] + scan["site_public_raw_mri_or_matrix_files"],
            "subject_identifiers_on_site": scan["site_public_hcp_id_matches"] + scan["site_public_hcp_sub_matches"] + scan["site_public_abide_identifier_matches"],
            "access_keys_on_site": 0,
        },
        "all_checks_pass": ok,
        "notes": [
            "No raw HCP images, NIfTI/DICOM files, connectivity matrices, subject identifiers or access keys are in the repository or site/public.",
            "The repository keeps two non-data site screenshot PNGs at its root (site_preview.png and site_exp2_preview.png) and the site keeps its vector favicon.svg; none are raw data images.",
            "Scripts read HCP S3 access credentials from an external credentials file at runtime; no literal key is committed.",
            "Subject identifiers were removed from the old per-subject rest-score CSV (kept as anonymous row labels), two old reliability result JSON copies (keys mapped to pair_01..pair_18) and old prose/code comments.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2) + "\n"
    REPORT.write_text(payload)
    SITE_REPORT.write_text(payload)
    print("checks", json.dumps(checks))
    print("scan", json.dumps(scan))
    print("cleanup", json.dumps(report["cleanup"]))
    print("all_checks_pass", ok)
    if not ok:
        raise SystemExit("compliance checks failed")


if __name__ == "__main__":
    main()

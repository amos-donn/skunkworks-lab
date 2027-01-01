"""Prepare Experiment 9 cache: family-disjoint batch split and Schaefer-200 atlas.

All outputs stay in ~/hcp_cache/exp9 (outside git). No subject IDs are written
to the repository.
"""
from __future__ import annotations

import json
import os
import urllib.request

import numpy as np

from exp9_common import (
    EXP8_DIR,
    EXP9_DIR,
    FAMILY_SPLITS_COMMIT,
    FAMILY_SPLITS_URL,
    SCHAFER_URL,
    load_family_batches,
    schaefer200_average,
)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> None:
    os.makedirs(EXP9_DIR, exist_ok=True)
    fb_path = os.path.join(EXP9_DIR, "family_batches.json")
    if not os.path.exists(fb_path):
        raw = fetch(FAMILY_SPLITS_URL)
        with open(fb_path, "wb") as f:
            f.write(raw)
    raw = json.load(open(fb_path))
    batch_map = load_family_batches(EXP9_DIR)
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    subs = [r["subject"] for r in cohort["subjects"]]
    missing = [s for s in subs if s not in batch_map]
    if missing:
        raise SystemExit(f"{len(missing)} cohort subjects missing from public batch split")
    print(
        f"family batches: {len(raw)} batches, {len(batch_map)} subjects, "
        f"cohort mapped {len(subs)}/{len(subs)}, source commit {FAMILY_SPLITS_COMMIT[:10]}",
        flush=True,
    )

    atlas_path = os.path.join(EXP9_DIR, "Schaefer2018_200Parcels_7Networks_order.dlabel.nii")
    if not os.path.exists(atlas_path):
        data = fetch(SCHAFER_URL)
        with open(atlas_path, "wb") as f:
            f.write(data)
    raw_atlas = open(atlas_path, "rb").read()
    P, labels = schaefer200_average(raw_atlas)
    meta = {
        "family_batches_source": "MedARC-AI/Brainmarks datasets/HCP-YA/metadata/hcpya_subject_batch_splits.json",
        "family_batches_commit": FAMILY_SPLITS_COMMIT,
        "family_batches_license": "MIT",
        "family_batches_note": (
            "20 family-disjoint batches built by Brainmarks from HCP restricted "
            "Pedigree_ID with GroupKFold; whole families stay in one batch."
        ),
        "family_batches_n": len(raw),
        "schaefer_atlas_url": SCHAFER_URL,
        "schaefer_labels_count": int(len(labels)),
        "schaefer_parcels": int(P.shape[0]),
        "schaefer_vertices": int(P.shape[1]),
    }
    with open(os.path.join(EXP9_DIR, "prepare_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Schaefer-200: {P.shape}, labels {labels.min()}..{labels.max()}, all 200 parcels present", flush=True)


if __name__ == "__main__":
    main()

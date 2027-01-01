"""Shared definitions for Experiment 10.

Task activation contrasts (level-2 MSMAll, 2-back etc. as named in each
task's Contrasts.txt):
  wm         cope11  2BK-0BK       (WM 2-back minus 0-back)
  relational cope4   REL-MATCH     (relational match minus match)
  social     cope6   TOM-RANDOM    (theory of mind minus random)
  motor      cope21  AVG-CUE       (movement execution minus cue)
  language   cope4   STORY-MATH    (story comprehension minus math)
  emotion    cope3   FACES-SHAPES  (faces minus shapes)
  gambling   cope6   REWARD-PUNISH (reward minus punishment)

All tasks are reduced to Glasser-360 and Schaefer-200 cortical parcel means
from the same raw cope map. Motion is the mean relative RMS of the LR and RL
runs for that task. Only small vectors stay in ~/hcp_cache/exp10 (outside git).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp8_common import BUCKET, N_CORT, N_PARCELS, PREFIX, make_client, motion_key  # noqa: E402
from exp9_common import N_SCHAEFER, cope_raw  # noqa: E402

EXP8_DIR = os.path.expanduser("~/hcp_cache/exp8")
EXP9_DIR = os.path.expanduser("~/hcp_cache/exp9")
EXP10_DIR = os.path.expanduser("~/hcp_cache/exp10")

TASKS = ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]
TASK_PREFIX = {
    "wm": "WM",
    "relational": "RELATIONAL",
    "social": "SOCIAL",
    "motor": "MOTOR",
    "language": "LANGUAGE",
    "emotion": "EMOTION",
    "gambling": "GAMBLING",
}
CONTRASTS = {
    "wm": {"cope": 11, "name": "2BK-0BK", "desc": "working-memory 2-back minus 0-back"},
    "relational": {"cope": 4, "name": "REL-MATCH", "desc": "relational processing minus match"},
    "social": {"cope": 6, "name": "TOM-RANDOM", "desc": "theory of mind minus random"},
    "motor": {"cope": 21, "name": "AVG-CUE", "desc": "motor execution average minus cue"},
    "language": {"cope": 4, "name": "STORY-MATH", "desc": "story comprehension minus math"},
    "emotion": {"cope": 3, "name": "FACES-SHAPES", "desc": "faces minus shapes"},
    "gambling": {"cope": 6, "name": "REWARD-PUNISH", "desc": "reward minus punishment"},
}


def task_cope_key(subj: str, task: str) -> str:
    p = TASK_PREFIX[task]
    c = CONTRASTS[task]["cope"]
    return (
        f"{PREFIX}/{subj}/MNINonLinear/Results/tfMRI_{p}/"
        f"tfMRI_{p}_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/"
        f"cope{c}.feat/cope1.dtseries.nii"
    )


def task_motion_keys(subj: str, task: str) -> list[str]:
    p = TASK_PREFIX[task]
    return [motion_key(subj, f"tfMRI_{p}_LR"), motion_key(subj, f"tfMRI_{p}_RL")]


def load_delivery_meta() -> dict:
    import json

    return json.load(open(os.path.join(EXP10_DIR, "tasks.json")))

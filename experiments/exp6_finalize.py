"""Merge the Experiment 6 results into the current lab notebook and site.

Experiment 6 finished before the site and notebook had later experiments
(7 to 23). This script adds the Experiment 6 log section, its real-numbers
section, its completed queue item and its footer JSON link without changing
any later experiment. It also appends the Experiment 6 section to the end
of the notebook, so existing text is never edited.

The HTML and markdown fragments live in temporary files unpacked next to
this script by the publish workflow:
  experiments/exp6_site_section.html
  experiments/exp6_site_findings.html
  experiments/exp6_site_queue_item.html
  experiments/exp6_notebook_section.md
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
INDEX = ROOT / "site" / "public" / "index.html"
NOTEBOOK = ROOT / "notebook" / "LAB_NOTEBOOK.md"

LOG_ANCHOR = "<h3>Experiment 5 — Honest reliability ceiling</h3>"
FIND_ANCHOR = "<h2>Real numbers — Experiment 5</h2>"
OLD_Q6 = (
    "<li><strong>Experiment 6 — Better graph features (queued).</strong> Test spectral and "
    "thresholded graph summaries plus node-level features with elastic net, and check whether "
    "they add anything on top of the confound-removal model.</li>"
)
FOOT_OLD = "<code>experiments/results/exp5_ceiling.json</code>,"
FOOT_NEW = (
    "<code>experiments/results/exp5_ceiling.json</code>, "
    "<code>experiments/results/exp6_results.json</code>,"
)


def main() -> None:
    section = (EXP / "exp6_site_section.html").read_text()
    findings = (EXP / "exp6_site_findings.html").read_text()
    q6_new = (EXP / "exp6_site_queue_item.html").read_text()
    nb_section = (EXP / "exp6_notebook_section.md").read_text()

    page = INDEX.read_text()
    if "<h3>Experiment 6 — Nonlinear models and compact interpretable features</h3>" in page:
        print("site already has Experiment 6 section; skipping site edits")
    else:
        if LOG_ANCHOR not in page:
            raise SystemExit("Experiment 5 log anchor not found")
        page = page.replace(LOG_ANCHOR, section + LOG_ANCHOR, 1)
        if FIND_ANCHOR not in page:
            raise SystemExit("Experiment 5 findings anchor not found")
        page = page.replace(FIND_ANCHOR, findings + FIND_ANCHOR, 1)
        if OLD_Q6 not in page:
            raise SystemExit("queued Experiment 6 item not found")
        page = page.replace(OLD_Q6, q6_new, 1)
    if "experiments/results/exp6_results.json" not in page:
        if FOOT_OLD not in page:
            raise SystemExit("footer exp5 anchor not found")
        page = page.replace(FOOT_OLD, FOOT_NEW, 1)
    INDEX.write_text(page)
    print(f"site index ready: {len(page)} bytes")

    nb = NOTEBOOK.read_text()
    if "## Experiment 6 - Nonlinear models and compact interpretable features" in nb:
        print("notebook already has Experiment 6 section; skipping notebook edit")
    else:
        if not nb.endswith("\n"):
            nb += "\n"
        nb = nb.rstrip("\n") + "\n\n" + nb_section.lstrip("\n")
        if not nb.endswith("\n"):
            nb += "\n"
        NOTEBOOK.write_text(nb)
        print(f"appended notebook section: {len(nb)} bytes")


if __name__ == "__main__":
    main()

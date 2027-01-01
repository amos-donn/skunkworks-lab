"""Shared formatting helpers for Experiment 11 site and notebook updates."""
from __future__ import annotations


def r_ci_pair(summary: dict, digits: int = 4) -> tuple[str, str]:
    r = summary["r"]
    return f"{r['median']:.{digits}f}", f"[{r['ci95_low']:.{digits}f}, {r['ci95_high']:.{digits}f}]"


def metrics_cells(m: dict, digits: int = 4) -> list[str]:
    s = m["summary"]
    r = s["r"]
    splits = f"{s.get('n_splits_r_ge_050', 'n/a')}/{s.get('n_reps', 20)}"
    return [
        f"{r['median']:.{digits}f}",
        f"[{r['ci95_low']:.{digits}f}, {r['ci95_high']:.{digits}f}]",
        f"{s['r2']['median']:.4f}",
        f"{s['mae']['median']:.2f}",
        f"{s['hi_lo_formula']['median']:.2f}%",
        f"{s['hi_lo_empirical']['median']:.2f}%",
        f"{s['within_10']['median']:.1f}%",
        f"{s['within_15']['median']:.1f}%",
        splits,
    ]


def r500_cells(summary: dict, digits: int = 4) -> list[str]:
    return [
        f"{summary['r_median']:.{digits}f}",
        f"[{summary['r_percentile_2_5']:.{digits}f}, {summary['r_percentile_97_5']:.{digits}f}]",
        f"{summary['r2_median']:.4f}",
        f"{summary['mae_median']:.2f}",
        f"{summary['hi_lo_formula_median']:.2f}%",
        f"{summary['hi_lo_empirical_median']:.2f}%",
        f"{summary['within_10_median']:.1f}%",
        f"{summary['within_15_median']:.1f}%",
    ]


def paired_desc(c: dict) -> str:
    if not c or "median_delta_r_b_minus_a" not in c:
        return "n/a"
    ci = c["delta_r_ci95"]
    return (
        f"Δr = {c['median_delta_r_b_minus_a']:+.4f} "
        f"(95% paired split-design interval [{ci[0]:+.4f}, {ci[1]:+.4f}], "
        f"B better in {c['n_reps_b_better_r']}/{c['n_paired_reps']}; "
        f"ΔR² = {c['median_delta_r2_b_minus_a']:+.4f}, "
        f"ΔMAE = {c['median_delta_mae_b_minus_a']:+.3f})"
    )


def html_table(header: list[str], rows: list[str], note: str = "", numeric_from: int = 1) -> str:
    head = "".join(
        f'<th class="num">{h}</th>' if i >= numeric_from else f"<th>{h}</th>"
        for i, h in enumerate(header)
    )
    body = "".join(rows)
    note_html = f'<p class="note">{note}</p>\n' if note else ""
    return (
        note_html
        + '      <div class="tablewrap"><table>\n        <thead><tr>'
        + head
        + "</tr></thead>\n        <tbody>"
        + body
        + "</tbody></table></div>\n"
    )


def html_row(cells: list[str], first_html: str, numeric_from: int = 1) -> str:
    out = [f"<td>{first_html}</td>"]
    for i, c in enumerate(cells):
        cls = ' class="num"' if (i + 1) >= numeric_from else ""
        out.append(f"<td{cls}>{c}</td>")
    return "<tr>" + "".join(out) + "</tr>"


def md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def md_header(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |\n| " + " | ".join(["---"] * len(cells)) + " |"

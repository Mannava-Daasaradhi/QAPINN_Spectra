"""Write the paper's tables from the committed adjudication records, so no number in them is
typed by hand:

- paper/sections/claims_table.tex: every pre-registered check outside groundwater, with its
  verdict for one copy of the circuit and for eight;
- paper/sections/groundwater_tables.tex: the groundwater claims for one copy and for eight,
  and the models' errors.

Claims are labelled in plain words; their pre-registered wording is in docs/predictions*.md.
"""
from __future__ import annotations

import json

from report.common import REPO_ROOT

RESULTS = REPO_ROOT / "results"
SECTIONS = REPO_ROOT / "paper" / "sections"

# Every check in the one-copy record, by problem. claims_table() stops if the record holds a
# check that is not listed here, so a claim cannot drop out of the paper unnoticed.
CLAIMS = {
    "Poisson": {
        "PR-1": "Error $\\ge2\\times$ below the large MLP's",
        "PR-2": "Error $\\ge1.3\\times$ below the Fourier-feature network's",
        "PR-3": "Error within $1.3\\times$ of the frequency-matched model's",
        "PR-6 (poisson)": "Error $\\ge1.5\\times$ below the random-frequency circuit's",
        "PR-7 (poisson)": "NTK flatter inside $\\Omega$ than outside (gap $\\ge0.5$)",
        "PR-8 (poisson)": "$\\ge70\\%$ of the gain over the MLP lies inside $\\Omega$",
        "PR-11": "Leaves lazy training before the MLP (NTK drift)",
        "PR-12": "Encoder drift below 0.2",
    },
    "Heat": {
        "PR-4": "No model beats the large MLP by more than 5\\%",
        "PR-6 (heat)": "Error $\\ge1.5\\times$ below the random-frequency circuit's",
    },
    "Helmholtz": {
        "PR-5": "Error ratio to the MLP improves over $k=4,10,20$",
        "PR-7 (helmholtz_k10)": "NTK flatter inside $\\Omega$ than outside, $k=10$",
        "PR-8 (helmholtz_k10)": "$\\ge70\\%$ of the gain over the MLP lies inside $\\Omega$, $k=10$",
    },
    "Design rule": {
        "PR-9": "Higher coverage gives lower error (correlation $\\le-0.7$)",
        "PR-10": "No barren plateau (gradient-variance slope $<0.69$)",
    },
}
# The checks re-tested on the eight-copy circuit (docs/predictions_v2.md).
RETESTED = ("PR-1", "PR-2", "PR-3", "PR-6 (poisson)", "PR-7 (poisson)", "PR-8 (poisson)", "PR-11", "PR-12")
# Confirmed by the pre-registered rule but weaker evidence than that sounds (FINDINGS.md E5,
# E8, E9, E10); the tables mark them and the paper says why.
WEAK_ONE_COPY = ("PR-5", "PR-8 (poisson)", "G-4")
WEAK_EIGHT_COPIES = ("PR-2", "PR-7 (poisson)", "PR-8 (poisson)", "G-4")

GROUNDWATER = {
    "G-1": "Error below 1\\%",
    "G-2": "Error $\\ge1.3\\times$ below the same-size MLP's",
    "G-3": "Error $\\ge1.5\\times$ below the random-frequency circuit's",
    "G-4": "Gain over the MLP lies inside $\\Omega$ ($\\ge70\\%$)",
    "G-5": "Waterlogged length within 5\\% of the exact 713\\,m",
}
# The frequency-matched classical model (c_rff_matched_v2) is not tabulated: it was trained
# at the step size selected for it on Poisson (5e-4, cosine-decayed), at which Adam moves
# its output offset by at most about 5 in 20,000 steps, while the groundwater mound needs
# about 32 (checked from its checkpoints, 2026-09-30). Its 22.9% error measures that step
# size, not what fixed features can do here; the record stays in the adjudication file.
MODELS = (  # (adjudication family, label, parameters)
    ("q_serial_v2", "SMCD circuit, 8 copies", "91"),
    ("q_random_v2", "same circuit, random frequencies", "91"),
    ("c_mlp_matched_v2", "MLP, same size", "91"),
    ("c_mlp", "MLP, large", "8{,}513"),
)


def _load(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _against_baseline(times_lower: float) -> str:
    """The circuit's error against the baseline's, in words."""
    word, r = ("lower", times_lower) if times_lower >= 1 else ("higher", 1 / times_lower)
    digits = 2 if r < 2 else 1 if r < 100 else 0
    return f"${r:,.{digits}f}\\times$ {word}".replace(",", "{,}")


def _power(x: float) -> str:
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def _measured(key: str, v: dict) -> str:
    """The number a verdict rests on."""
    if key == "PR-3":  # recorded as circuit over baseline, the other ratios the other way round
        return _against_baseline(1 / v["measured_ratio"])
    if "measured_ratio" in v:
        return _against_baseline(v["measured_ratio"])
    if key == "PR-4":
        return ", ".join(f"{100 * b:.0f}\\%" for b in v["violators"].values())
    if key == "PR-5":
        first, *rest = v["ratios"].values()
        return f"{first:.4f}, " + ", ".join(f"{r:.2f}" for r in rest)
    if "measured_gap" in v:
        return f"gap ${v['measured_gap']:.1f}$"
    if "overlap_fraction" in v:
        return "no gain" if v["overlap_fraction"] is None else f"{100 * v['overlap_fraction']:.1f}\\%"
    if key == "PR-9":
        return f"${v['by_problem']['poisson']['spearman_rho']:+.2f}$ on Poisson"
    if key == "PR-10":
        return f"slope {v['slope_b']:.2f}"
    if key == "PR-11":
        return f"{v['median_hybrid_drift']:.1f} vs.\\ {_power(v['median_classical_drift'])}"
    if key == "PR-12":
        return f"{v['median_frobenius']:.2f}"
    if key == "G-1":
        return f"{100 * v['median_rel_l2']:.2f}\\%"
    if key == "G-5":
        return f"{v['median_waterlogged_m']:.0f}\\,m"
    return ""


def _cell(rec: dict, key: str, weak: tuple[str, ...]) -> str:
    """A verdict and the number behind it, e.g. "Refuted (1.46x lower)"."""
    verdict = rec[key]["verdict"]
    text = verdict.replace("_", " ").capitalize()
    if verdict == "CONFIRMED":
        text = f"\\textbf{{{text}}}" + ("$^\\dagger$" if key in weak else "")
    measured = _measured(key, rec[key])
    return f"{text} ({measured})" if measured else text


def _confirmed(rec: dict, keys) -> str:
    return f"{sum(rec[k]['verdict'] == 'CONFIRMED' for k in keys)} of {len(keys)}"


def claims_table() -> None:
    one, eight = _load("adjudication_v1_full_corrected.json"), _load("adjudication_v2.json")
    if not one or not eight:
        return
    listed = [key for group in CLAIMS.values() for key in group]
    if set(listed) != set(one):
        raise SystemExit(f"claims_table: checks missing from CLAIMS or from the record: {set(listed) ^ set(one)}")
    rows = []
    for problem, group in CLAIMS.items():
        space = "\\addlinespace[3pt]\n  " if rows else ""
        rows.append(f"  {space}\\multicolumn{{3}}{{l}}{{\\emph{{{problem}}}}} \\\\")
        for key, label in group.items():
            retest = _cell(eight, key, WEAK_EIGHT_COPIES) if key in RETESTED else "---"
            rows.append(f"  {label} & {_cell(one, key, WEAK_ONE_COPY)} & {retest} \\\\")
    body = (
        "\\begin{table}[htbp]\n  \\centering\n  \\footnotesize\n  \\setlength{\\tabcolsep}{5pt}\n  \\begin{tabular}{lll}\n  \\toprule\n"
        "  Claim & One copy & Eight copies \\\\\n  \\midrule\n" + "\n".join(rows) +
        f"\n  \\midrule\n  Confirmed & {_confirmed(one, listed)} & {_confirmed(eight, RETESTED)} \\\\\n"
        "  \\bottomrule\n  \\end{tabular}\n"
        "  \\caption{Every pre-registered check outside groundwater, for one copy of the SMCD circuit\n"
        "    (seeds 0--4) and for eight (held-out seeds 10--14). ``Lower'' and ``higher'' compare the\n"
        "    circuit's median error with the named model's. The checks on $\\Omega$ use one seed and\n"
        "    the two design-rule checks seeds 0--2.\n"
        "    ---: not re-tested. $\\dagger$: confirmed by the registered rule, but weaker evidence than\n"
        "    that sounds; see the text.}\n"
        "  \\label{tab:claims}\n\\end{table}\n")
    (SECTIONS / "claims_table.tex").write_text(
        "% Generated by scripts/report/paper_tables.py from results/adjudication_v1_full_corrected.json\n"
        "% and results/adjudication_v2.json.\n" + body, encoding="utf-8", newline="\n")


def groundwater_tables() -> None:
    one, rec = _load("adjudication_groundwater_v1.json"), _load("adjudication_groundwater_v2.json")
    if not one or not rec:
        return
    fam = rec["families"]
    claims = "\n".join(f"  {label} & {_cell(one, g, WEAK_ONE_COPY)} & {_cell(rec, g, WEAK_EIGHT_COPIES)} \\\\"
                       for g, label in GROUNDWATER.items())
    rows = "\n".join(f"  {label} & {size} & {100 * fam[f]['median_rel_l2']:.2f}\\% & "
                     f"{fam[f]['median_waterlogged_m']:.0f} \\\\" for f, label, size in MODELS if f in fam)
    body = (
        "\\begin{table}[htbp]\n  \\centering\n  \\small\n  \\setlength{\\tabcolsep}{5pt}\n  \\begin{tabular}{lll}\n  \\toprule\n"
        "  Pre-registered claim & One copy & Eight copies \\\\\n  \\midrule\n" + claims +
        f"\n  \\midrule\n  Confirmed & {_confirmed(one, GROUNDWATER)} & {_confirmed(rec, GROUNDWATER)} \\\\\n"
        "  \\bottomrule\n  \\end{tabular}\\\\[8pt]\n"
        "  \\begin{tabular}{lrrr}\n  \\toprule\n"
        "  Model & parameters & median error & waterlogged (m) \\\\\n  \\midrule\n" + rows +
        "\n  \\bottomrule\n  \\end{tabular}\n"
        "  \\caption{Groundwater, held-out seeds 10--14: the pre-registered claims for the SMCD\n"
        "    circuit with one copy and with eight (top), and the median relative $L^2$ error and\n"
        "    waterlogged length of the eight-copy circuit and the models it is compared with (bottom).\n"
        f"    Exact waterlogged length: {rec['exact_waterlogged_m']:.0f}\\,m. $\\dagger$: holds for the other models\n"
        "    too; see the text.}\n"
        "  \\label{tab:gw}\n\\end{table}\n")
    (SECTIONS / "groundwater_tables.tex").write_text(
        "% Generated by scripts/report/paper_tables.py from results/adjudication_groundwater_v1.json\n"
        "% and results/adjudication_groundwater_v2.json.\n" + body, encoding="utf-8", newline="\n")


def main() -> None:
    claims_table()
    groundwater_tables()


if __name__ == "__main__":
    main()

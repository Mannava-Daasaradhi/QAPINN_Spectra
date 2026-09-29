"""Why the design and the copies matter, from exact per-mode errors.

Reads only committed records: results/report/mode_errors.json (Poisson, written from the
checkpoints by scripts/export_mode_errors.py), each groundwater run's prediction.npz,
design_card.json and metrics.json.

- design_vs_random_copies: the eight-copy SMCD circuit against the same circuit with
  random frequencies, every held-out seed, Poisson and groundwater.
- random_reach: the error left at each sine mode k*pi after training, designed against
  random frequencies, with the random circuits' reach marked.
- copies_modes: the error at pi and 15 pi over training for one copy, eight copies and the
  MLP on Poisson.
"""
from __future__ import annotations

import json
import statistics

import matplotlib.pyplot as plt
import numpy as np
from cost_ledger import enumerate_core_matrix_run_ids  # in scripts/, like the report package

from report.common import COLORS, MUTED, REPO_ROOT, save, style

RUNS_DIR = REPO_ROOT / "results" / "runs"
DESIGNED, RANDOM, ONE_COPY, MLP = COLORS["q_serial"], COLORS["q_random"], COLORS["q_parallel"], COLORS["c_mlp"]
EXPERIMENTS = {"poisson": ("v2_poisson_instrumented", "v2_poisson_plain"),
               "groundwater": ("v2_groundwater_quantum",)}
TITLES = {"poisson": "Poisson", "groundwater": "Groundwater"}


def _runs(problem: str, family: str) -> list[tuple[int, str]]:
    out = []
    for exp in EXPERIMENTS[problem]:
        for run_id, info in enumerate_core_matrix_run_ids(REPO_ROOT / "configs" / "exp" / f"{exp}.yaml").items():
            if info["family"] == family and (RUNS_DIR / run_id / "metrics.json").is_file():
                out.append((info["seed"], run_id))
    return sorted(out)


def _rel_l2(run_id: str) -> float:
    return json.loads((RUNS_DIR / run_id / "metrics.json").read_text(encoding="utf-8"))["rel_l2"]


def _reach(run_id: str) -> float:
    """Largest frequency the circuit can produce: the sum of its encoding scalings."""
    card = json.loads((RUNS_DIR / run_id / "design_card.json").read_text(encoding="utf-8"))
    return float(np.abs(np.asarray(card["scalings"], dtype=float)).sum())


def _sine_modes(x: np.ndarray, e: np.ndarray, k_max: int) -> np.ndarray:
    ks = np.arange(1, k_max + 1)
    return (2.0 / len(x)) * np.sin(np.pi * np.outer(ks, x)) @ e


def design_vs_random_copies() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, problem in zip(axes, ("poisson", "groundwater")):
        designed, random = _runs(problem, "q_serial_v2"), _runs(problem, "q_random_v2")
        seeds = [s for s, _ in designed]
        d_vals, r_vals = [_rel_l2(r) for _, r in designed], [_rel_l2(r) for _, r in random]
        x = np.arange(len(seeds))
        ax.bar(x - 0.19, d_vals, width=0.36, color=DESIGNED, label="SMCD circuit, 8 copies")
        ax.bar(x + 0.19, r_vals, width=0.36, color=RANDOM, label="same circuit, random frequencies")
        ratio = statistics.median(r_vals) / statistics.median(d_vals)
        ax.set_yscale("log")
        ax.set_xticks(x, [f"seed {s}" for s in seeds])
        ax.set_title(f"{TITLES[problem]}: designed {ratio:.0f}x lower error (median)" if ratio >= 10
                     else f"{TITLES[problem]}: designed {ratio:.1f}x lower error (median)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("relative L2 error (log)")
    axes[0].legend(loc="center left", fontsize=7)
    fig.tight_layout()
    save(fig, "mechanism_design_vs_random")


def _poisson_final_modes(config: str) -> np.ndarray:
    data = json.loads((REPO_ROOT / "results" / "report" / "mode_errors.json").read_text(encoding="utf-8"))
    rows = [np.abs(np.asarray(r["coeff"])[-1]) for r in data["runs"].values() if r["config"] == config]
    return np.asarray(rows)


def _groundwater_final_modes(family: str, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    from qapinn.config import load_config
    from qapinn.pdes.groundwater import Groundwater

    params = dict(load_config("groundwater", "c_mlp").pde.params)
    pde = Groundwater(**params)
    rows, solution = [], None
    for _, run_id in _runs("groundwater", family):
        with np.load(RUNS_DIR / run_id / "prediction.npz") as p:
            order = np.argsort(p["x"])
            x, u = p["x"][order], p["u"][order]
        exact = pde.head_m(x * params["length_m"])
        rows.append(np.abs(_sine_modes(x, u - exact, k_max)))
        lift = params["head_left"] + (params["head_right"] - params["head_left"]) * x
        solution = np.abs(_sine_modes(x, exact - lift, k_max))
    return np.asarray(rows), solution


def random_reach() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    reach = max(_reach(r) for problem in EXPERIMENTS for _, r in _runs(problem, "q_random_v2")) / np.pi
    k_max = {"poisson": 20, "groundwater": 40}
    for ax, problem in zip(axes, ("poisson", "groundwater")):
        k = np.arange(1, k_max[problem] + 1)
        if problem == "poisson":
            designed = _poisson_final_modes("q_serial_v2")[:, : k_max[problem]]
            random = _poisson_final_modes("q_random_v2")[:, : k_max[problem]]
            for mode, amp in ((1, 1.0), (15, 0.3)):
                ax.bar(mode, amp, width=0.7, color="#d9d9d9", zorder=1)
            ax.set_ylabel("error amplitude at kπ (log)")
        else:
            designed, solution = _groundwater_final_modes("q_serial_v2", k_max[problem])
            random, _ = _groundwater_final_modes("q_random_v2", k_max[problem])
            # The head minus its straight-line lift is symmetric about mid-field, so its even
            # sine modes are zero; only the modes the solution actually has are drawn.
            real = solution > 1e-9
            ax.bar(k[real], solution[real], width=0.7, color="#d9d9d9", zorder=1)
            ax.set_ylim(1e-6, 30)
            ax.set_ylabel("error amplitude at kπ (m, log)")
        ax.axvspan(0.4, reach, color=RANDOM, alpha=0.12, linewidth=0, zorder=0)
        ax.annotate("random circuits'\nreach", (reach, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -4),
                    textcoords="offset points", fontsize=7, color=MUTED, va="top")
        for rows, color, label in ((designed, DESIGNED, "SMCD circuit, 8 copies"),
                                   (random, RANDOM, "same circuit, random frequencies")):
            med = np.median(rows, axis=0)
            ax.plot(k, np.maximum(med, 1e-7), color=color, marker="o", markersize=3.5, linewidth=1.4, label=label,
                    zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("sine mode k (frequency kπ)")
        ax.set_title(f"{TITLES[problem]}: error left after training (median of 5 seeds)", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left", fontsize=7)
    axes[1].annotate("grey: the solution's own modes", (0.98, 0.97), xycoords="axes fraction", ha="right", va="top",
                     fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, "mechanism_random_reach")


def copies_modes() -> None:
    data = json.loads((REPO_ROOT / "results" / "report" / "mode_errors.json").read_text(encoding="utf-8"))
    groups = {
        "q_serial": (ONE_COPY, "-", "SMCD circuit, 1 copy (seeds 0-4)"),
        "q_serial_v2": (DESIGNED, "-", "SMCD circuit, 8 copies (seeds 10-14)"),
        "c_mlp": (MLP, "--", "MLP, 8,513 parameters (seeds 0-4)"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (mode, name) in zip(axes, ((1, "slow wave  sin(πx)"), (15, "fast wave  sin(15πx)"))):
        for config, (color, ls, label) in groups.items():
            runs = [r for r in data["runs"].values() if r["config"] == config]
            steps = np.maximum(np.asarray(runs[0]["steps"]), 1)
            rel = np.asarray([np.abs(np.asarray(r["coeff"])[:, mode - 1]) / abs(r["coeff"][0][mode - 1])
                              for r in runs])
            ax.fill_between(steps, rel.min(axis=0), rel.max(axis=0), color=color, alpha=0.12, linewidth=0)
            ax.plot(steps, np.median(rel, axis=0), color=color, linestyle=ls, marker="o", markersize=3.5, label=label)
        ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training step (log; 1 = start)")
        ax.set_title(f"Poisson, error at the {name}", fontsize=9)
    axes[0].set_ylabel("error / starting error (log)")
    axes[1].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, "mechanism_copies")


def main() -> None:
    style()
    design_vs_random_copies()
    random_reach()
    copies_modes()


if __name__ == "__main__":
    main()

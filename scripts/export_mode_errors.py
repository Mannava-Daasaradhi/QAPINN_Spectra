"""Exact per-mode error of Poisson runs at every checkpoint, from the saved checkpoints.

The spectral-error instrument (xai/specerr.npz) is an FFT on the evaluation grid, whose
bins are 2 pi apart on the unit interval: pi and 15 pi, the two modes of the Poisson
solution, fall exactly halfway between bins. The error of a hard-boundary model vanishes
at both ends of the interval, so its sine series is exact instead: projecting the error
onto sin(k pi x) gives the amplitude at k pi with no leakage (the same projection SMCD's
target spectrum and scripts/make_figures.py's staircase use).

Checkpoints are not committed, so this runs once on a machine that holds them and writes
results/report/mode_errors.json; the report figures read only that file. Runs covered:
the one-copy circuit, MLP and Fourier-feature network of the five-seed core matrix
(seeds 0-4) and the eight-copy circuit and its random-frequency twin of the held-out
re-test (seeds 10-14). Each record keeps the rel_l2 of its final checkpoint, which for
the one-copy circuit is the trained value that scripts/recompute_final_metrics.py
reports, not the value in its metrics.json.

Run: uv run python scripts/export_mode_errors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cost_ledger import enumerate_core_matrix_run_ids

from qapinn.config import ExpConfig
from qapinn.models import build as build_model
from qapinn.pdes import build as build_pde
from qapinn.reference import reference_solution
from qapinn.train.checkpoint import load_checkpoint

RUNS_DIR = REPO_ROOT / "results" / "runs"
OUTPUT = REPO_ROOT / "results" / "report" / "mode_errors.json"
K_MAX = 40
SETS = (  # (experiment config, family names as the configs list them)
    ("core_matrix_full", ("q_serial", "c_mlp", "c_ff")),
    ("v2_poisson_instrumented", ("q_serial_v2",)),
    ("v2_poisson_plain", ("q_random_v2",)),
)


def sine_modes(x: np.ndarray, e: np.ndarray, k_max: int = K_MAX) -> np.ndarray:
    """Coefficients c_k of e(x) = sum_k c_k sin(k pi x) on [0, 1] from uniform samples."""
    ks = np.arange(1, k_max + 1)
    return (2.0 / len(x)) * np.sin(np.pi * np.outer(ks, x)) @ e


def run_record(run_dir: Path) -> dict | None:
    cfg = ExpConfig(**yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
    ckpts = {int(p.stem.split("_")[1]): p for p in (run_dir / "checkpoints").glob("step_*.pt")}
    if not ckpts:
        return None
    pde = build_pde(cfg.pde)
    model = build_model(cfg.model, input_dim=pde.dim, pde=pde, smcd_eps=cfg.smcd_eps,
                        smcd_coverage_target=cfg.smcd_coverage_target)
    grid = pde.eval_grid(cfg.pde.n_eval)
    x = grid.numpy()[:, 0]
    u_ref = reference_solution(pde, grid.numpy()).reshape(-1)
    steps, coeffs, rel = [], [], None
    for step in sorted(ckpts):
        load_checkpoint(model, ckpts[step])
        with torch.no_grad():
            u = pde.apply_hard_bc(grid, model(grid)).numpy().reshape(-1)
        steps.append(step)
        coeffs.append(sine_modes(x, u - u_ref))
        rel = float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref))
    return {
        "family": cfg.model.family,
        "n_replicas": cfg.model.n_replicas or 1,
        "seed": cfg.seed,
        "lr": cfg.train.lr,
        "steps": steps,
        "rel_l2_final": float(f"{rel:.10g}"),
        "coeff": [[float(f"{c:.8g}") for c in row] for row in coeffs],
    }


def main() -> None:
    out = {"k": list(range(1, K_MAX + 1)), "problem": "poisson", "runs": {}}
    for exp, families in SETS:
        for run_id, info in enumerate_core_matrix_run_ids(REPO_ROOT / "configs" / "exp" / f"{exp}.yaml").items():
            if info["problem"] != "poisson" or info["family"] not in families:
                continue
            record = run_record(RUNS_DIR / run_id)
            if record is None:
                print(f"{run_id}: no checkpoints on this machine, skipped")
                continue
            record["config"] = info["family"]
            record["experiment"] = exp
            out["runs"][run_id] = record
            print(f"{run_id} {exp:24s} {info['family']:12s} s{record['seed']}: final rel_l2 {record['rel_l2_final']:.4g}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.relative_to(REPO_ROOT)} ({len(out['runs'])} runs)")


if __name__ == "__main__":
    main()

"""Shot noise of reading a trained groundwater model out on quantum hardware.

On hardware each copy's expectation value <Z>_j at a point x is estimated from S shots,
with variance (1 - <Z>_j^2) / S. The model's water table is u = B + D (b + sum_j w_j <Z>_j),
so its readout variance at x is D(x)^2 sum_j w_j^2 (1 - <Z>_j(x)^2) / S, exactly. This
script evaluates it for the eight-copy SMCD circuit's five held-out groundwater runs, from
their saved final checkpoints, and samples the waterlogged length under that noise. It
covers readout only: training on hardware would also estimate derivatives from shots.

Checkpoints are not committed, so this runs once on a machine that holds them and writes
results/report/readout_noise.json.

Run: uv run python scripts/export_readout_noise.py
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
from qapinn.pdes.groundwater import waterlogged_length_m
from qapinn.train.checkpoint import load_checkpoint

OUTPUT = REPO_ROOT / "results" / "report" / "readout_noise.json"
SHOTS = (1_000, 10_000, 100_000)
THRESHOLD_M = 7.5
N_DRAWS = 200


def readout(run_dir: Path) -> dict:
    cfg = ExpConfig(**yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
    pde = build_pde(cfg.pde)
    model = build_model(cfg.model, input_dim=pde.dim, pde=pde, smcd_eps=cfg.smcd_eps,
                        smcd_coverage_target=cfg.smcd_coverage_target)
    final_step = cfg.train.steps_adam + cfg.train.steps_lbfgs
    load_checkpoint(model, run_dir / "checkpoints" / f"step_{final_step}.pt")
    x = pde.eval_grid(cfg.pde.n_eval)
    with torch.no_grad():
        z = model.encoder(x)
        expvals = torch.cat([model.circuit(z)] + [c(z) for c in model.extra_circuits], dim=-1).numpy()
        weights = model.head.weight.reshape(-1).numpy()
        u = pde.apply_hard_bc(x, model(x)).reshape(-1).numpy()
        mask = pde.bc_mask(x).reshape(-1).numpy()
    var_one_shot = mask**2 * ((weights**2)[None, :] * (1.0 - expvals**2)).sum(axis=1)
    X = x.numpy().reshape(-1) * pde.params["length_m"]
    rng = np.random.default_rng(0)
    out = {"seed": cfg.seed, "noiseless_waterlogged_m": waterlogged_length_m(X, u, THRESHOLD_M), "shots": {}}
    for shots in SHOTS:
        sd = np.sqrt(var_one_shot / shots)
        lengths = [waterlogged_length_m(X, u + rng.normal(size=u.shape) * sd, THRESHOLD_M) for _ in range(N_DRAWS)]
        out["shots"][str(shots)] = {"rms_sd_mm": float(1000 * np.sqrt(np.mean(sd**2))),
                                    "max_sd_mm": float(1000 * sd.max()),
                                    "waterlogged_sd_m": float(np.std(lengths))}
    return out


def main() -> None:
    runs = {}
    ids = enumerate_core_matrix_run_ids(REPO_ROOT / "configs" / "exp" / "v2_groundwater_quantum.yaml")
    for run_id, info in sorted(ids.items(), key=lambda item: item[1]["seed"]):
        if info["family"] == "q_serial_v2":
            runs[run_id] = readout(REPO_ROOT / "results" / "runs" / run_id)
            print(run_id, json.dumps(runs[run_id]))
    summary = {str(s): {k: float(np.median([r["shots"][str(s)][k] for r in runs.values()]))
                        for k in ("rms_sd_mm", "max_sd_mm", "waterlogged_sd_m")} for s in SHOTS}
    record = {"model": "q_serial_v2", "problem": "groundwater", "median_over_seeds": summary, "runs": runs}
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

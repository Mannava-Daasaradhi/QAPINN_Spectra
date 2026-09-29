"""Recompute the final metrics of runs whose metrics.json was measured on a corrupted model.

The gradient-variance instrument (`qapinn.xai.gradvar.gradient_variance`) re-initialised
the quantum parameter group in place and, until 2026-09-30, did not restore it. The
training loop runs it at the final checkpoint, after saving that checkpoint and before
computing the run's final `rel_l2`, `l_inf` and `residual_norm`. So every quantum-family
run whose instrument list included `gradvar` has final metrics measured with a trained
encoder and head around circuit angles at their last random draw. The saved final
checkpoint is the trained model, so the true values are recoverable exactly.

This script re-evaluates each affected run's final checkpoint with the training loop's
own metric function and writes results/final_metrics_corrected.json:
{run_id: {"rel_l2", "l_inf", "residual_norm", "recorded_rel_l2", ...}}. It does not
modify any run's metrics.json. Checkpoints are not committed, so it needs a machine that
holds them (or a retrained run: training is deterministic per seed and device).

--verify additionally repeats the old instrument's re-initialisation on the run's own
device and checks that the metric of the resulting model equals the recorded one, which
confirms the cause run by run.

Run: uv run python scripts/recompute_final_metrics.py [--verify] [--write]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from adjudicate_predictions import portable_record

from qapinn.config import ExpConfig
from qapinn.models import build as build_model
from qapinn.pdes import build as build_pde
from qapinn.train.checkpoint import load_checkpoint
from qapinn.train.loop import _compute_metrics
from qapinn.xai import _GRADVAR_N_SAMPLES, _GRADVAR_N_SAMPLES_SMOKE
from qapinn.xai.gradvar import DEFAULT_BATCH_SEED, _reinit_param, _select_params

RUNS_DIR = REPO_ROOT / "results" / "runs"
OUTPUT = REPO_ROOT / "results" / "final_metrics_corrected.json"
QUANTUM_FAMILIES = ("q_serial", "q_random", "q_parallel", "q_octave")


def affected_runs() -> list[Path]:
    """Completed quantum-family runs whose final checkpoint ran the gradvar instrument."""
    out = []
    for metrics in sorted(RUNS_DIR.glob("*/metrics.json")):
        cfg = yaml.safe_load((metrics.parent / "config.yaml").read_text(encoding="utf-8"))
        instruments = cfg["train"].get("instruments")
        if cfg["model"]["family"] in QUANTUM_FAMILIES and (instruments is None or "gradvar" in instruments):
            out.append(metrics.parent)
    return out


def _load(run_dir: Path, device: str):
    cfg = ExpConfig(**yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
    pde = build_pde(cfg.pde)
    model = build_model(cfg.model, input_dim=pde.dim, pde=pde, smcd_eps=cfg.smcd_eps,
                        smcd_coverage_target=cfg.smcd_coverage_target, noise=cfg.train.noise)
    final_step = cfg.train.steps_adam + cfg.train.steps_lbfgs
    load_checkpoint(model, run_dir / "checkpoints" / f"step_{final_step}.pt")
    return cfg, pde, model.to(device), final_step


def _old_gradvar_reinit(model, n_samples: int) -> None:
    """The draws the unfixed instrument left in place: n_samples re-initialisations of
    the quantum group with its generator, exactly as gradient_variance makes them."""
    params = _select_params(model, "quantum")
    device = params[0].device
    reinit_gen = torch.Generator(device=device).manual_seed(DEFAULT_BATCH_SEED + 1)
    for _ in range(n_samples):
        for p in params:
            _reinit_param(p, reinit_gen)


def recompute(run_dir: Path, verify: bool) -> dict:
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    recorded = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_device = "cuda" if "cuda" in str(provenance.get("device")) and torch.cuda.is_available() else "cpu"

    cfg, pde, model, final_step = _load(run_dir, run_device)
    grid = pde.eval_grid(cfg.pde.n_eval).to(run_device)
    trained = _compute_metrics(model, pde, grid, cfg.train.bc_mode)
    entry = {
        "problem": cfg.pde.name,
        "family": cfg.model.family,
        "seed": cfg.seed,
        "noise": cfg.train.noise,
        "checkpoint_step": final_step,
        "rel_l2": trained["rel_l2"],
        "l_inf": trained["l_inf"],
        "residual_norm": trained["residual_norm"],
        "recorded_rel_l2": recorded["rel_l2"],
    }
    if verify:
        if run_device != str(provenance.get("device")).split(":")[0]:
            entry["verified"] = None  # the generator's draws depend on the device
        else:
            # A --smoke run (20 Adam + 5 L-BFGS steps) drew the instrument's smaller sample.
            smoke = (cfg.train.steps_adam, cfg.train.steps_lbfgs) == (20, 5)
            _old_gradvar_reinit(model, _GRADVAR_N_SAMPLES_SMOKE if smoke else _GRADVAR_N_SAMPLES)
            buggy = _compute_metrics(model, pde, grid, cfg.train.bc_mode)["rel_l2"]
            entry["verified"] = portable_record(buggy) == portable_record(recorded["rel_l2"])
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="reproduce each recorded value from the checkpoint")
    parser.add_argument("--write", action="store_true", help=f"write {OUTPUT.relative_to(REPO_ROOT)}")
    parser.add_argument("--only", nargs="+", metavar="RUN_ID",
                        help="recompute only these runs; with --write, update their entries in place")
    cli = parser.parse_args()

    report, missing = {}, []
    for run_dir in affected_runs():
        if cli.only and run_dir.name not in cli.only:
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        final_step = cfg["train"]["steps_adam"] + cfg["train"]["steps_lbfgs"]
        if not (run_dir / "checkpoints" / f"step_{final_step}.pt").is_file():
            missing.append(run_dir.name)
            continue
        entry = recompute(run_dir, cli.verify)
        report[run_dir.name] = entry
        flag = "" if "verified" not in entry else f"  reproduced={entry['verified']}"
        print(f"{run_dir.name} {entry['problem']:10s} {entry['family']:10s} s{entry['seed']}: "
              f"recorded {entry['recorded_rel_l2']:.4g} -> trained {entry['rel_l2']:.4g}{flag}", flush=True)

    print(f"{len(report)} runs recomputed, {len(missing)} without a local checkpoint: {missing}")
    if cli.verify:
        checked = [e["verified"] for e in report.values() if e.get("verified") is not None]
        print(f"reproduced the recorded rel_l2 exactly: {sum(checked)} of {len(checked)} checked")
    if cli.write:
        if cli.only and OUTPUT.is_file():
            report = {**json.loads(OUTPUT.read_text(encoding="utf-8")), **report}
        OUTPUT.write_text(json.dumps(portable_record(report), indent=2, sort_keys=True) + "\n",
                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

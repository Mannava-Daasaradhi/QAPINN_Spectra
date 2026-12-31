# Changelog

## Unreleased — branch `v2` (2026-09-28 to 2026-09-30)

The pre-registered protocol finished at five seeds, an improved quantum model (circuit
copies) re-tested on fresh seeds, an applied problem (groundwater under canal-irrigated
farmland), and a bug that corrupted every quantum run's recorded final error. Design:
`docs/superpowers/specs/2026-09-28-v1-completion-v2-groundwater-design.md`. Details and
numbers: FINDINGS.md, "Post-submission errata (2026-09-30)" and "After the submission".

### Added

- **Full protocol.** `configs/exp/core_matrix_full.yaml`, `coverage_sweep_full.yaml` and
  `depth_sweep_full.yaml` run `docs/predictions.md` as written (five seeds, full budget,
  two qubit counts); `adjudicate_predictions.py --protocol full` writes
  `results/adjudication_v1_full.json`.
- **Circuit copies** (`n_replicas` in `SerialHybrid`): K copies of the SMCD circuit with
  their own angles, mixed by a linear head. Selected on tuning seeds 0–2 by a rule
  committed before the lab ran (`scripts/select_v2_config.py`,
  `results/lab_selection.json`): eight copies, learning rate 1e-2.
- **Groundwater problem** (`configs/pde/groundwater.yaml`, `src/qapinn/pdes/groundwater.py`):
  steady Dupuit flow between two rivers under six leaking canals, closed-form solution,
  waterlogged length as the practical answer. Pre-registered for the one-copy models
  (`docs/predictions_groundwater.md`) and for circuit copies (`docs/predictions_v2.md`),
  both committed and pushed before their runs; `scripts/adjudicate_groundwater.py`.
- **Re-test on fresh seeds 10–14** of the eight-copy model on Poisson
  (`adjudicate_predictions.py --protocol v2`) and groundwater.
- **Exact per-mode errors** (`scripts/export_mode_errors.py` →
  `results/report/mode_errors.json`) and mechanism figures (`scripts/report/fig_mechanism.py`);
  readout shot noise of the trained groundwater model (`scripts/export_readout_noise.py`
  → `results/report/readout_noise.json`).
- `tasks.py report` / `make report`: every report figure, data file and table from
  committed records.
- The WISER report (`paper/wiser_report/`) and a rewritten `paper/main.tex` (22 pages).

### Fixed

- **The gradient-variance instrument left the circuit re-initialised**
  (`src/qapinn/xai/gradvar.py`). It runs at the final checkpoint, after the checkpoint is
  saved and before the final metrics are computed, so every quantum run that recorded it
  (the core matrix, coverage and depth sweeps) has `metrics.json` values measured with the
  circuit angles at a random draw. Confirmed by reproducing each recorded value from the
  saved checkpoint. The instrument now restores the parameters, and a test checks that no
  instrument changes a model. `scripts/recompute_final_metrics.py` re-evaluates the
  affected runs' final checkpoints into `results/final_metrics_corrected.json`;
  `adjudicate_predictions.py --corrected` writes `results/adjudication_corrected.json` and
  `results/adjudication_v1_full_corrected.json` next to the original records, which are
  unchanged. All 160 affected runs reproduce their recorded value from the checkpoint
  exactly. At the full protocol 6 of 15 checks were confirmed and 4 of 15 are on the
  trained models: the heat design-vs-random ratio is 1.46x (under the 1.5x bar), on
  Poisson the random-frequency circuit is more accurate than the one-copy designed
  circuit, and two hybrid families beat the MLP on heat, which the smoothing-operator
  prediction ruled out. The submitted record stays at 3 of 15.
- **Run records not committed.** The 206 runs behind the full-protocol, v2, lab and
  groundwater verdicts were on disk only; they are now in `results/runs/` (checkpoints
  excepted, and twelve design cards of 3–843 MB that `smcd()` regenerates from each
  config). A fresh clone regenerates every verdict file byte for byte.
- `results/runs_index.csv` was stale on this branch (the full-protocol config relabels
  the core runs).

### Changed

- CI also regenerates the full-protocol, v2, groundwater, lab-selection and corrected
  records and runs the v2 and groundwater pre-registration checks.
- The paper and the WISER report no longer rest any claim on (FINDINGS.md E7–E10):
  the NTK decay-exponent gap of the eight-copy circuit (a floating-point artifact), the
  share of the improvement inside Ω as evidence for the design (every model scores
  98–100%), the one-copy heat comparisons (corrupted final metrics), the comparison with
  the Fourier-feature network (diverged at its selected learning rate on the held-out
  seeds), and the frequency-matched model on groundwater (limited by its step size).
- The paper reports every pre-registered claim with its verdict again, including those that
  failed (Section 5.6; 5 of 20 checks confirmed with one copy, 10 of 13 with eight). From
  2026-09-29 it had presented only the claims that held. `scripts/report/paper_tables.py`
  generates both verdict tables from the corrected records and stops if a recorded check is
  missing from them.

## 1.1.1 — 2026-09-27

Fixes found by the first CI runs on GitHub's Linux runners, a corrected abstract, and a
smaller `results/`. No result changed.

- Removed 298 development smoke runs and incomplete runs from `results/runs/` (4,974
  files, 9.3 MB). No figure, verdict or test read them, and none was in
  `results/runs_index.csv`. They remain in the history and in tag `v1.0-submission`.

- `results/adjudication.json`: all 15 verdicts and their numbers as a committed,
  machine-readable record (`python scripts/adjudicate_predictions.py --write`). Floats
  are rounded to 10 significant digits so the record compares exactly across machines.
  CI regenerates it and requires an exact match.
- Figures are byte-identical only on the machine that drew them. Linux rasterizes all 20
  PNGs, and the 7 PDFs with raster content (heatmaps, loss landscape), slightly
  differently from Windows (anti-aliasing and float rounding). The other PDFs and all
  JSON and CSV outputs match exactly. `scripts/compare_figures.py` checks each PNG
  against the committed one with a pixel tolerance: size within 2 px, and at most 2% of
  pixels changed by more than a quarter of the colour range after the best alignment. On
  the same machine it reports every figure identical. The submitted, wrong-band Poisson
  heatmap fails it: different size, and 61.5% of pixels changed even when cropped to
  match.
- CI: `astral-sh/setup-uv` is pinned to an exact version (no floating `@v10` tag
  exists), and the test job checks out full history (the pre-registration check verifies
  commit ancestry, which a depth-1 clone lacks). Regenerated figures are uploaded as a
  build artifact.
- `tasks.py repro-all` refreshes `results/adjudication.json`.
- The paper's abstract now states the results. It described only the method, and said
  the XAI instruments "prove the mechanism", which the adjudicated results do not
  support.

## 1.1.0 — 2026-09-25 (post-submission)

Changes after the WISER 2026 BQP Challenge. The judged version is tag `v1.0-submission`
(`d20e961`). None of the 15 pre-registered verdicts changed, and no experiment was re-run.

### Corrected (see FINDINGS.md, "Post-submission errata")

- **PR-8, Poisson: 99.9% of the improvement lies inside Ω, not 71.3%.** The overlap code
  folded the symmetric frequency set Ω onto |ω| while Poisson's error spectrum is
  two-sided, so the mirrored half of Ω counted as outside. Verdict unchanged (CONFIRMED).
- **PR-7, Helmholtz k=10: the decay-exponent gap is −8.37, not −9.67.** The old number
  predates PR-7's switch to committed data (`16ff015`). Verdict unchanged (REFUTED).
- **Paper figures marked the wrong band.** `tasks.py figures` shaded the design card's four
  encoding scalings as Ω instead of the realised frequency set in every `freq_heatmap_*`
  and in `ntk_spectrum_p1/p4`. Adjudication always used the correct Ω.
- Caveats added to F1 (coverage sweep: 9 distinct measurements, reduced budget, ordering
  reverses at full budget), F5/F13 (Helmholtz k=10/20 "parity" is between models that all
  score rel-L2 ≈ 1) and F2 (classical baselines were not size-matched).

### Fixed

- Figure regeneration is deterministic. PDFs no longer embed a timestamp, and the
  adjudicator and `tasks.py figures` draw identical figures from one Ω source, so on a
  given machine running either leaves the working tree clean. (Across operating systems
  raster pixels still differ slightly; see 1.1.1.)
- The test suite no longer writes into the committed `results/`. `test_runner.py` and
  one XAI test trained into `results/runs/`, and one of them deleted a committed smoke run
  that a later test recreated on CUDA. That is the "determinism violation" noted during
  T4.9. It was CPU-vs-CUDA rounding (1e-15 in rel-L2 on the run re-checked), not
  same-device nondeterminism.
  `test_size_matching.py` rewrote `results/size_matching.json`. A new
  `QAPINN_RESULTS_DIR` variable and an autouse fixture now keep every test in a temp
  directory.
- Re-running a config into its existing run directory (a retry after a crash, or
  `sweep --no-resume`) appended to `xai/specerr.npz` instead of replacing it. This is the
  root cause of the duplicate-row corruption `scripts/dedupe_specerr.py` repaired in 10
  core-matrix runs. `train()` now clears a run's old instrument output first.
- `scripts/verify_preregistration.py` run directly exited 1: it scanned development smoke
  runs that predate pre-registration. It now checks the six pre-registered experiments:
  181 runs, 0 violations.
- `tasks.py figures` returned 0 even when a figure errored, and `--strict` could never
  pass because of the deliberately excluded staircase figure.
- `tasks.py slides` passed an argument list with `shell=True`, which ran a bare `npx` on
  Linux.
- Figure legibility: the headline figure's ρ labels overlapped the data and printed
  p = 3.2e-5 as "p=0.000"; the ablation figure was a six-panel strip whose text was ~3 pt
  at page width; the decision map collapsed five of six problems onto one point; heatmap
  axis labels were clipped and the Ω band was lost in a ±3,200 axis.
- A dropped `≈` glyph and straight double quotes in the paper source.
- Six cited references had no authors, and some had no year or venue either (the arXiv
  IDs were in `refs.bib` but never printed). They were completed from arXiv and Crossref
  metadata, and each cited arXiv ID was checked to exist and match its title.

### Added

- CI (GitHub Actions): lint, the test suite, and checks that regenerating from committed
  results reproduces the committed files (see 1.1.1 for the final form).
- `tasks.py repro-all`, previously a stub: every experiment sweep (resumable), figures,
  adjudication and the pre-registration check.
- `configs/exp/baseline_tuning_confirm.yaml`: the config behind F14's four full-budget
  runs, which were launched without one. A test pins it to their exact run IDs.
- Figures embedded in the paper (21 pages; the submitted version, 15 pages, had none) and
  an errata section.
- `results/README.md`, and `results/runs_index.csv` (generated by `scripts/index_runs.py`)
  mapping every run ID to its experiment.
- `CITATION.cff`, this changelog, and the Demo Day deck (`slides/demoday/`).
- The `v1.0-submission` tag, planned in T5.15 but never created.

### Changed

- `pytest` moved from runtime to dev dependencies; package metadata added to
  `pyproject.toml`; version 1.1.0.
- Lint-clean under ruff 0.16's default rules.
- Removed empty `.gitkeep` files from directories that have content.

## 1.0.0 — 2026-08-07 (`v1.0-submission`)

The version submitted to and judged at the WISER Summer Program 2026 Industry Challenge.

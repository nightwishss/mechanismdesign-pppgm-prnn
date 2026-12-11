# PP-PGM and PRNN: reproducible experiments

Code and numerical results for multi-dimensional, multi-facility location with
closest-facility Euclidean costs. The repository is organized by the sections of
the paper. It contains no manuscript, LaTeX source, rendered figures,
or PDFs.

## Start here

The recorded environment is **Python 3.10.19, PyTorch 2.2.2, NumPy 1.26.4**.
Use Python 3.10 and install the two numerical dependencies:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify_numeric_results.py
python tools/export_numeric_results.py
python section_02_sp_mechanisms/verify.py
python section_03_prnn/smoke_test.py --device cpu
```

The first two scripts validate the saved per-profile arrays and rebuild the
numerical tables without training or plotting. The mechanism tests check the
implementation, and the smoke run exercises the training and deviation search
with deliberately small budgets. Formal experiments have their own fixed-budget
entry points below.

## Sections and experiments

| Directory | Contents | Numerical tables |
|---|---|---|
| `section_02_sp_mechanisms/` | Public-partition median and incentive checks | Mechanism tests |
| `section_03_prnn/` | PRNN training/evaluation overview and smoke test | Training pipeline |
| `section_04_experiments/4_1_1_main_benchmark/` | Main two-dimensional comparison | 1–2, 8–10 |
| `section_04_experiments/4_1_2_phantom_selection/` | Single-start phantoms, three-start selection, contextual repeated anchors | 3–5 |
| `section_04_experiments/4_1_3_learning_baselines/` | One-dimensional MoulinNet and RegretNet-nm comparisons | 6 |
| `section_04_experiments/4_1_4_scalability/` | Larger 2D and 3D instances | 12 |
| `appendix_b_search_audit/` | Weak versus union/Strong deviation searches | 11 |
| `src/` | Shared numerical mechanisms, models, training and evaluation | Configuration summary in 7 |
| `results/reference/` | Saved configurations, training histories, per-profile costs and gains | Reference data |
| `results/tables/` | Recomputed CSV tables | 1–12 |

Each section provides its command and protocol. The shared core files retain the
numerical implementation used for the reported runs. Section entry points make
the paths portable and direct new output to `runs/`, separate from the reference
results.

## What can be reproduced

**Saved numerical summaries.** Costs and unilateral-gain arrays are included as
NPZ, with configurations and summary metadata in JSON. The verification scripts
recompute means and sample standard deviations across seeds. NPZ files contain
numeric arrays and can be loaded with `allow_pickle=False`.

**Phantom mechanisms.** The small selected phantom coordinates and context-anchor
weights are included as JSON, together with the numerical inputs needed for
replay. These rules can be reconstructed without binary model checkpoints.

**Full PRNN and reference-network training.** Training scripts, data-generation
seeds, optimizer settings and evaluation budgets are included. Large neural
checkpoints and optimizer-state binaries are deliberately omitted from this code
and numerical-results version. To reevaluate those networks, run training first;
reading saved arrays is a different operation. The original main and learning
runs used Apple MPS, while the three-start and context experiments used CPU.
Floating-point differences across hardware can affect a fresh training run.

All experiments use synthetic locations. Public influence groups and phantom
parameters stay fixed under an individual deviation. The PRNN terminal search
holds the other reports fixed and evaluates the deviating agent at her true
location. Saved detected gains are finite-search estimates, not certificates of
strategyproofness for neural mechanisms.

## New runs

The top-level dispatcher runs the same section protocols:

```sh
python reproduce.py --experiment main --device cpu
python reproduce.py --experiment uniform
python reproduce.py --experiment context-replay
# Full training of all experiments (choose an empty run directory):
python reproduce.py --experiment all --device cpu --output runs/full_run
```

Individual section commands:

```sh
python section_04_experiments/4_1_1_main_benchmark/run.py --device cpu
python section_04_experiments/4_1_2_phantom_selection/run_single_start.py --device cpu
python section_04_experiments/4_1_2_phantom_selection/uniform_initialization/run.py
python section_04_experiments/4_1_3_learning_baselines/run.py --device cpu
python section_04_experiments/4_1_4_scalability/run.py --device cpu
python appendix_b_search_audit/run.py --device cpu
```

The single-start comparison and search audit reuse the corresponding main-case
checkpoint when it exists under the same run root. See the contextual-anchor
subdirectory for its training and saved-parameter replay commands.

This public repository provides code, documentation, and numerical results.
Manuscripts and rendered figures are not included.

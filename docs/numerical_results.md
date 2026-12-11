# Numerical results

`results/reference/` contains the numerical outputs reported in the paper. Files are organized by experiment and seed. The archive excludes manuscripts, LaTeX, rendered figures and large model checkpoints.

## Recompute the numeric tables

From the repository root:

```sh
python tools/export_numeric_results.py
python tools/verify_numeric_results.py
```

These commands need NumPy only. They validate saved arrays and write CSV/JSON; they do not train models or produce figures. `export_numeric_results.py` writes one CSV for each table. `verify_numeric_results.py` also checks archive hashes and compares the rounded numeric cells against `results/published_numeric_values.json`.

| CSV | Experiment |
|---|---|
| `table01_main_benchmark.csv` | Two-dimensional main benchmark |
| `table02_cost_rankings.csv` | Lowest mean costs and PRNN reductions |
| `table03_single_start_phantoms.csv` | Single-start fitted phantoms and PRNN |
| `table04_uniform_initialization.csv` | Symmetric, diagonal and horizontal phantom initialization |
| `table05_context_anchors.csv` | Five context-informed mechanisms in two scenarios |
| `table06_one_dimensional_learning.csv` | MoulinNet, RegretNet-nm and additional comparisons |
| `table07_training_configuration.csv` | Shared PRNN training configurations |
| `table08_terminal_gains_k1.csv` | Main-benchmark terminal gains, one facility |
| `table09_terminal_gains_k2.csv` | Main-benchmark terminal gains, two facilities |
| `table10_terminal_gains_k3.csv` | Main-benchmark terminal gains, three facilities |
| `table11_search_strength.csv` | Weak search versus the union with multistart search |
| `table12_large_scale.csv` | Two- and three-dimensional scale demonstrations |

CSV tables use one row per method/configuration, so they can be filtered and analyzed without parsing presentation-oriented formatting. All values retain full precision; the verification script applies the table-specific rounding only when checking the published numerical cells. `per_seed_metrics.json` retains the separate replication values.

## Arrays and aggregation

- Main, single-start phantom, one-dimensional and scale outputs contain individual costs, unilateral gains, and the checked-agent identities in NPZ files. JSON files record seeds, split sizes, evaluation budgets, training configurations and original summaries.
- Uniform-initialization outputs contain facilities, per-profile total costs and paired differences from the no-phantom rule. The validation-selected row is retained in the raw results; Table 4 displays the five constituent rules.
- Context outputs contain true positions, public context, facilities, anchors, individual costs, detected gains and best reports. Only the five methods appearing in Table 5 are included. Their costs are also checked directly from the saved geometry. The test sample has 1,000 profiles per scenario/seed and is distinct from the initial training-protocol test stream.
- Search-strength outputs contain the complete weak and strong gain arrays. Strong is the pointwise union of weak and multistart findings; the main tables use the multistart search alone.

Social cost is summed across agents before averaging across profiles. Mean detected gain averages agent–profile pairs. Mean profile-maximum detected gain first maximizes over checked agents and then averages profiles. Across-seed dispersion is the sample standard deviation (`ddof=1`); the scale examples have one seed, so their CSV seed-SD fields are empty. Table 4 percentages are averaged across the three within-seed percentage reductions.

## Provenance and reproduction scope

`results/source_manifest.json` records source-collection labels, relative paths, original SHA-256 values and packaged SHA-256 values. NPZ arrays are byte-identical copies. JSON numerical values are unchanged; local absolute provenance paths have been replaced by portable labels. Paths beginning with `not_bundled/` explicitly identify omitted checkpoint/data tensors, not files claimed to exist in this repository.

The numeric-table checks reaggregate saved outputs. Re-evaluating the main PRNN models requires rerunning the training entry points to create checkpoints. Synthetic data can be regenerated from the recorded split seeds. Training was run with PyTorch 2.2.2 and NumPy 1.26.4; the main small-case runs used Apple MPS, while the initialization diagnostic and context calibration used CPU. Fresh training on other hardware can produce different floating-point trajectories, so numeric aggregation and training reproduction are separate operations.

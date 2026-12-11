# Section 4.1.2 — Context-informed repeated anchors

This module reproduces the two-dimensional context experiment (Table 5): 10 agents, two facilities, and two public influence groups of five. Each agent can use the nearest facility. A public direction informs two anchors; the anchors are combined with current reports by the same coordinate-median mechanism.

The five evaluated rules are the phantom-free median, historical-quantile anchors, public-direction corners, 12-parameter calibrated anchors, and the context-only learned layout. Models are fitted separately for stable hotspots and hidden common translation. The predictor observes the public direction, not the translation or the current reports.

## Reproduce the reported numbers

From the repository root, with the documented NumPy/PyTorch environment installed:

```sh
python section_04_experiments/4_1_2_phantom_selection/context_anchors/context_anchors.py evaluate --output runs/context_reference_evaluation
```

This loads the small numeric JSON parameter files in `reference_parameters/`, regenerates the same independent 1,000-profile test set for each scenario and seed, and recomputes all costs and the unilateral deviation search. It writes JSON, CSV, and NumPy arrays only. It does not retrain or select models on the test data.

For a quick service-cost replay without the deviation search, add `--cost-only`. Those outputs explicitly state that incentive gains were not evaluated.

To replay and automatically compare against the original per-seed numeric targets:

```sh
python section_04_experiments/4_1_2_phantom_selection/context_anchors/context_anchors.py verify-reference --output runs/context_reference_check
```

This also writes `verification.json` and fails if a metric differs by at least `2e-6`. The packaged replay was checked for all 30 records, including the complete incentive search, with zero difference in all four reported metrics.

## Train from scratch

```sh
python section_04_experiments/4_1_2_phantom_selection/context_anchors/context_anchors.py train --output runs/context_training
python section_04_experiments/4_1_2_phantom_selection/context_anchors/context_anchors.py evaluate --parameters runs/context_training/parameters --output runs/context_retrained_evaluation
```

Both commands require an empty output directory, so reference results and previous runs are not silently overwritten. `--scenarios stable_context` and `--seeds 0` can run a subset. Defaults cover both scenarios and all three seeds. The implementation uses CPU and one thread, matching this experiment's recorded environment: Python 3.10.19, PyTorch 2.2.2, NumPy 1.26.4.

## Training and test protocol

Each scenario/seed has 2,000 training profiles and 512 validation profiles. Historical longitudinal quartiles and a transverse median initialize an affine map from the two-dimensional public direction to the four anchor coordinates (eight weights, four biases). Box clipping keeps anchors in `[0,1]^2`.

The context-only layout receives 1,000 Adam updates. Its learned affine map then initializes two separate median models with two or four copies of each group's anchor; each receives another 1,000 updates. Learning rate is 0.01 and batch size is 128. Validation is checked at initialization and every 25 updates; exact ties retain the earlier checkpoint. The phantom-free rule and the two positive counts are compared on validation, with smaller counts breaking exact ties. The full selection budget is 3,000 updates per scenario/seed; a chosen positive-count path uses 2,000. The saved reference fits selected four copies in both families for every scenario and seed.

Table 5 uses the independent test stream at offset `30000000`, with no overlap with fitting or validation. The data generator also defines an auxiliary test stream at offset `20000000`; this stream is not used for Table 5.

For incentive evaluation, 128 test profiles and all ten agents are checked. Candidate reports comprise truth, an 11-by-11 grid, and 32 uniform candidates per agent. Only one agent's report changes at a time; public context, model parameters and groups remain fixed. These are finite-search detected gains. The structural SP guarantee is separate from the numerical search.

## Files and output schema

- `context_anchors.py`: mechanism, training, data generation, independent evaluation and CLI.
- `test_context_anchors.py`: checks affine initialization, the exact repeated-median identity, JSON parameter round trips, and all 30 reference service-cost records.
- `reference_parameters/<scenario>/seed<seed>/`: four saved model parameter files and the validation-count selection record. The corner rule needs no trained parameters. All files are plain JSON; no pickle/model binary is needed to replay the results.
- `reference_parameters/reference_metrics.json`: the 30 original seed/method numeric targets.
- `reference_parameters/source_parameter_hashes.json`: original checkpoint hashes and relative provenance names.

An evaluation writes `summary.csv`, `summary.json`, its configuration/environment, and per-scenario/per-seed `.json` / `.npz` results. Each `.npz` includes positions, public context, anchors, facility locations, individual costs, social costs and paired differences; a full evaluation additionally includes best candidate reports and detected gains.

The output method names are `no_phantom`, `historical_quantiles`, `public_direction_corners`, `calibrated_phantoms` and `context_only_layout`. Each JSON row also gives `source_method`: for the saved fits these are respectively `no_phantom`, `quantile_m4`, `corner_m4`, `neural_finetuned_m4` and `context_constant`. A retrained fit follows its validation-selected count rather than hard-coding four copies.

Run the small checks with:

```sh
python -m unittest discover -s section_04_experiments/4_1_2_phantom_selection/context_anchors -p 'test_*.py' -v
```

## Packaging changes

The quantile estimator, affine initialization, median decoder, training loop, data generators and unilateral search follow the archived code. The two audit functions were extracted from the older pilot module; that unrelated larger neural pilot is not included. Outputs use explicit local run directories and portable JSON instead of machine-specific paths and pickled reference checkpoints. Only the five reported methods are exposed; the unused shared-report ablations and initial-test result exports are omitted. Counts two and four and their validation selection remain part of training.

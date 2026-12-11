# Section 4.1.2 — Uniform phantom initialization (Table 4)

Three initializations use the same training/validation/test data, public partition,
Gaussian perturbation and 500 minibatches per seed. The validation set selects
both the checkpoint and the final method, including the no-phantom rule.

From the repository root:

```sh
python section_04_experiments/4_1_2_phantom_selection/uniform_initialization/run.py
python section_04_experiments/4_1_2_phantom_selection/uniform_initialization/verify_reference.py
```

The first command fits all three starts for seeds 0, 1, 2 on CPU and writes only
under `runs/uniform_initialization/`. `--output` chooses another run directory.
The second reconstructs the saved facilities and numerical costs without training.

`inputs/` contains the exact numeric train/validation/test arrays, plus the shared
noise and minibatch indices for verification. `reference_parameters/` stores only
numeric phantom coordinates, public groups, and validation choices. The saved
single-start comparison was originally trained on MPS; it is replayed from its
frozen coordinates, not relabeled as a new CPU fit. The three-start solver,
seeds, optimizer, budgets and selection criteria are unchanged.

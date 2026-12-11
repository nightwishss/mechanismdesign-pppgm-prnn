"""Three-start phantom selection with shared data, perturbations, and minibatches.

The optimizer and validation rule match the saved experiment. Input tensors are
stored as NumPy arrays; the published single-start parameters are stored as JSON.
"""
from __future__ import annotations

import copy
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

MODULE = Path(__file__).resolve().parent
REPO = MODULE.parents[2]
OUT = REPO / "runs/uniform_initialization"
sys.path.insert(0, str(REPO / "src"))
from core import PublicPartitionMedian

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

BRANCHES = ("symmetric", "role_diagonal", "role_horizontal")
PROTOCOL = {
    "date": "2026-12-10",
    "purpose": "Uniform phantom initialization comparison using the same data, public partition, and two phantoms per group",
    "seeds": [0, 1, 2], "d": 2, "n": 10, "K": 2,
    "data": "Shared Uniform data: train 2000, validation 256, test 300 per seed",
    "public_partition_seed": "1000 + seed; identical across branches and counterfactual reports",
    "phantoms_per_group": 2,
    "initialization_centers": {
        "symmetric": [[[1/3, 1/3], [2/3, 2/3]], [[1/3, 1/3], [2/3, 2/3]]],
        "role_diagonal": [[[1/3, 1/3], [1/3, 1/3]], [[2/3, 2/3], [2/3, 2/3]]],
        "role_horizontal": [[[1/4, 1/2], [1/4, 1/2]], [[3/4, 1/2], [3/4, 1/2]]],
    },
    "noise": "One shared Gaussian tensor per seed, SD .05, added to all branch centers; clip initial values to [.01,.99]",
    "parameters": "8 unconstrained logits, sigmoid to [0,1]",
    "optimizer": "Adam", "learning_rate": .03, "steps_per_branch": 500,
    "batch_size": 128, "batch_stream": "Identical precomputed indices across all three branches within seed",
    "checkpoint_evaluation": "initialization, step 1, and every 25 steps",
    "checkpoint_selection": "minimum validation SC; keep earliest step on exact tie",
    "candidate_selection_order": ["no_phantom", *BRANCHES],
    "candidate_selection": "minimum validation SC among no-phantom and the three frozen branch checkpoints; listed order resolves exact ties",
    "total_training_budget": "3 branches x 500 updates per seed = 1500; the single-start comparison uses 500 updates per seed",
    "test_policy": "No test-cost access until all three checkpoints and candidate choice for the seed are frozen; no post-test extra candidate or tuning",
    "single_start_reference": "Evaluate the saved single-start phantom parameters separately from the three CPU initialization runs.",
    "device": "CPU", "threads": 1,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def profile_sc(positions, facilities):
    return torch.linalg.vector_norm(positions[:, :, None, :] - facilities[:, None, :, :], dim=-1).min(-1).values.sum(-1)


@torch.no_grad()
def mean_sc(mech, x):
    return float(profile_sc(x, mech(x)).mean())


def fit_branch(name, seed, data, noise, batch_indices, output):
    public_seed = 1000 + seed
    initial = (torch.tensor(PROTOCOL["initialization_centers"][name], dtype=data["train"].dtype) + noise).clamp(.01, .99)
    raw = torch.nn.Parameter(torch.logit(initial))
    optimizer = torch.optim.Adam([raw], lr=PROTOCOL["learning_rate"])
    best_phi = initial.clone()
    best_step = 0
    best_val = mean_sc(PublicPartitionMedian(2, public_seed, initial), data["validation"])
    best_opt = copy.deepcopy(optimizer.state_dict())
    history = [{"step": 0, "validation_sc": best_val, "phantoms": initial.tolist()}]
    train_losses = []
    started = time.monotonic()
    for step, indices in enumerate(batch_indices, 1):
        x = data["train"][indices]
        loss = profile_sc(x, PublicPartitionMedian(2, public_seed, raw.sigmoid())(x)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach()))
        if step == 1 or step % 25 == 0:
            phi = raw.detach().sigmoid()
            val = mean_sc(PublicPartitionMedian(2, public_seed, phi), data["validation"])
            history.append({"step": step, "training_sc": train_losses[-1], "validation_sc": val, "phantoms": phi.tolist()})
            if val < best_val:
                best_val, best_phi, best_step = val, phi.clone(), step
                best_opt = copy.deepcopy(optimizer.state_dict())
    payload = {
        "method": name, "seed": seed, "public_seed": public_seed,
        "initial_phantoms": initial, "selected_phantoms": best_phi,
        "selected_step": best_step, "validation_sc": best_val,
        "final_phantoms": raw.detach().sigmoid(), "final_logits": raw.detach(),
        "selected_optimizer_state": best_opt, "final_optimizer_state": optimizer.state_dict(),
        "history": history, "training_losses": train_losses,
        "elapsed_seconds": time.monotonic() - started,
    }
    torch.save(payload, output / f"{name}.pt")
    write_json(output / f"{name}_training.json", {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in payload.items() if "optimizer_state" not in k})
    print(json.dumps({"event": "fitted", "seed": seed, "method": name, "selected_step": best_step, "validation_sc": best_val}), flush=True)
    return payload


def check_explicit_median(x, mech, phantoms):
    numpy_values = []
    for k, group in enumerate(mech.groups(x.shape[1])):
        values = x[:, group, :].numpy()
        if phantoms is not None:
            values = np.concatenate([values, np.broadcast_to(phantoms[k].numpy(), (len(x), *phantoms[k].shape))], axis=1)
        rank = (values.shape[1] - 1) // 2
        numpy_values.append(np.sort(values, axis=1)[:, rank, :])
    expected = np.stack(numpy_values, axis=1)
    actual = mech(x).numpy()
    delta = float(np.max(np.abs(actual - expected)))
    assert delta == 0., delta
    return delta


@torch.no_grad()
def evaluate(name, seed, phantoms, data, base_facilities, output):
    mech = PublicPartitionMedian(2, 1000 + seed, phantoms)
    facilities = mech(data["test"])
    costs = profile_sc(data["test"], facilities)
    base_costs = profile_sc(data["test"], base_facilities)
    probe = torch.cat([data["test"], torch.zeros(1,10,2), torch.ones(1,10,2), torch.full((1,10,2),.5)])
    decoder_error = check_explicit_median(probe, mech, phantoms)
    equal_coordinates = (facilities == base_facilities)
    row = {
        "method": name, "seed": seed, "test_profiles": len(costs),
        "social_cost": float(costs.mean()), "profile_sd": float(costs.std()),
        "paired_difference_vs_no_phantom": float((costs - base_costs).mean()),
        "improvement_pct_vs_no_phantom": float(100 * (base_costs.mean() - costs.mean()) / base_costs.mean()),
        "coordinate_output_equal_to_no_phantom_fraction": float(equal_coordinates.float().mean()),
        "whole_output_equal_to_no_phantom_fraction": float(equal_coordinates.reshape(len(costs),-1).all(-1).float().mean()),
        "explicit_numpy_multiset_median_max_error": decoder_error,
        "phantoms": None if phantoms is None else phantoms.tolist(),
        "validation_sc": mean_sc(mech, data["validation"]),
    }
    np.savez_compressed(output / f"{name}_evaluation.npz", facilities=facilities.numpy(), costs=costs.numpy(), paired_difference=(costs-base_costs).numpy(), baseline_facilities=base_facilities.numpy())
    write_json(output / f"{name}_evaluation.json", row)
    return row


def summarize(rows, choices, completed):
    aggregate = {}
    methods = ["no_phantom", "old_frozen_replay", *BRANCHES, "validation_selected"]
    for name in methods:
        rr = [row for row in rows if row["method"] == name]
        vals = np.array([row["social_cost"] for row in rr])
        deltas = np.array([row["paired_difference_vs_no_phantom"] for row in rr])
        aggregate[name] = {"mean_sc": float(vals.mean()), "seed_sd": float(vals.std(ddof=1)), "seed_costs": vals.tolist(), "mean_paired_difference": float(deltas.mean()), "mean_seed_improvement_pct": float(np.mean([row["improvement_pct_vs_no_phantom"] for row in rr]))}
    result = {"complete": completed, "protocol": PROTOCOL, "rows": rows, "aggregate": aggregate, "validation_choices": choices}
    write_json(OUT / "summary.json", result)
    return result


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Three fixed phantom initializations, selected only on validation cost (Table 4).")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    reference = (REPO / "results/reference").resolve()
    if OUT == reference or reference in OUT.parents:
        parser.error("Choose an output outside results/reference.")
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    protocol = {**PROTOCOL, "script_sha256": sha(__file__), "core_sha256": sha(REPO / "src/core.py"), "input_sha256": {f"seed{s}.npz": sha(MODULE/f"inputs/seed{s}.npz") for s in range(3)}}
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Protocol changed; do not overwrite or mix experiments"
    else:
        write_json(protocol_path, protocol)
    write_json(out / "environment.json", {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "threads": torch.get_num_threads()})
    rows, choices = [], []
    for seed in range(3):
        output = out / f"seed{seed}"; output.mkdir(exist_ok=True)
        completion = output / "completed.json"
        if completion.exists():
            cached = json.loads(completion.read_text()); rows.extend(cached["rows"]); choices.append(cached["selection"]); continue
        with np.load(MODULE / f"inputs/seed{seed}.npz", allow_pickle=False) as arrays:
            data = {key: torch.from_numpy(arrays[key].copy()) for key in ["train", "validation", "test"]}
        rng = torch.Generator().manual_seed(seed)
        noise = .05 * torch.randn(2,2,2,generator=rng)
        batches = torch.stack([torch.randint(len(data["train"]),(128,),generator=rng) for _ in range(500)])
        torch.save({"shared_noise": noise, "batch_indices": batches, "groups": PublicPartitionMedian(2,1000+seed).groups(10)}, output / "shared_training_inputs.pt")
        fitted = {name: fit_branch(name,seed,data,noise,batches,output) for name in BRANCHES}
        base = PublicPartitionMedian(2,1000+seed)
        validation = {"no_phantom": mean_sc(base,data["validation"]), **{name:fitted[name]["validation_sc"] for name in BRANCHES}}
        order = PROTOCOL["candidate_selection_order"]
        selected = min(order,key=lambda name:(validation[name],order.index(name)))
        selection = {"seed":seed,"method":selected,"validation_scores":validation,"rule":PROTOCOL["candidate_selection"],"test_used":False}
        write_json(output/"selection.json",selection)
        # All fitting and validation selection above is finished before accessing test costs.
        base_facilities = base(data["test"])
        old = json.loads((MODULE/f"reference_parameters/seed{seed}.json").read_text())["single_start"]
        old["phantoms"] = torch.tensor(old["phantoms"], dtype=data["test"].dtype)
        evaluated = {"no_phantom":None,"old_frozen_replay":old["phantoms"],**{name:fitted[name]["selected_phantoms"] for name in BRANCHES}}
        evaluated["validation_selected"] = evaluated[selected]
        seed_rows = [evaluate(name,seed,phi,data,base_facilities,output) for name,phi in evaluated.items()]
        for row in seed_rows:
            if row["method"] in fitted:row["selected_step"] = fitted[row["method"]]["selected_step"]
            elif row["method"] == "old_frozen_replay":row["selected_step"] = old["selected_step"]
            elif row["method"] == "validation_selected":row["selected_from"] = selected
        write_json(completion,{"rows":seed_rows,"selection":selection,"complete":True})
        rows.extend(seed_rows);choices.append(selection);summarize(rows,choices,False)
    result = summarize(rows,choices,True)
    print(json.dumps({"event":"complete","aggregate":result["aggregate"],"choices":choices}),flush=True)


if __name__ == "__main__":
    main()

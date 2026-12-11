"""Two-dimensional context-to-anchor PP-PGM used for the context experiment.

Quantile estimation, affine initialization, the median decoder, training seeds,
validation selection, and unilateral search follow the archived implementation.
Only packaging, numeric serialization, and command-line/output handling differ.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from core import PublicPartitionMedian

SCENARIOS = ("stable_context", "latent_translation")
COUNTS = (0, 2, 4)
CONFIG = {
    "d": 2, "n": 10, "K": 2, "seeds": [0, 1, 2], "counts": [0, 2, 4],
    "train_size": 2000, "validation_size": 512, "test_size": 1000,
    "steps_layout": 1000, "steps_finetune_per_count": 1000,
    "batch_size": 128, "learning_rate": 0.01, "validation_every": 25,
    "public_partition_seed": "1000 + seed", "batch_seed": "740000000 + seed",
    "test_offset": 30000000, "device": "cpu", "threads": 1,
    "checkpoint_selection": "minimum validation SC including initialization; earliest on exact tie",
    "count_selection": "minimum validation SC over 0,2,4; smaller count on exact tie",
    "public_context": "exogenous direction; unchanged in unilateral deviations",
    "scenario_fits": "separate fit per scenario and seed",
}

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def announce(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)

def individual_costs(true, facilities):
    return torch.linalg.vector_norm(true[:, :, None, :] - facilities[:, None, :, :], dim=-1).min(-1).values


@torch.no_grad()
def audit_unilateral(model, x, fixed_context, seed, grid_side=11, random_count=32):
    """Candidate-major batching with explicitly repeated, immutable context.

    This routine does not use a context closure that could silently misalign the
    profile rows when a generic evaluator reshapes counterfactual batches.
    """
    base = individual_costs(x, model(x, fixed_context))
    B, n, d = x.shape
    gains = torch.zeros(B, n)
    reports = x.clone()
    vals = torch.linspace(0, 1, grid_side)
    grid = torch.cartesian_prod(vals, vals)
    gen = torch.Generator().manual_seed(44000 + seed)
    for i in range(n):
        candidates = torch.cat((x[:, i, :].unsqueeze(0), grid[:, None, :].expand(-1, B, -1),
                                torch.rand(random_count, B, d, generator=gen)), 0)
        best_cost = base[:, i].clone()
        for chunk in candidates.split(16):
            C = len(chunk)
            worlds = x.unsqueeze(0).expand(C, -1, -1, -1).clone()
            worlds[:, :, i] = chunk
            same_context = fixed_context.unsqueeze(0).expand(C, -1, -1).reshape(C * B, 2)
            facilities = model(worlds.reshape(C * B, n, d), same_context).reshape(C, B, 2, d)
            costs = torch.linalg.vector_norm(x[None, :, i, None, :] - facilities, dim=-1).min(-1).values
            candidate_cost, at = costs.min(0)
            better = candidate_cost < best_cost
            best_cost = torch.minimum(best_cost, candidate_cost)
            reports[better, i] = chunk[at[better], torch.arange(B)[better]]
        gains[:, i] = (base[:, i] - best_cost).clamp_min(0)
    return gains, reports


def make_data(scenario, seed):
    scenario_index = SCENARIOS.index(scenario)
    result = {}
    for split, size, offset in [("train", 2000, 0), ("validation", 512, 10000000), ("test", 1000, 20000000)]:
        stream = 700000000 + 100000000 * scenario_index + 100000 * seed + offset
        g = torch.Generator().manual_seed(stream)
        theta = torch.rand(size, generator=g) * torch.pi
        context = torch.stack((theta.cos(), theta.sin()), -1)
        signs = 2 * torch.randint(0, 2, (size, 10, 1), generator=g) - 1
        translation = (torch.rand(size, 1, 2, generator=g) * 2 - 1) * .16
        if scenario == "stable_context":
            translation.zero_()
        positions = .5 + .28 * signs * context[:, None] + translation + .04 * torch.randn(size, 10, 2, generator=g)
        result[split] = {"positions": positions.clamp(0, 1), "public_context": context,
                         "theta": theta, "latent_translation": translation, "stream_seed": stream}
    return result


def estimate_quantiles(train):
    relative = train["positions"] - .5
    u = train["public_context"]
    v = torch.stack((-u[:, 1], u[:, 0]), -1)
    longitudinal = (relative * u[:, None]).sum(-1).reshape(-1)
    transverse = (relative * v[:, None]).sum(-1).reshape(-1)
    a = torch.quantile(longitudinal, torch.tensor([.25, .75]))
    b = torch.quantile(transverse, .5)
    return {"longitudinal_quartiles": a.tolist(), "perpendicular_median": float(b),
            "historical_values_used": len(longitudinal), "fixed_public_center": [.5, .5]}


class QuantileAnchors(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        self.register_buffer("a", torch.tensor(statistics["longitudinal_quartiles"]))
        self.register_buffer("b", torch.tensor(statistics["perpendicular_median"]))

    def forward(self, context):
        perpendicular = torch.stack((-context[:, 1], context[:, 0]), -1)
        return (.5 + self.a[None, :, None] * context[:, None] + self.b * perpendicular[:, None]).clamp(0, 1)


class AffineAnchors(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        self.linear = nn.Linear(2, 4)
        a = statistics["longitudinal_quartiles"]
        b = statistics["perpendicular_median"]
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[a[0], -b], [b, a[0]], [a[1], -b], [b, a[1]]]))
            self.linear.bias.fill_(.5)

    def forward(self, context):
        return self.linear(context).reshape(-1, 2, 2).clamp(0, 1)


class AnchorMedian(nn.Module):
    def __init__(self, predictor, count, seed, constant=False):
        super().__init__()
        if count not in (0, 2, 4):
            raise ValueError("Fixed predeclared phantom counts are 0,2,4")
        self.predictor, self.count, self.seed, self.constant = predictor, count, seed, constant
        self.groups = PublicPartitionMedian(2, 1000 + seed).groups(10)

    def anchors(self, public_context):
        return self.predictor(public_context)

    def forward(self, reports, public_context):
        if len(reports) != len(public_context):
            raise ValueError("Context/profile rows must match")
        q = self.anchors(public_context)
        if self.constant:
            return q
        rank_radius = self.count // 2
        output = []
        for k, group in enumerate(self.groups):
            ordered = reports[:, group, :].sort(dim=1).values
            lo, hi = ordered[:, 2 - rank_radius], ordered[:, 2 + rank_radius]
            output.append(torch.maximum(lo, torch.minimum(q[:, k], hi)))
        return torch.stack(output, 1)


def mean_sc(model, split):
    x, s = split["positions"], split["public_context"]
    return individual_costs(x, model(x, s)).sum(1).mean()


class DirectionCorners(nn.Module):
    def forward(self,context):
        return torch.stack(((context<0).to(context.dtype),(context>=0).to(context.dtype)),1)


def fresh_test(scenario,seed):
    stream=700000000+100000000*SCENARIOS.index(scenario)+100000*seed+30000000
    g=torch.Generator().manual_seed(stream)
    theta=torch.rand(1000,generator=g)*torch.pi
    context=torch.stack((theta.cos(),theta.sin()),-1)
    signs=2*torch.randint(0,2,(1000,10,1),generator=g)-1
    translation=(torch.rand(1000,1,2,generator=g)*2-1)*.16
    if scenario=="stable_context":translation.zero_()
    x=.5+.28*signs*context[:,None]+translation+.04*torch.randn(1000,10,2,generator=g)
    return {"positions":x.clamp(0,1),"public_context":context,"theta":theta,
            "latent_translation":translation,"stream_seed":stream}


def fit(model, data, seed, name, folder):
    start = time.monotonic()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    g = torch.Generator().manual_seed(740000000 + seed)
    model.train()
    with torch.no_grad():
        val = float(mean_sc(model, data["validation"]))
    best_val, best_step, best = val, 0, copy.deepcopy(model.state_dict())
    history = [{"step": 0, "validation_sc": val}]
    training = []
    x, s = data["train"]["positions"], data["train"]["public_context"]
    for step in range(1, 1001):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = individual_costs(x[idx], model(x[idx], s[idx])).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        training.append(float(loss.detach()))
        if step % 25 == 0:
            with torch.no_grad():
                val = float(mean_sc(model, data["validation"]))
            history.append({"step": step, "training_sc": training[-1], "validation_sc": val})
            if val < best_val:
                best_val, best_step, best = val, step, copy.deepcopy(model.state_dict())
    last = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    metadata = {"name": name, "seed": seed, "count": model.count, "constant": model.constant,
                "steps": 1000, "selected_step": best_step, "validation_sc": best_val,
                "validation_history": history, "training_sc": training, "seconds": time.monotonic() - start,
                "parameters": sum(p.numel() for p in model.parameters())}
    write_json(folder / f"{name}_training_states.json",
               {"selected_state": {k: v.tolist() for k, v in best.items()},
                "last_state": {k: v.tolist() for k, v in last.items()}})
    write_json(folder / f"{name}_training.json", metadata)
    announce("training_complete", method=name, seed=seed, selected_step=best_step, validation_sc=best_val)


def save_parameters(path, model, statistics, scenario, name):
    write_json(path, {
        "format": "context-anchor-parameters-v1", "scenario": scenario,
        "name": name, "seed": model.seed, "count": model.count,
        "constant": model.constant, "statistics": statistics,
        "predictor_kind": "quantile" if isinstance(model.predictor, QuantileAnchors) else "affine",
        "state": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()},
    })


def load_parameters(path):
    payload = json.loads(Path(path).read_text())
    if payload["format"] != "context-anchor-parameters-v1":
        raise ValueError("Unsupported parameter format")
    cls = QuantileAnchors if payload["predictor_kind"] == "quantile" else AffineAnchors
    model = AnchorMedian(cls(payload["statistics"]), payload["count"],
                         payload["seed"], payload["constant"])
    template = model.state_dict()
    model.load_state_dict({k: torch.tensor(v, dtype=template[k].dtype)
                           for k, v in payload["state"].items()})
    return model.eval()


def prepare_output(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}. Use a new run directory.")
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "environment.json", {
        "python": sys.version, "torch": str(torch.__version__),
        "numpy": str(np.__version__), "platform": platform.platform(),
        "device": "cpu", "threads": torch.get_num_threads(),
    })
    return path


def train(output, scenarios, seeds):
    output = prepare_output(output)
    write_json(output / "config.json", {**CONFIG, "scenarios": scenarios, "seeds": seeds})
    for scenario in scenarios:
        for seed in seeds:
            folder = output / "parameters" / scenario / f"seed{seed}"
            folder.mkdir(parents=True)
            data = make_data(scenario, seed)
            # The initial offset-20000000 test stream is not the final table's test set.
            # Only training and validation are consumed during model selection.
            statistics = estimate_quantiles(data["train"])
            write_json(folder / "quantile_statistics.json", statistics)
            write_json(folder / "data_config.json", {
                "scenario": scenario, "seed": seed, "public_partition_seed": 1000 + seed,
                "groups": [g.tolist() for g in PublicPartitionMedian(2, 1000+seed).groups(10)],
                "training_stream": data["train"]["stream_seed"],
                "validation_stream": data["validation"]["stream_seed"],
            })
            models = {"no_phantom": AnchorMedian(QuantileAnchors(statistics), 0, seed),
                      "quantile_m2": AnchorMedian(QuantileAnchors(statistics), 2, seed),
                      "quantile_m4": AnchorMedian(QuantileAnchors(statistics), 4, seed)}
            constant = AnchorMedian(AffineAnchors(statistics), 0, seed, constant=True)
            fit(constant, data, seed, "context_constant", folder)
            models["context_constant"] = constant
            for count in (2, 4):
                fine = AnchorMedian(copy.deepcopy(constant.predictor), count, seed)
                name = f"neural_finetuned_m{count}"
                fit(fine, data, seed, name, folder)
                models[name] = fine
            with torch.no_grad():
                scores = {name: float(mean_sc(model, data["validation"]))
                          for name, model in models.items()}
            choices = {}
            for family, options in {
                "quantile_selected": ["no_phantom", "quantile_m2", "quantile_m4"],
                "neural_finetuned_selected": ["no_phantom", "neural_finetuned_m2", "neural_finetuned_m4"],
            }.items():
                chosen = min(options, key=lambda name: (scores[name], models[name].count))
                choices[family] = {"chosen_method": chosen, "count": models[chosen].count,
                                   "validation_sc": scores[chosen],
                                   "candidate_scores": {n: scores[n] for n in options}}
            write_json(folder / "selection.json", choices)
            for name, model in models.items():
                save_parameters(folder / f"{name}.json", model, statistics, scenario, name)
            announce("fit_complete", scenario=scenario, seed=seed, selection=choices)
    announce("training_complete", parameters=str(output / "parameters"))


METHOD_LABELS = {
    "no_phantom": "No phantoms",
    "historical_quantiles": "Historical quantiles",
    "public_direction_corners": "Public-direction corners",
    "calibrated_phantoms": "12-parameter cost calibration",
    "context_only_layout": "Context-only learned layout",
}


def selected_models(parameters, scenario, seed):
    folder = Path(parameters) / scenario / f"seed{seed}"
    choices = json.loads((folder / "selection.json").read_text())
    names = {
        "no_phantom": "no_phantom",
        "historical_quantiles": choices["quantile_selected"]["chosen_method"],
        "calibrated_phantoms": choices["neural_finetuned_selected"]["chosen_method"],
        "context_only_layout": "context_constant",
    }
    models = {label: load_parameters(folder / f"{name}.json") for label, name in names.items()}
    models["public_direction_corners"] = AnchorMedian(DirectionCorners(), 4, seed).eval()
    names["public_direction_corners"] = "corner_m4"
    return models, names


@torch.no_grad()
def evaluate(parameters, output, scenarios, seeds, cost_only=False):
    output = prepare_output(output)
    write_json(output / "config.json", {
        **CONFIG, "scenarios": scenarios, "seeds": seeds,
        "methods": list(METHOD_LABELS), "test_stream":
        "700000000 + 100000000*scenario_index + 100000*seed + 30000000",
        "gains_evaluated": not cost_only, "audit_profiles": 128,
        "audit_agents": 10, "audit_grid_side": 11, "audit_random_candidates": 32,
        "selection_uses_this_test_set": False,
    })
    rows = []
    for scenario in scenarios:
        for seed in seeds:
            models, source_names = selected_models(parameters, scenario, seed)
            data = fresh_test(scenario, seed)
            x, z = data["positions"], data["public_context"]
            folder = output / scenario / f"seed{seed}"
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "test_data.npz", positions=x.numpy(),
                                public_context=z.numpy(), theta=data["theta"].numpy(),
                                latent_translation=data["latent_translation"].numpy())
            write_json(folder / "data_config.json", {
                "scenario": scenario, "seed": seed, "stream": data["stream_seed"],
                "test_size": 1000, "public_partition_seed": 1000+seed,
                "groups": [g.tolist() for g in models["no_phantom"].groups],
            })
            reference = individual_costs(x, models["no_phantom"](x, z)).sum(1)
            for name in METHOD_LABELS:
                model = models[name]
                facilities, anchors = model(x, z), model.anchors(z)
                costs = individual_costs(x, facilities)
                sc = costs.sum(1)
                arrays = {"positions": x.numpy(), "public_context": z.numpy(),
                          "facilities": facilities.numpy(), "anchors": anchors.numpy(),
                          "individual_costs": costs.numpy(), "social_cost": sc.numpy(),
                          "paired_delta_vs_no_phantom": (sc-reference).numpy()}
                row = {"scenario": scenario, "seed": seed, "method": name,
                       "source_method": source_names[name], "count": model.count,
                       "social_cost": float(sc.mean()), "mean_cost": float(costs.mean()),
                       "social_cost_profile_sd": float(sc.std()),
                       "improvement_pct_vs_no_phantom": float(100*(reference-sc).mean()/reference.mean()),
                       "gains_evaluated": not cost_only, "test_profiles": 1000}
                if not cost_only:
                    gains, reports = audit_unilateral(model, x[:128], z[:128], seed+100*SCENARIOS.index(scenario))
                    arrays.update(gains=gains.numpy(), best_reports=reports.numpy())
                    row.update(mean_gain=float(gains.mean()),
                               mean_profile_max_gain=float(gains.max(1).values.mean()),
                               max_detected_gain=float(gains.max()), audit_profiles=128,
                               audit_agents=10, audit_candidates_per_agent=154)
                np.savez_compressed(folder / f"{name}.npz", **arrays)
                write_json(folder / f"{name}.json", row)
                rows.append(row)
                announce("evaluation_complete", **row)
    aggregate = []
    for scenario in scenarios:
        for name in METHOD_LABELS:
            selected = [r for r in rows if r["scenario"] == scenario and r["method"] == name]
            values = np.asarray([r["social_cost"] for r in selected])
            aggregate.append({"scenario": scenario, "method": name, "label": METHOD_LABELS[name],
                              "mean_total_sc": float(values.mean()),
                              "seed_sd": float(values.std(ddof=1)) if len(values)>1 else None,
                              "seeds": seeds, "seed_costs": values.tolist()})
    write_json(output / "summary.json", {"rows": rows, "aggregate": aggregate,
                                         "complete": len(rows)==len(scenarios)*len(seeds)*5})
    with (output / "summary.csv").open("w", newline="") as handle:
        fields = ["scenario", "method", "label", "mean_total_sc", "seed_sd"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(aggregate)
    announce("evaluation_complete_all", summary=str(output / "summary.csv"))


def verify_reference(output, scenarios, seeds, cost_only=False):
    evaluate(HERE / "reference_parameters", output, scenarios, seeds, cost_only)
    observed = json.loads((Path(output) / "summary.json").read_text())["rows"]
    reference = json.loads((HERE / "reference_parameters/reference_metrics.json").read_text())
    metrics = ["social_cost"] if cost_only else ["social_cost", "mean_gain", "mean_profile_max_gain", "max_detected_gain"]
    errors = {name: 0.0 for name in metrics}
    for row in observed:
        match = next(r for r in reference if (r["scenario"], r["seed"], r["method"]) ==
                     (row["scenario"], row["seed"], row["source_method"]))
        for name in metrics:
            errors[name] = max(errors[name], abs(row[name] - match[name]))
    passed = max(errors.values()) < 2e-6
    report = {"passed": passed, "rows_recomputed": len(observed),
              "maximum_absolute_errors": errors, "tolerance": 2e-6,
              "gains_evaluated": not cost_only}
    write_json(Path(output) / "verification.json", report)
    if not passed:
        raise AssertionError(report)
    announce("reference_verified", **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["train", "evaluate", "verify-reference"]:
        arg = sub.add_parser(command)
        arg.add_argument("--output", type=Path, required=True, help="New, empty run directory")
        arg.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
        arg.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        if command == "evaluate":
            arg.add_argument("--parameters", type=Path, default=HERE / "reference_parameters")
        if command in ["evaluate", "verify-reference"]:
            arg.add_argument("--cost-only", action="store_true", help="Skip the unilateral search; only reproduces service costs")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not all(s in [0,1,2] for s in args.seeds):
        parser.error("Use distinct seeds from 0, 1, 2 to reproduce the reported experiment")
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.output, args.scenarios, args.seeds)
    elif args.command == "evaluate":
        evaluate(args.parameters, args.output, args.scenarios, args.seeds, args.cost_only)
    else:
        verify_reference(args.output, args.scenarios, args.seeds, args.cost_only)


if __name__ == "__main__":
    main()

"""Reproducible, resumable facility-location experiments.

Each run saves trained mechanisms, configurations, independent training,
validation and test data, and public partition seeds. Training and evaluation
budgets are set through the command-line arguments; see --help for options.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch

from core import (TrainConfigRL, train_prnn_rl, load_checkpoint, evaluate_regret,
                  ConstantRule, DictatorialRule, PercentileRule, PublicPartitionMedian)
from learning_baselines import (ReferenceTrainConfig, train_reference, load_reference,
                                best_rank_rule, fit_constant, FittedConstant,
                                OrderedPercentile1D)
from phantom_fit import fit_phantoms


ROOT = Path(__file__).resolve().parents[1]


def evaluation_implementation_fingerprint():
    """Record numerical mechanism/evaluation sources, excluding reporting code.

    Reporting-only changes do not invalidate cached numerical evaluations.
    Results without a stored fingerprint retain an unspecified source identity.
    """
    digest = hashlib.sha256()
    for name in ["core.py", "learning_baselines.py", "phantom_fit.py"]:
        digest.update(name.encode())
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    return digest.hexdigest()


EVALUATION_IMPLEMENTATION_SHA256 = evaluation_implementation_fingerprint()


def tensor_fingerprint(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def serial(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(serial(value), indent=2, ensure_ascii=False))
    temp.replace(path)


def announce(event, **fields):
    print(json.dumps({"event": event, **serial(fields)}, ensure_ascii=False), flush=True)


def mechanism_fingerprint(model):
    digest = hashlib.sha256(type(model).__name__.encode())
    if isinstance(model, torch.nn.Module):
        for key, tensor in sorted(model.state_dict().items()):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    else:
        public_parameters = {k: v for k, v in vars(model).items() if not k.startswith("_")}
        digest.update(json.dumps(serial(public_parameters), sort_keys=True).encode())
    return digest.hexdigest()


def get_device(name):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable in this execution environment")
    return torch.device(name)


def case_directory(args, suite, d, n, K, seed):
    path = Path(args.output) / suite / f"d{d}_n{n}_k{K}" / f"seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset(args, path, d, n, K, seed, device):
    spec = {"d": d, "n": n, "K": K, "seed": seed, "train_size": args.train_size,
            "validation_size": args.val_size, "test_size": args.test_size,
            "distribution": "independent Uniform([0,1]^d)",
            "train_seed": 100000 * seed + 1000 * d + 100 * K + n,
            "validation_seed": 100000 * seed + 1000 * d + 100 * K + n + 10000000,
            "test_seed": 100000 * seed + 1000 * d + 100 * K + n + 20000000,
            "public_partition_seed": 1000 + seed}
    config_path, tensor_path = path / "data_config.json", path / "data.pt"
    if config_path.exists():
        if json.loads(config_path.read_text()) != spec:
            raise RuntimeError(f"Data configuration changed at {path}; choose another --output to preserve results")
        tensors = torch.load(tensor_path, map_location="cpu")
    else:
        tensors = {}
        for split, size, seed_key in [("train", args.train_size, "train_seed"),
                                      ("validation", args.val_size, "validation_seed"),
                                      ("test", args.test_size, "test_seed")]:
            gen = torch.Generator().manual_seed(spec[seed_key])
            tensors[split] = torch.rand(size, n, d, generator=gen)
        torch.save(tensors, tensor_path)
        write_json(config_path, spec)
    return tensors["train"].to(device), tensors["validation"].to(device), tensors["test"].to(device), spec


def ensure_config(path, cfg):
    target = path / "training_config.json"
    if target.exists() and json.loads(target.read_text()) != serial(cfg):
        raise RuntimeError(f"Training configuration changed at {path}; use a fresh --output directory")
    write_json(target, cfg)


def train_or_load_prnn(args, path, train, d, n, K, seed, device, steps=None):
    steps = args.steps if steps is None else steps
    # PRNN uses the shared configuration and a fixed number of sampled agents per step.
    cfg = TrainConfigRL(d=d, n=n, K=K, steps=steps,
                        batch_size=min(args.batch_size, len(train)),
                        inc_agent_sample=min(max(1, n // 4), n), seed=seed)
    path.mkdir(parents=True, exist_ok=True)
    ensure_config(path, {"kind": "prnn_training", "config": asdict(cfg)})
    checkpoint = path / "prnn.pt"
    if checkpoint.exists():
        model, adversary, payload = load_checkpoint(checkpoint, device=device)
        if payload.get("config") != asdict(cfg):
            raise RuntimeError("PRNN checkpoint and requested training configuration differ; use another --output")
        announce("resume_checkpoint", path=checkpoint)
        return model, payload
    announce("training_start", kind="PRNN", d=d, n=n, K=K, seed=seed, steps=steps)
    started = time.monotonic()
    def progress(*items, **kwargs):
        # Core may supply one dictionary or step/history keyword fields.
        if len(items) == 2 and isinstance(items[0], int) and isinstance(items[1], dict):
            payload = {"step": items[0], **{k: v[-1] for k, v in items[1].items() if isinstance(v, list) and v}}
        else:
            payload = items[0] if len(items) == 1 and isinstance(items[0], dict) else {"items": items, **kwargs}
        step = payload.get("step", payload.get("step1", 0))
        if step and (int(step) % args.log_every == 0 or int(step) == steps):
            announce("training_progress", n=n, K=K, seed=seed, **payload)
    model, adversary, hist = train_prnn_rl(cfg, train, device,
                                          checkpoint_path=checkpoint, verbose=False,
                                          progress_callback=progress)
    elapsed = time.monotonic() - started
    write_json(path / "training_history.json", hist)
    write_json(path / "training_timing.json", {"seconds": elapsed, "steps": steps})
    announce("training_complete", kind="PRNN", n=n, K=K, seed=seed, seconds=elapsed)
    return model, {"config": asdict(cfg), "hist": hist, "elapsed_seconds": elapsed}


@torch.no_grad()
def costs_on_test(model, x, batch_size=128):
    if isinstance(model, torch.nn.Module):
        model.eval()
    costs = []
    for batch in x.split(batch_size):
        facilities = model(batch)
        if isinstance(facilities, tuple):
            facilities = facilities[0]
        c = torch.linalg.vector_norm(batch[:, :, None] - facilities[:, None], dim=-1).min(-1).values
        costs.append(c.cpu())
    return torch.cat(costs)


def evaluate_and_save(args, path, name, model, test, spec, seed, gradient=None, metadata=None):
    path.mkdir(parents=True, exist_ok=True)
    agent_count = min(test.shape[1], args.eval_agents) if args.eval_agents > 0 else test.shape[1]
    gen = torch.Generator().manual_seed(9000 + seed)
    agents = torch.randperm(test.shape[1], generator=gen)[:agent_count].sort().values
    eval_spec = {"profiles": min(args.eval_profiles, len(test)), "agents": agents.tolist(),
                 "steps": args.eval_steps, "lr": args.eval_lr, "restarts": args.eval_restarts,
                 "random_candidates": args.eval_candidates, "seed": 8000 + seed,
                 "gradient": gradient, "batch_size": args.eval_batch_size,
                 "agent_batch_size": args.agent_batch_size,
                 "mechanism_sha256": mechanism_fingerprint(model),
                 "evaluation_implementation_sha256": EVALUATION_IMPLEMENTATION_SHA256,
                 "test_tensor_sha256": tensor_fingerprint(test),
                 "protocol_version": "unilateral-best-so-far-v1"}
    file = path / f"{name}.json"
    if file.exists():
        old = json.loads(file.read_text())
        if old.get("requested_evaluation") == eval_spec:
            announce("resume_evaluation", name=name, path=file)
            return old
        # Preserve the old evaluation rather than silently overwrite it.
        stamp = hashlib.sha256(json.dumps(old.get("requested_evaluation"), sort_keys=True).encode()).hexdigest()[:10]
        file.rename(path / f"{name}_previous_{stamp}.json")
        for extension in [".npz"]:
            raw = path / f"{name}{extension}"
            if raw.exists():
                raw.rename(path / f"{name}_previous_{stamp}{extension}")
    started = time.monotonic()
    costs = costs_on_test(model, test)
    subset = test[:eval_spec["profiles"]]
    evaluated = evaluate_regret(model, subset, steps=args.eval_steps, lr=args.eval_lr,
                                restarts=args.eval_restarts, random_candidates=args.eval_candidates,
                                seed=8000 + seed, agent_indices=agents,
                                batch_size=args.eval_batch_size,
                                agent_batch_size=args.agent_batch_size, gradient=gradient)
    gains = evaluated["gains"].detach().cpu().numpy()
    cost_np = costs.numpy()
    sc = cost_np.sum(1)
    summary = {"social_cost": float(sc.mean()), "mean_cost": float(cost_np.mean()),
               "social_cost_profile_sd": float(sc.std(ddof=1)) if len(sc) > 1 else 0.,
               "mean_gain": float(gains.mean()),
               "mean_profile_max_gain": float(gains.max(1).mean()),
               "max_detected_gain": float(gains.max()), "p99_detected_gain": float(np.quantile(gains, .99))}
    result = {"method": name, "data": spec, "summary": summary,
              "requested_evaluation": eval_spec, "evaluation_protocol": evaluated.get("protocol", {}),
              "evaluation_seconds": time.monotonic() - started, "metadata": metadata or {},
              "regret_interpretation": "detected unilateral gain; lower estimate of maximum possible gain",
              "cost_profiles": len(test), "regret_profiles": len(subset)}
    np.savez_compressed(path / f"{name}.npz", costs=cost_np, gains=gains,
                        agent_indices=agents.numpy())
    write_json(file, result)
    announce("evaluation_complete", method=name, **summary,
             seconds=result["evaluation_seconds"])
    return result


def run_main(args, device, cases=None):
    cases = cases or [(2, n, K) for K in [1, 2, 3] for n in [5, 8, 10, 15]]
    for d, n, K in cases:
        for seed in args.seeds:
            path = case_directory(args, "main", d, n, K, seed)
            train, val, test, spec = dataset(args, path, d, n, K, seed, device)
            models = [("constant_original", ConstantRule(K, d, seed, device=device), False),
                      ("dictatorial", DictatorialRule(K), False),
                      ("percentile_interpolated", PercentileRule(K), False),
                      ("pp_pgm_no_phantoms", PublicPartitionMedian(K, spec["public_partition_seed"]), False)]
            for name, model, gradient in models:
                evaluate_and_save(args, path / "evaluation", name, model, test, spec, seed, gradient)
            model, payload = train_or_load_prnn(args, path, train, d, n, K, seed, device)
            evaluate_and_save(args, path / "evaluation", "prnn", model, test, spec, seed, True,
                              {"checkpoint": str(path / "prnn.pt"), "training_config": payload.get("config")})


def run_phantom(args, device):
    d, n, K = 2, 10, 2
    for seed in args.seeds:
        # Reuse exactly the main-case split and partition, not a separately favourable dataset.
        shared = case_directory(args, "main", d, n, K, seed)
        train, val, test, spec = dataset(args, shared, d, n, K, seed, device)
        path = case_directory(args, "phantom", d, n, K, seed)
        ckpt = path / "phantoms.pt"
        if ckpt.exists():
            payload = torch.load(ckpt, map_location="cpu")
            expected = {"K": K, "d": d, "public_seed": spec["public_partition_seed"],
                        "seed": seed, "count_per_group": args.phantom_count,
                        "steps": args.phantom_steps}
            if any(payload["config"].get(key) != value for key, value in expected.items()):
                raise RuntimeError("Phantom configuration differs; choose another --output")
            phi = payload["phantoms"].to(device)
            model = PublicPartitionMedian(K, spec["public_partition_seed"], phi)
        else:
            model, payload = fit_phantoms(train, val, K, spec["public_partition_seed"], seed=seed,
                                         count=args.phantom_count, steps=args.phantom_steps,
                                         checkpoint_path=ckpt)
        write_json(path / "phantom_training.json", payload)
        evaluate_and_save(args, path / "evaluation", "pp_pgm_learned_phantoms", model, test,
                          spec, seed, False, {"fitting": payload["config"],
                                             "validation_sc": payload["validation_sc"],
                                             "phantoms": payload["phantoms"]})
        evaluate_and_save(args, path / "evaluation", "pp_pgm_no_phantoms",
                          PublicPartitionMedian(K, spec["public_partition_seed"]), test, spec, seed, False)
        prnn, cfg = train_or_load_prnn(args, shared, train, d, n, K, seed, device)
        evaluate_and_save(args, path / "evaluation", "prnn", prnn, test, spec, seed, True,
                          {"checkpoint": str(shared / "prnn.pt"), "reused_main_case": True})


def run_learning(args, device):
    for K in [2, 3]:
        d, n = 1, 5
        for seed in args.seeds:
            path = case_directory(args, "learning", d, n, K, seed)
            train, val, test, spec = dataset(args, path, d, n, K, seed, device)
            reference_cfg = ReferenceTrainConfig(n=n, K=K, steps=args.learning_steps,
                                                 batch_size=args.batch_size, seed=seed)
            for kind in ["moulinnet", "regretnet_nm"]:
                ckpt = path / f"{kind}.pt"
                if ckpt.exists():
                    model, payload = load_reference(ckpt, device)
                    if payload["config"] != asdict(reference_cfg):
                        raise RuntimeError("Reference training budget differs; use another --output")
                else:
                    announce("training_start", kind=kind, K=K, seed=seed, steps=args.learning_steps)
                    model, payload = train_reference(kind, reference_cfg, train, val, device, ckpt)
                write_json(path / f"{kind}_training.json", {k: v for k, v in payload.items() if k != "state_dict"})
                evaluate_and_save(args, path / "evaluation", kind, model, test, spec, seed,
                                  kind == "regretnet_nm", {"reference_implementation": payload["status"],
                                                            "config": payload["config"]})
            best_rank, rank_metadata = best_rank_rule(train, K)
            evaluate_and_save(args, path / "evaluation", "best_fixed_ranks", best_rank, test,
                              spec, seed, False, rank_metadata)
            const_ckpt = path / "fitted_constant.pt"
            if const_ckpt.exists():
                metadata = torch.load(const_ckpt, map_location="cpu")
                if metadata.get("steps") != args.constant_steps or metadata.get("seed") != seed:
                    raise RuntimeError("Fitted-constant training budget/seed differs; use another --output")
                const = FittedConstant(torch.tensor(metadata["locations"], device=device))
            else:
                const, metadata = fit_constant(train, val, K, seed=seed, steps=args.constant_steps)
                torch.save(metadata, const_ckpt)
            evaluate_and_save(args, path / "evaluation", "fitted_constant", const, test,
                              spec, seed, False, metadata)
            evaluate_and_save(args, path / "evaluation", "dictatorial", DictatorialRule(K), test,
                              spec, seed, False)
            evaluate_and_save(args, path / "evaluation", "pp_pgm_no_phantoms",
                              PublicPartitionMedian(K, spec["public_partition_seed"]), test, spec, seed, False)
            model, payload = train_or_load_prnn(args, path / "prnn_training", train, d, n, K,
                                                seed, device, steps=args.learning_steps)
            evaluate_and_save(args, path / "evaluation", "prnn", model, test, spec, seed, True,
                              {"training_config": payload.get("config")})


def run_scale(args, device):
    for d, n, K, steps in [(2, 50, 5, args.steps), (3, 100, 10, args.steps_3d)]:
        for seed in args.seeds:
            path = case_directory(args, "scale", d, n, K, seed)
            train, val, test, spec = dataset(args, path, d, n, K, seed, device)
            model, payload = train_or_load_prnn(args, path, train, d, n, K, seed, device, steps)
            evaluate_and_save(args, path / "evaluation", "prnn", model, test, spec, seed, True,
                              {"large_instance_evaluation": True, "training_config": payload.get("config")})
            for name, baseline in [("constant_original", ConstantRule(K, d, seed, device=device)),
                                   ("dictatorial", DictatorialRule(K)),
                                   ("percentile_interpolated", PercentileRule(K)),
                                   ("pp_pgm_no_phantoms", PublicPartitionMedian(K, spec["public_partition_seed"]))]:
                evaluate_and_save(args, path / "evaluation", name, baseline, test, spec, seed, False)


def run_evaluation_audit(args, device):
    """One fixed representative model; compare weak and strengthened search."""
    d, n, K = 2, 10, 2
    for seed in args.seeds:
        shared = case_directory(args, "main", d, n, K, seed)
        train, val, test, spec = dataset(args, shared, d, n, K, seed, device)
        model, payload = train_or_load_prnn(args, shared, train, d, n, K, seed, device)
        x = test[:min(args.eval_profiles, len(test))]
        agents = torch.arange(n)
        weak = evaluate_regret(model, x, steps=50, lr=0.1, restarts=1, random_candidates=0,
                               seed=8000 + seed, agent_indices=agents, gradient=True,
                               batch_size=args.eval_batch_size, agent_batch_size=args.agent_batch_size,
                               boundary_candidates=False)
        strong = evaluate_regret(model, x, steps=args.eval_steps, lr=args.eval_lr,
                                 restarts=args.eval_restarts, random_candidates=args.eval_candidates,
                                 seed=8000 + seed, agent_indices=agents, gradient=True,
                                 batch_size=args.eval_batch_size, agent_batch_size=args.agent_batch_size)
        # A combined search retains candidates from both protocols, so stronger
        # evidence cannot discard a deviation already found by the weak search.
        weak_g = weak["gains"].cpu()
        combined = torch.maximum(weak_g, strong["gains"].cpu())
        path = case_directory(args, "regret_audit", d, n, K, seed)
        np.savez_compressed(path / "gains.npz", weak=weak_g.numpy(), strong=combined.numpy())
        result = {"data": spec, "model_checkpoint": str(shared / "prnn.pt"),
                  "weak_protocol": weak.get("protocol", {}), "new_protocol": strong.get("protocol", {}),
                  "weak_mean_gain": float(weak_g.mean()), "strong_mean_gain": float(combined.mean()),
                  "weak_mean_profile_max": float(weak_g.max(1).values.mean()),
                  "strong_mean_profile_max": float(combined.max(1).values.mean()),
                  "description": "weak=single-start search initialized at the truthful report; strong=union of single-start and multistart candidates",
                  "certificate": False}
        write_json(path / "audit.json", result)
        announce("regret_audit_complete", **result)


def _strip_replication_seeds(value):
    """Replications may vary their RNG seeds, not their algorithmic budgets."""
    if isinstance(value, dict):
        return {k: _strip_replication_seeds(v) for k, v in value.items()
                if k != "seed" and not k.endswith("_seed")}
    if isinstance(value, list):
        return [_strip_replication_seeds(v) for v in value]
    return value


def _result_protocol_signature(result):
    data = _strip_replication_seeds(result["data"])
    evaluation = dict(result.get("evaluation_protocol", {}))
    if evaluation:
        checked = evaluation.pop("agent_indices", [])
        evaluation["checked_agent_count"] = len(checked)
        evaluation.pop("elapsed_seconds", None)
        evaluation = _strip_replication_seeds(evaluation)
    else:
        # Compatibility with existing saved rows; do not silently manufacture
        # the detailed protocol for a row that did not record one.
        evaluation = dict(result.get("requested_evaluation", {}))
        evaluation["checked_agent_count"] = len(evaluation.pop("agents", []))
        for key in ["mechanism_sha256", "evaluation_implementation_sha256", "test_tensor_sha256"]:
            evaluation.pop(key, None)
        evaluation = _strip_replication_seeds(evaluation)
    metadata = result.get("metadata", {})
    training = metadata.get("training_config", metadata.get("config", metadata.get("fitting")))
    if training is None and result["method"] == "prnn" and metadata.get("checkpoint"):
        # Phantom bridge reuses the saved main-case checkpoint. Its companion
        # configuration is authoritative; it is not guessed from CLI defaults.
        companion = Path(metadata["checkpoint"]).with_suffix(".config.json")
        if companion.exists():
            training = json.loads(companion.read_text())
    if training is None and result["method"] == "fitted_constant":
        training = {key: metadata[key] for key in ["steps", "lr"] if key in metadata}
    return {"data": data, "evaluation": evaluation,
            "cost_profiles": result["cost_profiles"], "regret_profiles": result["regret_profiles"],
            "training": _strip_replication_seeds(training)}


def aggregate(args):
    rows = []
    records = {}
    for path in sorted(Path(args.output).glob("*/d*_n*_k*/seed*/evaluation/*.json")):
        if "_previous_" in path.name:
            continue
        data = json.loads(path.read_text())
        records[str(path)] = data
        rows.append({"suite": path.parts[-5], "d": data["data"]["d"], "n": data["data"]["n"],
                     "K": data["data"]["K"], "seed": data["data"]["seed"], "method": data["method"],
                     **data["summary"], "evaluation_seconds": data["evaluation_seconds"],
                     "cost_profiles": data["cost_profiles"], "regret_profiles": data["regret_profiles"],
                     "regret_agents": len(data["requested_evaluation"]["agents"]), "source": str(path)})
    if rows:
        with (Path(args.output) / "per_seed_results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        grouped = {}
        for row in rows:
            key = tuple(row[k] for k in ["suite", "d", "n", "K", "method"])
            grouped.setdefault(key, []).append(row)
        summary = []
        for key, group in grouped.items():
            signatures = [_result_protocol_signature(records[row["source"]]) for row in group]
            encoded = [json.dumps(sig, sort_keys=True) for sig in signatures]
            if len(set(encoded)) != 1:
                raise RuntimeError(f"Cannot aggregate incompatible training/data/evaluation protocols: {key}")
            if len({r["seed"] for r in group}) != len(group):
                raise RuntimeError(f"Duplicate replication seed in aggregate group: {key}")
            source_hashes = [records[row["source"]].get("requested_evaluation", {}).get(
                "evaluation_implementation_sha256") for row in group]
            known_hashes = sorted({h for h in source_hashes if h})
            if len(known_hashes) > 1:
                raise RuntimeError(f"Cannot aggregate different numerical implementation hashes: {key}")
            entry = dict(zip(["suite", "d", "n", "K", "method"], key))
            entry["replications"] = len(group)
            entry["seeds"] = [r["seed"] for r in group]
            for metric in ["social_cost", "mean_cost", "mean_gain", "mean_profile_max_gain"]:
                values = np.array([r[metric] for r in group])
                entry[metric] = float(values.mean())
                entry[metric + "_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
            seed_maxima = np.array([r["max_detected_gain"] for r in group])
            entry["max_detected_gain"] = float(seed_maxima.max())
            entry["mean_seed_max_detected_gain"] = float(seed_maxima.mean())
            entry["seed_max_detected_gain_sd"] = float(seed_maxima.std(ddof=1)) if len(group) > 1 else None
            entry["common_protocol"] = signatures[0]
            entry["evaluation_implementation_sha256"] = known_hashes[0] if known_hashes else None
            entry["implementation_hash_coverage"] = (
                "all" if all(source_hashes) else "partial" if known_hashes else "not_recorded")
            entry["implementation_identity_verified"] = bool(all(source_hashes))
            summary.append(entry)
        write_json(Path(args.output) / "aggregate_results.json", summary)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["smoke", "main", "phantom", "learning", "scale", "evaluate", "aggregate", "all"], default="smoke")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--steps-3d", type=int, default=1200)
    parser.add_argument("--learning-steps", type=int, default=1000)
    parser.add_argument("--phantom-steps", type=int, default=500)
    parser.add_argument("--phantom-count", type=int, default=2)
    parser.add_argument("--constant-steps", type=int, default=300)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--test-size", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-profiles", type=int, default=128)
    parser.add_argument("--eval-agents", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--eval-lr", type=float, default=0.05)
    parser.add_argument("--eval-restarts", type=int, default=4)
    parser.add_argument("--eval-candidates", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--agent-batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    if args.suite == "smoke":
        args.output = args.output / "smoke"
        args.steps = args.learning_steps = args.phantom_steps = args.constant_steps = 3
        args.train_size, args.val_size, args.test_size = 24, 12, 12
        args.batch_size, args.eval_profiles, args.eval_steps = 4, 4, 2
        args.eval_restarts, args.eval_candidates, args.seeds = 2, 2, [0]
    args.output.mkdir(parents=True, exist_ok=True)
    invocation = {"argv": sys.argv, "arguments": vars(args), "python": sys.version,
                  "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
                  "device": str(device), "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    invocation_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    write_json(args.output / "invocations" / f"{invocation_id}_{args.suite}.json", invocation)
    announce("suite_start", suite=args.suite, device=str(device), seeds=args.seeds, steps=args.steps)
    if args.suite in {"main", "all"}:
        run_main(args, device)
    if args.suite in {"phantom", "all"}:
        run_phantom(args, device)
    if args.suite in {"learning", "all"}:
        run_learning(args, device)
    if args.suite in {"scale", "all"}:
        run_scale(args, device)
    if args.suite in {"evaluate", "all"}:
        run_evaluation_audit(args, device)
    if args.suite == "smoke":
        run_main(args, device, cases=[(2, 10, 2)])
        run_phantom(args, device)
        run_learning(args, device)
        run_evaluation_audit(args, device)
    rows = aggregate(args)
    announce("suite_complete", suite=args.suite, stored_method_seed_rows=len(rows))


if __name__ == "__main__":
    main()

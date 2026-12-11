"""Offline fixed-phantom fitting for the uniform facility-location comparison.

No current test report enters parameter fitting. Phantom count and public partition
seed are pre-specified. Only phantom coordinates are optimized; validation selects
the frozen iterate. This is a finite-sample heuristic, not a global-optimum claim.
"""
from __future__ import annotations

import time
from pathlib import Path
import torch
from torch import nn
from core import PublicPartitionMedian


def mean_sc(mech, x):
    y = mech(x)
    return torch.linalg.vector_norm(x[:, :, None] - y[:, None], dim=-1).min(-1).values.sum(1).mean()


def fit_phantoms(train_data, val_data, K, public_seed, seed=0, count=2,
                 steps=500, lr=0.03, batch_size=128, checkpoint_path=None):
    if count < 1:
        raise ValueError("Training requires a positive, pre-specified phantom count")
    torch.manual_seed(seed)
    device, d = train_data.device, train_data.shape[-1]
    # Mildly randomized, report-independent initialization around fixed quantiles.
    levels = torch.arange(1, count + 1, device=device, dtype=train_data.dtype) / (count + 1)
    initial = levels[None, :, None].expand(K, count, d).clone()
    initial = (initial + 0.05 * torch.randn_like(initial)).clamp(0.01, 0.99)
    raw = nn.Parameter(torch.logit(initial))
    optimizer = torch.optim.Adam([raw], lr=lr)
    best_val, best_phi, best_step = float("inf"), initial.detach().clone(), 0
    history, started = [], time.monotonic()
    with torch.no_grad():
        baseline_sc = float(mean_sc(PublicPartitionMedian(K, public_seed), val_data))
        best_val = float(mean_sc(PublicPartitionMedian(K, public_seed, initial), val_data))
    for step in range(steps):
        x = train_data[torch.randint(len(train_data), (min(batch_size, len(train_data)),), device=device)]
        mech = PublicPartitionMedian(K, public_seed, raw.sigmoid())
        loss = mean_sc(mech, x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            with torch.no_grad():
                phi = raw.sigmoid()
                val = float(mean_sc(PublicPartitionMedian(K, public_seed, phi), val_data))
                if val < best_val:
                    best_val, best_phi, best_step = val, phi.clone(), step + 1
            history.append({"step": step + 1, "training_sc": float(loss.detach()),
                            "validation_sc": val, "elapsed_seconds": time.monotonic() - started})
    payload = {"kind": "offline_fixed_phantoms", "phantoms": best_phi.cpu(),
               "config": {"K": K, "d": d, "public_seed": public_seed, "seed": seed,
                          "count_per_group": count, "steps": steps, "lr": lr,
                          "batch_size": batch_size, "optimizer": "Adam",
                          "objective": "mean total nearest-facility Euclidean cost"},
               "history": history, "validation_sc": best_val, "selected_step": best_step,
               "validation_sc_no_phantoms": baseline_sc,
               "elapsed_seconds": time.monotonic() - started,
               "selection": "minimum validation SC among evaluated fixed-count iterates",
               "guarantee": "SP from frozen parameters; no optimizer/global-efficiency guarantee"}
    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, checkpoint_path)
    return PublicPartitionMedian(K, public_seed, best_phi.detach()), payload

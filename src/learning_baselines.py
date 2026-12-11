"""One-dimensional reference implementations of MoulinNet and RegretNet-nm.

Golowich, Narasimhan and Parkes (IJCAI 2018), sections 4--6:
MoulinNet uses a monotone min/max coalition-parameter network, not phantom fitting.
RegretNet-nm uses a fully connected mechanism and pairwise regret during training.
These are PyTorch reference implementations, not the authors' original TensorFlow
code. Budgets/initialization are recorded and are not claimed to reproduce Table 1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import itertools
import time

import torch
from torch import nn


def individual_cost(x, y):
    return torch.linalg.vector_norm(x[:, :, None, :] - y[:, None, :, :], dim=-1).min(-1).values


class MoulinNetReference(nn.Module):
    """Equations (2)--(3), evaluated through the sorted-prefix formula (Theorem 3).

    a_S = min_l max_j (<w_lj, eta(S)> + b_lj), w_lj <= 0.
    Clipping a_S to [0,1] preserves monotonicity and feasibility. Including the
    empty coalition with a_empty=1 would not change the output, so it is omitted.
    Separate parameter sets are learned for each facility. Only d=1 is supported.
    """
    def __init__(self, n: int, K: int, groups: int = 3, units: int = 3, seed: int = 0):
        super().__init__()
        self.n, self.K, self.groups, self.units = n, K, groups, units
        gen = torch.Generator().manual_seed(seed)
        self.weights = nn.Parameter(-0.01 * torch.randn(K, groups, units, n, generator=gen).abs())
        centers = torch.linspace(0.0, 1.0, K + 2)[1:-1]
        self.offsets = nn.Parameter(centers[:, None, None].expand(K, groups, units).clone()
                                    + 0.01 * torch.randn(K, groups, units, generator=gen))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.n, 1):
            raise ValueError(f"MoulinNetReference requires [B,{self.n},1]")
        values, order = x[:, :, 0].sort(dim=1)
        membership = torch.nn.functional.one_hot(order, num_classes=self.n).cumsum(dim=1)
        eta = 2.0 * membership.to(x.dtype) - 1.0
        # Constrain in forward too: SP must not rely on the caller remembering projection.
        scores = torch.einsum("bpn,kljn->bpklj", eta, self.weights.clamp(max=0))
        scores = scores + self.offsets[None, None]
        a = scores.max(-1).values.min(-1).values.clamp(0, 1)  # B,p,K
        output = torch.maximum(values[:, :, None], a).min(dim=1).values
        return output[:, :, None]

    @torch.no_grad()
    def project(self):
        self.weights.clamp_(max=0)


class RegretNetNMReference(nn.Module):
    """Four 40-unit ReLU hidden layers (section 6); bounded output for [0,1]."""
    def __init__(self, n: int, K: int, seed: int = 0, width: int = 40, layers: int = 4):
        super().__init__()
        self.n, self.K = n, K
        torch.manual_seed(seed)
        modules, prev = [], n
        for _ in range(layers):
            layer = nn.Linear(prev, width)
            nn.init.normal_(layer.weight, 0, 0.01)
            nn.init.constant_(layer.bias, 0.1)
            modules.extend([layer, nn.ReLU()])
            prev = width
        final = nn.Linear(prev, K)
        nn.init.normal_(final.weight, 0, 0.01)
        # A sigmoid explicitly enforces the paper's [0,1] outcome domain.
        # This numerical parameterization is disclosed as an implementation choice.
        nn.init.constant_(final.bias, 0.0)
        modules.extend([final, nn.Sigmoid()])
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.n, 1):
            raise ValueError(f"RegretNetNMReference requires [B,{self.n},1]")
        return self.net(x[:, :, 0])[:, :, None]


def pairwise_regret(model, x, peaks):
    """Equation (5): all true/misreport pairs from M sampled peaks, per agent.

    x: [B,n,1]; peaks: [B,n,M]. For each candidate truth t and misreport r,
    compare c(t, f(t,x_-i)) - c(t, f(r,x_-i)). Other reports stay fixed.
    Returns [B,n], a training proxy, not the actual-profile test regret.
    """
    B, n, _ = x.shape
    M = peaks.shape[-1]
    reports = x[:, None, None].expand(B, n, M, n, 1).clone()
    for i in range(n):
        reports[:, i, :, i, 0] = peaks[:, i]
    facilities = model(reports.reshape(B * n * M, n, 1)).reshape(B, n, M, -1)
    # B,n,true-candidate,report-candidate,K
    costs = (peaks[:, :, :, None, None] - facilities[:, :, None, :, :]).abs().min(-1).values
    truthful = costs.diagonal(dim1=2, dim2=3)
    gains = truthful[:, :, :, None] - costs
    return gains.clamp_min(0).amax(dim=(-1, -2))


@dataclass
class ReferenceTrainConfig:
    n: int = 5
    K: int = 2
    steps: int = 500
    batch_size: int = 64
    seed: int = 0
    moulin_lr: float = 0.03
    regret_lr: float = 0.005
    pairwise_peaks: int = 5
    penalty: float = 10.0
    lambda_every: int = 50
    log_every: int = 50


def train_reference(kind, cfg: ReferenceTrainConfig, train_data, val_data, device="cpu",
                    checkpoint_path=None):
    if kind not in {"moulinnet", "regretnet_nm"}:
        raise ValueError(kind)
    torch.manual_seed(cfg.seed)
    model = (MoulinNetReference(cfg.n, cfg.K, seed=cfg.seed) if kind == "moulinnet"
             else RegretNetNMReference(cfg.n, cfg.K, seed=cfg.seed)).to(device)
    train_data, val_data = train_data.to(device), val_data.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.moulin_lr if kind == "moulinnet" else cfg.regret_lr)
    lam = 0.0
    hist = []
    started = time.monotonic()
    model.train()
    for step in range(cfg.steps):
        ids = torch.randint(len(train_data), (cfg.batch_size,), device=device)
        x = train_data[ids]
        # Paper optimizes per-agent average SC. All reported table SC uses sums.
        cost = individual_cost(x, model(x)).mean()
        if kind == "regretnet_nm":
            peaks = torch.rand(len(x), cfg.n, cfg.pairwise_peaks, device=device)
            proxy = pairwise_regret(model, x, peaks).mean(0).max()
            loss = cost + lam * proxy + cfg.penalty * proxy.square()
        else:
            proxy = cost.new_zeros(())
            loss = cost
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if kind == "moulinnet":
            model.project()
        elif (step + 1) % cfg.lambda_every == 0:
            lam += cfg.penalty * float(proxy.detach())
        if kind == "regretnet_nm" and (step + 1) % 100 == 0:
            for group in opt.param_groups:
                group["lr"] *= 0.99
        if step == 0 or (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
            with torch.no_grad():
                val = float(individual_cost(val_data, model(val_data)).sum(1).mean())
            hist.append({"step": step + 1, "mean_cost_train": float(cost.detach()),
                         "pairwise_proxy": float(proxy.detach()), "lambda": lam,
                         "validation_sc": val, "elapsed_seconds": time.monotonic() - started})
    model.eval()
    payload = {"kind": kind, "config": asdict(cfg), "state_dict": model.cpu().state_dict(),
               "history": hist, "elapsed_seconds": time.monotonic() - started,
               "status": "PyTorch reference implementation; not author-code reproduction"}
    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, checkpoint_path)
    model.to(device)
    return model, payload


def load_reference(path, device="cpu"):
    payload = torch.load(path, map_location="cpu")
    cfg = ReferenceTrainConfig(**payload["config"])
    model = (MoulinNetReference(cfg.n, cfg.K, seed=cfg.seed) if payload["kind"] == "moulinnet"
             else RegretNetNMReference(cfg.n, cfg.K, seed=cfg.seed))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload


class OrderedPercentile1D(nn.Module):
    """Fixed ranks (no linear interpolation); indices selected on training data."""
    def __init__(self, ranks):
        super().__init__()
        self.register_buffer("ranks", torch.tensor(ranks, dtype=torch.long))

    def forward(self, x):
        return x.sort(dim=1).values[:, self.ranks]


@torch.no_grad()
def best_rank_rule(train_data, K):
    n = train_data.shape[1]
    best, best_cost = None, float("inf")
    for ranks in itertools.combinations_with_replacement(range(n), K):
        rule = OrderedPercentile1D(ranks).to(train_data.device)
        sc = float(individual_cost(train_data, rule(train_data)).mean())
        if sc < best_cost:
            best, best_cost = ranks, sc
    return OrderedPercentile1D(best).to(train_data.device), {"ranks": list(best), "training_mean_cost": best_cost}


class FittedConstant(nn.Module):
    def __init__(self, locations):
        super().__init__()
        self.register_buffer("locations", locations.detach().clone())

    def forward(self, x):
        return self.locations[None].expand(len(x), -1, -1)


def fit_constant(train_data, val_data, K, seed=0, steps=300, lr=0.03):
    """Optimize report-independent locations using training data only; validate/freeze."""
    torch.manual_seed(seed)
    raw = nn.Parameter(torch.logit(torch.rand(K, train_data.shape[-1], device=train_data.device).clamp(.05, .95)))
    opt = torch.optim.Adam([raw], lr=lr)
    best_points, best_val = raw.detach().sigmoid(), float("inf")
    for step in range(steps):
        x = train_data[torch.randint(len(train_data), (min(256, len(train_data)),), device=train_data.device)]
        y = raw.sigmoid()[None].expand(len(x), -1, -1)
        loss = individual_cost(x, y).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step + 1 == steps:
            with torch.no_grad():
                points = raw.sigmoid()
                val = float(individual_cost(val_data, points[None].expand(len(val_data), -1, -1)).sum(1).mean())
                if val < best_val:
                    best_val, best_points = val, points.clone()
    return FittedConstant(best_points), {"steps": steps, "lr": lr, "seed": seed,
                                          "validation_sc": best_val, "locations": best_points.cpu().tolist()}

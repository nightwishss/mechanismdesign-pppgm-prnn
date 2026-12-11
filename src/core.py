"""PP-PGM mechanisms, PRNN training, and unilateral incentive evaluation.

Facilities serve agents at their nearest location under Euclidean costs.
PRNN training alternates mechanism and deviation-policy updates.
Incentive evaluation holds true locations and all other reports fixed.
"""
from __future__ import annotations

import math
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple, Literal, Callable, Optional, Sequence, Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class MHAttention(nn.Module):
    """Multi-head attention."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        B, h, L, dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, h * dh)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        Q = self._split(self.q_proj(q))
        K = self._split(self.k_proj(k))
        V = self._split(self.v_proj(v))
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, V)
        out = self._merge(out)
        return self.o_proj(out)

class AttnBlock(nn.Module):
    """Self-attention block."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MHAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class CrossAttnBlock(nn.Module):
    """Cross-attention block."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.lnq = nn.LayerNorm(d_model)
        self.lnm = nn.LayerNorm(d_model)
        self.attn = MHAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        q = q + self.attn(self.lnq(q), self.lnm(mem), self.lnm(mem))
        q = q + self.ffn(self.ln2(q))
        return q

class MechanismNetAttention(nn.Module):
    """PRNN-Mechanism: an attention-based encoder-decoder for facility placement."""
    def __init__(
        self,
        d_in: int, n_agents: int, k_facilities: int,
        d_model: int = 128, n_heads: int = 4,
        n_enc_layers: int = 2, n_dec_layers: int = 2,
        dropout: float = 0.0,
        out_tau: float = 1.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_in = d_in
        self.n_agents = n_agents
        self.k_facilities = k_facilities
        self.out_tau = out_tau

        self.embed = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LeakyReLU(0.1),
            nn.Linear(d_model, d_model),
        )
        self.encoder = nn.ModuleList([AttnBlock(d_model, n_heads, dropout) for _ in range(n_enc_layers)])
        self.queries = nn.Parameter(torch.randn(k_facilities, d_model) / math.sqrt(d_model))
        self.decoder = nn.ModuleList([CrossAttnBlock(d_model, n_heads, dropout) for _ in range(n_dec_layers)])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_in),
        )

    def forward(self, x_report: torch.Tensor) -> torch.Tensor:
        B, n, d = x_report.shape
        assert n == self.n_agents and d == self.d_in
        mem = self.embed(x_report)
        for blk in self.encoder:
            mem = blk(mem)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        for blk in self.decoder:
            q = blk(q, mem)
        y = self.head(q)
        return torch.sigmoid(y / self.out_tau)

@dataclass
class AggConfig:
    agg: Literal["max","smoothmax","cvar"] = "max"
    smooth_alpha: float = 20.0
    cvar_alpha: float = 0.9

@dataclass
class TrainConfigRL:
    d: int = 2
    n: int = 20
    K: int = 3

    steps: int = 500
    batch_size: int = 256

    # Optimizers
    lr_mech: float = 3e-4
    weight_decay: float = 1e-4
    adv_lr: float = 3e-4

    # Augmented Lagrangian
    mu: float = 50.0
    lambda0: float = 0.1
    lambda_update_every: int = 25
    lambda_cap: float = 500.0

    # Incentive evaluation
    inc_agent_sample: int = 8
    use_soft_hinge: bool = True
    hinge_beta: float = 30.0
    agg_cfg: AggConfig = field(default_factory=AggConfig)

    # Deviation-policy parameters
    adv_steps: int = 1
    adv_samples: int = 8
    ent_coef: float = 1e-3
    baseline_momentum: float = 0.95
    reward_temp: float = 0.5

    # Network architecture
    d_model: int = 128
    n_heads: int = 4
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    dropout: float = 0.0
    out_tau: float = 1.5

    seed: int = 0


def pairwise_l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distance, including exactly zero distance at coincident points."""
    return torch.linalg.vector_norm(a.unsqueeze(-2) - b.unsqueeze(-3), dim=-1)


def closest_facility_cost(x_true: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return pairwise_l2(x_true, y).min(dim=-1).values


def social_cost(x_true: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sum over agents; no implicit normalization by n."""
    return closest_facility_cost(x_true, y).sum(dim=-1)


def sample_uniform_instances(num_instances: int, n: int, d: int, seed: int,
                             device: Any = "cpu") -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.random((num_instances, n, d), dtype=np.float32)).to(device)


def soft_hinge(z: torch.Tensor, beta: float = 30.0) -> torch.Tensor:
    """Training surrogate only: its value at zero is log(2)/beta, not zero regret."""
    return F.softplus(beta * z) / beta


def aggregate_incentive(gains: torch.Tensor, agg: str = "max",
                        smooth_alpha: float = 20.0,
                        cvar_alpha: float = 0.9) -> torch.Tensor:
    """Aggregate the checked agents (last axis), preserving profile axes."""
    if agg == "max":
        return gains.max(dim=-1).values
    if agg == "mean":
        return gains.mean(dim=-1)
    if agg == "smoothmax":
        return torch.logsumexp(smooth_alpha * gains, dim=-1) / smooth_alpha
    if agg == "cvar":
        # Discrete top-k training surrogate, not a population CVaR claim.
        k = max(1, int((1.0 - cvar_alpha) * gains.shape[-1]))
        return gains.sort(dim=-1, descending=True).values[..., :k].mean(dim=-1)
    raise ValueError(f"Unknown aggregation: {agg}")


def logit_normal_log_prob(z_action: torch.Tensor, base: torch.Tensor,
                          mu: torch.Tensor, logstd: torch.Tensor) -> torch.Tensor:
    """Score-function log density with the sampled action HELD FIXED.

    z_action has [S,B,n,d]; base/mu/logstd have [B,n,d]. Detaching the
    action is essential: differentiating through z=base+mu+std*eps would
    cancel the Gaussian mean score. The fixed-action Jacobian is constant
    with respect to the policy parameters. Stable log-sigmoid avoids clamps.
    """
    action = z_action.detach()
    loc = base.unsqueeze(0) + mu.unsqueeze(0)
    scale_log = logstd.unsqueeze(0)
    normal_logp = -0.5 * ((action - loc) * (-scale_log).exp()).square()
    normal_logp = normal_logp - scale_log - 0.5 * math.log(2 * math.pi)
    log_jacobian = F.logsigmoid(action) + F.logsigmoid(-action)
    return (normal_logp - log_jacobian).sum(dim=(-1, -2))


class RLAdversaryPolicy(nn.Module):
    """PRNN-Deviation: a shared actor with pooled profile features.

    Training maintains a scalar exponential-moving-average reward baseline.
    """
    def __init__(self, d_in: int, n_agents: int, d_hidden: int = 128,
                 min_logstd: float = -4.0, max_logstd: float = 1.0):
        super().__init__()
        self.d_in, self.n_agents = d_in, n_agents
        self.min_logstd, self.max_logstd = min_logstd, max_logstd
        self.phi = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, d_hidden), nn.GELU())
        self.ctx = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, d_hidden))
        self.mu_head = nn.Linear(2 * d_hidden, d_in)
        self.logstd_head = nn.Linear(2 * d_hidden, d_in)

    def forward(self, x_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, n, d = x_true.shape
        if n != self.n_agents or d != self.d_in:
            raise ValueError("Profile shape differs from the configured actor.")
        h = self.phi(x_true)
        context = self.ctx(h.mean(dim=1, keepdim=True)).expand(-1, n, -1)
        features = torch.cat([h, context], dim=-1)
        return (self.mu_head(features),
                self.logstd_head(features).clamp(self.min_logstd, self.max_logstd))

    def sample(self, x_true: torch.Tensor, n_samples: int = 8):
        mu, logstd = self(x_true)
        base = torch.logit(x_true.clamp(1e-6, 1 - 1e-6))
        eps = torch.randn((n_samples,) + base.shape, device=base.device, dtype=base.dtype)
        z = base.unsqueeze(0) + mu.unsqueeze(0) + logstd.exp().unsqueeze(0) * eps
        reports = z.detach().sigmoid()
        logp = logit_normal_log_prob(z, base, mu, logstd)
        # The bonus is entropy in latent Gaussian space, not entropy
        # of the transformed report distribution.
        entropy = (0.5 * math.log(2 * math.pi * math.e) + logstd).sum(dim=(-1, -2))
        return reports, logp, entropy.unsqueeze(0).expand(n_samples, -1)


def unilateral_gains_subsample(mech: Callable, x_true: torch.Tensor,
                               r: torch.Tensor, agent_idx: torch.Tensor,
                               use_soft_hinge: bool = True,
                               hinge_beta: float = 30.0, y_truth=None):
    """Unilateral gains evaluated at true locations for both outcomes."""
    B, n, d = x_true.shape
    idx = torch.as_tensor(agent_idx, device=x_true.device, dtype=torch.long)
    s = idx.numel()
    y_truth = mech(x_true) if y_truth is None else y_truth
    c_truth = closest_facility_cost(x_true, y_truth)[:, idx]
    x_mis = x_true.unsqueeze(1).expand(B, s, n, d).clone()
    x_mis[:, torch.arange(s, device=x_true.device), idx, :] = r[:, idx, :]
    y_mis = mech(x_mis.reshape(B * s, n, d)).reshape(B, s, -1, d)
    c_mis = torch.linalg.vector_norm(x_true[:, idx, :].unsqueeze(2) - y_mis, dim=-1).min(-1).values
    delta = c_truth - c_mis
    gains = soft_hinge(delta, hinge_beta) if use_soft_hinge else delta.clamp_min(0)
    return gains, y_truth, y_mis


class ConstantRule:
    """Random fixed locations, or locations supplied by an offline procedure."""
    differentiable_reports = False
    def __init__(self, K: int, d: int, seed: int = 0, device: Any = "cpu", points=None):
        if points is None:
            points = np.random.default_rng(seed).random((K, d), dtype=np.float32)
        self.fac = torch.as_tensor(points, dtype=torch.float32, device=device)
        if tuple(self.fac.shape) != (K, d):
            raise ValueError("Constant points must have shape [K,d].")

    def __call__(self, reports):
        return self.fac.to(reports).unsqueeze(0).expand(reports.shape[0], -1, -1)


class DictatorialRule:
    """Facility locations from the first K agent identities, fixed in advance."""
    differentiable_reports = False
    def __init__(self, K: int):
        self.K = K

    def __call__(self, reports):
        if self.K < 1:
            raise ValueError("K must be positive.")
        y = reports[:, :min(self.K, reports.shape[1]), :]
        if y.shape[1] < self.K:
            y = torch.cat([y, y[:, -1:, :].expand(-1, self.K - y.shape[1], -1)], dim=1)
        return y


class PercentileRule:
    """Linearly interpolated percentile comparator, without an SP guarantee."""
    differentiable_reports = False
    def __init__(self, K: int, quantiles: Optional[Sequence[float]] = None):
        self.K = K
        self.qs = list(quantiles) if quantiles is not None else [(k + 1) / (K + 1) for k in range(K)]
        if len(self.qs) != K or any(q < 0 or q > 1 for q in self.qs):
            raise ValueError("Specify exactly K quantiles in [0,1].")

    def __call__(self, reports):
        # Explicit interpolation matches torch.quantile's default while also
        # supporting devices for which torch.quantile is unavailable.
        sorted_reports = reports.sort(dim=1).values
        n = reports.shape[1]
        outputs = []
        for q in self.qs:
            at = q * (n - 1)
            lo, hi = int(math.floor(at)), int(math.ceil(at))
            outputs.append(sorted_reports[:, lo] * (hi - at) + sorted_reports[:, hi] * (at - lo)
                           if hi != lo else sorted_reports[:, lo])
        return torch.stack(outputs, dim=1)


class PublicPartitionMedian:
    """Report-independent identity partition and coordinate-wise LOWER median.

    phantoms: None, a tensor [K,m,d], or K tensors [m_k,d]. The same fixed
    phantom coordinates and partition must be used for truthful and deviated
    reports. Tensors can carry gradients during OFFLINE fitting; freeze them
    before deployment. All agents subsequently use their nearest facility.
    """
    differentiable_reports = False
    def __init__(self, K: int, public_seed: int, phantoms=None):
        self.K, self.public_seed, self.phantoms = K, public_seed, phantoms
        self._partition_cache = {}

    def groups(self, n: int):
        if not 1 <= self.K <= n:
            raise ValueError("This implementation requires 1 <= K <= n.")
        if n not in self._partition_cache:
            generator = torch.Generator(device="cpu").manual_seed(self.public_seed)
            permutation = torch.randperm(n, generator=generator)
            chunks = torch.chunk(permutation, self.K)
            # torch.chunk may return fewer than K chunks (e.g. n=4,K=3).
            # Use tensor_split to obtain exactly K nonempty groups in that case.
            if len(chunks) != self.K:
                chunks = torch.tensor_split(permutation, self.K)
            self._partition_cache[n] = tuple(chunks)
        return self._partition_cache[n]

    def __call__(self, reports):
        B, n, d = reports.shape
        outputs = []
        for k, group in enumerate(self.groups(n)):
            values = reports[:, group.to(reports.device), :]
            if self.phantoms is not None:
                phantom = torch.as_tensor(self.phantoms[k], dtype=reports.dtype, device=reports.device)
                if phantom.numel():
                    phantom = phantom.reshape(-1, d)
                    values = torch.cat([values, phantom.unsqueeze(0).expand(B, -1, -1)], dim=1)
            outputs.append(values.median(dim=1).values)
        return torch.stack(outputs, dim=1)


Mechanism1_PublicPartitionClusterMedian = PublicPartitionMedian


def save_checkpoint(path, mech, adv, cfg, hist, *, optimizer_mech=None,
                    optimizer_adversary=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "minimal-prnn-v1", "config": asdict(cfg),
        "mechanism_state": mech.state_dict(), "adversary_state": adv.state_dict(),
        "history": hist, "torch_version": str(torch.__version__),
        "cpu_rng_state": torch.get_rng_state(), "extra": extra or {},
    }
    if optimizer_mech is not None:
        payload["optimizer_mechanism"] = optimizer_mech.state_dict()
    if optimizer_adversary is not None:
        payload["optimizer_adversary"] = optimizer_adversary.state_dict()
    torch.save(payload, path)
    path.with_suffix(".config.json").write_text(json.dumps(payload["config"], indent=2))
    path.with_suffix(".history.json").write_text(json.dumps(hist, indent=2))


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    raw = dict(payload["config"])
    raw["agg_cfg"] = AggConfig(**raw["agg_cfg"])
    cfg = TrainConfigRL(**raw)
    mech = MechanismNetAttention(cfg.d, cfg.n, cfg.K, cfg.d_model, cfg.n_heads,
                                 cfg.n_enc_layers, cfg.n_dec_layers, cfg.dropout, cfg.out_tau).to(device)
    adv = RLAdversaryPolicy(cfg.d, cfg.n, max(64, cfg.d_model)).to(device)
    mech.load_state_dict(payload["mechanism_state"])
    adv.load_state_dict(payload["adversary_state"])
    mech.eval()
    adv.eval()
    return mech, adv, payload


def train_prnn_rl(cfg: TrainConfigRL, train_data: torch.Tensor, device="cpu",
                  checkpoint_path=None, verbose=False, progress_callback=None):
    """Train PRNN with reward weighting and alternating updates.

    Softmax-weighted candidate rewards provide an optimization surrogate for
    the maximum over candidates. The likelihood score holds sampled actions
    fixed. A scalar EMA of rewards from previous batches supplies the baseline.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    train_data = train_data.to(device)
    mech = MechanismNetAttention(cfg.d, cfg.n, cfg.K, cfg.d_model, cfg.n_heads,
                                 cfg.n_enc_layers, cfg.n_dec_layers, cfg.dropout, cfg.out_tau).to(device)
    adv = RLAdversaryPolicy(cfg.d, cfg.n, max(64, cfg.d_model)).to(device)
    optM = torch.optim.AdamW(mech.parameters(), lr=cfg.lr_mech, weight_decay=cfg.weight_decay)
    optA = torch.optim.AdamW(adv.parameters(), lr=cfg.adv_lr, weight_decay=0.0)
    lam = torch.tensor(cfg.lambda0, device=device)
    baseline = torch.tensor(0.0, device=device)
    hist = {"step": [], "sc": [], "sc_n": [], "inc": [], "inc_p99": [],
            "lam": [], "baseline": [], "elapsed_seconds": []}
    start = time.monotonic()
    mech.train()
    adv.train()
    agg_kwargs = dict(agg=cfg.agg_cfg.agg, smooth_alpha=cfg.agg_cfg.smooth_alpha,
                      cvar_alpha=cfg.agg_cfg.cvar_alpha)
    for step in range(cfg.steps):
        batch_idx = torch.randint(train_data.shape[0], (cfg.batch_size,), device=device)
        X = train_data[batch_idx]
        m = cfg.inc_agent_sample
        agent_idx = (torch.randperm(cfg.n, device=device)[:m] if 0 < m < cfg.n
                     else torch.arange(cfg.n, device=device))
        for _ in range(cfg.adv_steps):
            reports, logp, entropy = adv.sample(X, cfg.adv_samples)
            with torch.no_grad():
                rewards = candidate_reward_scores(mech, X, reports, agent_idx, **agg_kwargs)
                weights = torch.softmax(rewards / max(1e-6, cfg.reward_temp), dim=0)
                reward = (weights * rewards).sum(0)
            weighted_logp = (weights * logp).sum(0)
            weighted_entropy = (weights * entropy).sum(0)
            # Use the PREVIOUS EMA so that the baseline does not use this batch's actions.
            lossA = -((reward - baseline).detach() * weighted_logp).mean()
            lossA = lossA - cfg.ent_coef * weighted_entropy.mean()
            optA.zero_grad(set_to_none=True)
            lossA.backward()
            optA.step()
            baseline = cfg.baseline_momentum * baseline + (1 - cfg.baseline_momentum) * reward.mean()
        with torch.no_grad():
            reports, _, _ = adv.sample(X, cfg.adv_samples)
            rewards = candidate_reward_scores(mech, X, reports, agent_idx, **agg_kwargs)
            best = rewards.argmax(0)
            r_best = reports.gather(0, best.view(1, -1, 1, 1).expand(1, cfg.batch_size, cfg.n, cfg.d)).squeeze(0)
        Y = mech(X)
        sc = social_cost(X, Y).mean()
        gains, _, _ = unilateral_gains_subsample(mech, X, r_best.detach(), agent_idx,
                                                 cfg.use_soft_hinge, cfg.hinge_beta,
                                                 y_truth=Y if cfg.dropout == 0 else None)
        inc_profile = aggregate_incentive(gains, **agg_kwargs)
        inc = inc_profile.mean()
        lossM = sc + lam * inc + cfg.mu * inc.square()
        optM.zero_grad(set_to_none=True)
        lossM.backward()
        optM.step()
        if (step + 1) % cfg.lambda_update_every == 0:
            lam = (lam + cfg.mu * inc.detach()).clamp(0, cfg.lambda_cap)
        hist["step"].append(step + 1)
        hist["sc"].append(float(sc.detach()))
        hist["sc_n"].append(float(sc.detach()) / cfg.n)
        hist["inc"].append(float(inc.detach()))
        hist["inc_p99"].append(float(torch.quantile(inc_profile.detach(), .99)))
        hist["lam"].append(float(lam))
        hist["baseline"].append(float(baseline))
        hist["elapsed_seconds"].append(time.monotonic() - start)
        if (step + 1) % 100 == 0 or step == cfg.steps - 1:
            if verbose:
                print(f"step={step+1} SC={hist['sc'][-1]:.6f} training_surrogate={hist['inc'][-1]:.6f}", flush=True)
            if progress_callback is not None:
                progress_callback(step + 1, hist)
    mech.eval()
    adv.eval()
    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, mech, adv, cfg, hist,
                        optimizer_mech=optM, optimizer_adversary=optA)
    return mech, adv, hist


def _unilateral_candidate_costs(mech, x_true, candidates, agent_indices):
    """candidates [C,B,A,d]; output [C,B,A], each in its OWN deviation world."""
    C, B, A, d = candidates.shape
    n = x_true.shape[1]
    profiles = x_true.unsqueeze(0).unsqueeze(2).expand(C, B, A, n, d).clone()
    profiles[:, :, torch.arange(A, device=x_true.device), agent_indices, :] = candidates
    facilities = mech(profiles.reshape(C * B * A, n, d)).reshape(C, B, A, -1, d)
    true_locations = x_true[:, agent_indices, :].unsqueeze(0).unsqueeze(-2)
    return torch.linalg.vector_norm(true_locations - facilities, dim=-1).min(-1).values


@torch.no_grad()
def candidate_reward_scores(mech, x_true, reports, agent_indices,
                            agg="max", smooth_alpha=20.0, cvar_alpha=.9,
                            max_counterfactual_tokens=16384):
    """Batched candidate evaluation for deterministic mechanism forwards.

    Each sample/agent still has a separate unilateral counterfactual. There is
    no joint deviation. A token budget limits temporary attention activations.
    With active dropout, samples are evaluated individually so that random
    truthful outcomes are not shared across candidate samples.
    """
    kwargs = dict(agg=agg, smooth_alpha=smooth_alpha, cvar_alpha=cvar_alpha)
    active_dropout = isinstance(mech, nn.Module) and mech.training and any(
        isinstance(m, nn.Dropout) and m.p > 0 for m in mech.modules())
    if active_dropout:
        return torch.stack([aggregate_incentive(unilateral_gains_subsample(
            mech, x_true, reports[s], agent_indices, use_soft_hinge=False)[0], **kwargs)
                            for s in range(reports.shape[0])])
    idx = torch.as_tensor(agent_indices, device=x_true.device, dtype=torch.long)
    c_truth = closest_facility_cost(x_true, mech(x_true))[:, idx]
    B, n, _ = x_true.shape
    chunk = max(1, max_counterfactual_tokens // (B * idx.numel() * n))
    scores = []
    for s0 in range(0, reports.shape[0], chunk):
        candidate = reports[s0:s0 + chunk, :, idx, :]
        c_mis = _unilateral_candidate_costs(mech, x_true, candidate, idx)
        gains = (c_truth.unsqueeze(0) - c_mis).clamp_min(0)
        scores.append(aggregate_incentive(gains, **kwargs))
    return torch.cat(scores, dim=0)


def summarize_regret(costs: torch.Tensor, gains: torch.Tensor) -> dict:
    """No ambiguities between mean-agent gain and profile-maximum gain."""
    costs, gains = costs.detach().cpu(), gains.detach().cpu()
    sc = costs.sum(-1)
    profile_max = gains.max(-1).values
    return {
        "mean_cost": float(costs.mean()),
        "mean_social_cost": float(sc.mean()),
        "social_cost_std_profiles": float(sc.std(unbiased=False)),
        "mean_gain": float(gains.mean()),
        "mean_profile_max_gain": float(profile_max.mean()),
        "max_gain": float(gains.max()),
        "p99_gain": float(torch.quantile(gains.flatten(), .99)),
        "p99_profile_max_gain": float(torch.quantile(profile_max, .99)),
        "profiles": int(gains.shape[0]),
        "agents_checked": int(gains.shape[1]),
    }


def evaluate_regret(mech: Callable, x_true: torch.Tensor, *, steps: int = 40,
                    lr: float = .05, restarts: int = 4, random_candidates: int = 16,
                    seed: int = 20261201, agent_indices=None, batch_size: int = 32,
                    agent_batch_size: int = 4, gradient: Optional[bool] = None,
                    boundary_candidates: bool = True, grid_points: int = 0,
                    initial_reports: Optional[torch.Tensor] = None,
                    candidate_chunk_size: int = 4) -> dict:
    """Independent terminal search, not an upper bound or SP certificate.

    For each checked agent, keep all other reports fixed and evaluate BOTH
    truthful and deviated outcomes at the same true location. Every candidate
    and projected-gradient iterate competes with the best found so far.
    Restart zero is truthful; the remaining restarts are independently random.
    Candidate and restart RNG streams are separate, so larger search budgets
    retain the same candidate prefix (for identical batch sizes/seed).

    All learned mechanisms run in eval mode (dropout disabled). The gradient
    objective is a SUM over independent deviation worlds, keeping the effective
    step size independent of test-batch size. Discrete rules can be searched
    with the same random/boundary/grid candidates without differentiability.
    initial_reports [B,A,d] can carry best deviations from an earlier search.
    """
    if x_true.ndim != 3 or x_true.shape[0] == 0:
        raise ValueError("x_true must be a nonempty [B,n,d] tensor.")
    if steps < 0 or restarts < 1 or random_candidates < 0 or lr < 0:
        raise ValueError("Invalid search budget.")
    if min(batch_size, agent_batch_size, candidate_chunk_size) < 1:
        raise ValueError("Search chunk sizes must be positive.")
    x_true = x_true.detach()
    B_total, n, d = x_true.shape
    dev, dtype = x_true.device, x_true.dtype
    ids = torch.arange(n, device=dev) if agent_indices is None else torch.as_tensor(agent_indices, device=dev, dtype=torch.long)
    if ids.ndim != 1 or ids.numel() == 0 or ids.unique().numel() != ids.numel() or bool(((ids < 0) | (ids >= n)).any()):
        raise ValueError("agent_indices must be distinct valid indices.")
    if initial_reports is not None and tuple(initial_reports.shape) != (B_total, ids.numel(), d):
        raise ValueError("initial_reports must align with checked agents: [B,A,d].")
    is_module = isinstance(mech, nn.Module)
    old_training = mech.training if is_module else None
    params = list(mech.parameters()) if is_module else []
    old_requires_grad = [p.requires_grad for p in params]
    if is_module:
        mech.eval()
        for p in params:
            p.requires_grad_(False)
    if gradient is None:
        gradient = bool(getattr(mech, "differentiable_reports", is_module))
    all_costs, all_gains, all_reports = [], [], []
    start = time.monotonic()
    try:
        for b0 in range(0, B_total, batch_size):
            X = x_true[b0:b0 + batch_size]
            B = X.shape[0]
            with torch.no_grad():
                costs = closest_facility_cost(X, mech(X))
            gain_parts, report_parts = [], []
            for a0 in range(0, ids.numel(), agent_batch_size):
                idx = ids[a0:a0 + agent_batch_size]
                A = idx.numel()
                truth = X[:, idx, :]
                best_cost = costs[:, idx].clone()
                best_report = truth.clone()
                local_seed = seed + 104729 * b0 + 13007 * a0

                def random_reports(count, offset):
                    generator = torch.Generator(device="cpu").manual_seed(local_seed + offset)
                    return torch.rand((count, B, A, d), generator=generator, dtype=torch.float32).to(device=dev, dtype=dtype)

                def retain(candidate, value):
                    nonlocal best_cost, best_report
                    value, winner = value.detach().min(dim=0)
                    chosen = candidate.detach().gather(0, winner[None, :, :, None].expand(1, B, A, d)).squeeze(0)
                    better = value < best_cost
                    best_report = torch.where(better.unsqueeze(-1), chosen, best_report)
                    best_cost = torch.minimum(best_cost, value)

                fixed_candidates = [truth.unsqueeze(0)]
                if initial_reports is not None:
                    fixed_candidates.append(initial_reports[b0:b0 + B, a0:a0 + A].to(X).unsqueeze(0))
                if boundary_candidates:
                    if d <= 3:
                        corners = torch.tensor([[float((j >> k) & 1) for k in range(d)]
                                                for j in range(2 ** d)], device=dev, dtype=dtype)
                        fixed_candidates.append(corners[:, None, None, :].expand(-1, B, A, -1))
                    else:
                        # 2d coordinate-boundary candidates; no exponential grid.
                        axial = truth.unsqueeze(0).expand(2 * d, -1, -1, -1).clone()
                        for k in range(d):
                            axial[2 * k, ..., k] = 0
                            axial[2 * k + 1, ..., k] = 1
                        fixed_candidates.append(axial)
                if grid_points:
                    if d != 1 or grid_points < 2:
                        raise ValueError("grid_points is a one-dimensional grid of size >= 2.")
                    grid = torch.linspace(0, 1, grid_points, device=dev, dtype=dtype)
                    fixed_candidates.append(grid[:, None, None, None].expand(-1, B, A, 1))
                if random_candidates:
                    fixed_candidates.append(random_reports(random_candidates, 1709))
                fixed = torch.cat(fixed_candidates, dim=0).clamp(0, 1)
                with torch.no_grad():
                    for c0 in range(0, fixed.shape[0], candidate_chunk_size):
                        candidate = fixed[c0:c0 + candidate_chunk_size]
                        retain(candidate, _unilateral_candidate_costs(mech, X, candidate, idx))
                if gradient and steps:
                    starts = [truth.unsqueeze(0)]
                    if restarts > 1:
                        starts.append(random_reports(restarts - 1, 7919))
                    initial = torch.cat(starts, dim=0)
                    for r0 in range(0, initial.shape[0], candidate_chunk_size):
                        reports = initial[r0:r0 + candidate_chunk_size].detach().requires_grad_(True)
                        for step in range(steps + 1):
                            with torch.enable_grad():
                                candidate_cost = _unilateral_candidate_costs(mech, X, reports, idx)
                            retain(reports, candidate_cost)
                            if step == steps or not candidate_cost.requires_grad:
                                break
                            grad = torch.autograd.grad(candidate_cost.sum(), reports, only_inputs=True, allow_unused=True)[0]
                            if grad is None:
                                break
                            reports = (reports - lr * grad).clamp(0, 1).detach().requires_grad_(True)
                gain_parts.append((costs[:, idx] - best_cost).clamp_min(0))
                report_parts.append(best_report)
            all_costs.append(costs.detach().cpu())
            all_gains.append(torch.cat(gain_parts, dim=1).detach().cpu())
            all_reports.append(torch.cat(report_parts, dim=1).detach().cpu())
    finally:
        if is_module:
            for p, flag in zip(params, old_requires_grad):
                p.requires_grad_(flag)
            mech.train(old_training)
    costs, gains = torch.cat(all_costs), torch.cat(all_gains)
    protocol = {
        "steps": steps if gradient else 0, "step_size": lr,
        "restarts": restarts if gradient and steps else 0,
        "random_candidates": random_candidates, "boundary_candidates": boundary_candidates,
        "grid_points": grid_points, "seed": seed, "batch_size": batch_size,
        "agent_batch_size": agent_batch_size, "candidate_chunk_size": candidate_chunk_size,
        "gradient": bool(gradient), "agent_indices": ids.detach().cpu().tolist(),
        "best_so_far": True, "truthful_candidate_included": True,
        "model_mode_during_evaluation": "eval", "per_agent_gradient_reduction": "sum",
        "gain_interpretation": "detected lower estimate of maximum unilateral gain; not a certificate",
        "elapsed_seconds": time.monotonic() - start,
    }
    return {"gains": gains, "costs": costs, "agent_indices": ids.detach().cpu(),
            "best_reports": torch.cat(all_reports), "summary": summarize_regret(costs, gains),
            "protocol": protocol}



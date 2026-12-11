"""Meaningful checks for literature reference implementations (no training claims)."""
import itertools
import tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest

import torch
from learning_baselines import (MoulinNetReference, RegretNetNMReference,
                                pairwise_regret, train_reference, load_reference,
                                ReferenceTrainConfig, individual_cost)


class ReferenceTests(unittest.TestCase):
    def test_prefix_equals_coalition_definition(self):
        n, K = 4, 2
        model = MoulinNetReference(n, K)
        x = torch.rand(20, n, 1)
        candidates = []
        for mask in itertools.product([0, 1], repeat=n):
            if not any(mask):
                continue
            eta = 2 * torch.tensor(mask, dtype=x.dtype) - 1
            scores = (model.weights.clamp(max=0) * eta).sum(-1) + model.offsets
            a = scores.max(-1).values.min(-1).values.clamp(0, 1)
            peak = x[:, [i for i, present in enumerate(mask) if present], 0].max(-1).values
            candidates.append(torch.maximum(peak[:, None], a[None]))
        exact = torch.stack(candidates).min(0).values[:, :, None]
        torch.testing.assert_close(model(x), exact)

    def test_multifacility_sp_on_exhaustive_small_grid(self):
        grid = torch.linspace(0, 1, 5)
        x = torch.tensor(list(itertools.product(grid.tolist(), repeat=3)))[:, :, None]
        for seed in [0, 3]:
            model = MoulinNetReference(3, 2, seed=seed)
            truth = individual_cost(x, model(x))
            for i in range(3):
                for report in grid:
                    changed = x.clone()
                    changed[:, i, 0] = report
                    new_cost = individual_cost(x, model(changed))[:, i]
                    self.assertLessEqual(float((truth[:, i] - new_cost).max()), 2e-6)

    def test_pairwise_proxy_matches_literal_definition(self):
        model = RegretNetNMReference(2, 2)
        x = torch.rand(2, 2, 1)
        peaks = torch.rand(2, 2, 3)
        computed = pairwise_regret(model, x, peaks)
        expected = torch.zeros_like(computed)
        for b in range(2):
            for i in range(2):
                for t in range(3):
                    true_profile = x[b:b+1].clone()
                    true_profile[0, i, 0] = peaks[b, i, t]
                    cost_true = individual_cost(true_profile, model(true_profile))[0, i]
                    for r in range(3):
                        reported = true_profile.clone()
                        reported[0, i, 0] = peaks[b, i, r]
                        cost_dev = individual_cost(true_profile, model(reported))[0, i]
                        expected[b, i] = torch.maximum(expected[b, i], cost_true - cost_dev)
        torch.testing.assert_close(computed, expected)

    def test_reference_checkpoint_roundtrip(self):
        train, val = torch.rand(12, 3, 1), torch.rand(4, 3, 1)
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ["moulinnet", "regretnet_nm"]:
                path = Path(tmp) / (kind + ".pt")
                cfg = ReferenceTrainConfig(n=3, K=2, steps=2, batch_size=4)
                model, _ = train_reference(kind, cfg, train, val, checkpoint_path=path)
                loaded, payload = load_reference(path)
                torch.testing.assert_close(model(val), loaded(val))
                self.assertEqual(payload["config"]["steps"], 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

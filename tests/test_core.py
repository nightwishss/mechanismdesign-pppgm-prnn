"""Correctness checks for incentive semantics and deviation-search gradients.

Run: python -m unittest -v test_core.py (from this directory).
These are mathematical regression checks, not mechanism performance results.
"""
import itertools
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import nn

from core import (
    ConstantRule, PercentileRule, PublicPartitionMedian, TrainConfigRL,
    logit_normal_log_prob, unilateral_gains_subsample, evaluate_regret,
    summarize_regret, social_cost, train_prnn_rl, load_checkpoint,
    _unilateral_candidate_costs,
    candidate_reward_scores, aggregate_incentive, MechanismNetAttention,
)


class MeanRule(nn.Module):
    def forward(self, reports):
        return reports.mean(dim=1, keepdim=True)


class FixedModule(nn.Module):
    def forward(self, reports):
        return reports.new_full((reports.shape[0], 1, reports.shape[-1]), .8)


class CoreCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fixed_action_score_matches_analytic_normal_score(self):
        dtype = torch.float64
        base = torch.tensor([[[.2]], [[-.3]]], dtype=dtype)
        mu = torch.tensor([[[.1]], [[.4]]], dtype=dtype, requires_grad=True)
        logstd = torch.tensor([[[-.7]], [[.2]]], dtype=dtype, requires_grad=True)
        eps = torch.tensor([[[[.3]], [[-1.2]]], [[[.8]], [[.4]]]], dtype=dtype)
        z = base[None] + mu[None] + logstd.exp()[None] * eps
        score = logit_normal_log_prob(z, base, mu, logstd)
        grad_mu, grad_logstd = torch.autograd.grad(score.sum(), (mu, logstd))
        self.assertTrue(torch.allclose(grad_mu, (eps / logstd.exp()[None]).sum(0), atol=1e-10))
        self.assertTrue(torch.allclose(grad_logstd, (eps.square() - 1).sum(0), atol=1e-10))

    def test_constant_facilities_cannot_create_gain_by_moving_report(self):
        x = torch.tensor([[[.1], [.3]], [[.7], [.2]]])
        r = torch.full_like(x, .8)
        gains, _, _ = unilateral_gains_subsample(FixedModule(), x, r, torch.arange(2), False)
        self.assertEqual(float(gains.max()), 0.0)
        result = evaluate_regret(FixedModule(), x, steps=3, restarts=2, random_candidates=3)
        self.assertEqual(result['summary']['max_gain'], 0.0)

    def test_unilateral_world_changes_only_one_agent(self):
        x = torch.tensor([[[.4], [.6]]])
        r = torch.tensor([[[.2], [.9]]])
        gains, _, y_mis = unilateral_gains_subsample(MeanRule(), x, r, torch.arange(2), False)
        self.assertTrue(torch.allclose(y_mis[0, :, 0, 0], torch.tensor([.4, .65])))
        self.assertTrue(torch.allclose(gains, torch.tensor([[.1, .05]]), atol=1e-6))

    def test_sp_public_partition_lower_medians_on_2d_grid(self):
        # All profiles on {0,.5,1}^{3 agents x 2 coordinates}; every unilateral
        # alternative in the same grid. Includes nearest-facility switching.
        x = torch.tensor(list(itertools.product([0., .5, 1.], repeat=6))).reshape(-1, 3, 2)
        reports = torch.tensor(list(itertools.product([0., .5, 1.], repeat=2)))
        ids = torch.arange(3)
        for seed in [0, 7]:
            for phantom in [None, torch.tensor([[[.2, .8]], [[.7, .1]]])]:
                rule = PublicPartitionMedian(2, seed, phantom)
                c_truth = torch.linalg.vector_norm(x.unsqueeze(2) - rule(x).unsqueeze(1), dim=-1).min(-1).values
                candidates = reports[:, None, None, :].expand(-1, len(x), 3, -1)
                c_mis = _unilateral_candidate_costs(rule, x, candidates, ids)
                self.assertLessEqual(float((c_truth[None] - c_mis).max()), 2e-7)

    def test_even_lower_median_and_report_independent_partition(self):
        rule = PublicPartitionMedian(1, 9)
        x = torch.tensor([[[.2], [.8]]])
        self.assertTrue(torch.allclose(rule(x), torch.tensor([[[.2]]])))
        first = [g.clone() for g in rule.groups(2)]
        rule(1 - x)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, rule.groups(2))))

    def test_interpolated_percentile_is_not_automatically_sp(self):
        x = torch.tensor([[[.4], [.6]]])
        result = evaluate_regret(PercentileRule(1), x, gradient=False, steps=0,
                                 random_candidates=0, grid_points=11)
        self.assertGreater(result['summary']['max_gain'], .0999)

    def test_gradient_step_does_not_depend_on_test_batch_size(self):
        one = torch.tensor([[[.4], [.6]]])
        kw = dict(steps=1, lr=.1, restarts=1, random_candidates=0,
                  boundary_candidates=False, agent_indices=[0], agent_batch_size=1)
        a = evaluate_regret(MeanRule(), one, batch_size=1, **kw)
        b = evaluate_regret(MeanRule(), one.expand(5, -1, -1).clone(), batch_size=5, **kw)
        self.assertTrue(torch.allclose(a['gains'].expand(5, -1), b['gains'], atol=1e-7))
        self.assertGreater(float(a['gains'][0, 0]), .02)

    def test_larger_search_keeps_previously_found_candidates(self):
        torch.manual_seed(8)
        x = torch.rand(5, 3, 1)
        common = dict(lr=.6, seed=13, batch_size=5, agent_batch_size=2)
        weak = evaluate_regret(MeanRule(), x, steps=2, restarts=2, random_candidates=3, **common)
        strong = evaluate_regret(MeanRule(), x, steps=10, restarts=4, random_candidates=8, **common)
        self.assertTrue(bool((strong['gains'] + 1e-7 >= weak['gains']).all()))
        reused = evaluate_regret(MeanRule(), x, steps=0, random_candidates=0,
                                 boundary_candidates=False, initial_reports=strong['best_reports'], **common)
        self.assertTrue(torch.allclose(reused['gains'], strong['gains'], atol=1e-7))

    def test_aggregation_order_and_social_cost_units(self):
        costs = torch.tensor([[1., 3.], [2., 4.]])
        gains = torch.tensor([[0., .2], [.1, 0.]])
        stats = summarize_regret(costs, gains)
        self.assertAlmostEqual(stats['mean_social_cost'], 5.0)
        self.assertAlmostEqual(stats['mean_cost'], 2.5)
        self.assertAlmostEqual(stats['mean_gain'], .075, places=6)
        self.assertAlmostEqual(stats['mean_profile_max_gain'], .15, places=6)

    def test_batched_candidate_rewards_equal_original_separate_loop(self):
        torch.manual_seed(9)
        model = MechanismNetAttention(2, 4, 2, d_model=8, n_heads=2,
                                      n_enc_layers=1, n_dec_layers=1, dropout=0)
        x = torch.rand(3, 4, 2)
        reports = torch.rand(5, 3, 4, 2)
        idx = torch.tensor([0, 2])
        for aggregation in ['max', 'smoothmax', 'cvar']:
            with torch.no_grad():
                loop = torch.stack([aggregate_incentive(unilateral_gains_subsample(
                    model, x, r, idx, False)[0], aggregation) for r in reports])
            full = candidate_reward_scores(model, x, reports, idx, agg=aggregation)
            chunked = candidate_reward_scores(model, x, reports, idx, agg=aggregation,
                                               max_counterfactual_tokens=48)
            self.assertTrue(torch.allclose(loop, full, atol=1e-6))
            self.assertTrue(torch.allclose(loop, chunked, atol=1e-6))

    def test_training_and_checkpoint_roundtrip(self):
        cfg = TrainConfigRL(n=3, K=2, d=2, steps=2, batch_size=4,
                             d_model=8, n_heads=2, n_enc_layers=1,
                             n_dec_layers=1, adv_samples=2, inc_agent_sample=3)
        torch.manual_seed(1)
        x = torch.rand(8, 3, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            model, actor, history = train_prnn_rl(cfg, x, checkpoint_path=path)
            loaded, loaded_actor, payload = load_checkpoint(path)
            self.assertTrue(torch.equal(model(x), loaded(x)))
            self.assertEqual(len(history['sc']), 2)
            self.assertTrue(torch.isfinite(model(x)).all())
            self.assertEqual(payload['config']['n'], 3)
            # Architecture still treats user reports as a set.
            self.assertTrue(torch.allclose(model(x), model(x[:, [2, 0, 1]]), atol=1e-6))


if __name__ == '__main__':
    unittest.main(verbosity=2)

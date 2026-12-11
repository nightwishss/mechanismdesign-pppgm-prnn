"""Check portable parameters, the repeated-median identity, and reference costs."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

import context_anchors as ca


torch.set_num_threads(1)


class ContextAnchorChecks(unittest.TestCase):
    def test_affine_initialization_matches_quantile_rule(self):
        data = ca.make_data("stable_context", 0)
        stats = ca.estimate_quantiles(data["train"])
        q = ca.QuantileAnchors(stats)
        affine = ca.AffineAnchors(stats)
        z = data["validation"]["public_context"]
        torch.testing.assert_close(q(z), affine(z), rtol=0, atol=1e-7)

    def test_decoder_is_augmented_coordinate_median(self):
        data = ca.fresh_test("latent_translation", 1)
        x, z = data["positions"][:32], data["public_context"][:32]
        ref = ca.load_parameters(ca.HERE / "reference_parameters/latent_translation/seed1/neural_finetuned_m4.json")
        for count in (0, 2, 4):
            model = ca.AnchorMedian(ref.predictor, count, 1)
            outputs = []
            for k, group in enumerate(model.groups):
                values = torch.cat((x[:, group], model.anchors(z)[:, k:k+1].expand(-1, count, -1)), 1)
                outputs.append(values.median(1).values)
            torch.testing.assert_close(model(x, z), torch.stack(outputs, 1), rtol=0, atol=0)

    def test_json_roundtrip(self):
        path = ca.HERE / "reference_parameters/latent_translation/seed0/neural_finetuned_m4.json"
        payload = json.loads(path.read_text())
        model = ca.load_parameters(path)
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "parameters.json"
            ca.save_parameters(saved, model, payload["statistics"], payload["scenario"], payload["name"])
            restored = ca.load_parameters(saved)
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, restored.state_dict()[key], rtol=0, atol=0)

    def test_reference_costs_all_30_records(self):
        rows = json.loads((ca.HERE / "reference_parameters/reference_metrics.json").read_text())
        for scenario in ca.SCENARIOS:
            for seed in range(3):
                models, sources = ca.selected_models(ca.HERE / "reference_parameters", scenario, seed)
                data = ca.fresh_test(scenario, seed)
                x, z = data["positions"], data["public_context"]
                for name, model in models.items():
                    with torch.no_grad():
                        value = float(ca.individual_costs(x, model(x, z)).sum(1).mean())
                    ref = next(r for r in rows if (r["scenario"], r["seed"], r["method"]) == (scenario, seed, sources[name]))
                    self.assertAlmostEqual(value, ref["social_cost"], delta=2e-6)


if __name__ == "__main__":
    unittest.main()

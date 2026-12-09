"""추가 feature ablation의 정보 제거·표현 변경과 학습 가능성을 검증한다."""
from __future__ import annotations

import unittest

import torch

from experiments.local_field_ablation import LocalFieldAblation
from experiments.local_feature_ablation_v3 import FEATURE_VARIANTS, LocalFeatureAblation


class LocalFeatureAblationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.center = torch.randn(2, 5, 32)
        self.neighbor = torch.randn(2, 5, 24, 32)
        self.difference = self.neighbor-self.center.unsqueeze(2)
        self.distance = torch.rand(2, 5, 24).sort(-1).values
        self.full = LocalFieldAblation()._descriptor(self.center, self.difference, self.distance, 73)

    def test_no_center_only_masks_explicit_center(self):
        result = LocalFeatureAblation(variant="no_center")._descriptor(
            self.center, self.difference, self.distance, 73)
        self.assertEqual(int(result[..., :32].count_nonzero()), 0)
        self.assertTrue(torch.equal(result[..., 32:], self.full[..., 32:]))

    def test_each_distance_stat_isolated_with_features_unchanged(self):
        for statistic, variant in enumerate(("distance_mean", "distance_rms", "distance_max")):
            result = LocalFeatureAblation(variant=variant)._descriptor(
                self.center, self.difference, self.distance, 73)
            self.assertTrue(torch.equal(result[..., :96], self.full[..., :96]))
            self.assertTrue(torch.equal(result[..., 99:163], self.full[..., 99:163]))
            for start in (96, 163):
                for offset in range(3):
                    if offset == statistic:
                        self.assertTrue(torch.equal(result[..., start+offset], self.full[..., start+offset]))
                    else:
                        self.assertEqual(int(result[..., start+offset].count_nonzero()), 0)

    def test_absolute_neighbor_uses_neighbor_not_difference(self):
        result = LocalFeatureAblation(variant="absolute_neighbor")._descriptor(
            self.center, self.difference, self.distance, 73)
        self.assertTrue(torch.equal(result[..., :32], self.center))
        for k, start in ((8, 32), (24, 99)):
            torch.testing.assert_close(result[..., start:start+32], self.neighbor[:, :, :k].mean(2))
            torch.testing.assert_close(result[..., start+32:start+64], self.neighbor[:, :, :k].max(2).values)
            self.assertTrue(torch.equal(result[..., start+64:start+67], self.full[..., start+64:start+67]))

    def test_parameter_schema_identity_gradient_and_serialization(self):
        base = LocalFieldAblation()
        xyz, features = torch.randn(2, 43, 3), torch.randn(2, 43, 448)
        expected = {name: tuple(value.shape) for name, value in base.state_dict().items()}
        for variant in FEATURE_VARIANTS:
            with self.subTest(variant=variant):
                model = LocalFeatureAblation(variant=variant)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 54508)
                self.assertEqual({name: tuple(v.shape) for name, v in model.state_dict().items()}, expected)
                model.load_state_dict(base.state_dict(), strict=True)
                self.assertTrue(torch.equal(model(xyz, features), features))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                for _ in range(2):
                    optimizer.zero_grad()
                    (model(xyz, features)-.3*features).square().mean().backward()
                    optimizer.step()
                self.assertGreater(float(model.point_projection[1].weight.grad.abs().max()), 0)
                restored = LocalFeatureAblation(variant=variant)
                restored.load_state_dict(model.state_dict(), strict=True)
                self.assertTrue(torch.equal(restored(xyz, features), model(xyz, features)))
                self.assertEqual(model.configuration()["variant"], variant)

    def test_custom_projection_width_and_single_point(self):
        for variant in FEATURE_VARIANTS:
            model = LocalFeatureAblation(feature_dim=20, projected_dim=4, hidden_dim=8, variant=variant)
            xyz, features = torch.randn(1, 1, 3), torch.randn(1, 1, 20)
            self.assertTrue(torch.equal(model(xyz, features), features))
            descriptor = model._descriptor(torch.randn(1, 1, 4), torch.empty(1, 1, 0, 4),
                                           torch.empty(1, 1, 0), 1)
            self.assertEqual(tuple(descriptor.shape), (1, 1, 26))


if __name__ == "__main__":
    unittest.main()

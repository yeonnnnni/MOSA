"""local ablation의 초기 동등성·마스킹·이웃 cache를 확인한다."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.local_field import LocalFieldAdapter
from experiments.local_field_ablation import LocalFieldAblation, VARIANTS, fixed_random_indices
from experiments.cache_local_neighbors_v3 import compute_neighbors


class LocalFieldAblationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.xyz = torch.randn(2, 73, 3)
        self.features = torch.randn(2, 73, 448)

    def test_legacy_full_nonzero_residual_parity(self):
        legacy = LocalFieldAdapter(chunk_size=32)
        nn = torch.nn.init
        nn.normal_(legacy.head[-1].weight, std=.01)
        nn.normal_(legacy.head[-1].bias, std=.01)
        model = LocalFieldAblation(chunk_size=32)
        model.load_state_dict(legacy.state_dict())
        self.assertTrue(torch.equal(legacy(self.xyz, self.features), model(self.xyz, self.features)))

    def test_variants_equal_parameters_identity_and_two_step_gradient(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = LocalFieldAblation(variant=variant)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 54508)
                self.assertTrue(torch.equal(model(self.xyz, self.features), self.features))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                for _ in range(2):
                    optimizer.zero_grad()
                    (model(self.xyz, self.features)-self.features*.3).square().mean().backward()
                    optimizer.step()
                self.assertGreater(float(model.point_projection[1].weight.grad.abs().max()), 0)

    def test_descriptor_removed_blocks_are_zero(self):
        center, difference = torch.randn(2, 4, 32), torch.randn(2, 4, 24, 32)
        distances = torch.rand(2, 4, 24).sort(-1).values
        masks = {
            "k8": [slice(99, 166)], "k24": [slice(32, 99)],
            "distance_only": [slice(32, 96), slice(99, 163)],
            "feature_only": [slice(96, 99), slice(163, 166)],
            "mean_only": [slice(64, 96), slice(131, 163)],
            "max_only": [slice(32, 64), slice(99, 131)],
            "center_only": [slice(32, 166)],
        }
        for variant, slices in masks.items():
            descriptor = LocalFieldAblation(variant=variant)._descriptor(center, difference, distances, 73)
            self.assertTrue(torch.equal(descriptor[:, :, :32], center))
            for block in slices:
                self.assertEqual(int(torch.count_nonzero(descriptor[:, :, block])), 0)

    def test_random_neighbors_are_fixed_unique_and_exclude_self(self):
        for n in (1, 2, 9, 73):
            indices = fixed_random_indices(n)
            self.assertTrue(np.array_equal(indices, fixed_random_indices(n)))
            self.assertEqual(indices.shape, (n, min(n-1, 24)))
            self.assertTrue((indices != np.arange(n)[:, None]).all())
            self.assertTrue(all(len(set(row)) == len(row) for row in indices))

    def test_cached_nearest_no_ties_parity_and_nonself_duplicates(self):
        model = LocalFieldAblation()
        torch.nn.init.normal_(model.head[-1].weight, std=.01)
        pairs = [compute_neighbors(row.numpy()) for row in self.xyz]
        indices = torch.from_numpy(np.stack([p[0] for p in pairs]).astype(np.int64))
        distances = torch.from_numpy(np.stack([p[1] for p in pairs]))
        torch.testing.assert_close(model(self.xyz, self.features, (indices, distances)),
                                   model(self.xyz, self.features), rtol=1e-5, atol=5e-7)
        duplicate_xyz = np.zeros((35, 3), np.float32)
        indices, distances = compute_neighbors(duplicate_xyz)
        self.assertTrue((indices != np.arange(35)[:, None]).all())
        self.assertTrue((distances == 0).all())

    def test_single_point_input(self):
        for variant in VARIANTS:
            model = LocalFieldAblation(variant=variant)
            self.assertTrue(torch.equal(model(self.xyz[:1, :1], self.features[:1, :1]), self.features[:1, :1]))


if __name__ == "__main__":
    unittest.main()

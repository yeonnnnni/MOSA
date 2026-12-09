"""물체 수 ablation의 누출 방지와 동일 학습 예산을 CPU에서 검사한다."""
from collections import Counter
from types import SimpleNamespace
import math
import unittest

import numpy as np
import torch

from experiments.train_count_layout_v4 import (
    arguments, count_epoch_samples, micro_groups, training_conditions,
    training_groups, validation_samples,
)
from espresso.metrics import bce_dice_loss


def source_fixture(annotations=131, split="train"):
    samples = []
    for index in range(annotations):
        for count in range(2, 7):
            for gap in ("touch", "close", "moderate"):
                samples.append(dict(source_annotation_index=index, n_objects=count,
                                    gap_key=gap, sample_id=f"a{index}_n{count}_{gap}"))
    return SimpleNamespace(samples=samples,
                           manifest=dict(source_annotations=annotations, source_split=split))


class CountTrainingProtocolTest(unittest.TestCase):
    def test_single_count_keeps_all_annotations(self):
        source = source_fixture()
        for count in (2, 3, 4, 5):
            for epoch in range(12):
                rows = count_epoch_samples(source, epoch, [count])
                self.assertEqual(len(rows), 131)
                self.assertEqual(len({s["source_annotation_index"] for s in rows}), 131)
                self.assertEqual({s["n_objects"] for s in rows}, {count})

    def test_epochs_balance_all_count_gap_conditions(self):
        source = source_fixture()
        for counts in ((2, 3), (2, 3, 4), (2, 3, 4, 5)):
            seen = {index: Counter() for index in range(131)}
            prepared = training_conditions(source, counts)
            epochs = 3 * len(counts)
            for epoch in range(epochs):
                for sample in count_epoch_samples(source, epoch, counts, prepared):
                    index = sample["source_annotation_index"]
                    seen[index][(sample["n_objects"], sample["gap_key"])] += 1
            for frequencies in seen.values():
                self.assertEqual(frequencies, Counter({(count, gap): 1 for count in counts
                                                       for gap in ("touch", "close", "moderate")}))

    def test_missing_count_rejected(self):
        source = source_fixture()
        source.samples = [s for s in source.samples
                          if not (s["source_annotation_index"] == 7 and s["n_objects"] == 4)]
        with self.assertRaisesRegex(ValueError, "조건이 빠짐"):
            training_conditions(source, [2, 3, 4])

    def test_reduced_gap_coverage_rejected(self):
        source = source_fixture()
        source.samples = [s for s in source.samples if s["gap_key"] != "close"]
        with self.assertRaisesRegex(ValueError, "세 간격 조건이 빠짐"):
            training_conditions(source, [2, 3, 4])

    def test_duplicate_condition_rejected(self):
        source = source_fixture()
        source.samples.append(source.samples[0].copy())
        with self.assertRaisesRegex(ValueError, "여러 학습 배치"):
            training_conditions(source, [2])

    def test_validation_excludes_extrapolation_and_test(self):
        source = source_fixture(split="val")
        for counts in ((4,), (5,), (2, 3, 4), (2, 3, 4, 5)):
            selected = validation_samples(source, counts)
            self.assertEqual(len(selected), 131 * len(counts) * 3)
            self.assertEqual({s["n_objects"] for s in selected}, set(counts))
            self.assertNotIn(6, {s["n_objects"] for s in selected})
        source.manifest["source_split"] = "test"
        with self.assertRaisesRegex(ValueError, "Val만"):
            validation_samples(source, [2])

    def test_optimizer_updates_and_sample_weights_are_fixed(self):
        args = SimpleNamespace(microbatch=32, max_microbatch_points=131072)
        for annotations in (131, 11558, 16120):
            source = source_fixture(annotations)
            for counts in ((4,), (5,), (2, 3), (2, 3, 4), (2, 3, 4, 5)):
                rows = count_epoch_samples(source, 0, counts)
                plan = training_groups(rows, 64, seed=42)
                self.assertEqual(len(plan), math.ceil(annotations / 64))
                self.assertEqual(sorted(i for group in plan for i in group), list(range(annotations)))
                for group in plan:
                    micros = micro_groups(rows, group, args)
                    self.assertEqual(sorted(i for micro in micros for i in micro), sorted(group))
                    self.assertAlmostEqual(sum(len(micro) / len(group) for micro in micros), 1.0)
                    for micro in micros:
                        count = rows[micro[0]]["n_objects"]
                        self.assertEqual({rows[i]["n_objects"] for i in micro}, {count})
                        self.assertLessEqual(len(micro), args.microbatch)
                        self.assertLessEqual(len(micro) * count * 2048, args.max_microbatch_points)

    def test_gradient_accumulation_matches_per_sample_mean(self):
        # 서로 다른 점 수의 microbatch가 각 annotation을 같은 가중치로 학습하는지 확인.
        generator = torch.Generator().manual_seed(42)
        counts = [2, 3, 4, 5, 3, 4, 2]
        features = [torch.randn(count * 7, generator=generator) for count in counts]
        targets = [torch.rand(count * 7, generator=generator) for count in counts]
        reference_parameter = torch.tensor(0.4, requires_grad=True)
        reference_losses = [bce_dice_loss((feature * reference_parameter)[None], target[None])[0]
                            for feature, target in zip(features, targets)]
        torch.stack(reference_losses).mean().backward()
        parameter = torch.tensor(0.4, requires_grad=True)
        samples = [dict(n_objects=count) for count in counts]
        args = SimpleNamespace(microbatch=2, max_microbatch_points=32768)
        for micro in micro_groups(samples, list(range(len(samples))), args):
            logits = torch.stack([features[i] for i in micro]) * parameter
            target = torch.stack([targets[i] for i in micro])
            loss = bce_dice_loss(logits, target)[0]
            (loss * len(micro) / len(samples)).backward()
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=2e-6, atol=2e-7)

    def test_cli_aliases_and_selection_defaults(self):
        cli = []
        for name in ("checkpoint", "train-manifest", "val-manifest", "train-cache", "val-cache", "out"):
            cli.extend(["--" + name, "/tmp/" + name])
        cli += ["--setting", "seen", "--train-counts", "4,2,3", "--train-neighbors", "/tmp/neighbors"]
        args = arguments(cli)
        self.assertEqual(args.train_counts, [2, 3, 4])
        self.assertEqual(args.quick_val_manifest, args.val_manifest)
        self.assertEqual(str(args.train_neighbor_cache), "/tmp/neighbors")
        self.assertEqual(args.variant, "full")
        self.assertEqual(args.epochs, 12)


if __name__ == "__main__":
    unittest.main()

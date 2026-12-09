"""Test 평가기의 형식 분기·표본 순서·집계를 GPU 없이 검증한다."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.evaluate_scene_v3_test import (
    COMPACT_LOADERS, atomic_json, atomic_npz, checkpoint_info,
    digest, grouped_metrics, validate_samples, validate_selection_file, validate_initial_output, arguments)


class TestEvaluationContract(unittest.TestCase):
    def setUp(self):
        self.samples = [dict(sample_id=str(i), n_objects=2+i%2,
                             gap_key=("touch", "close", "moderate")[i%3], heldout=i%2 == 0)
                        for i in range(6)]
        self.ids = np.asarray([s["sample_id"] for s in self.samples])
        self.counts = np.asarray([s["n_objects"] for s in self.samples])
        self.heldout = np.asarray([s["heldout"] for s in self.samples])
        self.values = np.arange(24).reshape(6, 4)/25

    def test_group_metrics_and_units(self):
        result = grouped_metrics(self.values, self.samples, self.heldout, self.counts, self.ids)
        self.assertEqual(result["overall"]["n"], 6)
        self.assertAlmostEqual(result["overall"]["aIoU"], self.values[:, 0].mean()*100)
        self.assertAlmostEqual(result["overall"]["MAE"], self.values[:, 3].mean())
        self.assertEqual(sum(x["n"] for x in result["groups"].values()), 6)
        self.assertEqual(sum(x["n"] for x in result["by_gap"].values()), 6)
        self.assertEqual(sum(x["n"] for x in result["by_n_objects_gap"].values()), 6)
        self.assertEqual(result["heldout"]["n"] + result["observed"]["n"], 6)

    def test_reject_reordered_missing_and_nonfinite_metrics(self):
        with self.assertRaises(ValueError):
            grouped_metrics(self.values, self.samples, self.heldout, self.counts, self.ids[::-1])
        with self.assertRaises(ValueError):
            grouped_metrics(self.values, self.samples, ~self.heldout, self.counts, self.ids)
        invalid = self.values.copy()
        invalid[2, 0] = np.nan
        with self.assertRaises(ValueError):
            grouped_metrics(invalid, self.samples, self.heldout, self.counts, self.ids)

    def test_full_test_manifest_contract(self):
        samples = [dict(sample_id=f"{n}_{gap}_{i}", n_objects=n, gap_key=gap)
                   for n in (2, 3) for gap in ("touch", "close", "moderate") for i in range(2416)]
        source = SimpleNamespace(manifest=dict(source_split="test", part="test"), samples=samples)
        self.assertEqual(len(validate_samples(source)), 14496)
        source.samples = samples[:-1]
        with self.assertRaises(ValueError):
            validate_samples(source)
        source.samples = samples
        source.manifest["source_split"] = "val"
        with self.assertRaises(ValueError):
            validate_samples(source)

    def test_full_and_four_compact_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "baseline.pt"
            torch.save(dict(setting="seen", epoch=19, model={"vision.weight": torch.ones(1),
                                                              "decoder.weight": torch.zeros(1)}), source)
            info = checkpoint_info(source, "seen", digest(source))
            self.assertEqual(info["source_format"], "original_full_checkpoint")
            self.assertEqual(info["selected_epoch"], 19)
            for index, kind in enumerate(COMPACT_LOADERS):
                path = root / f"compact_{index}.pt"
                torch.save(dict(setting="seen", epoch=4, format=kind, model={"decoder.weight": torch.ones(1)},
                                source_checkpoint=str(source), source_checkpoint_sha256=digest(source),
                                variant="full", identity={"training": {"seed": 42}}), path)
                info = checkpoint_info(path, "seen")
                self.assertEqual(info["source_format"], kind)
                self.assertEqual(info["source_checkpoint_sha256"], digest(source))
            with self.assertRaises(ValueError):
                checkpoint_info(source, "unseen")
            with self.assertRaises(ValueError):
                checkpoint_info(source, "seen", "0"*64)

    def test_atomic_metric_files_preserve_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root/"result.json", dict(finished=True, n=6))
            self.assertTrue(json.loads((root/"result.json").read_text())["finished"])
            atomic_npz(root/"metrics.npz", metrics=self.values, sample_ids=self.ids)
            with np.load(root/"metrics.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["sample_ids"], self.ids)
                np.testing.assert_array_equal(saved["metrics"], self.values)
            self.assertFalse(list(root.glob("*.tmp")))

    def test_real_wrapper_selection_to_evaluator_initial_checks(self):
        from experiments import run_scene_v3_test_job as wrapper
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, manifest, plan, out = root/"baseline.pt", root/"test.json", root/"plan.json", root/"out"
            torch.save(dict(setting="seen", epoch=19, model={"vision.weight": torch.ones(1)}), source)
            manifest.write_text("{}\n")
            job = dict(id="A_seen", kind="test", condition="A", setting="seen", out=str(out),
                       checkpoint=str(source), expected_checkpoint_sha256=digest(source), selected_epoch=19,
                       manifest=str(manifest), feature_cache=str(root/"features"), neighbor_cache=str(root/"neighbors"))
            plan.write_text(json.dumps({"jobs": [job]}))

            def intercept(command, check):
                self.assertTrue(check)
                self.assertEqual(command[3], "experiments.evaluate_scene_v3_test")
                args = arguments(command[4:])
                info = checkpoint_info(args.checkpoint, args.setting, args.expected_checkpoint_sha256)
                self.assertEqual([p.name for p in out.iterdir()], ["selection.json"])
                self.assertEqual(validate_selection_file(out, info, digest(manifest)), digest(out/"selection.json"))
                validate_initial_output(out)
                atomic_json(out/"results.json", dict(done=True, split="test", n_samples=14496,
                                                       checkpoint_sha256=info["checkpoint_sha256"],
                                                       selected_epoch=info["selected_epoch"],
                                                       setting=info["setting"], manifest_sha256=digest(manifest)))

            with mock.patch("sys.argv", ["wrapper", "--plan", str(plan), "--job-id", "A_seen"]), \
                    mock.patch.object(wrapper.subprocess, "run", side_effect=intercept) as child:
                wrapper.main()
                self.assertEqual(child.call_count, 1)
            info = checkpoint_info(source, "seen")
            selection = json.loads((out/"selection.json").read_text())
            selection["selected_epoch"] = 18
            (out/"selection.json").write_text(json.dumps(selection))
            with self.assertRaises(ValueError):
                validate_selection_file(out, info, digest(manifest))
            with self.assertRaises(FileExistsError):
                validate_initial_output(out)


if __name__ == "__main__":
    unittest.main()

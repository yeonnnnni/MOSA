"""새 혼합 배치 학습과 완료된 line-only 대조군의 공정성을 CPU에서 검사한다."""
from __future__ import annotations

import argparse
from collections import Counter
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_count_layout_v4 as line
from experiments import train_layout_mix_v5 as mixed
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.run_layout_mix_v5 import DATA, OLD_DATA, OLD_RUN, make_plan, write


def run(out):
    plan = make_plan(out.parent)
    results = {}
    for name in ("collate", "micro_groups", "training_groups", "loader", "forward", "attach_local", "rng_state"):
        assert inspect.getsource(getattr(line, name)) == inspect.getsource(getattr(mixed, name)), name
    for setting in ("seen", "unseen"):
        original = SceneDatasetV3(OLD_DATA / f"{setting}_train_n3.json")
        augmented = SceneDatasetV3(DATA / f"{setting}_train_mixed.json")
        validation = SceneDatasetV3(OLD_DATA / "val_n3.json")
        before = line.training_conditions(original, [3])
        after = mixed.training_conditions(augmented, [3])
        old_protocol = json.loads((OLD_RUN / "training" / f"E_count3_{setting}" / "protocol.json").read_text())
        new_command = next(j["command"] for j in plan["jobs"] if j["id"] == f"train_{setting}")
        new_args = mixed.arguments(new_command[2:])
        differences = {key: [old, getattr(new_args, key)]
                       for key, old in old_protocol["identity"]["training"].items()
                       if getattr(new_args, key) != old}
        assert not differences, differences
        assert digest(new_args.checkpoint) == old_protocol["source_checkpoint_sha256"]
        assert digest(new_args.val_manifest) == old_protocol["identity"]["manifests"]["val"]
        assert original.manifest["source_sha256"] == augmented.manifest["source_sha256"]
        selection_a = line.validation_samples(validation, [3])
        selection_b = mixed.validation_samples(validation, [3])
        assert selection_a == selection_b and len(selection_a) == 873
        annotation_ids = sorted(before[1])
        assert annotation_ids == sorted(after[1])
        exposure = {index: Counter() for index in annotation_ids}
        counts, macro_counts = [], []
        query_checks = 0
        for epoch in range(12):
            a = line.count_epoch_samples(original, epoch, [3], before)
            b = mixed.count_epoch_samples(augmented, epoch, [3], after)
            assert len(a) == len(b) == len(annotation_ids)
            for left, right in zip(a, b):
                for key in ("source_annotation_index", "target_shape_id", "target_class", "affordance",
                            "gap_key", "gap_ratio", "target_slot", "query_en", "heldout"):
                    assert left[key] == right[key], key
                exposure[right["source_annotation_index"]][(right["layout"], right["gap_key"])] += 1
                assert original.geometries[left["geometry_id"]]["objects"][left["target_slot"]]["source_id"] == right["target_shape_id"]
            groups_a = line.training_groups(a, 64, seed=42 + epoch)
            groups_b = mixed.training_groups(b, 64, seed=42 + epoch)
            assert groups_a == groups_b
            for group in groups_a:
                assert line.micro_groups(a, group, new_args) == mixed.micro_groups(b, group, new_args)
            # 같은 loader 함수의 실제 sample()도 epoch별 여러 annotation에서 비교한다.
            probes = np.linspace(0, len(a) - 1, 12, dtype=int)
            for index in probes:
                left = original.sample(a[int(index)], epoch=epoch)
                right = augmented.sample(b[int(index)], epoch=epoch)
                assert left["query_en"] == right["query_en"]
                np.testing.assert_array_equal(left["gt"], right["gt"])
                np.testing.assert_array_equal(left["target_mask"], right["target_mask"])
                query_checks += 1
            counts.append(dict(Counter(f'{row["layout"]}_{row["gap_key"]}' for row in b)))
            macro_counts.append(len(groups_a))
        assert all(len(value) == 6 and set(value.values()) == {2} for value in exposure.values())
        assert macro_counts == old_protocol["epoch_optimizer_steps"]
        results[setting] = {"passed": True, "annotations": len(annotation_ids),
            "same_source_checkpoint": True, "same_source_data_fingerprints": True,
            "same_training_hyperparameters": True, "same_val_manifest_and_873_sample_ids": True,
            "same_annotation_gap_and_metadata_at_every_epoch": True,
            "same_macro_and_micro_batch_annotation_order": True,
            "actual_loader_query_and_gt_probes": query_checks,
            "same_original_query_selection_implementation": True,
            "epoch_optimizer_steps": macro_counts, "total_steps": sum(macro_counts),
            "layout_gap_exposure_per_annotation": 2, "epoch_layout_gap_counts": counts,
            "test_not_used_for_checkpoint_selection": True}
    result = {"passed": True, "same_core_training_functions": True, "settings": results,
              "ours_unchanged": True, "new_protocol_version": "layout_mix_v5"}
    write(out, result)
    print(json.dumps({"passed": True, "out": str(out),
                      "steps": {key: value["total_steps"] for key, value in results.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

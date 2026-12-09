"""최종 LASO 합성 장면의 데이터 누수·GT 대응·재현성을 CPU에서 검증한다."""
from __future__ import annotations

import csv
import pickle

import numpy as np
import pytest

from experiments.final_scene_data import FinalLASOSceneDataset, model_input


@pytest.fixture
def tiny_laso(tmp_path):
    """같은 shape의 다른 질문도 남기고 unseen 제외 조합을 포함하는 작은 LASO."""
    actions = {"mug": ("grasp", "contain"), "bottle": ("grasp", "pour"),
               "bag": ("grasp", "lift"), "chair": ("sit", "move")}
    rng = np.random.default_rng(8103)
    fixture = {"root": tmp_path, "annotations": {}, "objects": {}}
    for split in ("train", "val", "test"):
        objects, annotations = {}, []
        for class_index, (category, affordances) in enumerate(actions.items()):
            for instance in range(3):
                shape_id = f"{split}-{category}-{instance}"
                # 비대칭 점군과 점별 고유 GT로 잘못된 샘플 대응도 검출한다.
                points = rng.normal(size=(32, 3)).astype(np.float32)
                points[:, 0] *= 1.2 + class_index * 0.2
                points[:, 1] += np.arange(32, dtype=np.float32) * 0.03
                points += np.array([3.0 * instance, -2.0 * class_index, 0.4], dtype=np.float32)
                objects[shape_id] = points
                for affordance_index, affordance in enumerate(affordances):
                    mask = np.linspace(0.15, 1.0, 32, dtype=np.float32)
                    if affordance_index:
                        mask = mask[::-1].copy()
                    annotations.append({"shape_id": shape_id, "class": category,
                                        "affordance": affordance, "mask": mask})
        for prefix, value in (("objects", objects), ("anno", annotations)):
            with (tmp_path / f"{prefix}_{split}.pkl").open("wb") as stream:
                pickle.dump(value, stream)
        fixture["annotations"][split], fixture["objects"][split] = annotations, objects
    with (tmp_path / "Affordance-Question.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["Object", "Affordance", *[f"Question{i}" for i in range(15)]]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for category, affordances in actions.items():
            for affordance in affordances:
                writer.writerow({"Object": category, "Affordance": affordance,
                                 **{f"Question{i}": f"Which part of the {category} is used to {affordance}? Variant {i}."
                                    for i in range(15)}})
    return fixture


def dataset(fixture, split="train", setting="seen", **kwargs):
    return FinalLASOSceneDataset(fixture["root"], split=split, setting=setting,
                                seed=kwargs.pop("seed", 42), n_points=16, **kwargs)


def expected_annotations(fixture, setting):
    rows = fixture["annotations"]["train"]
    if setting == "unseen":
        rows = [row for row in rows if (row["class"], row["affordance"]) != ("mug", "grasp")]
    return rows


@pytest.mark.parametrize("setting", ("seen", "unseen"))
def test_every_training_pair_remains_a_target_in_official_order(tiny_laso, setting):
    scenes = dataset(tiny_laso, setting=setting)
    rows = expected_annotations(tiny_laso, setting)
    assert len(scenes) == len(rows)
    assert [scenes[index]["source_pair_index"] for index in range(len(scenes))] == list(range(len(rows)))
    for index, row in enumerate(rows):
        item = scenes[index]
        target = np.asarray(item["target_mask"], dtype=bool)
        heatmap = np.asarray(item["heatmap"])
        assert item["xyz"].shape == (16, 3)
        assert heatmap.shape == target.shape == (16,)
        assert np.isfinite(item["xyz"]).all() and np.isfinite(heatmap).all()
        assert np.all(heatmap[~target] == 0)
        assert np.all(heatmap[target] > 0)
        assert np.all(np.isin(heatmap[target], row["mask"]))
        assert row["class"] in item["text"].lower()
        assert bool(item["heldout"]) == ((row["class"], row["affordance"]) == ("mug", "grasp"))
    if setting == "unseen":
        assert len(scenes) == 21
        assert all(not scenes[index]["heldout"] for index in range(len(scenes)))
    else:
        assert len(scenes) == 24


@pytest.mark.parametrize("setting", ("seen", "unseen"))
def test_sampled_target_coordinates_still_match_their_gt(tiny_laso, setting):
    """고유 GT 값으로 원본 점을 역추적해 좌표와 mask의 순서 불일치를 잡는다."""
    scenes = dataset(tiny_laso, setting=setting)
    for index, row in enumerate(expected_annotations(tiny_laso, setting)):
        item = scenes[index]
        target = np.asarray(item["target_mask"], dtype=bool)
        values = np.asarray(item["heatmap"])[target]
        source_indices = np.array([np.flatnonzero(row["mask"] == value).item() for value in values])
        original = tiny_laso["objects"]["train"][row["shape_id"]][source_indices].astype(np.float64)
        current = np.asarray(item["xyz"])[target].astype(np.float64)
        original -= original.mean(axis=0)
        current -= current.mean(axis=0)
        scale = np.sum(original * current) / np.sum(original ** 2)
        assert scale > 0
        np.testing.assert_allclose(current, original * scale, rtol=3e-5, atol=3e-6)


def test_point_budget_and_target_instance_are_consistent(tiny_laso):
    scenes = dataset(tiny_laso)
    conditions = set()
    for index in range(len(scenes)):
        item = scenes[index]
        count = int(item["n_objects"])
        ids = np.asarray(item["object_index"])
        target = np.asarray(item["target_mask"], dtype=bool)
        conditions.add((count, item["layout"]))
        assert count in (2, 4)
        assert ids.shape == (16,)
        np.testing.assert_array_equal(np.unique(ids), np.arange(count))
        assert all(np.count_nonzero(ids == object_id) == 16 // count for object_id in range(count))
        assert np.count_nonzero(target) == 16 // count
        assert len(np.unique(ids[target])) == 1
    assert conditions == {(2, "apart"), (2, "touching"), (4, "apart"), (4, "touching")}


def test_touching_and_apart_have_the_claimed_geometry(tiny_laso):
    scenes = dataset(tiny_laso)
    for index in range(len(scenes)):
        item = scenes[index]
        points, ids = np.asarray(item["xyz"]), np.asarray(item["object_index"])
        objects = [points[ids == object_id] for object_id in np.unique(ids)]
        objects.sort(key=lambda cloud: cloud[:, 0].min())
        for left, right in zip(objects, objects[1:]):
            distance = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1).min()
            assert left[:, 0].max() <= right[:, 0].min() + 3e-6
            if item["layout"] == "touching":
                assert distance < 3e-6
            else:
                assert distance > 1e-3


@pytest.mark.parametrize("n_objects", (2, 4))
def test_paired_layouts_keep_objects_sampling_and_labels(tiny_laso, n_objects):
    scenes = dataset(tiny_laso)
    for index in (0, 3, 8, 17):
        apart = scenes.get_scene(index, n_objects=n_objects, layout="apart")
        touching = scenes.get_scene(index, n_objects=n_objects, layout="touching")
        for key in ("object_ids", "object_classes", "text", "source_pair_index"):
            assert apart[key] == touching[key]
        for key in ("original_point_index", "heatmap", "object_index", "target_mask", "isolated_xyz"):
            np.testing.assert_array_equal(apart[key], touching[key])
        assert not np.array_equal(apart["xyz"], touching["xyz"])


@pytest.mark.parametrize("split", ("train", "val"))
def test_all_scene_points_map_back_to_only_the_selected_source_split(tiny_laso, split):
    scenes = dataset(tiny_laso, split=split)
    objects = tiny_laso["objects"][split]
    for index in range(len(scenes)):
        item = scenes[index]
        ids = np.asarray(item["object_index"])
        original_indices = np.asarray(item["original_point_index"])
        assert set(item["object_ids"]).issubset(objects)
        for object_index, shape_id in enumerate(item["object_ids"]):
            selected = ids == object_index
            point_indices = original_indices[selected]
            assert len(np.unique(point_indices)) == len(point_indices)
            raw = objects[shape_id][point_indices]
            normalized = (raw - item["source_centers"][object_index]) / item["source_scales"][object_index]
            np.testing.assert_allclose(normalized, item["isolated_xyz"][object_index], rtol=3e-5, atol=3e-6)
            transform = np.asarray(item["isolated_to_scene"])[object_index]
            reconstructed = normalized @ transform[:3, :3].T + transform[:3, 3]
            np.testing.assert_allclose(reconstructed, np.asarray(item["xyz"])[selected], rtol=3e-5, atol=3e-6)
            assert np.all(np.asarray(item["target_mask"])[selected] == bool(item["target_objects"][object_index]))


def test_validation_subset_is_repeatable_and_shared_across_settings(tiny_laso):
    datasets = [dataset(tiny_laso, split="val", setting=setting, n_scenes=12)
                for setting in ("seen", "seen", "unseen")]
    assert all(len(scenes) == 12 for scenes in datasets)
    indices = [datasets[0][index]["source_pair_index"] for index in range(12)]
    assert len(set(indices)) == 12
    assert all(0 <= index < len(tiny_laso["annotations"]["val"]) for index in indices)
    for index in range(12):
        original = datasets[0][index]
        for scenes in datasets[1:]:
            repeated = scenes[index]
            for key in ("scene_id", "text", "source_pair_index", "n_objects", "layout", "heldout"):
                assert original[key] == repeated[key]
            for key in ("xyz", "heatmap", "object_index", "target_mask"):
                np.testing.assert_array_equal(original[key], repeated[key])


def test_model_input_excludes_instance_and_ground_truth_metadata(tiny_laso):
    sample = dataset(tiny_laso)[0]
    sample["private_marker"] = "metadata must stay outside model input"
    result = model_input(sample)
    assert set(result) == {"xyz", "text"}
    np.testing.assert_array_equal(result["xyz"], sample["xyz"])
    assert result["text"] == sample["text"]
    assert not any(shape_id in result["text"] for shape_id in tiny_laso["objects"]["train"])


def test_source_splits_and_seed_are_distinct(tiny_laso):
    source_ids = [set(tiny_laso["objects"][split]) for split in ("train", "val", "test")]
    assert all(not (source_ids[i] & source_ids[j]) for i in range(3) for j in range(i + 1, 3))
    first, repeated, changed = dataset(tiny_laso), dataset(tiny_laso), dataset(tiny_laso, seed=43)
    assert [first[index]["scene_id"] for index in range(len(first))] == [repeated[index]["scene_id"] for index in range(len(repeated))]
    assert any(not np.array_equal(first[index]["xyz"], changed[index]["xyz"]) for index in range(len(first)))


def test_training_cannot_silently_drop_target_pairs(tiny_laso):
    with pytest.raises(ValueError):
        dataset(tiny_laso, n_scenes=12)
    assert len(dataset(tiny_laso, n_scenes=24)) == 24
    assert len(dataset(tiny_laso, setting="unseen", n_scenes=21)) == 21


def test_small_positive_region_can_disappear_without_gt_guided_resampling(tiny_laso):
    """작은 GT 부위가 누락돼도 점을 다시 뽑지 않고 소실과 원본 빈 GT를 구별한다."""
    original = dataset(tiny_laso)[0]
    target_indices = original["original_point_index"][original["target_mask"]]
    row = tiny_laso["annotations"]["train"][0]
    missing_index = np.setdiff1d(np.arange(len(row["mask"])), target_indices)[0]
    row["mask"] = np.zeros_like(row["mask"])
    row["mask"][missing_index] = 1.0
    annotation_path = tiny_laso["root"] / "anno_train.pkl"
    with annotation_path.open("wb") as stream:
        pickle.dump(tiny_laso["annotations"]["train"], stream)

    lost = dataset(tiny_laso)[0]
    for key in ("xyz", "original_point_index", "object_index", "target_mask"):
        np.testing.assert_array_equal(lost[key], original[key])
    assert not lost["heatmap"].any()
    for values in lost["gt_sampling"]["thresholds"].values():
        assert values["original_positive_count"] == 1
        assert values["sampled_positive_count"] == 0
        assert not values["original_empty"]
        assert values["sampled_empty"]
        assert values["lost_all_positive"]

    row["mask"][missing_index] = 0.0
    with annotation_path.open("wb") as stream:
        pickle.dump(tiny_laso["annotations"]["train"], stream)
    empty = dataset(tiny_laso)[0]
    np.testing.assert_array_equal(empty["original_point_index"], original["original_point_index"])
    for values in empty["gt_sampling"]["thresholds"].values():
        assert values["original_positive_count"] == values["sampled_positive_count"] == 0
        assert values["original_empty"] and values["sampled_empty"]
        assert not values["lost_all_positive"]

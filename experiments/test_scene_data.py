"""합성 pilot의 실제 위험인 GT·대응점·split·query 제약을 CPU에서 확인한다."""
import pickle

import numpy as np
import pytest

try:
    from .scene_data import LASOSceneDataset, collate_scenes, split_audit
except ImportError:
    from scene_data import LASOSceneDataset, collate_scenes, split_audit


@pytest.fixture
def laso_root(tmp_path):
    rng = np.random.default_rng(41)
    for split in ("train", "val", "test"):
        objects, anno = {}, []
        for cls in ("knife", "mug", "bottle"):
            for j in range(4):
                sid = f"{split}-{cls}-{j}"
                points = rng.normal(size=(64, 3)).astype(np.float32)
                objects[sid] = points
                mask = np.zeros(64, dtype=np.float32)
                mask[np.argsort(points[:, 0])[-20:]] = 1
                anno.append(dict(shape_id=sid, **{"class": cls}, affordance="grasp", mask=mask))
        for name, data in (("objects", objects), ("anno", anno)):
            with (tmp_path / f"{name}_{split}.pkl").open("wb") as stream:
                pickle.dump(data, stream)
    return tmp_path


def dataset(root, **kwargs):
    return LASOSceneDataset(root, n_scenes=32, n_points=32, **kwargs)


def test_correspondence_target_mask_and_noun_negatives(laso_root):
    ds = dataset(laso_root)
    for sample in ds:
        k = sample["n_objects"]
        n = 32 // k
        assert sample["xyz"].shape == (32, 3)
        assert sample["isolated_xyz"].shape == (k, n, 3)
        for j, sid in enumerate(sample["object_ids"]):
            section = slice(j * n, (j + 1) * n)
            indices = sample["original_point_index"][section]
            raw = ds.objects[sid][indices]
            isolated = (raw - sample["source_centers"][j]) / sample["source_scales"][j]
            np.testing.assert_allclose(isolated, sample["isolated_xyz"][j], atol=1e-6)
            scene = isolated + sample["isolated_to_scene"][j, :3, 3]
            np.testing.assert_allclose(scene, sample["xyz"][section], atol=1e-6)
            is_target = sample["object_classes"][j] == sample["target_class"]
            assert bool(sample["target_objects"][j]) == is_target
            assert np.all(sample["target_mask"][section] == is_target)
            if is_target:
                np.testing.assert_array_equal(sample["heatmap"][section],
                                               ds.records[(sid, sample["affordance"])]["mask"][indices])
            else:
                assert np.all(sample["heatmap"][section] == 0)
        assert "each " in sample["text"]


def test_paired_conditions_and_cross_k_sample_subset(laso_root):
    ds = dataset(laso_root)
    for start in range(0, 32, 4):
        two_apart, two_touch, four_apart, four_touch = [ds[start + j] for j in range(4)]
        for left, right in ((two_apart, two_touch), (four_apart, four_touch)):
            assert left["object_ids"] == right["object_ids"]
            assert left["text"] == right["text"]
            np.testing.assert_array_equal(left["original_point_index"], right["original_point_index"])
            np.testing.assert_array_equal(left["heatmap"], right["heatmap"])
        for sid in two_apart["object_ids"]:
            i = two_apart["object_ids"].index(sid)
            j = four_apart["object_ids"].index(sid)
            np.testing.assert_array_equal(two_apart["original_point_index"].reshape(2, 16)[i, :8],
                                           four_apart["original_point_index"].reshape(4, 8)[j])


def test_contact_and_apart_are_geometrically_valid(laso_root):
    ds = dataset(laso_root)
    for sample in ds:
        objects = sample["xyz"].reshape(sample["n_objects"], -1, 3)
        for left, right in zip(objects[:-1], objects[1:]):
            distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)
            if sample["layout"] == "touching":
                assert distances.min() < 1e-6
            else:
                assert distances.min() >= ds.apart_gap - 1e-6
            assert left[:, 0].max() <= right[:, 0].min() + 1e-6


def test_reproducibility_balanced_modes_and_variable_target_location(laso_root):
    ds1, ds2 = dataset(laso_root), dataset(laso_root)
    counts, locations = [], set()
    for i in range(len(ds1)):
        a, b = ds1[i], ds2[i]
        assert a["scene_id"] == b["scene_id"]
        np.testing.assert_array_equal(a["xyz"], b["xyz"])
        np.testing.assert_array_equal(a["original_point_index"], b["original_point_index"])
        counts.append(int(a["target_objects"].sum()))
        if a["target_mode"] == "single":
            locations.add(int(np.flatnonzero(a["target_objects"])[0]))
    assert counts.count(1) == counts.count(2) == 16
    assert len(locations) > 1
    assert ds1[0]["scene_id"] != dataset(laso_root, seed=123)[0]["scene_id"]


def test_no_absent_annotation_is_treated_as_negative(laso_root):
    with pytest.raises(ValueError, match="명시적 mask"):
        dataset(laso_root, target_mode="single", negative_policy="explicit_only")
    ds = dataset(laso_root, target_mode="all", negative_policy="explicit_only")
    assert ds[2]["target_objects"].all()
    assert ds[2]["target_mask"].all()


def test_split_disjoint_and_overlap_is_rejected_or_dropped(laso_root):
    train, val, test = [dataset(laso_root, split=s) for s in ("train", "val", "test")]
    assert not (set(train.objects) & set(val.objects) | set(train.objects) & set(test.objects)
                | set(val.objects) & set(test.objects))
    with (laso_root / "anno_val.pkl").open("rb") as stream:
        val_rows = pickle.load(stream)
    with (laso_root / "anno_train.pkl").open("rb") as stream:
        train_rows = pickle.load(stream)
    val_rows.append(train_rows[0])
    with (laso_root / "anno_val.pkl").open("wb") as stream:
        pickle.dump(val_rows, stream)
    with pytest.raises(ValueError, match="중복"):
        dataset(laso_root)
    dropped = dataset(laso_root, overlap_policy="drop")
    assert train_rows[0]["shape_id"] not in dropped.objects


def test_collate_contract_and_mixed_k_rejection(laso_root):
    ds = dataset(laso_root)
    batch = collate_scenes([ds[0], ds[1]])
    assert tuple(batch["xyz"].shape) == (2, 32, 3)
    assert tuple(batch["isolated_xyz"].shape) == (2, 2, 16, 3)
    assert len(batch["texts"]) == 2
    with pytest.raises(ValueError, match="K를 같게"):
        collate_scenes([ds[0], ds[2]])

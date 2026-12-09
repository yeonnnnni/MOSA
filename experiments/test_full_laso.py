"""전체 annotation 유지, 문구 분리, cache 대응을 확인하는 CPU 검사."""
import csv
import pickle

import numpy as np
import pytest

from experiments.full_laso import FullLASOTrain, normalize_question


@pytest.fixture
def full_root(tmp_path):
    rng = np.random.default_rng(902)
    for split in ("train", "val", "test"):
        objects, annotations = {}, []
        for cls, aff in (("mug", "grasp"), ("knife", "cut")):
            for i in range(17 if split == "train" else 2):
                sid = f"{split}-{cls}-{i}"
                objects[sid] = rng.normal(size=(32, 3)).astype(np.float32)
                mask = np.zeros(32, dtype=np.float32)
                mask[:8] = .8
                annotations.append({"shape_id": sid, "class": cls, "affordance": aff, "mask": mask})
        if split == "train":
            annotations.insert(5, annotations[0].copy())
        for name, value in (("objects", objects), ("anno", annotations)):
            with (tmp_path / f"{name}_{split}.pkl").open("wb") as stream:
                pickle.dump(value, stream)
    columns = ["Object", "Affordance"] + [f"Question{i}" for i in range(15)]
    with (tmp_path / "Affordance-Question.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for cls, aff in (("mug", "grasp"), ("knife", "cut")):
            row = {"Object": cls, "Affordance": aff,
                   **{f"Question{i}": f"train query {i} for {cls} {aff}" for i in range(1, 15)},
                   "Question0": f"evaluation query for {cls} {aff}"}
            row["Question1"] = "  " + row["Question0"].upper() + "  "
            row["Question3"] = row["Question2"]
            writer.writerow(row)
    return tmp_path


def test_full_order_duplicates_and_item_alignment(full_root):
    with (full_root / "anno_train.pkl").open("rb") as stream:
        original = pickle.load(stream)
    ds = FullLASOTrain(full_root, seed=14)
    assert len(ds) == len(original) == 35
    assert ds.audit["duplicate_annotation_rows_preserved"] == 1
    assert not ds.audit["subset"]
    for index, row in enumerate(original):
        sample = ds[index]
        assert sample["shape_id"] == row["shape_id"]
        assert sample["source_index"] == index
        assert sample["class_name"] == row["class"]
        assert sample["text"] == ds.texts[index]
        assert sample["question_field"] == ds.question_fields[index]
        np.testing.assert_array_equal(sample["heatmap"].numpy(), row["mask"])
        np.testing.assert_array_equal(sample["xyz"].numpy(), ds.shape_points(row["shape_id"]).numpy())
        assert ds.shape_ids[sample["shape_idx"]] == row["shape_id"]
    with pytest.raises(RuntimeError, match="subset"):
        ds.set_anno(ds.anno[:2])


def test_question_zero_exclusion_training_duplicates_and_determinism(full_root):
    first, repeat, other = [FullLASOTrain(full_root, seed=seed) for seed in (9, 9, 10)]
    assert first.texts == repeat.texts
    assert first.audit["sample_manifest_sha256"] == repeat.audit["sample_manifest_sha256"]
    assert first.texts != other.texts
    assert set(first.question_fields) == {f"Question{i}" for i in range(2, 15)}
    assert len(first.audit["rejected_query_fields"]) == 2
    assert len(first.audit["duplicate_training_variants_preserved"]) == 2
    assert not ({normalize_question(t) for t in first.texts} & first.eval_question_strings)
    assert not ({normalize_question(t) for t in first.cache_texts} & first.eval_question_strings)
    assert all(len(v) == 13 for v in first.query_variants.values())


def test_source_split_overlap_is_rejected(full_root):
    with (full_root / "anno_train.pkl").open("rb") as stream:
        train = pickle.load(stream)
    with (full_root / "anno_val.pkl").open("rb") as stream:
        val = pickle.load(stream)
    val.append(train[0])
    with (full_root / "anno_val.pkl").open("wb") as stream:
        pickle.dump(val, stream)
    with pytest.raises(ValueError, match="겹칩니다"):
        FullLASOTrain(full_root)


def test_no_valid_train_query_is_rejected(full_root):
    path = full_root / "Affordance-Question.csv"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        columns, rows = reader.fieldnames, list(reader)
    for number in range(1, 15):
        rows[0][f"Question{number}"] = rows[0]["Question0"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="학습 질문이 없습니다"):
        FullLASOTrain(full_root)

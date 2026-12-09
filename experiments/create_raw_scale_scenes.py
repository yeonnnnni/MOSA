"""LASO 원본 좌표 크기를 보존하고 이동만 적용한 2~3물체 장면을 만든다.

기존 시각 검토에서 선택한 val 형상을 재사용한다. 원본 점 순서와 soft GT를
유지하고, Question0 문구를 변경하지 않는다. 학습·추론은 실행하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
GAPS = {"far": .75, "near": .10, "touch": 0.0}
FAMILIES = {"K2": ["mug_A", "bag"], "K3": ["mug_A", "bag", "chair"]}
ORIGINAL_KO = {
    ("mug", "grasp"): "이 머그컵을 잡을 때, 손바닥이 손잡이의 어느 점에 닿을까?",
    ("mug", "contain"): "머그컵에 물을 부으면, 떨어지는 물이 어느 점에 먼저 닿을까?",
    ("bag", "lift"): "가방을 들어 올리려면, 손가락으로 어느 점을 잡아 들 가능성이 가장 높을까?",
    ("chair", "sit"): "이 의자에 앉는다면, 어느 점에 앉게 될까?",
}


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--source-manifest", type=Path,
                        default=ROOT / "runs/scene_rule_preview_20261208/manifest.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/raw_scale_scene_20261208")
    args = parser.parse_args()
    data_root, out = args.data_root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    old_manifest = json.loads(args.source_manifest.read_text())
    object_path = data_root / "objects_val.pkl"
    assert sha(object_path) == old_manifest["source_objects_sha256"]
    objects = {str(k): np.asarray(v) for k, v in read_pickle(object_path).items()}
    annotations = read_pickle(data_root / "anno_val.pkl")
    records, indices = {}, {}
    for index, row in enumerate(annotations):
        key = (str(row["shape_id"]), str(row["affordance"]))
        value = np.asarray(row["mask"], dtype=np.float32)
        assert value.shape == (2048,) and np.isfinite(value).all()
        assert 0 <= value.min() <= value.max() <= 1
        if key in records:
            np.testing.assert_array_equal(records[key], value)
        else:
            records[key], indices[key] = value.copy(), index
    with (data_root / "Affordance-Question.csv").open(newline="", encoding="utf-8-sig") as stream:
        questions = {(row["Object"], row["Affordance"]): row["Question0"]
                     for row in csv.DictReader(stream)}
    source = {}
    for key in ("mug_A", "bag", "chair"):
        meta = old_manifest["sources"][key]
        raw = objects[meta["source_id"]]
        assert raw.shape == (2048, 3) and raw.dtype == np.float32 and np.isfinite(raw).all()
        source[key] = dict(meta, xyz=raw.astype(np.float64))

    scenes, arrays, geometry_records = [], {}, []
    checks = Counter()
    max_inverse_error = 0.0
    max_isotropic_inverse_error = 0.0
    for family, keys in FAMILIES.items():
        for layout, gap in GAPS.items():
            placed, shifts, contacts = [], [], []
            for index, key in enumerate(keys):
                raw = source[key]["xyz"]
                shift = np.zeros(3, dtype=np.float64)
                if index:
                    right = int(placed[-1][:, 0].argmax())
                    left = int(raw[:, 0].argmin())
                    shift = placed[-1][right] - raw[left]
                    shift[0] += gap
                    contacts.append(dict(object_indices=[index - 1, index],
                        point_indices=[(index - 1) * 2048 + right, index * 2048 + left]))
                points = raw + shift
                error = float(np.abs(points - shift - raw).max())
                assert error < 1e-12
                max_inverse_error = max(max_inverse_error, error)
                checks["original_coordinates_after_inverse_translation"] += 1
                placed.append(points)
                shifts.append(shift)
            xyz = np.concatenate(placed)
            np.testing.assert_array_equal(placed[0], source["mug_A"]["xyz"])
            for contact in contacts:
                i, j = contact["object_indices"]
                a, b = contact["point_indices"]
                witness = float(np.linalg.norm(xyz[a] - xyz[b]))
                nearest = float(cKDTree(placed[i]).query(placed[j], k=1)[0].min())
                x_gap = float(placed[j][:, 0].min() - placed[i][:, 0].max())
                np.testing.assert_allclose([witness, nearest, x_gap], gap, rtol=0, atol=1e-12)
                contact.update(witness_distance=witness, minimum_surface_point_distance=nearest,
                               x_gap=x_gap)
                checks["actual_surface_gap"] += 1
            bbox_min, bbox_max = xyz.min(axis=0), xyz.max(axis=0)
            center = (bbox_min + bbox_max) / 2
            longest = float((bbox_max - bbox_min).max())
            scale = 1.8 / longest
            normalized = (xyz - center) * scale
            isotropic_error = float(np.abs(normalized / scale + center - xyz).max())
            assert isotropic_error < 1e-12
            assert np.abs(normalized).max() <= .9 + 1e-12
            max_isotropic_inverse_error = max(max_isotropic_inverse_error, isotropic_error)
            checks["scene_isotropic_normalization_inverse"] += 1
            geometry = dict(bbox_min=bbox_min.tolist(), bbox_max=bbox_max.tolist(),
                            bbox_center=center.tolist(), longest_side=longest,
                            normalization_scale=scale, contacts=contacts,
                            original_coordinates_scaled=False, rotation_applied=False,
                            whole_scene_recentered=False, occlusion_simulated=False)
            geometry_records.append(dict(family=family, layout=layout, n_points=len(xyz),
                                         **geometry))
            object_index = np.repeat(np.arange(len(keys), dtype=np.int64), 2048)
            original_point_index = np.tile(np.arange(2048, dtype=np.int64), len(keys))
            query_keys = [("mug", "grasp"), ("mug", "contain"), ("bag", "lift")]
            if family == "K3":
                query_keys.append(("chair", "sit"))
            for target_class, affordance in query_keys:
                scene_id = f"{family}_{layout}_{target_class}_{affordance}"
                parts, metadata = [], []
                for index, key in enumerate(keys):
                    src = source[key]
                    is_target = src["class"] == target_class
                    parts.append(records[(src["source_id"], affordance)].copy() if is_target
                                 else np.zeros(2048, dtype=np.float32))
                    metadata.append(dict(object_index=index, key=key, label=src["label"],
                        **{"class": src["class"]}, source_id=src["source_id"],
                        is_target=is_target, n_points=2048,
                        point_range=[index * 2048, (index + 1) * 2048],
                        translation=shifts[index].tolist(),
                        source_annotation_index=indices[(src["source_id"], affordance)] if is_target else None))
                assert sum(obj["is_target"] for obj in metadata) == 1
                gt = np.concatenate(parts)
                target_mask = np.asarray([obj["is_target"] for obj in metadata])[object_index]
                npz_file = out / "data" / f"{scene_id}.npz"
                payload = dict(xyz=xyz, gt=gt, object_index=object_index,
                               original_point_index=original_point_index, target_mask=target_mask,
                               isolated_xyz=np.stack([source[key]["xyz"] for key in keys]))
                np.savez_compressed(npz_file, **payload)
                with np.load(npz_file, allow_pickle=False) as saved:
                    for key, expected in payload.items():
                        np.testing.assert_array_equal(saved[key], expected)
                    for obj in metadata:
                        sl = slice(*obj["point_range"])
                        restored = saved["xyz"][sl] - np.asarray(obj["translation"])
                        np.testing.assert_allclose(restored, source[obj["key"]]["xyz"], atol=1e-12, rtol=0)
                        np.testing.assert_array_equal(saved["original_point_index"][sl], np.arange(2048))
                        expected_gt = records[(obj["source_id"], affordance)] if obj["is_target"] else np.zeros(2048, np.float32)
                        np.testing.assert_array_equal(saved["gt"][sl], expected_gt)
                        checks["saved_point_order_coordinates_and_gt"] += 1
                arrays[scene_id] = payload
                scenes.append(dict(scene_id=scene_id, family=family, layout=layout, gap=gap,
                    n_objects=len(keys), n_targets=1, n_points=len(xyz), target_class=target_class,
                    affordance=affordance, query_en=questions[(target_class, affordance)],
                    query_ko=ORIGINAL_KO[(target_class, affordance)], npz_file=str(npz_file),
                    objects=metadata, geometry=geometry, query_origin="LASO Question0 원문 그대로",
                    npz_sha256=sha(npz_file)))
                checks["saved_npz_roundtrip"] += 1
    for layout in GAPS:
        for target_class, affordance in (("mug", "grasp"), ("mug", "contain"), ("bag", "lift")):
            a = arrays[f"K2_{layout}_{target_class}_{affordance}"]
            b = arrays[f"K3_{layout}_{target_class}_{affordance}"]
            for key in ("xyz", "gt", "object_index", "original_point_index", "target_mask"):
                np.testing.assert_array_equal(a[key], b[key][:4096])
            checks["shared_prefix_exact_match"] += 1
    for scene in scenes:
        far = arrays[f"{scene['family']}_far_{scene['target_class']}_{scene['affordance']}"]
        item = arrays[scene["scene_id"]]
        for key in ("gt", "object_index", "original_point_index", "target_mask", "isolated_xyz"):
            np.testing.assert_array_equal(item[key], far[key])
        for obj in scene["objects"]:
            sl = slice(*obj["point_range"])
            delta = item["xyz"][sl] - far["xyz"][sl]
            np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape), atol=1e-12, rtol=0)
        checks["layout_only_translation_changes"] += 1
    assert len(scenes) == 21 and len(geometry_records) == 6
    source_meta = {key: {k: v for k, v in src.items() if k != "xyz"}
                   for key, src in source.items()}
    manifest = dict(purpose="LASO 원본 크기 보존 합성과 모델 내부 좌표 범위 점검",
        split="val", data_root=str(data_root), source_manifest=str(args.source_manifest.resolve()),
        source_selection="기존 seed 42 미리보기 형상 그대로 재사용; 예측 성능으로 재선택하지 않음",
        source_objects_sha256=sha(object_path), annotation_sha256=sha(data_root / "anno_val.pkl"),
        query_csv_sha256=sha(data_root / "Affordance-Question.csv"), generator_sha256=sha(Path(__file__)),
        sources=source_meta, n_geometries=6, n_query_cases=21,
        rules=dict(points_per_object=2048, maximum_objects=3, gaps=GAPS,
                   gap_unit="LASO 원본 좌표 단위", normalization_applied_to_data=False,
                   object_transforms="평행이동만 허용; 첫 머그컵 원본 좌표 그대로",
                   query="Question0 원문 그대로", targets=1,
                   isolated_xyz="원본 objects_val.pkl 좌표를 float64로 변환한 값 그대로"),
        model_input_policy="xyz와 Question0만 모델 입력; object_index와 GT는 검증·채점 전용",
        limitations=["3개 val 형상만 사용한 진단 예시이며 전체 성능 추정이 아님",
                     "LASO 원본 좌표는 실제 cm 단위 크기 비율을 의미하지 않음",
                     "간격은 임시값이며 일렬 배치·물리적 가림·지지면을 모델링하지 않음"],
        scenes=scenes)
    audit = dict(passed=True, n_scenes=len(scenes), n_geometries=len(geometry_records),
                 max_inverse_translation_error=max_inverse_error,
                 max_isotropic_inverse_error=max_isotropic_inverse_error,
                 checks=dict(checks), geometries=geometry_records)
    write_json(out / "manifest.json", manifest)
    write_json(out / "geometry_audit.json", audit)
    print(json.dumps({"output": str(out), "n_cases": len(scenes), "audit": audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

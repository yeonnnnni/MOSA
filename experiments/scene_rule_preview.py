"""LASO val 원본 점을 보존한 합성 장면 규칙의 시각 검토용 예시 생성.

모델 학습·추론을 실행하지 않는다. 배치 간격은 검토용 임시 값이며,
물체마다 원본 2,048점과 GT의 순서를 보존한다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
GAPS = {"far": 0.75, "near": 0.10, "touch": 0.0}
FAMILIES = {"A": ["mug_A", "bag"],
            "B": ["mug_A", "bag", "chair", "keyboard"],
            "C": ["mug_A", "bag", "chair", "mug_B"]}
QUERIES = {
    ("mug", "grasp"): ("Point to the parts of all mugs in this scene that you would grasp.",
                         "이 장면의 모든 머그컵에서 잡을 부위를 찾아라."),
    ("mug", "contain"): ("Point to the parts of all mugs in this scene that can contain things.",
                           "이 장면의 모든 머그컵에서 내용물을 담는 부위를 찾아라."),
    ("bag", "lift"): ("Point to the parts of all bags in this scene that you would use to lift them.",
                       "이 장면의 모든 가방에서 들어 올릴 때 잡을 부위를 찾아라."),
    ("chair", "sit"): ("Point to the parts of all chairs in this scene that you would sit on.",
                        "이 장면의 모든 의자에서 앉을 부위를 찾아라."),
}
LABELS = {"mug_A": "머그컵 A", "mug_B": "머그컵 B", "bag": "가방",
          "chair": "의자", "keyboard": "키보드"}


def load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mask_summary(mask):
    return {"min": float(mask.min()), "max": float(mask.max()), "sum": float(mask.sum()),
            "n_positive": int((mask > 0).sum()), "n_above_half": int((mask > .5).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/scene_rule_preview_20261208")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_root, out = args.data_root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenes").mkdir(exist_ok=True)
    annotation = {split: load(data_root / f"anno_{split}.pkl") for split in ("train", "val", "test")}
    split_ids = {split: {str(r["shape_id"]) for r in rows} for split, rows in annotation.items()}
    overlap = {f"{a}:{b}": len(split_ids[a] & split_ids[b])
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    assert not any(overlap.values()), overlap
    # Train/test는 ID 교집합 확인에만 사용하며 좌표와 mask는 사용하지 않는다.
    objects = {str(k): np.asarray(v) for k, v in load(data_root / "objects_val.pkl").items()}
    classes, records, row_indices = {}, {}, {}
    pools = defaultdict(set)
    for row_index, row in enumerate(annotation["val"]):
        sid, category, affordance = str(row["shape_id"]), str(row["class"]).lower(), str(row["affordance"])
        assert sid not in classes or classes[sid] == category
        classes[sid] = category
        pools[category].add(sid)
        mask = np.asarray(row["mask"])
        assert mask.shape == (2048,) and np.isfinite(mask).all()
        assert 0 <= mask.min() <= mask.max() <= 1
        key = (sid, affordance)
        if key in records:
            np.testing.assert_array_equal(records[key], mask)
        else:
            records[key], row_indices[key] = mask.copy(), row_index

    requirements = {"mug": ("grasp", "contain"), "bag": ("lift", "grasp"),
                    "chair": ("sit",), "keyboard": ("press",)}
    selected, selection_records = {}, {}
    for category, required in requirements.items():
        # 각 category의 정렬된 shape 목록에 독립적으로 같은 seed를 적용한다.
        shuffled = np.asarray(sorted(pools[category]))
        np.random.default_rng(args.seed).shuffle(shuffled)
        eligible = [str(sid) for sid in shuffled
                    if all((str(sid), aff) in records for aff in required)]
        n_needed = 2 if category == "mug" else 1
        assert len(eligible) >= n_needed, (category, required)
        chosen = eligible[:n_needed]
        labels = ("mug_A", "mug_B") if category == "mug" else (category,)
        selected.update(zip(labels, chosen))
        selection_records[category] = {"required_affordances": list(required),
            "candidate_count": len(shuffled), "eligible_count": len(eligible),
            "shuffled_candidate_ids": shuffled.tolist(), "selected_source_ids": chosen}

    source, source_manifest = {}, {}
    for label, sid in selected.items():
        xyz = objects[sid]
        assert xyz.shape == (2048, 3) and np.isfinite(xyz).all()
        assert sid in split_ids["val"] and sid not in split_ids["train"] | split_ids["test"]
        xyz64 = xyz.astype(np.float64)
        center = xyz64.mean(axis=0)
        radius = float(np.linalg.norm(xyz64 - center, axis=1).max())
        assert radius > 0
        normalized = (xyz64 - center) / radius
        np.testing.assert_allclose(normalized.mean(axis=0), 0, atol=1e-14)
        source[label] = {"xyz": xyz.copy(), "normalized": normalized, "center": center,
                         "radius": radius, "sid": sid, "class": classes[sid]}
        gt_info = {aff: {"annotation_index": row_indices[(sid, aff)],
                        **mask_summary(mask)}
                   for (object_id, aff), mask in records.items() if object_id == sid}
        source_manifest[label] = {"source_id": sid, "class": classes[sid], "label": LABELS[label],
            "split": "val", "n_points": len(xyz), "source_dtype": str(xyz.dtype),
            "center": center.tolist(), "unit_radius": radius, "affordances": gt_info}

    scene_records, arrays, check_counts = [], {}, defaultdict(int)
    for family, labels in FAMILIES.items():
        for layout, gap in GAPS.items():
            placed, translations, contacts = [], [], []
            for index, label in enumerate(labels):
                points = source[label]["normalized"]
                shift = np.zeros(3, dtype=np.float64)
                if index:
                    right = int(placed[-1][:, 0].argmax())
                    left = int(points[:, 0].argmin())
                    shift = placed[-1][right] - points[left]
                    shift[0] += gap
                    contacts.append({"object_indices": [index - 1, index],
                        "original_point_indices": [right, left],
                        "point_indices": [(index - 1) * 2048 + right, index * 2048 + left]})
                placed.append(points + shift)
                translations.append(shift)
            xyz = np.concatenate(placed)
            object_index = np.repeat(np.arange(len(labels), dtype=np.int64), 2048)
            original_point_index = np.tile(np.arange(2048, dtype=np.int64), len(labels))
            assert len(xyz) == len(labels) * 2048
            for index, label in enumerate(labels):
                recovered = (placed[index] - translations[index]) * source[label]["radius"] + source[label]["center"]
                np.testing.assert_allclose(recovered, source[label]["xyz"], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(original_point_index[object_index == index], np.arange(2048))
                check_counts["source_coordinate_restoration"] += 1
            # 첫 머그컵 좌표와 원점은 장면 수·배치가 바뀌어도 동일하다.
            np.testing.assert_array_equal(placed[0], source["mug_A"]["normalized"])
            for contact in contacts:
                i, j = contact["object_indices"]
                a, b = contact["point_indices"]
                witness = float(np.linalg.norm(xyz[a] - xyz[b]))
                minimum = float(cKDTree(placed[i]).query(placed[j], k=1)[0].min())
                x_gap = float(placed[j][:, 0].min() - placed[i][:, 0].max())
                np.testing.assert_allclose([witness, minimum, x_gap], gap, rtol=0, atol=1e-12)
                contact.update(witness_distance=witness, minimum_surface_point_distance=minimum, x_gap=x_gap)
                check_counts["adjacent_gap_and_contact"] += 1
            query_keys = [("mug", "grasp")]
            if family == "B":
                query_keys += [("bag", "lift"), ("chair", "sit"), ("mug", "contain")]
            for target_class, affordance in query_keys:
                scene_id = f"{family}_{layout}_{target_class}_{affordance}"
                gt_list, object_meta = [], []
                target_objects = []
                for index, label in enumerate(labels):
                    record = source[label]
                    is_target = record["class"] == target_class
                    target_objects.append(is_target)
                    gt = records[(record["sid"], affordance)].copy() if is_target else np.zeros(2048, dtype=np.float32)
                    assert gt.shape == (2048,)
                    gt_list.append(gt)
                    object_meta.append({"object_index": index, "key": label, "label": LABELS[label],
                        "class": record["class"], "source_id": record["sid"], "is_target": is_target,
                        "n_points": 2048, "point_range": [index * 2048, (index + 1) * 2048],
                        "source_center": record["center"].tolist(), "source_radius": record["radius"],
                        "translation": translations[index].tolist(),
                        "source_annotation_index": row_indices[(record["sid"], affordance)] if is_target else None,
                        "raw_gt": mask_summary(records[(record["sid"], affordance)]) if is_target else None,
                        "scene_gt": mask_summary(gt)})
                gt = np.concatenate(gt_list)
                target_mask = np.asarray(target_objects, dtype=bool)[object_index]
                assert sum(target_objects) == (2 if family == "C" else 1)
                for index, label in enumerate(labels):
                    expected = records[(source[label]["sid"], affordance)] if target_objects[index] else np.zeros(2048, dtype=np.float32)
                    np.testing.assert_array_equal(gt[object_index == index], expected)
                    check_counts["gt_exact_source_match_or_zero"] += 1
                query_en, query_ko = QUERIES[(target_class, affordance)]
                npz_file = out / "scenes" / f"{scene_id}.npz"
                np.savez_compressed(npz_file, xyz=xyz, gt=gt, object_index=object_index,
                    original_point_index=original_point_index, target_mask=target_mask,
                    isolated_xyz=np.stack([source[label]["normalized"] for label in labels]))
                arrays[scene_id] = {"xyz": xyz, "gt": gt, "object_index": object_index,
                                    "original_point_index": original_point_index,
                                    "target_mask": target_mask}
                scene_records.append({"scene_id": scene_id, "family": family, "layout": layout,
                    "affordance": affordance, "target_class": target_class, "npz_file": str(npz_file),
                    "query_en": query_en, "query_ko": query_ko, "objects": object_meta,
                    "n_targets": sum(target_objects), "n_objects": len(labels), "n_points": len(xyz),
                    "gap": gap, "gt": mask_summary(gt), "geometry": {"contacts": contacts,
                        "whole_scene_recentered": False, "physical_scale_preserved": False,
                        "occlusion_simulated": False, "rotation_applied": False},
                    "query_origin": "시각 검토를 위해 작성한 category 명시 템플릿; LASO 원문 질문 아님",
                    "model_prediction_available": False})

    # 세 배치에서 물체·점 순서·GT가 같고 translation만 달라지는지 확인한다.
    for record in scene_records:
        paired = f"{record['family']}_far_{record['target_class']}_{record['affordance']}"
        a, b = arrays[record["scene_id"]], arrays[paired]
        for key in ("gt", "object_index", "original_point_index", "target_mask"):
            np.testing.assert_array_equal(a[key], b[key])
        for i in range(record["n_objects"]):
            delta = (a["xyz"] - b["xyz"])[a["object_index"] == i]
            np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape), rtol=0, atol=1e-12)
        check_counts["paired_layout_same_points_gt_only_translation"] += 1
    for layout in GAPS:
        a = arrays[f"A_{layout}_mug_grasp"]
        b = arrays[f"B_{layout}_mug_grasp"]
        c = arrays[f"C_{layout}_mug_grasp"]
        np.testing.assert_array_equal(a["xyz"], b["xyz"][:4096])
        np.testing.assert_array_equal(a["gt"], b["gt"][:4096])
        np.testing.assert_array_equal(b["xyz"][:6144], c["xyz"][:6144])
        for cls, aff in QUERIES:
            np.testing.assert_array_equal(b["xyz"], arrays[f"B_{layout}_{cls}_{aff}"]["xyz"])
        check_counts["shared_objects_same_geometry_and_query_only_changes_gt"] += 1
    for record in scene_records:
        with np.load(record["npz_file"]) as saved:
            for key, expected in arrays[record["scene_id"]].items():
                np.testing.assert_array_equal(saved[key], expected)
        check_counts["saved_npz_roundtrip"] += 1

    manifest = {"purpose": "데이터 규칙을 함께 정하기 위한 시각 검토 예시; 성능 평가 또는 학습 데이터 확정 아님",
        "seed": args.seed, "split": "val", "data_root": str(data_root),
        "confirmed_rules": {"query": "물체 종류를 명시한 기능 부위 질문", "points_per_object": 2048,
            "target_count": "정답 1개를 기본으로, 2개인 경우는 별도 묶음"},
        "provisional_rules": {"gaps": GAPS, "gap_unit": "물체별 최대 반경을 1로 만든 정규화 좌표",
            "placement": "x방향 일렬 배치; 인접 물체의 x극점 y/z를 일치시킴",
            "touch": "표면 점 한 쌍 접촉; 바닥·물리·가림 시뮬레이션 없음",
            "scale": "물체별 최대 반경 동일화; 실제 물체 크기 비율을 알 수 없어 반영하지 않음",
            "rotation": "원본 회전 유지", "first_object_position": "머그컵 A의 중심 원점 유지"},
        "model_input_policy": "향후 모델 입력은 xyz와 query_en만; object ID/경계/GT는 합성·시각화·감사 전용",
        "query_policy": "물체 수에 따라 문구를 바꾸지 않음; all mugs는 한 개와 두 개 모두에 동일하게 적용",
        "point_order_policy": "물체별 원본 index 0..2047 그대로 연결; 재샘플링·중복추가·GT 기반 선택 없음",
        "selection_policy": "category별 shape ID 정렬→독립 seed42 shuffle→필수 annotation을 모두 가진 첫 shape",
        "source_selection": selection_records, "sources": source_manifest,
        "data_sha256": {f"anno_{split}.pkl": sha(data_root / f"anno_{split}.pkl") for split in annotation},
        "source_objects_sha256": sha(data_root / "objects_val.pkl"),
        "generator_sha256": sha(Path(__file__)), "n_geometries": 9, "n_query_cases": len(scene_records),
        "npz_schema": {"xyz": "float64 [N,3] 배치 좌표", "gt": "float32 [N] LASO soft GT 또는 비대상 0",
            "object_index": "int64 [N] 시각화/감사 전용 물체 번호", "original_point_index": "int64 [N] 원본 점 번호",
            "target_mask": "bool [N] 정답 물체 소속 여부; 기능 부위 GT와 다름",
            "isolated_xyz": "float64 [K,2048,3] 각 물체의 정규화 후 이동 전 좌표"},
        "scenes": scene_records}
    audit = {"passed": True, "source_split_id_overlap": overlap,
        "source_shape_counts": {split: len(ids) for split, ids in split_ids.items()},
        "selected_source_ids": selected, "selected_unique_shapes": len(set(selected.values())),
        "all_selected_from_val": True, "points_per_object": 2048,
        "scene_point_counts": sorted({r["n_points"] for r in scene_records}),
        "checks": dict(check_counts), "coordinate_tolerance": 1e-12,
        "gt_tolerance": 0, "query_case_count": len(scene_records), "geometry_count": 9,
        "test_usage": "annotation의 shape ID 분리 확인에만 사용; test 좌표·질문·성능·mask는 사용하지 않음",
        "model_inference_run": False, "training_run": False}
    write_json(out / "manifest.json", manifest)
    write_json(out / "audit.json", audit)
    print(json.dumps({"manifest": str(out / "manifest.json"), "audit": str(out / "audit.json"),
        "n_geometries": 9, "n_query_cases": len(scene_records), "passed": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()

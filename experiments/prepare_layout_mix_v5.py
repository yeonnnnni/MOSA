"""일렬 학습 대조군을 재사용하는 line/bent 혼합 학습 manifest와 계획을 준비한다.

이 파일은 GPU 작업을 실행하거나 예약하지 않는다. 원본 모든 annotation과
세 간격을 유지하고, 공통 line-only Val을 써서 기존 count3 실행과 비교한다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest, load_source, write_json
from experiments.scene_count_layout_v4 import layout_geometry

BASE = Path("/4T/data/affordance")
DATA = BASE / "datasets/scene_count_layout_v4_20261208"
OLD_RUN = BASE / "runs/count_layout_v4_20261208_1920"
CONDITIONS = [(layout, gap) for layout in ("line", "bent")
              for gap in ("touch", "close", "moderate")]


def make_manifest(parent_path, target_subset=None):
    """공간 순서를 고정한 채 line에 대응하는 bent만 추가한다."""
    parent_path = Path(parent_path)
    parent = json.loads(parent_path.read_text())
    if parent["source_split"] != "train":
        raise ValueError("혼합 학습 생성은 원본 Train만 허용함")
    objects, annotations, questions, classes = load_source(parent["source_root"], "train")
    selected = set(target_subset) if target_subset is not None else None
    line_rows = [s for s in parent["samples"] if s["n_objects"] == 3
                 and (selected is None or s["target_shape_id"] in selected)]
    geometries, bent_geometries = {}, {}
    for gid in sorted({s["geometry_id"] for s in line_rows}):
        original = parent["geometries"][gid]
        geometries[gid] = original
        bent_id = gid + "_bent"
        order = [obj["source_id"] for obj in original["objects"]]
        bent = layout_geometry(order, objects, classes, original["target_shape_id"],
                               original["gap_key"], bent_id, "bent")
        assert [obj["source_id"] for obj in bent["objects"]] == order
        assert bent["target_slot"] == original["target_slot"]
        # 앞 두 물체의 원좌표는 동일하고 세 번째 물체의 이동만 바뀐다.
        assert np.allclose(bent["objects"][0]["translation"], original["objects"][0]["translation"])
        assert np.allclose(bent["objects"][1]["translation"], original["objects"][1]["translation"])
        bent_geometries[bent_id] = bent
    geometries.update(bent_geometries)
    rows = []
    for row in line_rows:
        for layout in ("line", "bent"):
            rows.append({**row, "layout": layout,
                         "sample_id": row["sample_id"] + ("_bent" if layout == "bent" else ""),
                         "geometry_id": row["geometry_id"] + ("_bent" if layout == "bent" else ""),
                         "condition_index": CONDITIONS.index((layout, row["gap_key"]))})
    rows.sort(key=lambda s: (s["source_annotation_index"], s["condition_index"]))
    shape_ids = sorted({row["target_shape_id"] for row in rows})
    annotation_ids = sorted({row["source_annotation_index"] for row in rows})
    base = {**parent, "version": 5, "diagnostic_family": "layout_training",
            "parent_manifest": str(parent_path.resolve()), "parent_manifest_sha256": digest(parent_path),
            "source_annotations": len(annotation_ids), "source_shapes": len(shape_ids),
            "n_samples": len(rows), "n_geometries": len(geometries),
            "selected_target_shape_ids": shape_ids,
            "selected_source_annotation_indices": annotation_ids,
            "geometries": geometries, "samples": rows, "conditions": CONDITIONS,
            "conditions_per_annotation": 6,
            "assignments": [a for a in parent["assignments"] if a["target_shape_id"] in set(shape_ids)],
            "layout_training": {"probabilities": {"line": 0.5, "bent": 0.5},
                "schedule": "annotation index+epoch를 6조건으로 나눈 나머지; 12epoch에 각 조건 2회",
                "gap_schedule_matches_line_control_per_epoch": True,
                "new_rotations_or_scaling": False,
                "same_three_objects_and_order_as_line_control": True,
                "common_validation": str(DATA / "val_n3.json"),
                "validation_layout": "line", "validation_samples": 873,
                "test_used_for_checkpoint_selection": False},
            "limitations": parent["limitations"] + [
                "배치 변화는 정규화 후 물체 크기·위치도 함께 바꿈",
                "공통 line-only Val로 선택하므로 배치 균형 Val 선택과 다른 연구 질문임",
                "Test 배치 진단으로 동기를 얻은 후속 탐색 실험이며 새로운 독립 벤치마크가 아님"]}
    bent_only = {**base, "geometries": bent_geometries,
                 "samples": [s for s in rows if s["layout"] == "bent"],
                 "n_geometries": len(bent_geometries), "n_samples": len(rows) // 2,
                 "conditions": [("bent", gap) for gap in ("touch", "close", "moderate")],
                 "conditions_per_annotation": 3, "cache_partition": "bent_only"}
    return base, bent_only


def audit_schedule(manifest, parent):
    rows = defaultdict(dict)
    for row in manifest["samples"]:
        rows[row["source_annotation_index"]][(row["layout"], row["gap_key"])] = row
    assert all(set(values) == set(CONDITIONS) for values in rows.values())
    assert len(rows) == manifest["source_annotations"]
    gaps = ["touch", "close", "moderate"]
    exposure = defaultdict(Counter)
    for epoch in range(12):
        selected = []
        for index, values in sorted(rows.items()):
            key = CONDITIONS[(index + epoch) % 6]
            row = values[key]
            assert row["gap_key"] == gaps[(index + epoch) % 3]
            exposure[index][key] += 1
            selected.append(row)
        assert len(selected) == len(rows)
    assert all(set(counts.values()) == {2} for counts in exposure.values())
    for gid, geometry in manifest["geometries"].items():
        if geometry["layout"] == "line":
            assert geometry == parent["geometries"][gid]
    return {"passed": True, "same_line_geometry_exact": True,
            "annotation_exposures_equal_line_control": True,
            "same_gap_for_each_annotation_at_every_epoch": True,
            "each_layout_gap_seen_twice_in_12_epochs": True,
            "train_annotations": len(rows)}


def feasibility():
    state = json.loads((OLD_RUN / "state.json").read_text())
    outputs = {}
    for setting in ("seen", "unseen"):
        source = DATA / f"{setting}_train_n3.json"
        m = json.loads(source.read_text())
        geometry_count = m["n_geometries"]
        features = geometry_count * 6144 * 448 * 2
        neighbors = geometry_count * 6144 * 24 * 6
        test_job = state["jobs"][f"cache_{setting}_test_layout"]
        train_job = state["jobs"][f"train_n3_{setting}"]
        extraction = test_job["elapsed_seconds"] / 1440 * geometry_count
        outputs[setting] = {
            "source_manifest": str(source), "source_manifest_sha256": digest(source),
            "annotations": m["source_annotations"], "shapes": m["source_shapes"],
            "new_bent_geometries": geometry_count,
            "new_bent_feature_gib": features / 2**30,
            "new_bent_neighbor_gib": neighbors / 2**30,
            "mixed_neighbor_cache_if_not_reusing_line_gib": 2 * neighbors / 2**30,
            "line_feature_cache": str(BASE / "cache/scene_v3_20261208" / setting / "train"),
            "line_neighbor_cache": str(BASE / "cache/scene_v3_neighbors_20261208" / f"{setting}_train"),
            "line_control_best_checkpoint": str(OLD_RUN / "training" / f"E_count3_{setting}" / "ckpt/best.pt"),
            "common_val_manifest": str(DATA / "val_n3.json"), "common_val_count": 873,
            "common_val_cache": str(BASE / "cache/count_layout_v4_20261208/bundles" / setting / "val_n3"),
            "observed_line_training_minutes": train_job["elapsed_seconds"] / 60,
            "observed_layout_cache_seconds": test_job["elapsed_seconds"],
            "estimated_bent_feature_minutes": extraction / 60,
            "estimated_training_minutes": train_job["elapsed_seconds"] / 60,
            "estimated_extraction_and_training_minutes": (extraction + train_job["elapsed_seconds"]) / 60,
        }
    return {"status": "준비 계획; 실행 또는 예약하지 않음", "ours": "기존 E 고정",
            "new_training_runs": 2, "line_controls_reused": 2,
            "all_original_annotations_and_three_gaps": True,
            "epochs": 12, "effective_batch": 64, "seed": 42,
            "required_trainer": "기존 활성 코드를 바꾸지 않는 별도 layout-aware 학습기 필요",
            "common_checkpoint_selection": "동일한 원본 3물체 line-only Val 873개의 aIoU",
            "need_new_bent_val_cache": False,
            "disk_gate": "n5 임시 캐시 정리 후 신규 캐시·checkpoint 및 안전 여유 공간을 검증한 뒤 실행",
            "timing_caveat": "기존 실측에서 선형 환산한 추정; cache 혼잡·GPU 공유·검사·평가 시간은 별도",
            "settings": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--settings", nargs="+", choices=["seen", "unseen"], default=["seen", "unseen"])
    parser.add_argument("--write-manifests", action="store_true")
    parser.add_argument("--smoke-shapes", type=int, default=0)
    args = parser.parse_args()
    plan = feasibility()
    if not args.write_manifests:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.out is None:
        parser.error("--write-manifests에는 새 --out 경로가 필요함")
    args.out.mkdir(parents=True, exist_ok=False)
    for setting in args.settings:
        parent_path = DATA / f"{setting}_train_n3.json"
        parent = json.loads(parent_path.read_text())
        subset = (sorted({s["target_shape_id"] for s in parent["samples"]})[:args.smoke_shapes]
                  if args.smoke_shapes else None)
        started = time.perf_counter()
        mixed, bent = make_manifest(parent_path, subset)
        audit = audit_schedule(mixed, parent)
        write_json(args.out / f"{setting}_train_mixed.json", mixed)
        write_json(args.out / f"{setting}_train_bent.json", bent)
        audit["generation_seconds"] = time.perf_counter() - started
        write_json(args.out / f"{setting}_audit.json", audit)
        print(json.dumps({"setting": setting, **audit}, ensure_ascii=False), flush=True)
    write_json(args.out / "plan.json", plan)


if __name__ == "__main__":
    main()

"""기존 v3를 보존하며 물체 수와 배치 일반화 진단 manifest를 만든다.

원본 점군, 질문, soft GT와 split을 재사용한다. 모델 입력은 전체 장면 좌표와
질문뿐이며 물체 ID/경계는 합성 및 채점에만 쓴다. v3 로더로 좌표를 복원할 수
있지만 학습 epoch 조건 순환은 이 파일의 conditions 길이를 사용해야 한다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import (
    GAPS, SceneDatasetV3, construct_geometry, digest, excluded_categories,
    load_source, write_json,
)


def balanced_shape_subset(manifest, count, seed):
    """종류별 순환 추출. 성능, GT 양성 수 또는 질문별 난이도는 사용하지 않는다."""
    by_class = defaultdict(list)
    for row in manifest["assignments"]:
        by_class[row["target_class"]].append(row["target_shape_id"])
    rng = np.random.default_rng(seed)
    for cls in sorted(by_class):
        by_class[cls] = list(rng.permutation(sorted(by_class[cls])))
    wanted = sum(map(len, by_class.values())) if count <= 0 else min(
        count, sum(map(len, by_class.values())))
    selected = []
    offset = 0
    while len(selected) < wanted:
        for cls in sorted(by_class):
            if offset < len(by_class[cls]) and len(selected) < wanted:
                selected.append(str(by_class[cls][offset]))
        offset += 1
    return selected


def _slot_counts(samples):
    counts = sorted({s["n_objects"] for s in samples})
    first_gap = next(iter(GAPS))
    return {str(n): [sum(s["n_objects"] == n and s["gap_key"] == first_gap
                         and s["target_slot"] == slot for s in samples)
                    for slot in range(n)] for n in counts}


def count_manifest(parent_path, max_count, target_shapes=0, seed=42, fixed_shape_gap=False):
    """n2/n3를 그대로 재사용하고 같은 distractor 집합을 순차 확장한다."""
    if not 3 <= max_count <= 6:
        raise ValueError("현재 진단은 최대 물체 수 3~6개를 지원함")
    parent_path = Path(parent_path)
    parent = json.loads(parent_path.read_text())
    part = parent["part"]
    selected = set(balanced_shape_subset(parent, target_shapes, seed + 7001))
    objects, annotations, questions, classes = load_source(
        parent["source_root"], parent["source_split"])
    allowed = set(parent.get("allowed_source_shape_ids", [a["target_shape_id"] for a in parent["assignments"]]))
    class_pools = defaultdict(list)
    for sid in sorted(allowed):
        class_pools[classes[sid]].append(sid)
    parent_assignments = {a["target_shape_id"]: a for a in parent["assignments"]}
    shape_gaps = {}
    if fixed_shape_gap:
        # 각 종류 안에서 형상 수가 세 간격에 최대 1개 차이로 나뉘도록 고정한다.
        gap_rng = np.random.default_rng(seed + 6001)
        for cls in sorted(class_pools):
            ids = [str(sid) for sid in gap_rng.permutation(sorted(selected & set(class_pools[cls])))]
            gap_order = list(gap_rng.permutation(list(GAPS)))
            for index, sid in enumerate(ids):
                shape_gaps[sid] = str(gap_order[index % len(GAPS)])
    old_samples = [s for s in parent["samples"] if s["target_shape_id"] in selected
                   and (not fixed_shape_gap or s["gap_key"] == shape_gaps[s["target_shape_id"]])]
    gids = {s["geometry_id"] for s in old_samples}
    geometries = {gid: parent["geometries"][gid] for gid in sorted(gids)}
    samples = list(old_samples)
    # annotation이 여러 개인 형상도 해당 원본 annotation을 전부 유지한다.
    rows = {s["source_annotation_index"]: s for s in old_samples}
    weights = Counter(s["target_shape_id"] for s in rows.values())
    rng = np.random.default_rng(seed + {"seen_train": 811, "unseen_train": 829,
                                       "val": 847, "test": 871}[part])
    ordered_targets = list(rng.permutation(sorted(selected)))
    ordered_targets.sort(key=lambda sid: -weights[sid])
    slot_counts = {n: np.zeros(n, dtype=np.int64) for n in range(4, max_count + 1)}
    assignments = {}
    for sid in ordered_targets:
        original = parent_assignments[sid]
        assignment = {**original, "orders": dict(original["orders"])}
        # v3 n3 배치의 distractor 순서가 n4/n5/n6에서도 prefix로 유지된다.
        distractors = [x for x in original["orders"]["3"] if x != sid]
        blocked = excluded_categories(classes[sid]) | {classes[x] for x in distractors}
        candidates = sorted(set(class_pools) - blocked)
        extra_classes = list(rng.choice(candidates, max_count - 3, replace=False))
        distractors += [str(rng.choice(class_pools[str(cls)])) for cls in extra_classes]
        assignment["nested_distractor_shape_ids"] = distractors
        assignment["nested_distractor_classes"] = [classes[x] for x in distractors]
        for count in range(4, max_count + 1):
            tied = np.flatnonzero(slot_counts[count] == slot_counts[count].min())
            slot = int(rng.choice(tied))
            slot_counts[count][slot] += weights[sid]
            order = distractors[:count - 1].copy()
            order.insert(slot, sid)
            assignment["orders"][str(count)] = order
            for gap in ([shape_gaps[sid]] if fixed_shape_gap else GAPS):
                gid = f"{part}_{sid}_n{count}_{gap}"
                geometries[gid] = construct_geometry(order, objects, classes, sid, gap, gid)
        assignments[sid] = assignment
    conditions = [(n, gap) for n in range(2, max_count + 1) for gap in GAPS]
    for index, row in sorted(rows.items()):
        sid = row["target_shape_id"]
        for count in range(4, max_count + 1):
            for gap in ([shape_gaps[sid]] if fixed_shape_gap else GAPS):
                gid = f"{part}_{sid}_n{count}_{gap}"
                samples.append({**row, "sample_id": f"{part}_a{index:06d}_n{count}_{gap}",
                                "geometry_id": gid, "n_objects": count,
                                "gap_key": gap, "gap_ratio": GAPS[gap],
                                "target_slot": geometries[gid]["target_slot"],
                                "condition_index": conditions.index((count, gap))})
    samples.sort(key=lambda s: (s["source_annotation_index"], s["condition_index"]))
    original = {s["sample_id"]: s for s in parent["samples"]}
    assert all(s == original[s["sample_id"]] for s in samples if s["n_objects"] <= 3)
    assert all(g == parent["geometries"][gid] for gid, g in geometries.items()
               if g["n_objects"] <= 3)
    manifest = {**parent, "version": 4, "diagnostic_family": "object_count",
                "parent_manifest": str(parent_path.absolute()),
                "parent_manifest_sha256": digest(parent_path),
                "source_annotations": len(rows), "source_shapes": len(selected),
                "selected_target_shape_ids": sorted(selected),
                "allowed_source_shape_ids": sorted(allowed),
                "selected_source_annotation_indices": sorted(rows),
                "target_shape_selection": {"count": len(selected), "seed": seed + 7001,
                    "policy": "종류별 형상 균형 순환 추출, 모든 해당 annotation 유지, 성능 미사용"},
                "conditions": conditions, "n_geometries": len(geometries),
                "n_samples": len(samples), "geometries": geometries, "samples": samples,
                "assignments": [assignments[sid] for sid in sorted(assignments)],
                "target_slot_weighted_counts": _slot_counts(samples),
                "count_nesting_policy": "n2/n3 원본 정확 보존; n3 distractor 공간 순서를 prefix로 추가 종류 확장",
                "epoch_schedule": "원본 annotation당 epoch마다 한 조건; 학습기가 허용 조건 수로 순환",
                "conditions_per_annotation": max_count - 1 if fixed_shape_gap else len(conditions),
                "fixed_shape_gap": fixed_shape_gap,
                "fixed_shape_gap_assignment": shape_gaps,
                "fixed_shape_gap_policy": "종류별 형상 균형 3간격 배정; seed 6043; 같은 형상의 모든 물체 수에서 동일 간격" if fixed_shape_gap else None,
                "fixed_shape_gap_counts": dict(Counter(shape_gaps.values())),
                "n2_n3_parent_geometry_and_sample_exact": True,
                "limitations": parent["limitations"] + [
                    "물체 수 증가와 함께 장면 정규화 후 개별 물체 크기도 감소함",
                    "개수별 target 위치는 가중 균형이지만 같은 위치를 유지하지는 않음",
                    "진단 subset 수치는 원본 전체 Test의 집계와 구분해야 함"]}
    return manifest


def _separation_planes(arrays):
    planes = []
    for i, j in itertools.combinations(range(len(arrays)), 2):
        candidates = []
        for axis in range(3):
            forward = float(arrays[j][:, axis].min() - arrays[i][:, axis].max())
            backward = float(arrays[i][:, axis].min() - arrays[j][:, axis].max())
            candidates.extend([(forward, axis, 1), (backward, axis, -1)])
        margin, axis, sign = max(candidates)
        if margin < -1e-10:
            raise AssertionError("축 방향 분리평면이 없는 물체 배치")
        planes.append({"objects": [i, j], "axis": axis, "sign": sign, "margin": margin})
    return planes


def layout_geometry(order, objects, classes, target_id, gap_key, gid, layout):
    """line은 v3 규칙, bent는 마지막 물체를 전체 앞 장면의 +z 지지점에 배치한다."""
    if layout == "line":
        record = construct_geometry(order, objects, classes, target_id, gap_key, gid)
    elif layout == "bent":
        if len(order) != 3:
            raise ValueError("꺾인 배치 진단은 3물체만 지원함")
        record = construct_geometry(order, objects, classes, target_id, gap_key, gid)
        arrays = [objects[sid].astype(np.float64) for sid in order]
        translations = [np.asarray(o["translation"], dtype=np.float64) for o in record["objects"]]
        previous = np.concatenate([a + t for a, t in zip(arrays[:2], translations[:2])])
        left_index, right_index = int(previous[:, 2].argmax()), int(arrays[2][:, 2].argmin())
        translations[2] = previous[left_index] - arrays[2][right_index] + np.array([0, 0, record["gap"]])
        placed = [a + t for a, t in zip(arrays, translations)]
        merged = np.concatenate(placed)
        minimum, maximum = merged.min(0), merged.max(0)
        scale = 1.8 / float((maximum - minimum).max())
        record.update(layout="bent", normalization_center=((minimum + maximum) / 2).tolist(),
                      normalization_scale=scale,
                      normalized_reference_D=record["reference_D"] * scale,
                      normalized_gap=record["gap"] * scale,
                      gap_witness_indices=[],
                      support_contacts=[{"objects": [0, 1], "axis": 0},
                                        {"objects": [left_index // 2048, 2], "axis": 2,
                                         "point_indices": [left_index % 2048, right_index]}],
                      layout_policy="앞선 2물체 전체의 +z 지지점과 세번째 물체 -z 지지점 정렬; 물체 회전 없음")
        for obj, shift in zip(record["objects"], translations):
            obj["translation"] = shift.tolist()
    else:
        raise ValueError(f"미지원 배치: {layout}")
    from scipy.spatial import cKDTree
    arrays = [objects[o["source_id"]].astype(np.float64) + o["translation"] for o in record["objects"]]
    record["separation_planes"] = _separation_planes(arrays)
    distances = []
    for i, j in itertools.combinations(range(len(arrays)), 2):
        minimum = float(cKDTree(arrays[i]).query(arrays[j], workers=1)[0].min())
        distances.append({"objects": [i, j], "minimum_surface_distance": minimum,
                          "gap_ratio": minimum / record["reference_D"],
                          "normalized_minimum_surface_distance": minimum * record["normalization_scale"]})
    record["pairwise_distances"] = distances
    # 서로 가까운 pair의 실제 최소 표면 간격은 line/bent에서 동일한 gap 규칙이다.
    assert abs(min(d["minimum_surface_distance"] for d in distances) - record["gap"]) < 1e-10
    return record


def layout_manifest(parent_path, target_shapes=60, seed=42, gaps=("close", "moderate"),
                    layouts=("line", "bent")):
    parent_path = Path(parent_path)
    parent = json.loads(parent_path.read_text())
    selected = set(balanced_shape_subset(parent, target_shapes, seed + 9001))
    objects, annotations, questions, classes = load_source(parent["source_root"], parent["source_split"])
    assignments = {a["target_shape_id"]: a for a in parent["assignments"]}
    rows = {s["source_annotation_index"]: s for s in parent["samples"] if s["target_shape_id"] in selected}
    geometries, samples = {}, []
    conditions = [(layout, permutation, gap) for layout in layouts
                  for permutation in range(6) for gap in gaps]
    part = parent["part"]
    for index, row in sorted(rows.items()):
        sid = row["target_shape_id"]
        sources = [sid] + assignments[sid]["distractor_shape_ids"][:2]
        for pindex, order in enumerate(itertools.permutations(sources)):
            for layout in layouts:
                for gap in gaps:
                    gid = f"{part}_layout_{sid}_n3_{layout}_p{pindex}_{gap}"
                    if gid not in geometries:
                        geometries[gid] = layout_geometry(list(order), objects, classes, sid, gap, gid, layout)
                    samples.append({**row, "sample_id": f"{part}_layout_a{index:06d}_n3_{layout}_p{pindex}_{gap}",
                                    "geometry_id": gid, "n_objects": 3, "gap_key": gap,
                                    "gap_ratio": GAPS[gap], "target_slot": list(order).index(sid),
                                    "layout": layout, "permutation_index": pindex,
                                    "condition_index": conditions.index((layout, pindex, gap))})
    return {**parent, "version": 4, "diagnostic_family": "layout_order", "is_order_diagnostic": True,
            "parent_manifest": str(parent_path.absolute()), "parent_manifest_sha256": digest(parent_path),
            "source_annotations": len(rows), "source_shapes": len(selected),
            "selected_target_shape_ids": sorted(selected), "selected_source_annotation_indices": sorted(rows),
            "target_shape_selection": {"count": len(selected), "seed": seed + 9001,
                "policy": "종류별 형상 균형 순환 추출, 모든 해당 annotation 유지, 성능 미사용"},
            "conditions": conditions, "n_geometries": len(geometries), "n_samples": len(samples),
            "conditions_per_annotation": len(conditions), "fixed_shape_gap": False,
            "geometries": geometries, "samples": samples,
            "assignments": [assignments[sid] for sid in sorted(selected)],
            "target_slot_weighted_counts": {},
            "placement": "3물체 공간 순서 6개 × 일렬/꺾인 배치; 동일 source/query/GT",
            "layout_pairing": "모든 annotation에서 source 형상 3개, query, GT, gap ratio가 동일함",
            "limitations": parent["limitations"] + [
                "배치/순서 변화는 정규화 배율, 상대 위치, 물체 크기를 함께 바꾸는 진단임",
                "bent의 세번째 물체는 앞선 2물체 중 +z 최상단 물체와 인접함",
                "각 pair의 거리는 서로 다를 수 있으며 전체 최소 표면 간격만 같게 맞춤",
                "진단 subset 결과이며 모든 자연스러운 배치에 대한 일반화를 보장하지 않음"]}


def manifest_summary(manifest):
    geometry_counts = Counter(g["n_objects"] for g in manifest["geometries"].values())
    sample_counts = Counter(s["n_objects"] for s in manifest["samples"])
    bytes_by_n = {str(n): int(count * n * 2048 * 448 * 2) for n, count in geometry_counts.items()}
    return {"family": manifest["diagnostic_family"], "part": manifest["part"],
            "target_shapes": manifest["source_shapes"], "annotations": manifest["source_annotations"],
            "geometries": manifest["n_geometries"], "samples": manifest["n_samples"],
            "geometry_count_by_n": dict(geometry_counts), "sample_count_by_n": dict(sample_counts),
            "fp16_feature_gib_by_n": {n: value / 2**30 for n, value in bytes_by_n.items()},
            "reuse_v3_n2_n3": manifest["diagnostic_family"] == "object_count",
            "additional_feature_gib": sum(value for n, value in bytes_by_n.items()
                if int(n) > 3 or manifest["diagnostic_family"] != "object_count") / 2**30}


def audit_manifest(path, numerical_checks=24):
    """split/원문/GT/좌표/간격 및 v3 재사용 동일성을 검사한다."""
    ds = SceneDatasetV3(path)
    parent = json.loads(Path(ds.manifest["parent_manifest"]).read_text())
    assert digest(ds.manifest["parent_manifest"]) == ds.manifest["parent_manifest_sha256"]
    allowed = set(ds.manifest["allowed_source_shape_ids"])
    assert allowed == set(parent.get("allowed_source_shape_ids", [a["target_shape_id"] for a in parent["assignments"]]))
    source_ids = {str(a["shape_id"]) for a in ds.annotations}
    annotation_ids = set()
    conditions_per_annotation = defaultdict(set)
    for sample in ds.samples:
        annotation = ds.annotations[sample["source_annotation_index"]]
        annotation_ids.add(sample["source_annotation_index"])
        conditions_per_annotation[sample["source_annotation_index"]].add(sample["condition_index"])
        assert str(annotation["shape_id"]) == sample["target_shape_id"]
        assert sample["query_en"] == ds.questions[(sample["target_class"], sample["affordance"])]["Question0"]
    assert len(annotation_ids) == ds.manifest["source_annotations"]
    assert all(len(x) == ds.manifest["conditions_per_annotation"] for x in conditions_per_annotation.values())
    for gid, geometry in ds.geometries.items():
        assert geometry["n_points"] == geometry["n_objects"] * 2048
        ids = [obj["source_id"] for obj in geometry["objects"]]
        categories = [obj["cls"] for obj in geometry["objects"]]
        assert set(ids) <= allowed <= source_ids
        assert len(set(categories)) == len(categories)
        target = geometry["target_shape_id"]
        assert ids[geometry["target_object_index"]] == target
        assert all(ds.classes[sid] not in excluded_categories(ds.classes[target]) for sid in ids if sid != target)
        if ds.manifest["diagnostic_family"] == "object_count" and geometry["n_objects"] <= 3:
            assert geometry == parent["geometries"][gid]
    rng = np.random.default_rng(9821)
    ids = sorted(ds.geometries)
    selected = [ids[int(i)] for i in rng.choice(len(ids), min(numerical_checks, len(ids)), replace=False)]
    max_gap_error = 0.0
    from scipy.spatial import cKDTree
    for gid in selected:
        geometry = ds.geometry(gid)
        assert np.abs(geometry["normalized_xyz"]).max() <= .900002
        arrays = [ds.objects[obj["source_id"]].astype(np.float64) + obj["translation"]
                  for obj in geometry["objects"]]
        _separation_planes(arrays)
        minimum = min(float(cKDTree(arrays[i]).query(arrays[j], workers=1)[0].min())
                      for i, j in itertools.combinations(range(len(arrays)), 2))
        max_gap_error = max(max_gap_error, abs(minimum - geometry["gap"]))
        sample = ds.sample(ds.samples_by_geometry[gid][0])
        np.testing.assert_array_equal(sample["gt"][sample["target_mask"]], sample["target_gt"])
        assert not sample["gt"][~sample["target_mask"]].any()
        assert sample["target_mask"].sum() == 2048
    assert max_gap_error < 1e-10
    return {"passed": True, "source_hashes_verified": True,
            "all_original_annotations_and_questions_preserved": True,
            "no_split_leakage_or_new_source_shapes": True,
            "numerical_checks": len(selected), "max_raw_gap_error": max_gap_error,
            "per_object_2048_points_no_rotation_no_resampling": True,
            "source_object_ids_are_generation_and_metric_only": True,
            **manifest_summary(ds.manifest)}


def partition_manifest(manifest, counts):
    """geometry 원문을 바꾸지 않는 캐시 추출/평가용 물체 수 부분집합이다."""
    counts = set(counts)
    samples = [s for s in manifest["samples"] if s["n_objects"] in counts]
    gids = {s["geometry_id"] for s in samples}
    geometries = {gid: g for gid, g in manifest["geometries"].items() if gid in gids}
    if not samples:
        raise ValueError("빈 물체 수 partition")
    per_annotation = Counter(s["source_annotation_index"] for s in samples)
    assert len(set(per_annotation.values())) == 1
    return {**manifest, "n_geometries": len(geometries), "n_samples": len(samples),
            "samples": samples, "geometries": geometries,
            "count_partition": sorted(counts),
            "conditions": [condition for condition in manifest["conditions"] if condition[0] in counts],
            "conditions_per_annotation": next(iter(per_annotation.values())),
            "target_slot_weighted_counts": _slot_counts(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["seen_train", "unseen_train", "val", "test"],
                        choices=["seen_train", "unseen_train", "val", "test"])
    parser.add_argument("--train-max", type=int, default=5)
    parser.add_argument("--eval-max", type=int, default=6)
    parser.add_argument("--val-shapes", type=int, default=120)
    parser.add_argument("--test-shapes", type=int, default=240)
    parser.add_argument("--layout-shapes", type=int, default=60)
    parser.add_argument("--layout-gaps", nargs="+", choices=list(GAPS), default=["close", "moderate"])
    parser.add_argument("--layouts", nargs="+", choices=["line", "bent"], default=["line", "bent"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-checks", type=int, default=24)
    parser.add_argument("--no-layout", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == args.parent_root.resolve():
        raise ValueError("기존 v3 저장 위치에는 기록하지 않음")
    args.out.mkdir(parents=True, exist_ok=True)
    # parts별 실행을 이어가더라도 이미 통과한 train/val/test audit를 잃지 않는다.
    results = {p.stem.removesuffix("_audit"): json.loads(p.read_text())
               for p in args.out.glob("*_audit.json")}
    for part in args.parts:
        path = args.out / f"{part}.json"
        if path.exists():
            raise FileExistsError(f"기존 manifest를 덮어쓰지 않음: {path}")
        train = part.endswith("train")
        manifest = count_manifest(args.parent_root / f"{part}.json",
                                  args.train_max if train else args.eval_max,
                                  0 if train else (args.val_shapes if part == "val" else args.test_shapes),
                                  args.seed, fixed_shape_gap=False)
        write_json(path, manifest)
        for count in range(2, (args.train_max if train else args.eval_max) + 1):
            write_json(args.out / f"{part}_n{count}.json", partition_manifest(manifest, [count]))
        write_json(args.out / f"{part}_reuse_n2_n3.json", partition_manifest(manifest, [2, 3]))
        results[part] = audit_manifest(path, args.audit_checks)
        write_json(args.out / f"{part}_audit.json", results[part])
        print(json.dumps(results[part], ensure_ascii=False), flush=True)
        del manifest
        if part == "test" and not args.no_layout:
            layout_path = args.out / f"{part}_layout.json"
            if layout_path.exists():
                raise FileExistsError(f"기존 manifest를 덮어쓰지 않음: {layout_path}")
            # count subset 안에서 고르므로 모든 count/layout 실험이 같은 test 분할을 공유한다.
            manifest = layout_manifest(path, args.layout_shapes, args.seed,
                                       tuple(args.layout_gaps), tuple(args.layouts))
            write_json(layout_path, manifest)
            results[f"{part}_layout"] = audit_manifest(layout_path, args.audit_checks)
            write_json(args.out / f"{part}_layout_audit.json", results[f"{part}_layout"])
            print(json.dumps(results[f"{part}_layout"], ensure_ascii=False), flush=True)
            del manifest
    # 원본 shape ID 분리도 기존 pickle에서 별도 확인한다.
    first = json.loads((args.parent_root / f"{args.parts[0]}.json").read_text())
    split_ids = {}
    for split in ("train", "val", "test"):
        with (Path(first["source_root"]) / f"objects_{split}.pkl").open("rb") as stream:
            split_ids[split] = set(map(str, pickle.load(stream)))
    overlap = {f"{a}_{b}": len(split_ids[a] & split_ids[b])
               for a, b in itertools.combinations(split_ids, 2)}
    assert not any(overlap.values())
    write_json(args.out / "audit.json", {"passed": True, "source_split_overlaps": overlap,
                                        "manifests": results, "seed": args.seed})


if __name__ == "__main__":
    main()

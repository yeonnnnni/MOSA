"""합의된 LASO 일렬 합성 장면의 작은 manifest와 원본 기반 지연 로더.

점군과 soft GT를 장면마다 복제하지 않는다. 원본 형상, 평행이동, 원본 annotation
인덱스를 저장하고 요청 시 원본 점 순서 그대로 복원한다. object ID는 생성·채점용이다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import source_root
GAPS = {"touch": 0.0, "close": 0.03, "moderate": 0.20}
CONDITIONS = [(n, gap) for n in (2, 3) for gap in GAPS]
REMOVED = {"contain": ["microwave", "vase"], "cut": ["scissors"],
           "display": ["display"], "grasp": ["mug", "scissors"],
           "move": ["table"], "open": ["microwave", "trashcan"],
           "pour": ["mug", "trashcan"], "press": ["keyboard"],
           "stab": ["scissors"], "support": ["chair"], "wrap_grasp": ["vase"]}
# 원문의 screen, keyboard, door 표현이 다른 물체에도 해당할 수 있는 조합을 보수적으로 제외한다.
AMBIGUITY_GROUPS = [
    {"display", "laptop"}, {"keyboard", "laptop"},
    {"door", "dishwasher", "microwave", "refrigerator", "storagefurniture"},
]


def heldout(cls, aff):
    return cls.lower() in REMOVED.get(aff, [])


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                                    default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + "\n")
    temporary.replace(path)


def excluded_categories(target_class):
    excluded = {target_class}
    for group in AMBIGUITY_GROUPS:
        if target_class in group:
            excluded.update(group)
    return excluded


def sample_slot_counts(samples):
    """간격 3조건의 중복을 제외한 annotation 기준 대상 위치 분포다."""
    return {str(count): [sum(s["n_objects"] == count and s["gap_key"] == "touch"
                             and s["target_slot"] == slot for s in samples)
                         for slot in range(count)] for count in (2, 3)}


def load_source(source_root, split):
    source_root = Path(source_root)
    with (source_root / f"objects_{split}.pkl").open("rb") as f:
        objects = {str(k): np.asarray(v, dtype=np.float32) for k, v in pickle.load(f).items()}
    with (source_root / f"anno_{split}.pkl").open("rb") as f:
        annotations = pickle.load(f)
    with (source_root / "Affordance-Question.csv").open(newline="") as f:
        questions = {(r["Object"].lower(), r["Affordance"]): r for r in csv.DictReader(f)}
    classes = {}
    for a in annotations:
        sid, cls = str(a["shape_id"]), a["class"].lower()
        assert sid not in classes or classes[sid] == cls
        classes[sid] = cls
        assert objects[sid].shape == (2048, 3)
        assert np.asarray(a["mask"]).shape == (2048,)
        assert np.isfinite(objects[sid]).all() and np.isfinite(a["mask"]).all()
        assert np.min(a["mask"]) >= 0 and np.max(a["mask"]) <= 1
    return objects, annotations, questions, classes


def construct_geometry(ordered_ids, objects, classes, target_id, gap_key, geometry_id):
    """x축 지지점들을 정렬해 최소 점간 간격과 비관통을 동시에 보장한다."""
    arrays = [objects[sid].astype(np.float64) for sid in ordered_ids]
    lengths = [float(np.ptp(a, axis=0).max()) for a in arrays]
    reference_D = float(np.mean(lengths))
    gap = GAPS[gap_key] * reference_D
    translations = [np.zeros(3)]
    witnesses = []
    for i in range(1, len(arrays)):
        left, right = arrays[i - 1], arrays[i]
        li, ri = int(left[:, 0].argmax()), int(right[:, 0].argmin())
        shift = left[li] + translations[-1] - right[ri] + np.array([gap, 0, 0])
        translations.append(shift)
        witnesses.append([li, ri])
    minimum = np.min([a.min(0) + t for a, t in zip(arrays, translations)], axis=0)
    maximum = np.max([a.max(0) + t for a, t in zip(arrays, translations)], axis=0)
    center = (minimum + maximum) / 2
    scale = 1.8 / float((maximum - minimum).max())
    target_slot = ordered_ids.index(target_id)
    return dict(geometry_id=geometry_id, layout="line", n_objects=len(arrays),
                n_points=2048 * len(arrays), gap_key=gap_key, gap_ratio=GAPS[gap_key],
                reference_D=reference_D, gap=gap, normalization_center=center.tolist(),
                normalization_scale=scale, normalized_reference_D=reference_D * scale,
                normalized_gap=gap * scale, target_shape_id=target_id,
                target_object_index=target_slot, target_slot=target_slot,
                objects=[dict(source_id=sid, cls=classes[sid], translation=t.tolist(),
                              source_longest_side=length)
                         for sid, t, length in zip(ordered_ids, translations, lengths)],
                gap_witness_indices=witnesses)


class SceneDatasetV3:
    """학습·평가 공통 로더. 반환 object_index/GT는 모델 입력에 넣지 않는다."""

    def __init__(self, manifest_path, verify_hashes=True):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.source_root = source_root(self.manifest["source_root"])
        if verify_hashes:
            for name, expected in self.manifest["source_sha256"].items():
                assert digest(self.source_root / name) == expected, f"원본 변경 감지: {name}"
        self.objects, self.annotations, self.questions, self.classes = load_source(
            self.source_root, self.manifest["source_split"])
        self.geometries = self.manifest["geometries"]
        self.samples = self.manifest["samples"]
        self.samples_by_geometry = defaultdict(list)
        for sample in self.samples:
            self.samples_by_geometry[sample["geometry_id"]].append(sample)

    def __len__(self):
        return len(self.samples)

    @lru_cache(maxsize=12)
    def geometry(self, geometry_id):
        record = self.geometries[geometry_id]
        sources = [self.objects[o["source_id"]] for o in record["objects"]]
        # 평행이동 계산에는 float64를 쓰며 모델 전달 좌표는 float32다.
        raw64 = np.concatenate([a.astype(np.float64) + o["translation"]
                                for a, o in zip(sources, record["objects"])])
        xyz = raw64.astype(np.float32)
        # 원본 baseline의 float32 bbox 정규화와 같은 연산 순서다.
        minimum, maximum = xyz.min(0), xyz.max(0)
        center = (minimum + maximum) * np.float32(0.5)
        scale = np.float32(1.8) / np.maximum((maximum - minimum).max(), np.float32(1e-6))
        normalized = (xyz - center) * scale
        count = record["n_objects"]
        return {**record, "xyz": xyz, "normalized_xyz": normalized,
                "source_xyz": sources, "object_index": np.repeat(np.arange(count), 2048),
                "original_point_index": np.tile(np.arange(2048), count),
                "input_normalization_center": center, "input_normalization_scale": float(scale)}

    def sample(self, sample_or_index, epoch=None):
        s = self.samples[sample_or_index] if isinstance(sample_or_index, (int, np.integer)) else sample_or_index
        geo = self.geometry(s["geometry_id"])
        annotation = self.annotations[s["source_annotation_index"]]
        target_gt = np.asarray(annotation["mask"], dtype=np.float32)
        mask = geo["object_index"] == geo["target_object_index"]
        gt = np.zeros(geo["n_points"], dtype=np.float32)
        gt[mask] = target_gt
        query = s["query_en"]
        if epoch is not None and self.manifest["source_split"] == "train":
            qid = int(np.random.default_rng(np.random.SeedSequence([
                self.manifest["seed"], int(epoch), s["source_annotation_index"]])).integers(1, 15))
            query = self.questions[(s["target_class"], s["affordance"])][f"Question{qid}"]
        return {**geo, **s, "gt": gt, "target_mask": mask,
                "target_xyz": self.objects[s["target_shape_id"]], "target_gt": target_gt,
                "query_en": query}

    def epoch_samples(self, epoch):
        """annotation별 6조건을 순환하여 epoch 표본 수를 원본과 동일하게 유지한다."""
        return [s for s in self.samples if s["condition_index"] ==
                (int(epoch) + s["source_annotation_index"]) % len(CONDITIONS)]


def build_manifest(source_root, part, seed=42):
    split = "train" if part.endswith("train") else part
    setting = "unseen" if part == "unseen_train" else ("seen" if split == "train" else "shared")
    objects, annotations, questions, classes = load_source(source_root, split)
    allowed = [(i, a) for i, a in enumerate(annotations)
               if not (setting == "unseen" and heldout(a["class"], a["affordance"]))]
    shape_weights = Counter(str(a["shape_id"]) for _, a in allowed)
    shape_ids = sorted(shape_weights)
    class_pools = defaultdict(list)
    for sid in shape_ids:
        class_pools[classes[sid]].append(sid)
    # 파트별 seed를 명시적으로 고정한다. val/test는 seen/unseen에서 공통 파일이다.
    offset = {"seen_train": 11, "unseen_train": 29, "val": 47, "test": 71}[part]
    rng = np.random.default_rng(seed + offset)
    shuffled_ids = [shape_ids[i] for i in rng.permutation(len(shape_ids))]
    # 많은 질문을 가진 형상부터 배치하여 annotation 기준 대상 위치가 균형을 이루게 한다.
    shuffled_ids.sort(key=lambda sid: -shape_weights[sid])
    slot_counts = {2: np.zeros(2, dtype=int), 3: np.zeros(3, dtype=int)}
    geometries, shape_geometries, assignments = {}, {}, []
    distractor_counts = Counter()
    for serial, sid in enumerate(shuffled_ids):
        excluded = excluded_categories(classes[sid])
        candidates = sorted(set(class_pools) - excluded)
        assert len(candidates) >= 2
        selected_classes = [str(c) for c in rng.choice(candidates, 2, replace=False)]
        d1, d2 = [str(rng.choice(class_pools[c])) for c in selected_classes]
        distractor_counts.update(selected_classes)
        assignment = dict(target_shape_id=sid, target_class=classes[sid],
                          distractor_shape_ids=[d1, d2], distractor_classes=selected_classes,
                          excluded_categories=sorted(excluded), orders={})
        shape_geometries[sid] = {}
        for count in (2, 3):
            tied = np.flatnonzero(slot_counts[count] == slot_counts[count].min())
            target_slot = int(rng.choice(tied))
            slot_counts[count][target_slot] += shape_weights[sid]
            distractors = [d1] if count == 2 else [d1, d2]
            if count == 3 and int(rng.integers(2)):
                distractors.reverse()
            order = distractors.copy()
            order.insert(target_slot, sid)
            assignment["orders"][str(count)] = order
            for gap_key in GAPS:
                geometry_id = f"{part}_{sid}_n{count}_{gap_key}"
                geometries[geometry_id] = construct_geometry(order, objects, classes, sid, gap_key, geometry_id)
                shape_geometries[sid][(count, gap_key)] = geometry_id
        assignments.append(assignment)
    samples = []
    for annotation_index, a in allowed:
        sid, cls, aff = str(a["shape_id"]), a["class"].lower(), a["affordance"]
        gt = np.asarray(a["mask"])
        for condition_index, (count, gap_key) in enumerate(CONDITIONS):
            geometry_id = shape_geometries[sid][(count, gap_key)]
            samples.append(dict(sample_id=f"{part}_a{annotation_index:06d}_n{count}_{gap_key}",
                                source_annotation_index=annotation_index, geometry_id=geometry_id,
                                target_shape_id=sid, target_class=cls, affordance=aff,
                                query_en=questions[(cls, aff)]["Question0"], heldout=heldout(cls, aff),
                                n_objects=count, gap_key=gap_key, gap_ratio=GAPS[gap_key],
                                target_slot=geometries[geometry_id]["target_slot"],
                                condition_index=condition_index,
                                gt_positive_points=int((gt >= .5).sum())))
    source_names = [f"objects_{split}.pkl", f"anno_{split}.pkl", "Affordance-Question.csv"]
    return dict(version=3, part=part, source_split=split, setting=setting, seed=seed,
                source_root=str(Path(source_root).absolute()),
                source_sha256={name: digest(Path(source_root) / name) for name in source_names},
                source_annotations=len(allowed), source_shapes=len(shape_ids), allowed_source_shape_ids=shape_ids,
                n_geometries=len(geometries), n_samples=len(samples),
                points_per_object=2048, conditions=CONDITIONS,
                normalization="장면 전체 bbox 중심 이동, 최장변 1.8의 동일 배율 정규화",
                gap_definition="최종 정규화 후 인접 표면점 거리 / 포함 물체 bbox 최장변 평균",
                placement="x축 지지점 정렬과 평행이동; 회전·개별 크기변화·점 삭제 없음",
                ambiguity_exclusion_groups=[sorted(g) for g in AMBIGUITY_GROUPS],
                distractor_sampling="허용 종류 균등 비복원 추출 후 해당 종류 형상 균등 추출",
                target_slot_weighted_counts={str(n): c.tolist() for n, c in slot_counts.items()},
                distractor_category_counts=dict(sorted(distractor_counts.items())),
                query_policy={"eval": "Question0 원문", "train": "Question1~14 균등 선택; seed·epoch·annotation으로 재현 가능"},
                sparse_gt_policy="양성점 0 사례도 원본 그대로 보존하고 지표 유효 수 별도 보고",
                epoch_schedule="원본 annotation당 epoch마다 하나의 조건; 6 epoch에 전 조건 순환",
                limitations=["실제 물리 크기·바닥·중력·가림은 모델링하지 않음",
                             "중의성 제외는 명시된 종류 규칙에 기반하며 자연어의 모든 중의성을 보장하지 않음",
                             "접촉은 원본에 저장된 표면점 사이 거리 0을 의미함"],
                assignments=assignments, geometries=geometries, samples=samples)


def audit_manifest(manifest_path, numerical_checks=96):
    """전체 source/GT/분리평면과 일부 실제 KD 거리 계산으로 생성기를 검증한다."""
    from scipy.spatial import cKDTree
    ds = SceneDatasetV3(manifest_path)
    manifest = ds.manifest
    max_ratio_error = max_original_error = max_normalization_error = 0.0
    source_shapes = {str(a["shape_id"]) for a in ds.annotations}
    allowed_shapes = set(manifest.get("allowed_source_shape_ids", [s["target_shape_id"] for s in ds.samples]))
    missing = set()
    for geom in ds.geometries.values():
        categories = [o["cls"] for o in geom["objects"]]
        assert len(categories) == len(set(categories))
        assert geom["target_shape_id"] in [o["source_id"] for o in geom["objects"]]
        target_class = ds.classes[geom["target_shape_id"]]
        for o in geom["objects"]:
            if o["source_id"] not in source_shapes:
                missing.add(o["source_id"])
            assert o["source_id"] in allowed_shapes
            if o["source_id"] != geom["target_shape_id"]:
                assert o["cls"] not in excluded_categories(target_class)
        arrays = [ds.objects[o["source_id"]].astype(np.float64) + o["translation"] for o in geom["objects"]]
        D_after = np.mean([np.ptp(a, axis=0).max() for a in arrays]) * geom["normalization_scale"]
        for i, j in itertools.combinations(range(len(arrays)), 2):
            margin = float(arrays[j][:, 0].min() - arrays[i][:, 0].max())
            assert margin >= -1e-12
        for i, (li, ri) in enumerate(geom["gap_witness_indices"]):
            delta = arrays[i + 1][ri] - arrays[i][li]
            assert np.linalg.norm(delta[1:]) < 1e-12
            ratio = np.linalg.norm(delta) * geom["normalization_scale"] / D_after
            max_ratio_error = max(max_ratio_error, abs(ratio - geom["gap_ratio"]))
    assert not missing
    # 모든 sample의 GT source 인덱스, 원문 질문, heldout 여부를 확인한다.
    for s in ds.samples:
        a = ds.annotations[s["source_annotation_index"]]
        assert s["target_shape_id"] == str(a["shape_id"])
        assert s["target_class"] == a["class"].lower() and s["affordance"] == a["affordance"]
        assert s["query_en"] == ds.questions[(s["target_class"], s["affordance"])]["Question0"]
        assert s["heldout"] == heldout(s["target_class"], s["affordance"])
    rng = np.random.default_rng(913)
    geometry_ids = list(ds.geometries)
    indices = rng.choice(len(geometry_ids), min(numerical_checks, len(geometry_ids)), replace=False)
    max_kd_ratio_error = 0.0
    for index in indices:
        gid = geometry_ids[int(index)]
        g = ds.geometry(gid)
        normalized = g["normalized_xyz"]
        assert np.abs(normalized).max() <= .900001
        D_after = np.mean([np.ptp(normalized[g["object_index"] == i], axis=0).max()
                           for i in range(g["n_objects"])])
        for i in range(g["n_objects"] - 1):
            a = normalized[g["object_index"] == i]
            b = normalized[g["object_index"] == i + 1]
            actual = float(cKDTree(a).query(b, workers=1)[0].min()) / D_after
            max_kd_ratio_error = max(max_kd_ratio_error, abs(actual - g["gap_ratio"]))
        for i, obj in enumerate(g["objects"]):
            restored = g["xyz"][g["object_index"] == i].astype(np.float64) - obj["translation"]
            max_original_error = max(max_original_error, float(np.abs(restored - ds.objects[obj["source_id"]]).max()))
        sample = ds.sample(ds.samples_by_geometry[gid][0])
        np.testing.assert_array_equal(sample["gt"][sample["target_mask"]], sample["target_gt"])
        assert not sample["gt"][~sample["target_mask"]].any()
    assert max_ratio_error < 1e-12
    assert max_kd_ratio_error < 2e-6
    assert max_original_error < 1e-6
    if not manifest.get("is_order_diagnostic", False):
        for epoch in range(6):
            selected = ds.epoch_samples(epoch)
            assert len(selected) == manifest["source_annotations"]
            assert len({s["source_annotation_index"] for s in selected}) == len(selected)
    return dict(passed=True, part=manifest["part"], source_hashes_verified=True,
                n_geometries=len(ds.geometries), n_samples=len(ds.samples),
                all_geometries_separating_plane_verified=True,
                all_geometries_gap_witness_verified=True,
                all_samples_original_query_and_gt_references_verified=True,
                max_analytic_gap_ratio_error=max_ratio_error,
                numerical_geometry_checks=len(indices), max_float32_kdtree_gap_ratio_error=max_kd_ratio_error,
                max_inverse_translation_float32_error=max_original_error,
                all_epoch_schedules_preserve_original_annotation_count=not manifest.get("is_order_diagnostic", False),
                target_slot_counts=sample_slot_counts(ds.samples),
                zero_positive_annotations=len({s["source_annotation_index"] for s in ds.samples if s["gt_positive_points"] == 0}))


def build_quick_val(path, count=200):
    manifest = json.loads(Path(path).read_text())
    rows = {s["source_annotation_index"]: s for s in manifest["samples"]}
    groups = defaultdict(list)
    for index, s in rows.items():
        groups[(s["target_class"], s["affordance"])].append(index)
    rng = np.random.default_rng(manifest["seed"] + 101)
    selected = set()
    for key in sorted(groups):
        selected.add(int(rng.choice(groups[key])))
    remaining = sorted(set(rows) - selected)
    if count > len(selected):
        selected.update(int(i) for i in rng.choice(remaining, min(count - len(selected), len(remaining)), replace=False))
    selected_rows = [s for s in manifest["samples"] if s["source_annotation_index"] in selected]
    geometry_ids = {s["geometry_id"] for s in selected_rows}
    subset = {**manifest, "part": "quick_val", "parent_manifest": str(Path(path).absolute()),
              "parent_manifest_sha256": digest(path), "source_annotations": len(selected),
              "source_shapes": len({s["target_shape_id"] for s in selected_rows}),
              "n_geometries": len(geometry_ids), "n_samples": len(selected_rows),
              "samples": selected_rows,
              "geometries": {k: v for k, v in manifest["geometries"].items() if k in geometry_ids},
              "allowed_source_shape_ids": manifest.get("allowed_source_shape_ids", sorted({s["target_shape_id"] for s in manifest["samples"]})),
              "target_slot_weighted_counts": sample_slot_counts(selected_rows),
              "quick_val_selection": "모든 종류–기능 조합에서 1개 이상 선택 후 seed 고정 추가 추출; 성능과 무관"}
    subset["assignments"] = [a for a in manifest["assignments"] if a["target_shape_id"] in {s["target_shape_id"] for s in selected_rows}]
    return subset


def build_diagnostics(path):
    """성능을 보지 않고 val의 각 종류–기능에서 하나씩 선택한 진단 표본이다."""
    ds = SceneDatasetV3(path)
    manifest = ds.manifest
    rows = {s["source_annotation_index"]: s for s in ds.samples}
    groups = defaultdict(list)
    for index, s in rows.items():
        groups[(s["target_class"], s["affordance"])].append(index)
    rng = np.random.default_rng(manifest["seed"] + 307)
    selected = {int(rng.choice(groups[key])) for key in sorted(groups)}
    target_ids = {rows[index]["target_shape_id"] for index in selected}
    assignments = {a["target_shape_id"]: a for a in manifest["assignments"]}
    base_samples = [s for s in ds.samples if s["source_annotation_index"] in selected]
    geometry_ids = {s["geometry_id"] for s in base_samples}
    common = {**manifest, "parent_manifest": str(Path(path).absolute()),
              "parent_manifest_sha256": digest(path), "source_annotations": len(selected),
              "source_shapes": len(target_ids), "selected_source_annotation_indices": sorted(selected),
              "selection_policy": "val의 모든 종류–기능 조합에서 하나씩 seed 349로 선택; 모델 결과 미사용",
              "allowed_source_shape_ids": sorted(ds.objects),
              "assignments": [a for a in manifest["assignments"] if a["target_shape_id"] in target_ids]}
    controls = {**common, "part": "diagnostic_controls", "n_geometries": len(geometry_ids),
                "n_samples": len(base_samples), "samples": base_samples,
                "geometries": {k: v for k, v in ds.geometries.items() if k in geometry_ids},
                "target_slot_weighted_counts": sample_slot_counts(base_samples),
                "control_conditions": ["A_standard_single", "B_scale_matched_centered_single",
                                       "C_scene_frame_single", "D_full_scene"]}
    geometries, samples = {}, []
    for index in sorted(selected):
        original = rows[index]
        sid = original["target_shape_id"]
        assignment = assignments[sid]
        for count in (2, 3):
            source_ids = [sid] + assignment["distractor_shape_ids"][:count - 1]
            for permutation_index, order in enumerate(itertools.permutations(source_ids)):
                for gap_key in GAPS:
                    gid = f"order_val_{sid}_n{count}_p{permutation_index}_{gap_key}"
                    if gid not in geometries:
                        geometries[gid] = construct_geometry(list(order), ds.objects, ds.classes, sid, gap_key, gid)
                    samples.append({**original, "sample_id": f"order_val_a{index:06d}_n{count}_p{permutation_index}_{gap_key}",
                                    "geometry_id": gid, "n_objects": count, "gap_key": gap_key,
                                    "gap_ratio": GAPS[gap_key], "target_slot": list(order).index(sid),
                                    "condition_index": CONDITIONS.index((count, gap_key)),
                                    "permutation_index": permutation_index})
    orders = {**common, "part": "diagnostic_orders", "is_order_diagnostic": True,
              "n_geometries": len(geometries), "n_samples": len(samples),
              "geometries": geometries, "samples": samples,
              "target_slot_weighted_counts": sample_slot_counts(samples),
              "order_policy": "같은 형상 조합의 모든 공간 순서: 2물체 2순서, 3물체 6순서; 각 순서 간격 3조건"}
    return controls, orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["val", "test", "seen_train", "unseen_train"],
                        choices=["val", "test", "seen_train", "unseen_train"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_split_ids = {}
    for split in ("train", "val", "test"):
        with (args.source / f"objects_{split}.pkl").open("rb") as f:
            all_split_ids[split] = set(map(str, pickle.load(f)))
    overlaps = {f"{a}_{b}": len(all_split_ids[a] & all_split_ids[b]) for a, b in itertools.combinations(all_split_ids, 2)}
    assert not any(overlaps.values())
    for part in args.parts:
        start = time.perf_counter()
        path = args.out / f"{part}.json"
        if path.exists() and not args.resume:
            raise FileExistsError(f"기존 manifest를 덮어쓰지 않음: {path}")
        if path.exists():
            manifest = json.loads(path.read_text())
            assert manifest["seed"] == args.seed and manifest["source_root"] == str(args.source.absolute())
        else:
            manifest = build_manifest(args.source, part, args.seed)
            write_json(path, manifest)
        audit = audit_manifest(path)
        audit["original_split_shape_id_overlap"] = overlaps
        write_json(args.out / f"{part}_audit.json", audit)
        if part == "val":
            write_json(args.out / "quick_val.json", build_quick_val(path))
            for diagnostic in build_diagnostics(path):
                diagnostic_path = args.out / f"{diagnostic['part']}.json"
                write_json(diagnostic_path, diagnostic)
                write_json(args.out / f"{diagnostic['part']}_audit.json", audit_manifest(diagnostic_path))
        print(json.dumps(dict(part=part, path=str(path), n_geometries=manifest["n_geometries"],
                              n_samples=manifest["n_samples"], elapsed_seconds=time.perf_counter() - start,
                              audit_passed=audit["passed"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

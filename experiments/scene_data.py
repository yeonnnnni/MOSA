"""LASO annotation으로 만드는 보수적인 합성 장면 pilot.

원제안의 Affogato 장면 실험을 그대로 재현하는 코드가 아니다. 모든 물체에
동일한 명시적 affordance query를 사용한다. 기본 pilot은 물체 category를
query에 명시하므로 다른 category만 비표적으로 사용한다. 존재하지 않는
affordance annotation을 negative로 추정하지 않는다. GPU를 사용하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np


QUERY_TEMPLATES = {
    "lay": "Point to the part you would lie on.",
    "sit": "Point to the part you would sit on.",
    "support": "Point to the part that can support another object.",
    "grasp": "Point to the part you would use to grasp the object.",
    "lift": "Point to the part you would use to lift the object.",
    "contain": "Point to the part that can contain other objects.",
    "open": "Point to the part you would use to open the object.",
    "wrap_grasp": "Point to the part you would wrap your hand around to grasp the object.",
    "pour": "Point to the part you would use to pour something out.",
    "move": "Point to the part you would use to move the object.",
    "display": "Point to the part that displays information.",
    "push": "Point to the part you would push.",
    "pull": "Point to the part you would pull.",
    "listen": "Point to the part you would listen to.",
    "wear": "Point to the part you would wear.",
    "press": "Point to the part you would press.",
    "cut": "Point to the part used to cut something.",
    "stab": "Point to the part used to stab something.",
}
CLASS_NAMES = {
    "bag": "bag", "bed": "bed", "bowl": "bowl", "clock": "clock",
    "dishwasher": "dishwasher", "display": "display screen", "door": "door",
    "earphone": "earphone", "faucet": "faucet", "hat": "hat",
    "storagefurniture": "storage furniture", "keyboard": "keyboard", "knife": "knife",
    "laptop": "laptop", "microwave": "microwave", "mug": "mug",
    "refrigerator": "refrigerator", "chair": "chair", "scissors": "scissors",
    "table": "table", "trashcan": "trash can", "vase": "vase", "bottle": "bottle",
}
CLASS_QUERY_ACTIONS = {
    "lay": "that you would lie on", "sit": "that you would sit on",
    "support": "that can support another object", "grasp": "that you would grasp",
    "lift": "that you would hold to lift it", "contain": "that can contain other objects",
    "open": "that you would use to open it", "wrap_grasp": "that you would wrap your hand around",
    "pour": "that you would use to pour something out", "move": "that you would hold to move it",
    "display": "that displays information", "push": "that you would push",
    "pull": "that you would pull", "listen": "that you would listen to",
    "wear": "that you would wear", "press": "that you would press",
    "cut": "that you would use to cut something", "stab": "that you would use to stab something",
}


def class_query(cls: str, affordance: str) -> str:
    noun = CLASS_NAMES.get(cls.lower(), cls.lower())
    noun = {"scissors": "pair of scissors", "storage furniture": "piece of storage furniture"}.get(noun, noun)
    return f"Point to the part of each {noun} {CLASS_QUERY_ACTIONS[affordance]}."
DEFAULT_CONDITIONS = ((2, "apart"), (2, "touching"), (4, "apart"), (4, "touching"))
SPLITS = ("train", "val", "test")


def _seed(*parts: Any) -> int:
    data = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def _load(path: Path):
    # 공식 LASO pickle만 입력한다. 임의 출처의 pickle은 실행 가능한 형식이다.
    with path.open("rb") as stream:
        return pickle.load(stream)


def _annotations(root: Path) -> dict[str, list[dict]]:
    result = {}
    for split in SPLITS:
        path = root / f"anno_{split}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"공식 split을 모두 확인해야 합니다: {path}")
        result[split] = _load(path)
    return result


def split_audit(annotations: dict[str, list[dict]]) -> dict:
    """공식 annotation의 원본 shape ID 교집합을 계산한다."""
    ids = {s: {str(a["shape_id"]) for a in rows} for s, rows in annotations.items()}
    overlaps = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = sorted(ids[left] & ids[right])
            overlaps[f"{left}:{right}"] = {"count": len(overlap), "ids": overlap}
    ambiguous = set().union(*(set(v["ids"]) for v in overlaps.values()))
    return {
        "annotation_counts": {s: len(annotations[s]) for s in SPLITS},
        "object_counts": {s: len(ids[s]) for s in SPLITS},
        "overlaps": overlaps,
        "overlapping_object_ids": sorted(ambiguous),
        "pretraining_exposure": "확인되지 않음: 이번 split의 분리와 teacher 사전학습의 미노출은 다름",
    }


class LASOSceneDataset:
    """동일 index에서 항상 같은 물체·query·sampling을 반환하는 map-style dataset.

    target_mode='all': 모든 K개 물체의 같은 affordance가 실제 annotation에 있음.
    negative_policy='class_constraint': query에 target category를 명시하고,
    다른 category의 물체만 비표적으로 사용한다. 무관한 affordance의 부재를
    가정하는 것이 아니라 query의 명사 제약으로 GT=0을 정의한다.
    negative_policy='explicit_only': 해당 affordance의 명시적 all-zero mask만
    negative로 사용한다. 그런 annotation이 없으면 오류를 낸다.
    'multi'는 정확히 두 target, 'mixed'는 family마다 single/multi를 교대한다.

    apart/touching 한 쌍은 같은 물체와 원본 point index를 사용한다. K=2/4는
    같은 family의 물체 부분집합을 사용하며, 각 물체의 4-object 표본은 2-object
    표본의 앞쪽 절반이다. 좌우 물체 순서는 K별 고정 순열로 섞어 target의
    위치 단서를 제거한다. 고정 2,048점으로 인한 밀도 차이는 여전히 남는다.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        n_scenes: int = 64,
        seed: int = 20261202,
        n_points: int = 2048,
        condition_cycle=DEFAULT_CONDITIONS,
        target_mode: str = "mixed",
        negative_policy: str = "class_constraint",
        overlap_policy: str = "error",
        apart_gap: float = 0.75,
        affordances: list[str] | None = None,
        exclude_object_ids: list[str] | set[str] | None = None,
    ):
        if split not in SPLITS:
            raise ValueError(f"알 수 없는 split: {split}")
        if target_mode not in {"single", "multi", "all", "mixed"}:
            raise ValueError("target_mode은 single, multi, all, mixed 중 하나여야 합니다.")
        if negative_policy not in {"explicit_only", "class_constraint"}:
            raise ValueError("negative_policy은 explicit_only 또는 class_constraint여야 합니다.")
        if overlap_policy not in {"error", "drop"}:
            raise ValueError("overlap_policy은 error 또는 drop이어야 합니다.")
        conditions = tuple((int(k), str(layout)) for k, layout in condition_cycle)
        if not conditions or any(k not in {2, 4} or layout not in {"apart", "touching"}
                                 for k, layout in conditions):
            raise ValueError("조건은 2/4 objects와 apart/touching 조합이어야 합니다.")
        if n_scenes <= 0 or n_points <= 0 or any(n_points % k for k, _ in conditions):
            raise ValueError("양수 장면 수와 각 객체 수로 나누어지는 point budget이 필요합니다.")
        if apart_gap <= 0:
            raise ValueError("apart_gap은 양수여야 합니다.")
        self.root = Path(root)
        self.split, self.n_scenes, self.seed = split, int(n_scenes), int(seed)
        self.n_points, self.conditions = int(n_points), conditions
        self.target_mode, self.apart_gap = target_mode, float(apart_gap)
        self.negative_policy, self.overlap_policy = negative_policy, overlap_policy
        annotations = _annotations(self.root)
        self.audit = split_audit(annotations)
        overlap = set(self.audit["overlapping_object_ids"])
        if overlap and overlap_policy == "error":
            raise ValueError(f"공식 split 사이 shape ID 중복 {len(overlap)}개. "
                             "원인을 확인하거나 overlap_policy='drop'으로 모든 split에서 제외하세요.")
        self.dropped_overlap_ids = sorted(overlap) if overlap_policy == "drop" else []
        self.excluded_object_ids = sorted({str(sid) for sid in (exclude_object_ids or [])})
        blocked_ids = overlap | set(self.excluded_object_ids)
        raw_objects = _load(self.root / f"objects_{split}.pkl")
        self.objects = {str(key): np.asarray(value, dtype=np.float32)
                        for key, value in raw_objects.items() if str(key) not in blocked_ids}
        self.records: dict[tuple[str, str], dict] = {}
        self.object_classes: dict[str, str] = {}
        self.positive: dict[str, list[str]] = defaultdict(list)
        self.negative: dict[str, list[str]] = defaultdict(list)
        allowed = set(affordances) if affordances is not None else set(QUERY_TEMPLATES)
        if not allowed <= set(QUERY_TEMPLATES):
            raise ValueError(f"알 수 없는 affordance: {allowed - set(QUERY_TEMPLATES)}")
        self.skipped_weak_annotations = 0
        for row in annotations[split]:
            sid, aff = str(row["shape_id"]), str(row["affordance"])
            cls = str(row["class"]).lower()
            if sid not in blocked_ids:
                if sid in self.object_classes and self.object_classes[sid] != cls:
                    raise ValueError(f"같은 shape ID에 다른 category: {sid}")
                self.object_classes[sid] = cls
            if sid in blocked_ids or aff not in allowed:
                continue
            if sid not in self.objects:
                raise ValueError(f"annotation의 물체 좌표 없음: {sid}")
            points = self.objects[sid]
            mask = np.asarray(row["mask"], dtype=np.float32).reshape(-1)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(mask):
                raise ValueError(f"좌표/GT shape 불일치: {sid}, {points.shape}, {mask.shape}")
            if not np.isfinite(points).all() or not np.isfinite(mask).all():
                raise ValueError(f"유한하지 않은 좌표/GT: {sid}/{aff}")
            if mask.min() < 0 or mask.max() > 1:
                raise ValueError(f"GT가 [0,1] 범위 밖: {sid}/{aff}")
            key = (sid, aff)
            if key in self.records:
                if not np.array_equal(self.records[key]["mask"], mask):
                    raise ValueError(f"동일 shape/affordance에 모순된 mask: {key}")
                continue
            self.records[key] = {"mask": mask, "class": cls}
            if np.any(mask >= 0.5):
                self.positive[aff].append(sid)
            elif np.all(mask == 0):
                self.negative[aff].append(sid)
            else:
                self.skipped_weak_annotations += 1
        for groups in (self.positive, self.negative):
            for values in groups.values():
                values.sort()
        max_k = max(k for k, _ in conditions)
        min_points = self.n_points // min(k for k, _ in conditions)
        # replacement sampling은 중복 점을 만들어 대응과 metric을 왜곡하므로 금지한다.
        for groups in (self.positive, self.negative):
            for aff in list(groups):
                groups[aff] = [sid for sid in groups[aff] if len(self.objects[sid]) >= min_points]
        ntarget = max_k if target_mode == "all" else (1 if target_mode == "single" else 2)
        nnegative = max_k - (1 if target_mode == "mixed" else ntarget)
        self.query_groups = []
        if negative_policy == "class_constraint":
            positive_by_class = defaultdict(list)
            for aff, ids in self.positive.items():
                for sid in ids:
                    positive_by_class[(self.object_classes[sid], aff)].append(sid)
            for (cls, aff), ids in sorted(positive_by_class.items()):
                negatives = sorted(sid for sid, other_cls in self.object_classes.items()
                                   if other_cls != cls and sid in self.objects
                                   and len(self.objects[sid]) >= min_points)
                if len(ids) >= ntarget and len(negatives) >= nnegative:
                    self.query_groups.append({"class": cls, "affordance": aff,
                                              "positive": sorted(ids), "negative": negatives})
        else:
            for aff in sorted(allowed):
                if len(self.positive[aff]) >= ntarget and len(self.negative[aff]) >= nnegative:
                    self.query_groups.append({"class": None, "affordance": aff,
                                              "positive": self.positive[aff], "negative": self.negative[aff]})
        self.affordances = sorted({group["affordance"] for group in self.query_groups})
        if not self.query_groups:
            raise ValueError(
                f"{split}/{target_mode}: 명시적 mask로 조건을 구성할 수 없습니다. "
                f"positive 수={dict((a, len(v)) for a, v in self.positive.items())}, "
                f"all-zero negative 수={dict((a, len(v)) for a, v in self.negative.items())}. "
                "누락 annotation을 0으로 채우지 마세요. target_mode='all' pilot을 검토하세요."
            )

    def __len__(self):
        return self.n_scenes

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.n_scenes:
            raise IndexError(index)
        family = index // len(self.conditions)
        k, layout = self.conditions[index % len(self.conditions)]
        rng = np.random.default_rng(_seed(self.seed, self.split, family, "objects"))
        group = self.query_groups[int(rng.integers(len(self.query_groups)))]
        aff = group["affordance"]
        effective_mode = ("single" if family % 2 == 0 else "multi") if self.target_mode == "mixed" else self.target_mode
        max_k = max(count for count, _ in self.conditions)
        npos = max_k if effective_mode == "all" else (1 if effective_mode == "single" else 2)
        chosen_pos = list(rng.choice(group["positive"], npos, replace=False))
        chosen_neg = list(rng.choice(group["negative"], max_k - npos, replace=False))
        all_ids = [str(sid) for sid in chosen_pos + chosen_neg]
        order_rng = np.random.default_rng(_seed(self.seed, self.split, family, k, "order"))
        order = order_rng.permutation(k)
        object_ids = [all_ids[int(j)] for j in order]
        target_objects = np.array([int(j) < npos for j in order], dtype=bool)
        per_object = self.n_points // k
        max_per_object = self.n_points // min(count for count, _ in self.conditions)
        isolated, masks, indices, centers, scales = [], [], [], [], []
        for j, sid in enumerate(object_ids):
            points = self.objects[sid]
            sample_rng = np.random.default_rng(_seed(self.seed, self.split, family, sid, "points"))
            selected = sample_rng.permutation(len(points))[:max_per_object][:per_object]
            center = points.mean(axis=0)
            scale = float(np.linalg.norm(points - center, axis=1).max())
            if scale <= 0:
                raise ValueError(f"크기가 0인 point cloud: {sid}")
            isolated.append((points[selected] - center) / scale)
            if target_objects[j] or self.negative_policy == "explicit_only":
                masks.append(self.records[(sid, aff)]["mask"][selected])
            else:
                if self.object_classes[sid] == group["class"]:
                    raise AssertionError("category가 같은 물체를 명사 제약의 비표적으로 사용할 수 없음")
                masks.append(np.zeros(per_object, dtype=np.float32))
            indices.append(selected)
            centers.append(center)
            scales.append(scale)
        isolated_xyz = np.asarray(isolated, dtype=np.float32)
        isolated_heatmap = np.asarray(masks, dtype=np.float32)
        scene_objects, translations = [], []
        for j, points in enumerate(isolated_xyz):
            if j == 0:
                translation = np.zeros(3, dtype=np.float32)
            else:
                previous = scene_objects[-1]
                right_point = previous[int(np.argmax(previous[:, 0]))]
                left_point = points[int(np.argmin(points[:, 0]))]
                translation = right_point - left_point
                if layout == "apart":
                    translation = translation + np.array([self.apart_gap, 0, 0], dtype=np.float32)
            scene_objects.append(points + translation)
            translations.append(translation)
        xyz = np.concatenate(scene_objects).astype(np.float32)
        # 장면 중심 이동은 거리와 상대 배치를 유지한다. 모델 내부 정규화는 별도다.
        scene_center = xyz.mean(axis=0)
        xyz -= scene_center
        transforms = np.tile(np.eye(4, dtype=np.float32), (k, 1, 1))
        transforms[:, :3, 3] = np.asarray(translations) - scene_center
        point_object = np.repeat(np.arange(k, dtype=np.int64), per_object)
        target_mask = target_objects[point_object]
        configuration = dict(seed=self.seed, split=self.split, family=family, k=k,
                             layout=layout, mode=self.target_mode, budget=self.n_points,
                             affordance=aff, target_class=group["class"], negative_policy=self.negative_policy,
                             object_ids=object_ids, gap=self.apart_gap)
        digest = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:12]
        return {
            "xyz": xyz,
            "heatmap": isolated_heatmap.reshape(-1).copy(),
            "text": class_query(group["class"], aff) if group["class"] else QUERY_TEMPLATES[aff],
            "affordance": aff,
            "target_class": group["class"],
            "target_mask": target_mask,
            "object_index": point_object,
            "original_point_index": np.concatenate(indices).astype(np.int64),
            "isolated_xyz": isolated_xyz,
            "isolated_heatmap": isolated_heatmap,
            "target_objects": target_objects,
            "isolated_to_scene": transforms,
            "source_centers": np.asarray(centers, dtype=np.float32),
            "source_scales": np.asarray(scales, dtype=np.float32),
            "object_ids": object_ids,
            "object_classes": [self.object_classes[sid] for sid in object_ids],
            "scene_id": f"laso-pilot-{self.split}-{family:06d}-k{k}-{layout}-{digest}",
            "family_id": f"{self.split}-{family:06d}",
            "layout": layout,
            "n_objects": k,
            "target_mode": effective_mode,
            "query_source": "class_qualified_affordance_template" if group["class"] else "canonical_affordance_template",
            "negative_policy": self.negative_policy,
            "sampled_positive_points": int((isolated_heatmap >= 0.5).sum()),
        }

    def protocol(self) -> dict:
        return {
            "name": "LASO category 제약 합성 장면 pilot" if self.negative_policy == "class_constraint" else "LASO 명시적 annotation 합성 장면 pilot",
            "not_exact_proposal_reproduction": True,
            "split": self.split,
            "n_scenes": self.n_scenes,
            "seed": self.seed,
            "n_points_total": self.n_points,
            "conditions": self.conditions,
            "target_mode": self.target_mode,
            "negative_policy": self.negative_policy,
            "negative_justification": "query에 명시한 category와 다른 LASO category만 GT=0. affordance annotation 누락을 부재로 추정하지 않음" if self.negative_policy == "class_constraint" else "동일 affordance의 명시적 all-zero mask만 negative로 사용",
            "semantic_caveat": "category 제약 pilot은 일반 행동 문장으로 도구를 고르는 원래 Affogato 장면 과제와 다름. LASO category 라벨을 기준으로 명사 제약 해석",
            "overlap_policy": self.overlap_policy,
            "dropped_overlap_ids": self.dropped_overlap_ids,
            "excluded_object_ids": self.excluded_object_ids,
            "eligible_source_objects_after_exclusion": len(self.objects),
            "affordances": self.affordances,
            "positive_object_counts": {aff: len(self.positive[aff]) for aff in self.affordances},
            "explicit_negative_object_counts": {aff: len(self.negative[aff]) for aff in self.affordances},
            "split_audit": self.audit,
            "query_templates": {aff: QUERY_TEMPLATES[aff] for aff in self.affordances},
            "class_query_templates": {f"{g['class']}/{g['affordance']}": class_query(g["class"], g["affordance"])
                                      for g in self.query_groups if g["class"]},
            "eligible_class_affordance_groups": [{"class": g["class"], "affordance": g["affordance"],
                                                  "n_positive": len(g["positive"]), "n_negative": len(g["negative"])}
                                                 for g in self.query_groups],
            "point_sampling": "교체 없는 균등 순열. 모든 물체에 같은 점 수. GT 조건부 sampling 없음.",
            "object_order": "family와 K별 고정 무작위 순열. apart/touching은 동일 순서; target 위치 고정 없음",
            "point_count_caveat": "2-object는 물체당 N/2, 4-object는 N/4이므로 해상도 효과가 포함됨",
            "touching_definition": "인접 물체의 x방향 극점 한 쌍을 일치시킴. x구간 내부는 겹치지 않음",
            "physical_caveat": "합성 전체 표면 point cloud이며 실제 접촉 물리/가림/partial scan을 재현하지 않음",
            "coordinate_contract": "isolated_to_scene은 isolated_xyz에 적용. source_centers/scales로 원본 좌표 복원",
            "anchor_mask": "target 물체 전체의 대응점. positive part만의 mask가 아님",
            "all_target_limitation": "all 모드는 distractor가 없으므로 non-target 억제 성능을 주장할 수 없음",
            "checkpoint_exposure": "object split은 이번 scene 학습의 분리이며 baseline pretraining 미노출을 보장하지 않음",
            "sampled_gt_caveat": "작은 정답 부위가 표본에서 사라지면 AUC가 정의되지 않을 수 있어 별도 집계 필요",
        }


def collate_scenes(batch: list[dict]) -> dict:
    """K가 같은 sample만 묶는다. torch import도 이 함수에서만 수행한다."""
    import torch

    if not batch:
        raise ValueError("빈 batch")
    if len({b["n_objects"] for b in batch}) != 1:
        raise ValueError("한 batch 안의 K를 같게 구성하세요. K=2/4의 isolated point 수가 다릅니다.")
    tensor_keys = ("xyz", "heatmap", "target_mask", "object_index", "original_point_index",
                   "isolated_xyz", "isolated_heatmap", "target_objects", "isolated_to_scene",
                   "source_centers", "source_scales")
    output = {key: torch.from_numpy(np.stack([b[key] for b in batch])) for key in tensor_keys}
    output["texts"] = [b["text"] for b in batch]
    output["obj_index"] = None
    output["meta"] = [{key: value for key, value in b.items() if key not in tensor_keys} for b in batch]
    return output


def main():
    parser = argparse.ArgumentParser(description="LASO 합성 scene pilot의 CPU 검증 및 protocol 출력")
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--n-scenes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--target-mode", choices=("single", "multi", "all", "mixed"), default="mixed")
    parser.add_argument("--negative-policy", choices=("class_constraint", "explicit_only"), default="class_constraint")
    parser.add_argument("--overlap-policy", choices=("error", "drop"), default="error")
    parser.add_argument("--output", help="protocol JSON 저장 경로; 생략하면 표준 출력")
    args = parser.parse_args()
    dataset = LASOSceneDataset(args.root, split=args.split, n_scenes=args.n_scenes,
                               seed=args.seed, target_mode=args.target_mode,
                               negative_policy=args.negative_policy,
                               overlap_policy=args.overlap_policy)
    protocol = dataset.protocol()
    protocol["sample_manifest"] = [{key: item[key] for key in (
        "scene_id", "family_id", "object_ids", "affordance", "layout", "n_objects",
        "sampled_positive_points")} for item in dataset]
    payload = json.dumps(protocol, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()

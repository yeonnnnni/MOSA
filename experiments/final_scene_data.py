"""최종 Espresso snapshot 비교를 위한 LASO 합성 다중 물체 장면.

Train index는 공식 LASO setting별 annotation index와 일치한다. 각 원본 질문/GT
쌍을 정확히 한 장면의 유일한 target로 사용하며, 다른 category만 distractor로
선택한다. Object ID와 경계는 생성·GT·평가 metadata이고 모델 입력이 아니다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from espresso.data import LASO, laso_is_heldout
from experiments.scene_data import class_query

CONDITIONS = ((2, "apart"), (2, "touching"), (4, "apart"), (4, "touching"))


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _seed(*parts):
    encoded = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def model_input(item):
    """추론 입력 경계: source ID·경계·target·GT·물체 개수는 반환하지 않는다."""
    return {"xyz": item["xyz"], "text": item["text"]}


class FinalLASOSceneDataset:
    def __init__(self, root, split="train", setting="seen", seed=42, n_scenes=None,
                 n_points=2048, apart_gap=.75):
        if split not in ("train", "val") or setting not in ("seen", "unseen"):
            raise ValueError("split은 train/val, setting은 seen/unseen만 허용함")
        if n_points < 4 or n_points % 4 or not np.isfinite(apart_gap) or apart_gap <= 0:
            raise ValueError("n_points는 4의 양의 배수, apart_gap은 양수여야 함")
        self.root = Path(root).resolve()
        self.split, self.setting, self.seed = split, setting, int(seed)
        self.n_points, self.apart_gap = int(n_points), float(apart_gap)
        self.base = LASO(str(self.root), split, setting)
        self.anno, self.shape_ids = self.base.anno, self.base.shape_ids
        self.annotation_count = len(self.anno)
        if not self.annotation_count:
            raise ValueError("공식 LASO annotation이 비어 있음")
        self.n_scenes = self.annotation_count if n_scenes is None else int(n_scenes)
        if not 1 <= self.n_scenes <= self.annotation_count:
            raise ValueError("n_scenes는 1..공식 annotation 개수 범위여야 함")
        if split == "train" and self.n_scenes != self.annotation_count:
            raise ValueError("train은 공식 setting별 annotation 전체를 정확히 한 번 사용해야 함")
        if split == "val" and self.n_scenes < self.annotation_count:
            selected = np.random.default_rng(_seed(seed, split, "subset")).permutation(self.annotation_count)
            self.annotation_indices = np.sort(selected[:self.n_scenes])
        else:
            self.annotation_indices = np.arange(self.annotation_count, dtype=np.int64)
        # Test는 shape ID 중복 감사용으로만 연다. 좌표·질문·GT 평가에는 사용하지 않는다.
        ids = {}
        for name in ("train", "val", "test"):
            with (self.root / f"anno_{name}.pkl").open("rb") as stream:
                ids[name] = {str(row["shape_id"]) for row in pickle.load(stream)}
        self.split_id_overlaps = {f"{left}:{right}": len(ids[left] & ids[right])
            for left, right in (("train", "val"), ("train", "test"), ("val", "test"))}
        if any(self.split_id_overlaps.values()):
            raise ValueError(f"공식 split의 source shape ID가 겹침: {self.split_id_overlaps}")
        self.classes = {}
        for row in self.anno:
            sid, cls = str(row["shape_id"]), str(row["class"]).lower()
            if sid in self.classes and self.classes[sid] != cls:
                raise ValueError("동일 source shape ID에 다른 category가 있음")
            self.classes[sid] = cls
            if split == "train" and setting == "unseen" and laso_is_heldout(cls, row["affordance"]):
                raise AssertionError("공식 unseen train 제외 조합이 남아 있음")
            mask = np.asarray(row["mask"], dtype=np.float32)
            if mask.ndim != 1 or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError("기능 부위 GT는 유한한 [0,1] 점별 배열이어야 함")
        self._normalization = {}
        for sid in self.shape_ids:
            points = np.asarray(self.base.objects[sid], dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < self.n_points // 2 or not np.isfinite(points).all():
                raise ValueError(f"source point cloud 형식/최소 점 수 오류: {sid}")
            center = points.mean(axis=0)
            scale = float(np.linalg.norm(points - center, axis=1).max())
            if scale <= 0:
                raise ValueError(f"퇴화한 source point cloud: {sid}")
            self._normalization[sid] = center, scale
        for row in self.anno:
            if len(row["mask"]) != len(self.base.objects[str(row["shape_id"])]):
                raise ValueError("GT와 source 점 수가 다름")
        self._negatives = {cls: np.asarray([sid for sid in self.shape_ids if self.classes[sid] != cls])
                           for cls in sorted(set(self.classes.values()))}
        if any(len(pool) < 3 for pool in self._negatives.values()):
            raise ValueError("4개 물체 장면에는 target과 category가 다른 고유 shape가 최소 3개 필요함")
        self.data_sha256 = {name: _sha(self.root / name) for name in
            (f"anno_{split}.pkl", f"objects_{split}.pkl", "Affordance-Question.csv")}
        self.source_sha256 = {str(path.relative_to(ROOT)): _sha(path) for path in
            (Path(__file__).resolve(), ROOT / "experiments/scene_data.py", ROOT / "espresso/espresso/data.py")}
        self.scene_ids = [self.scene_id(index) for index in range(len(self))]
        self.scene_order_sha256 = hashlib.sha256("\n".join(self.scene_ids).encode()).hexdigest()

    def __len__(self):
        return self.n_scenes

    def _selection(self, index, n_objects=None, layout=None):
        if not 0 <= index < len(self):
            raise IndexError(index)
        default_k, default_layout = CONDITIONS[index % len(CONDITIONS)]
        k, layout = default_k if n_objects is None else int(n_objects), layout or default_layout
        if k not in (2, 4) or layout not in ("apart", "touching"):
            raise ValueError("장면 조건은 물체 2/4개와 apart/touching만 허용함")
        pair_index = int(self.annotation_indices[index])
        row = self.anno[pair_index]
        sid, cls, aff = str(row["shape_id"]), str(row["class"]).lower(), str(row["affordance"])
        # 동일 val seed에서는 seen/unseen의 후보·장면·순서가 같다.
        rng = np.random.default_rng(_seed(self.seed, self.split, pair_index, "objects"))
        pool = self._negatives[cls]
        distractors = pool[rng.choice(len(pool), 3, replace=False)].tolist()
        selected = [sid, *distractors][:k]
        order = np.random.default_rng(_seed(self.seed, self.split, pair_index, k, "order")).permutation(k)
        object_ids = [selected[int(position)] for position in order]
        targets = np.asarray([int(position) == 0 for position in order], dtype=bool)
        return row, pair_index, k, layout, object_ids, targets

    def scene_id(self, index, n_objects=None, layout=None):
        row, pair_index, k, layout, object_ids, _ = self._selection(index, n_objects, layout)
        record = dict(seed=self.seed, split=self.split, source_pair_index=pair_index, object_ids=object_ids,
                      target_class=row["class"], affordance=row["affordance"], n_objects=k,
                      layout=layout, n_points=self.n_points, apart_gap=self.apart_gap)
        key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:16]
        return f"laso-final-scene-{self.split}-{pair_index:06d}-{key}"

    def __getitem__(self, index):
        return self.get_scene(index)

    def get_scene(self, index, n_objects=None, layout=None):
        row, pair_index, k, layout, object_ids, targets = self._selection(index, n_objects, layout)
        per_object = self.n_points // k
        isolated, masks, original_indices, centers, scales = [], [], [], [], []
        for object_id, is_target in zip(object_ids, targets):
            points = np.asarray(self.base.objects[object_id], dtype=np.float32)
            rng = np.random.default_rng(_seed(self.seed, self.split, pair_index, object_id, "points"))
            selected = rng.permutation(len(points))[:self.n_points // 2][:per_object]
            center, scale = self._normalization[object_id]
            isolated.append((points[selected] - center) / scale)
            masks.append(np.asarray(row["mask"], dtype=np.float32)[selected] if is_target
                         else np.zeros(per_object, dtype=np.float32))
            original_indices.append(selected)
            centers.append(center)
            scales.append(scale)
        isolated = np.asarray(isolated, dtype=np.float32)
        placed, translations, witnesses = [], [], []
        for object_index, points in enumerate(isolated):
            points64 = points.astype(np.float64)
            translation = np.zeros(3)
            if object_index:
                right = int(np.argmax(placed[-1][:, 0]))
                left = int(np.argmin(points64[:, 0]))
                translation = placed[-1][right] - points64[left]
                translation[0] += self.apart_gap if layout == "apart" else 0.0
                witnesses.append(((object_index - 1) * per_object + right, object_index * per_object + left))
            placed.append(points64 + translation)
            translations.append(translation)
        xyz64 = np.concatenate(placed)
        scene_center = xyz64.mean(axis=0)
        xyz = (xyz64 - scene_center).astype(np.float32)
        transforms = np.tile(np.eye(4), (k, 1, 1))
        transforms[:, :3, 3] = np.asarray(translations) - scene_center
        object_index = np.repeat(np.arange(k, dtype=np.int64), per_object)
        target_mask = targets[object_index]
        grouped = xyz.reshape(k, per_object, 3).astype(np.float64)
        low, high = grouped.min(axis=1), grouped.max(axis=1)
        contact_distances = [float(np.linalg.norm(xyz[a].astype(np.float64) - xyz[b])) for a, b in witnesses]
        x_gaps = [float(low[j, 0] - high[i, 0]) for i in range(k) for j in range(i + 1, k)]
        volumes = np.prod(np.maximum(high - low, 0), axis=1)
        overlap_volumes = [float(np.prod(np.maximum(np.minimum(high[i], high[j]) - np.maximum(low[i], low[j]), 0)))
                           for i in range(k) for j in range(i + 1, k)]
        geometry = dict(contact_kind="point_contact" if layout == "touching" else "positive_gap",
                        contact_witness_distances=contact_distances, contact_witness_indices=[list(x) for x in witnesses],
                        contact_tolerance=1e-6, true_point_contact=bool(max(contact_distances) <= 1e-6),
                        minimum_inter_object_distance_bounds=[max(0., min(x_gaps)), min(contact_distances)],
                        minimum_gap_definition="x분리 하한과 실제 인접 극점 거리 상한; touching은 실제 점 접촉을 검증",
                        bbox_overlap_fraction=sum(overlap_volumes) / max(float(volumes.sum()), 1e-12),
                        bbox_near_only=False, physical_interpenetration_fraction=None,
                        overlap_definition="AABB 겹침 부피/물체 AABB 부피 합; 실제 물체 내부 겹침 비율은 point cloud만으로 미평가",
                        simulated_occlusion=False)
        if layout == "touching" and not geometry["true_point_contact"]:
            raise AssertionError("touching 장면에 실제 극점 접촉이 없음")
        if layout == "apart" and min(x_gaps) < self.apart_gap - 1e-5:
            raise AssertionError("apart 장면의 양의 분리 간격이 유지되지 않음")
        heatmap = np.concatenate(masks).astype(np.float32)
        original_gt = np.asarray(row["mask"], dtype=np.float32)
        sampled_gt = heatmap[target_mask]
        gt_sampling = dict(original_point_count=len(original_gt), sampled_target_point_count=len(sampled_gt),
                           original_max=float(original_gt.max()), sampled_max=float(sampled_gt.max()),
                           original_sum=float(original_gt.sum()), sampled_sum=float(sampled_gt.sum()),
                           threshold_rule="score > threshold", thresholds={})
        for threshold in (0.0, 0.1, 0.5):
            original_count, sampled_count = int((original_gt > threshold).sum()), int((sampled_gt > threshold).sum())
            gt_sampling["thresholds"][str(threshold)] = dict(original_positive_count=original_count,
                sampled_positive_count=sampled_count, original_empty=original_count == 0,
                sampled_empty=sampled_count == 0, lost_all_positive=original_count > 0 and sampled_count == 0)
        return dict(xyz=xyz, heatmap=heatmap,
                    text=class_query(str(row["class"]).lower(), row["affordance"]),
                    heldout=laso_is_heldout(row["class"], row["affordance"]), object_index=object_index,
                    target_mask=target_mask, scene_id=self.scene_id(index, k, layout),
                    source_pair_index=pair_index, source_shape_id=str(row["shape_id"]),
                    n_objects=k, layout=layout, object_ids=object_ids,
                    object_classes=[self.classes[sid] for sid in object_ids], target_objects=targets,
                    target_class=str(row["class"]).lower(), affordance=row["affordance"],
                    original_point_index=np.concatenate(original_indices).astype(np.int64),
                    isolated_xyz=isolated, isolated_to_scene=transforms,
                    source_centers=np.asarray(centers, dtype=np.float32), source_scales=np.asarray(scales),
                    family_id=f"{self.split}-{pair_index:06d}", geometry=geometry, gt_sampling=gt_sampling)

    @staticmethod
    def model_input(item):
        return model_input(item)

    def protocol(self):
        return dict(name="최종 snapshot LASO category 제약 합성 장면", split=self.split, setting=self.setting,
                    seed=self.seed, n_scenes=len(self), n_points=self.n_points, apart_gap=self.apart_gap,
                    source_annotation_count=self.annotation_count, source_pair_indices=self.annotation_indices.tolist(),
                    source_pairs_sha256=hashlib.sha256(json.dumps([(str(row["shape_id"]), row["class"], row["affordance"])
                                            for row in self.anno], separators=(",", ":")).encode()).hexdigest(),
                    scene_order_sha256=self.scene_order_sha256, data_sha256=self.data_sha256,
                    source_sha256=self.source_sha256, split_id_overlaps=self.split_id_overlaps,
                    train_coverage="공식 setting별 annotation index마다 유일한 target 1개; train subset/복제 없음",
                    annotation_filter="공식 LASO(root,split,setting)의 필터와 순서를 그대로 사용",
                    distractor_policy="같은 split·setting에서 허용된 shape만 사용; target과 category가 다른 3개 후보를 교체 없이 선택",
                    unseen_policy="train의 heldout class-affordance target 제외; 허용 annotation에 나타난 geometry만 distractor로 사용; distractor GT는 명사 제약으로 0",
                    heldout_gt_used_in_training=False, teacher_used=False, anchor_used=False,
                    target_mode="single", conditions=[list(item) for item in CONDITIONS],
                    model_inputs=["xyz", "text"], instance_metadata_use="합성·GT 대응·진단 평가만 사용; 모델 입력에 instance/target/물체 개수 제공 없음",
                    query_policy="category-qualified affordance template; 같은 category의 distractor를 두지 않음",
                    point_sampling="GT와 독립적인 교체 없는 균등 순열; 2/4물체당 각각 N/2,N/4점",
                    gt_sampling_audit="gt_sampling에 원본/샘플 GT의 >0, >0.1, >0.5 양성 점 수와 전체 소실 여부 기록; GT를 보고 점을 재선택하지 않음",
                    touch_policy="x극점을 정렬하여 실제 점 접촉; AABB 근접만으로 touching을 정의하지 않음",
                    physical_caveat="전체 표면의 합성 배치이며 실제 가림·충돌·사용 가능성 변화는 시뮬레이션하지 않음",
                    test_policy="test annotation은 shape ID 중복 감사에만 사용; test 점군/질문/지표는 읽거나 계산하지 않음")


def collate_final_scenes(items):
    """공통 장면 tensor를 묶으며 GT/instance는 감독·평가 키로 별도 보관한다."""
    import torch
    tensor_names = ("xyz", "heatmap", "object_index", "target_mask")
    result = {name: torch.from_numpy(np.stack([item[name] for item in items])) for name in tensor_names}
    result.update(texts=[item["text"] for item in items], heldout=torch.tensor([item["heldout"] for item in items]),
                  source_pair_index=torch.tensor([item["source_pair_index"] for item in items]),
                  scene_ids=[item["scene_id"] for item in items],
                  metadata=[{key: value for key, value in item.items() if key not in tensor_names} for item in items])
    return result

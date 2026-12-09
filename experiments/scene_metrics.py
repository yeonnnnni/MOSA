"""장면 단위 affordance 평가. 모든 비율은 0~1 단위이며 GPU를 사용하지 않는다.

sample_metrics의 object_ids에는 dataset의 object_index[N]를 넘긴다.
target_mask는 정답 부위가 아니라 정답 물체 전체의 점을 표시한다.
집계는 점을 합쳐 계산하지 않고 각 scene-query 샘플 지표의 산술평균을 낸다.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from sklearn.metrics import roc_auc_score


METRICS = (
    "target_auc", "scene_auc", "scene_aiou", "scene_mae", "target_mae",
    "non_target_point_positive_rate", "non_target_object_any_positive_rate",
    "isolated_target_auc", "target_auc_drop",
)
DEFAULT_GROUP_KEYS = ("method", "n_objects", "layout")


def _vector(value, name, dtype=None):
    array = np.asarray(value, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name}: expected a one-dimensional array, got {array.shape}")
    return array


def _finite_scalar(value):
    return value is not None and isinstance(value, (int, float, np.number)) and math.isfinite(float(value))


def _auc(pred, positive):
    if len(positive) == 0 or not positive.any() or positive.all():
        return float("nan")
    return float(roc_auc_score(positive, pred))


def sample_metrics(pred, gt, object_ids, target_mask, *, positive_threshold=0.5):
    """단일 scene-query의 scalar 지표를 반환한다.

    AUC는 GT >= 0.5를 양성으로 사용한다. aIoU는 LASO 재구현과 같이
    0~1 사이 20개 threshold에서 pred >= threshold의 IoU를 평균한다.
    GT가 비어 있으면 aIoU/AUC, GT가 모두 양성이면 AUC를 NaN으로 둔다.
    비표적이 없으면 비표적 지표를 NaN으로 두고 유효 수는 0으로 기록한다.
    target_mask는 물체별로 일정해야 하며 비표적 GT는 0이어야 한다.
    """
    pred = _vector(pred, "pred", np.float64)
    gt = _vector(gt, "gt", np.float64)
    objects = _vector(object_ids, "object_ids")
    target = _vector(target_mask, "target_mask", bool)
    if not len(pred) or not (len(pred) == len(gt) == len(objects) == len(target)):
        raise ValueError("pred, gt, object_ids, target_mask must have the same non-zero length")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("pred and gt must contain finite values")
    if ((pred < 0) | (pred > 1)).any() or ((gt < 0) | (gt > 1)).any():
        raise ValueError("pred and gt must be scores in [0, 1], not logits")
    if not 0 <= positive_threshold <= 1:
        raise ValueError("positive_threshold must be in [0, 1]")
    unique_objects = np.unique(objects)
    for object_id in unique_objects:
        membership = target[objects == object_id]
        if membership.any() and not membership.all():
            raise ValueError("target_mask must select whole objects, not only positive parts")
    if (gt[~target] != 0).any():
        raise ValueError("non-target objects must have zero ground truth")

    positive = gt >= 0.5
    n_positive = int(positive.sum())
    non_target = ~target
    negative_objects = np.unique(objects[non_target])
    painted = pred > positive_threshold
    object_painted = [bool(painted[objects == object_id].any()) for object_id in negative_objects]
    if n_positive:
        thresholds = np.linspace(0.0, 1.0, 20)
        masks = pred[None, :] >= thresholds[:, None]
        ious = (masks & positive).sum(axis=1) / (masks | positive).sum(axis=1)
        scene_aiou = float(ious.mean())
    else:
        scene_aiou = float("nan")
    values = {
        "target_auc": _auc(pred[target], positive[target]),
        "scene_auc": _auc(pred, positive),
        "scene_aiou": scene_aiou,
        "scene_mae": float(np.abs(pred - gt).mean()),
        "target_mae": float(np.abs(pred[target] - gt[target]).mean()) if target.any() else float("nan"),
        "non_target_point_positive_rate": float(painted[non_target].mean()) if non_target.any() else float("nan"),
        "non_target_object_any_positive_rate": float(np.mean(object_painted)) if object_painted else float("nan"),
    }
    result = dict(values)
    result.update({f"{key}_n_valid": int(math.isfinite(value)) for key, value in values.items()})
    result.update({
        "n_points": int(len(pred)),
        "n_objects": int(len(unique_objects)),
        "n_target_points": int(target.sum()),
        "n_non_target_points": int(non_target.sum()),
        "n_target_objects": int(len(np.unique(objects[target]))),
        "n_non_target_objects": int(len(negative_objects)),
        "n_gt_positive": n_positive,
        "n_gt_negative": int(len(gt) - n_positive),
        "n_target_gt_positive": int(positive[target].sum()),
        "n_target_gt_negative": int((~positive[target]).sum()),
        "gt_empty": int(n_positive == 0),
        "gt_all_positive": int(n_positive == len(gt)),
        "target_gt_empty": int(not positive[target].any()),
        "target_gt_all_positive": int(target.any() and positive[target].all()),
        "positive_threshold": float(positive_threshold),
    })
    return result


def _with_drop(record):
    """동일 점들로 평가한 isolated 기준이 있을 때만 하락을 계산한다."""
    output = dict(record)
    isolated = output.get("isolated_target_auc")
    scene = output.get("target_auc")
    if _finite_scalar(isolated) and _finite_scalar(scene):
        output["target_auc_drop"] = float(isolated) - float(scene)
    return output


def _mean_and_count(records, metric):
    values = np.array([float(row[metric]) for row in records if _finite_scalar(row.get(metric))])
    return {
        metric: float(values.mean()) if len(values) else None,
        f"{metric}_n_valid": int(len(values)),
        f"{metric}_std": float(values.std(ddof=1)) if len(values) > 1 else None,
    }


def summarize_records(records, group_keys=DEFAULT_GROUP_KEYS):
    """방법·물체 수·배치별 sample mean과 지표별 유효 샘플 수를 반환한다.

    입력은 scalar metric와 method/sample_id/n_objects/layout을 가진 dict 목록이다.
    정의되지 않은 값은 출력 JSON에서 null로 저장할 수 있도록 None으로 바꾼다.
    """
    groups = defaultdict(list)
    for raw in records:
        row = _with_drop(raw)
        missing = [key for key in group_keys if key not in row]
        if missing:
            raise ValueError(f"missing grouping metadata: {missing}")
        groups[tuple(row[key] for key in group_keys)].append(row)
    result = []
    for keys, rows in sorted(groups.items(), key=lambda pair: tuple(map(str, pair[0]))):
        summary = dict(zip(group_keys, keys))
        summary["n_samples"] = len(rows)
        for metric in METRICS:
            summary.update(_mean_and_count(rows, metric))
        for field in ("gt_empty", "gt_all_positive", "target_gt_empty", "target_gt_all_positive"):
            summary[f"n_{field}"] = sum(int(row.get(field, 0)) for row in rows)
        result.append(summary)
    return result


def paired_comparisons(records, methods=("B0", "B1", "M1"), group_keys=("n_objects", "layout")):
    """동일 sample_id의 방법 차이를 계산한다. delta는 later - earlier이다.

    모든 지표에 같은 해석을 강제하지 않는다. AUC는 양의 delta가 개선,
    MAE·과예측률·target_auc_drop은 음의 delta가 개선이다.
    입력에 같은 방법·조건·sample_id가 중복되면 조용히 덮어쓰지 않고 실패한다.
    """
    groups = defaultdict(dict)
    for raw in records:
        row = _with_drop(raw)
        for field in (*group_keys, "sample_id", "method"):
            if field not in row:
                raise ValueError(f"missing paired metadata: {field}")
        group = tuple(row[key] for key in group_keys)
        key = (str(row["sample_id"]), row["method"])
        if key in groups[group]:
            raise ValueError(f"duplicate record for {group}, {key}")
        groups[group][key] = row
    output = []
    for group, rows in sorted(groups.items(), key=lambda pair: tuple(map(str, pair[0]))):
        for earlier, later in combinations(methods, 2):
            earlier_ids = {sample_id for sample_id, method in rows if method == earlier}
            later_ids = {sample_id for sample_id, method in rows if method == later}
            shared_ids = sorted(earlier_ids & later_ids)
            if not shared_ids:
                continue
            item = dict(zip(group_keys, group))
            item.update({"reference": earlier, "method": later, "n_pairs": len(shared_ids),
                         "n_reference_only": len(earlier_ids - later_ids),
                         "n_method_only": len(later_ids - earlier_ids)})
            for metric in METRICS:
                deltas = [float(rows[(sid, later)][metric]) - float(rows[(sid, earlier)][metric])
                          for sid in shared_ids
                          if _finite_scalar(rows[(sid, earlier)].get(metric))
                          and _finite_scalar(rows[(sid, later)].get(metric))]
                item[f"{metric}_delta"] = float(np.mean(deltas)) if deltas else None
                item[f"{metric}_n_pairs"] = len(deltas)
            output.append(item)
    return output


def json_safe(value):
    """numpy scalar와 NaN을 표준 JSON으로 저장 가능한 값으로 바꾼다."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

"""같은 LASO 장면에서 직접 예측과 물체 분할 후 예측을 비교한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .scene_metrics import json_safe, sample_metrics, summarize_records


METHODS = ("whole", "gt_split", "learned_split")
PARTITION_FIELDS = ("layout", "n_objects", "target_mode")
COVERAGE = "multi_target_all_have_gt_hit"
BOOTSTRAP_METRICS = ("scene_aiou", "scene_auc", "target_auc", "non_target_point_positive_rate", COVERAGE)


def multi_target_hit(prediction, gt, object_index, target_mask):
    """복수 정답 물체 각각에서 점수 >0.5인 정답 점이 한 개 이상인지 확인한다."""
    targets = np.unique(object_index[target_mask])
    if len(targets) < 2:
        return False, None
    positive = gt >= 0.5
    members = [positive & (object_index == target) for target in targets]
    if not all(points.any() for points in members):
        return True, None
    return True, float(all((prediction[points] > 0.5).any() for points in members))


def evaluate(cache, predictions):
    indices = np.asarray(predictions["scene_indices"])
    items = cache["items"]
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices):
        raise ValueError("scene_indices는 비어 있지 않은 일차원 정수 배열이어야 합니다.")
    if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= len(items):
        raise ValueError("scene_indices에 중복되거나 장면 캐시 범위를 벗어난 값이 있습니다.")
    expected = (len(indices), cache["gt"].shape[1])
    method_arrays = {method: np.asarray(predictions[method]) for method in METHODS}
    if any(array.shape != expected for array in method_arrays.values()):
        raise ValueError(f"예측 배열은 모두 {expected} 크기여야 합니다.")

    records = []
    per_case = []
    for row_index, scene_index in enumerate(indices.tolist()):
        item = items[scene_index]
        gt = np.asarray(cache["gt"][scene_index])
        object_index = np.asarray(item["object_index"])
        target_mask = np.asarray(cache["target_mask"][scene_index], dtype=bool)
        metadata = {
            "scene_index": scene_index,
            "sample_id": item["scene_id"],
            "family_id": item["family_id"],
            "layout": item["layout"],
            "n_objects": item["n_objects"],
            "target_mode": item["target_mode"],
        }
        case = {**metadata, "methods": {}}
        for method, array in method_arrays.items():
            prediction = array[row_index]
            scores = sample_metrics(prediction, gt, object_index, target_mask)
            is_multi, hit = multi_target_hit(prediction, gt, object_index, target_mask)
            scores.update(is_multi_target=is_multi)
            scores[COVERAGE] = hit
            records.append({**metadata, "method": method, **scores})
            case["methods"][method] = {
                key: scores[key]
                for key in ("scene_aiou", "scene_auc", "target_auc", "non_target_point_positive_rate", COVERAGE)
            }
        case["n_gt_positive"] = scores["n_gt_positive"]
        case["n_target_objects"] = scores["n_target_objects"]
        per_case.append(case)
    return records, per_case


def summarize_methods(records):
    summaries = {row["method"]: row for row in summarize_records(records, group_keys=("method",))}
    by_method = defaultdict(list)
    for row in records:
        by_method[row["method"]].append(row)
    for method, method_rows in by_method.items():
        hits = [row[COVERAGE] for row in method_rows if row[COVERAGE] is not None]
        summary = summaries[method]
        summary["n_families"] = len({row["family_id"] for row in method_rows})
        summary["n_multi_target"] = sum(row["is_multi_target"] for row in method_rows)
        summary[COVERAGE] = float(np.mean(hits)) if hits else None
        summary[f"{COVERAGE}_n_valid"] = len(hits)
        summary[f"{COVERAGE}_n_hits"] = int(sum(hits))
    return summaries


def summarize_partitions(records, fields):
    buckets = defaultdict(list)
    for row in records:
        key = tuple(row[field] for field in fields)
        buckets[key].append(row)
    return [
        dict(zip(fields, key)) | {"methods": summarize_methods(group)}
        for key, group in sorted(buckets.items())
    ]


def paired_intervals(per_case, n_bootstrap, seed):
    """같은 family의 장면을 함께 재추출한 paired 차이의 95% 구간을 계산한다."""
    rows = []
    rng = np.random.default_rng(seed)
    for reference, method in combinations(METHODS, 2):
        for metric in BOOTSTRAP_METRICS:
            by_family = defaultdict(list)
            for case in per_case:
                old = case["methods"][reference][metric]
                new = case["methods"][method][metric]
                if old is not None and new is not None and np.isfinite(old) and np.isfinite(new):
                    by_family[case["family_id"]].append(new - old)
            counts = np.asarray([len(values) for values in by_family.values()])
            sums = np.asarray([sum(values) for values in by_family.values()])
            interval = None
            if len(sums) > 1:
                draws = rng.integers(len(sums), size=(n_bootstrap, len(sums)))
                estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
                interval = np.quantile(estimates, (0.025, 0.975)).tolist()
            rows.append({
                "reference": reference,
                "method": method,
                "metric": metric,
                "delta": float(sums.sum() / counts.sum()) if len(sums) else None,
                "ci95": interval,
                "n_pairs": int(counts.sum()),
                "n_families": len(sums),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("runs/object_first_laso/predictions_test.npz"))
    parser.add_argument("--scene-cache", type=Path,
                        default=Path("runs/architecture_overnight/cache/test_clean.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/object_first_laso/metrics_test.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap은 1 이상이어야 합니다.")

    cache = torch.load(args.scene_cache, map_location="cpu", weights_only=False, mmap=True)
    with np.load(args.predictions, allow_pickle=False) as predictions:
        records, per_case = evaluate(cache, predictions)
    scene_indices = [case["scene_index"] for case in per_case]
    result = {
        "predictions": str(args.predictions),
        "scene_cache": str(args.scene_cache),
        "n_scenes": len(per_case),
        "n_scene_cache": len(cache["items"]),
        "n_gt_positive_scenes": sum(case["n_gt_positive"] > 0 for case in per_case),
        "n_families": len({case["family_id"] for case in per_case}),
        "scene_indices": scene_indices,
        "metric_protocol": {
            "units": "지표는 0–1 비율이며 차이는 method에서 reference를 뺀 값",
            "aggregation": "유효한 장면별 지표의 산술평균",
            "gt_positive": "GT >= 0.5",
            "point_hit": "prediction > 0.5",
            COVERAGE: "복수의 정답 물체 모두에 GT 양성점이 있을 때, 각 정답 물체에서 양성점 하나 이상을 찾은 비율",
        },
        "overall": summarize_methods(records),
        "by_layout_and_n_objects": summarize_partitions(records, ("layout", "n_objects")),
        "bootstrap": {
            "n_draws": args.bootstrap,
            "seed": args.seed,
            "unit": "family_id",
            "comparisons": paired_intervals(per_case, args.bootstrap, args.seed),
        },
        "per_case": per_case,
    }
    for field in PARTITION_FIELDS:
        result[f"by_{field}"] = summarize_partitions(records, (field,))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial.json")
    partial.write_text(json.dumps(json_safe(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    partial.replace(args.out)
    print(f"{len(per_case)}개 장면의 지표 저장: {args.out}")


if __name__ == "__main__":
    main()

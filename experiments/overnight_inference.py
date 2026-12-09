"""공식 LASO val에서 원본 입력·전체 PCA·4방향 yaw TTA를 비교한다.

학습이나 test 선택에 사용하지 않는 별도 validation 진단이다. GPU 실행은 주 실행자가
독점적으로 조정한다. 각 형상의 PartField feature를 한 번 계산해 모든 질문과 모델에
공유하며, 종료 기한에 도달하면 완료한 조건만 기록한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from espresso.data import LASO
from espresso.metrics import batch_metrics, summarize
from .geometry_robustness import pca_diagnostics, transform_points
from .overnight_cache import _identity, check_gpu, load_base
from .overnight_train import SingleData, atomic_json, load_selection, ranked
from .run_pilot import ROOT, install_text_cache


CONDITIONS = ("clean", "rotate_z90", "rotate_x90", "anisotropic_xz")
YAW = ("clean", "rotate_z90", "rotate_z180", "rotate_z270")
PCA = {"clean": "pca_canonical", "rotate_z90": "pca_rotate_z90",
       "rotate_x90": "pca_rotate_x90", "anisotropic_xz": "pca_anisotropic_xz"}


class InferenceDeadline(Exception):
    pass


def check_deadline(deadline):
    if time.time() >= deadline:
        raise InferenceDeadline("정해진 추론 종료 시각에 도달했습니다.")


def yaw_variant(condition, quarter_turn):
    """z90 조건과 clean의 TTA가 같은 네 입력 집합을 정확히 참조한다."""
    if condition in ("clean", "rotate_z90"):
        return YAW[(quarter_turn + int(condition == "rotate_z90")) % 4]
    return condition if quarter_turn == 0 else f"{condition}__{YAW[quarter_turn]}"


def comparison_views():
    return {
        "ordinary": {condition: [condition] for condition in CONDITIONS},
        "whole_cloud_pca": {condition: [PCA[condition]] for condition in CONDITIONS},
        "yaw_tta4": {condition: [yaw_variant(condition, k) for k in range(4)] for condition in CONDITIONS},
    }


def variant_points(xyz, variant):
    """입력 교란 뒤 yaw 회전을 적용하며, 점 순서·float32를 보존한다."""
    if variant == "clean":
        return np.asarray(xyz, dtype=np.float32).copy()
    before, separator, yaw = variant.partition("__")
    moved = transform_points(xyz, before)
    return (transform_points(moved, yaw) if separator else moved).astype(np.float32, copy=False)


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_features(dataset, run, variant):
    directory = run / "features" / f"val_{variant}"
    metadata, array = directory / "complete.json", directory / "features.npy"
    if not metadata.is_file() or not array.is_file():
        return None
    if json.loads(metadata.read_text()) != _identity(dataset, variant):
        print(f"cache 식별자 불일치로 온라인 계산: {variant}", flush=True)
        return None
    features = np.load(array, mmap_mode="r")
    if features.shape != (len(dataset.shape_ids), 2048, 448) or features.dtype != np.float16:
        raise ValueError(f"기존 feature cache의 크기 또는 dtype이 잘못되었습니다: {array}")
    return features


@torch.no_grad()
def infer_variant(base, models, source, variant, run, deadline, shape_batch=4, query_batch=24):
    """완료한 variant만 반환한다. 부분 예측은 scalar 지표로 집계하지 않는다."""
    cached = _existing_features(source.dataset, run, variant)
    by_shape = [[] for _ in source.dataset.shape_ids]
    for index, shape in enumerate(source.ids):
        by_shape[int(shape)].append(index)
    predictions = {name: np.full(source.gt.shape, np.nan, dtype=np.float32) for name in models}
    for start in range(0, len(by_shape), shape_batch):
        check_deadline(deadline)
        stop = min(start + shape_batch, len(by_shape))
        xyz = np.stack([variant_points(points, variant) for points in source.xyz[start:stop]])
        cloud = torch.from_numpy(xyz).cuda()
        if cached is None:
            # 기존 cache와 똑같이 float16으로 반올림한 뒤 decoder에 float32로 전달한다.
            features = base.vision(cloud).half().float()
        else:
            features = torch.from_numpy(np.array(cached[start:stop], copy=True)).cuda().float()
        indices = np.array([i for rows in by_shape[start:stop] for i in rows], dtype=np.int64)
        local_shapes = source.ids[indices] - start
        for label, model in models.items():
            model.eval()
            for query_start in range(0, len(indices), query_batch):
                check_deadline(deadline)
                selected = indices[query_start:query_start + query_batch]
                local = torch.from_numpy(local_shapes[query_start:query_start + query_batch]).cuda()
                texts = [source.texts[i] for i in selected]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(cloud.index_select(0, local), texts,
                                   point_feat=features.index_select(0, local))
                predictions[label][selected] = output.float().sigmoid().cpu().numpy()
        if start % (shape_batch * 25) == 0 or stop == len(by_shape):
            print(json.dumps({"stage": "inference", "variant": variant,
                              "shapes": stop, "total_shapes": len(by_shape),
                              "existing_feature_cache": cached is not None}), flush=True)
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise ValueError(f"예측 누락 또는 nonfinite 출력: {variant}")
    return predictions


def summarize_views(predictions, gt, previous=None):
    output = previous if previous is not None else {name: {} for name in predictions}
    for name, variants in predictions.items():
        output.setdefault(name, {})
        for strategy, comparisons in comparison_views().items():
            output[name].setdefault(strategy, {})
            for condition, inputs in comparisons.items():
                if condition in output[name][strategy]:
                    continue
                if not all(key in variants for key in inputs):
                    continue
                # 정렬 후 합산해 clean/z90의 같은 yaw 집합에서 부동소수점 합산 순서도 맞춘다.
                pred = np.mean([variants[key] for key in sorted(inputs)], axis=0, dtype=np.float64).astype(np.float32)
                per_pair = batch_metrics(pred, gt)
                metrics = summarize(per_pair)
                metrics["n_valid"] = {key: int(np.isfinite(per_pair[:, i]).sum())
                                      for i, key in enumerate(("aIoU", "AUC", "SIM", "MAE"))}
                metrics["prediction_variants"] = inputs
                output[name][strategy][condition] = metrics
        ordinary = output[name]["ordinary"]
        for strategy in ("whole_cloud_pca", "yaw_tta4"):
            for condition, metrics in output[name][strategy].items():
                if condition in ordinary:
                    metrics["delta_vs_same_model_ordinary_pp"] = {
                        key: metrics[key] - ordinary[condition][key] for key in ("aIoU", "AUC", "SIM")}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/architecture_overnight")
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--deadline", required=True, help="시간대가 포함된 ISO 종료 시각")
    parser.add_argument("--max-minutes", type=float, default=12.)
    parser.add_argument("--shape-batch", type=int, default=4)
    parser.add_argument("--query-batch", type=int, default=24)
    args = parser.parse_args()
    until = datetime.fromisoformat(args.deadline)
    if until.tzinfo is None or args.max_minutes <= 0 or min(args.shape_batch, args.query_batch) <= 0:
        parser.error("시간대가 있는 deadline과 양수의 시간·batch 크기가 필요합니다.")
    started = time.time()
    deadline = min(until.timestamp(), started + args.max_minutes * 60)
    check_deadline(deadline)
    check_gpu()
    torch.manual_seed(20261202)
    run = ROOT / args.run
    run.mkdir(parents=True, exist_ok=True)
    output_file = run / "val_inference_robustness.json"
    predictions_dir = run / "inference_val"
    predictions_dir.mkdir(exist_ok=True)
    dataset = LASO(str(ROOT / "data/LASO_dataset"), "val", "seen")
    dataset.cache_data_root = str(ROOT / "data/LASO_dataset")
    source = SingleData(dataset)
    if len(source.ids) != 1215 or len(dataset.shape_ids) != 516:
        raise ValueError("공식 LASO val 전체 1215 pair / 516 shape와 다릅니다.")
    base = load_base().requires_grad_(False).eval()
    install_text_cache(base, source.texts)
    models = {"original": base}
    ranking_file = run / "validation_ranking.json"
    winner = None
    if ranking_file.is_file():
        rows = ranked(json.loads(ranking_file.read_text()))
        if rows:
            winner = dict(rows[0])
            checkpoint = Path(winner["checkpoint"])
            before = _file_sha(checkpoint)
            models["validation_winner"] = load_selection(base, winner).requires_grad_(False).eval()
            if _file_sha(checkpoint) != before:
                raise RuntimeError("winner checkpoint가 로딩 중 변경되었습니다. 순차 실행으로 재시도해야 합니다.")
            winner["checkpoint_sha256_at_snapshot"] = before
    pca = [pca_diagnostics(points) for points in source.xyz]
    payload = {
        "validation_only": True, "split": "val", "n_pairs": len(source.ids),
        "n_shapes": len(dataset.shape_ids), "winner_snapshot": winner,
        "winner_selection": "실행 시작 시 validation_ranking의 eligible 우선·objective 내림차순 1위",
        "started_at": datetime.fromtimestamp(started).astimezone().isoformat(),
        "deadline": datetime.fromtimestamp(deadline).astimezone().isoformat(),
        "geometry_source_sha256": _file_sha(Path(__file__).with_name("geometry_robustness.py")),
        "shapes_sha256": hashlib.sha256("\n".join(dataset.shape_ids).encode()).hexdigest(),
        "texts_sha256": hashlib.sha256("\n".join(source.texts).encode()).hexdigest(),
        "units": "aIoU/AUC/SIM은 %, 차이는 %p, MAE는 0~1",
        "pca": {"degenerate_axis_shapes": sum(row["degenerate_axes"] for row in pca),
                "rank_deficient_shapes": sum(row["rank_deficient"] for row in pca),
                "uses": "전체 입력 xyz만 사용; GT·class·instance를 canonicalization에 사용하지 않음",
                "caveat": "반복 고유값·대칭·퇴화에서 정확한 회전 등가성을 보장하지 않음"},
        "tta": "입력 교란 후 yaw 0/90/180/270도 sigmoid 확률 평균; 점 순서 유지; clean과 z90은 같은 입력 집합",
        "scope": "고정 checkpoint의 validation 진단이며 독립 test 성능 또는 신규 winner 선정 근거가 아님",
        "completed_variants": [], "complete": False, "models": {},
    }
    predictions = {name: {} for name in models}
    views = comparison_views()
    variants = list(dict.fromkeys(key for strategy in views.values() for keys in strategy.values() for key in keys))
    payload["requested_variants"] = variants
    atomic_json(output_file, payload)
    for variant in variants:
        try:
            values = infer_variant(base, models, source, variant, run, deadline,
                                   args.shape_batch, args.query_batch)
        except InferenceDeadline:
            payload["stop_reason"] = "deadline; 부분 variant는 지표에서 제외"
            break
        for name, value in values.items():
            predictions[name][variant] = value
        # 예측은 이번 snapshot으로 모두 덮어쓴다. 이전 실행의 부분 결과를 재사용하지 않는다.
        np.savez_compressed(predictions_dir / f"{variant}.npz", **values)
        payload["completed_variants"].append(variant)
        payload["models"] = summarize_views(predictions, source.gt, payload["models"])
        payload["elapsed_seconds"] = time.time() - started
        atomic_json(output_file, payload)
    else:
        payload["complete"] = True
        payload["stop_reason"] = "all_variants_complete"
    payload["elapsed_seconds"] = time.time() - started
    payload["finished_at"] = datetime.now().astimezone().isoformat()
    atomic_json(output_file, payload)
    print(json.dumps({"output": str(output_file), "complete": payload["complete"],
                      "completed_variants": len(payload["completed_variants"]),
                      "requested_variants": len(variants), "elapsed_seconds": payload["elapsed_seconds"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""고정 checkpoint를 물체 수·배치 paired manifest에서 평가한다.

GT/물체 경계는 forward 후 진단에만 사용한다. 부분 실행은 full_evaluation=False로
기록하며, 이 코드에서 학습하거나 Test로 checkpoint를 선택하지 않는다.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import resolve_source_checkpoint
from experiments.evaluate_scene_v3_test import atomic_json, atomic_npz, digest, now

LOADERS = {
    "frozen_partfield_text_decoder_v1": "experiments.train_scene_v3_frozen",
    "frozen_partfield_local_ablation_v1": "experiments.train_scene_v3_ablation",
    "frozen_partfield_scene_subset_ablation_v3": "experiments.train_scene_subset_ablation_v3",
}
DIAGNOSTICS = (
    "distractor_active_fraction", "target_affordance_recall",
    "target_affordance_precision", "target_active_fraction",
    "distractor_prediction_share", "distractor_probability_mass_share",
    "target_mean_probability", "distractor_mean_probability",
)


def checkpoint_info(path, setting, expected_sha=None):
    import torch
    path = Path(path).resolve()
    sha = digest(path)
    if expected_sha is not None and sha != expected_sha.lower():
        raise ValueError("미리 고정한 checkpoint SHA256과 다름")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != setting or saved.get("incomplete_epoch", False):
        raise ValueError("checkpoint 설정 또는 epoch 완료 상태가 잘못됨")
    kind = saved.get("format")
    if kind is not None and kind not in LOADERS:
        raise ValueError(f"지원하지 않는 checkpoint 형식: {kind}")
    if not isinstance(saved.get("model"), dict):
        raise ValueError("checkpoint model state가 없음")
    has_vision = any(k.startswith("vision.") for k in saved["model"])
    if kind is None:
        if not has_vision:
            raise ValueError("full baseline에 vision 가중치가 없음")
        source, source_sha = path, sha
    else:
        source = resolve_source_checkpoint(saved["source_checkpoint"], saved["source_checkpoint_sha256"])
        source_sha = saved["source_checkpoint_sha256"]
        if has_vision or digest(source) != source_sha:
            raise ValueError("compact checkpoint의 vision 출처가 다름")
    info = dict(checkpoint=str(path), checkpoint_sha256=sha,
                source_checkpoint=str(source), source_checkpoint_sha256=source_sha,
                source_format=kind or "original_full_checkpoint", setting=setting,
                selected_epoch=int(saved["epoch"]), variant=saved.get("variant", "none"),
                train_domain=saved.get("train_domain", "scene" if kind else "no_additional_training"),
                scene_subset=saved.get("scene_subset"), train_counts=saved.get("train_counts"),
                protocol_version=saved.get("protocol_version"),
                seed=int(saved.get("identity", {}).get("training", {}).get("seed", 42)))
    if info["selected_epoch"] < 0:
        raise ValueError("음수 epoch")
    del saved
    return info


def load_model(info):
    import torch
    from experiments.train_scene_v3_frozen import UnavailableVision
    if info["source_format"] == "original_full_checkpoint":
        from experiments.evaluate_scene_rule_baseline import build_model
        model, epoch = build_model(info["checkpoint"], info["setting"])
        model.vision = UnavailableVision()
    else:
        module = importlib.import_module(LOADERS[info["source_format"]])
        model, metadata = module.load_scene_v3_checkpoint(
            info["checkpoint"], setting=info["setting"], with_vision=False)
        epoch = metadata["epoch"]
    if int(epoch) != info["selected_epoch"]:
        raise ValueError("복원한 epoch가 다름")
    model.eval().requires_grad_(False)
    if any(name.startswith("vision.") for name, _ in model.named_parameters()):
        raise ValueError("cache 평가에 vision parameter가 남음")
    gc.collect()
    torch.cuda.empty_cache()
    return model


def row_metadata(source, sample):
    """모델 입력과 분리된 분석용 metadata. 원본 object 순서를 그대로 저장한다."""
    geo = source.geometries[sample["geometry_id"]]
    def get(*keys, default=None):
        for container in (sample, geo):
            for key in keys:
                if key in container:
                    return container[key]
        return default
    order = [str(obj["source_id"]) for obj in geo["objects"]]
    return dict(sample_id=str(sample["sample_id"]), geometry_id=str(sample["geometry_id"]),
                n_objects=int(sample["n_objects"]), gap_key=str(sample["gap_key"]),
                heldout=bool(sample["heldout"]), target_slot=int(geo["target_object_index"]),
                source_annotation_index=int(sample["source_annotation_index"]),
                layout=str(get("layout", "layout_key", default="line")),
                permutation=str(get("permutation_index", "permutation_id", "permutation", "order_key", default="base")),
                suite=str(get("suite", "evaluation_family", "family", default=source.manifest.get("diagnostic_family", "unspecified"))),
                pair_id=str(get("pair_id", default=f"a{sample['source_annotation_index']:06d}")),
                object_order=order)


def validate_samples(source, sample_limit=0):
    if source.manifest["source_split"] != "test":
        raise ValueError("이 evaluator는 source_split=test만 허용함")
    if not source.samples:
        raise ValueError("빈 평가 manifest")
    ids = [s["sample_id"] for s in source.samples]
    if len(set(ids)) != len(ids):
        raise ValueError("manifest sample_id 중복")
    for sample in source.samples:
        meta = row_metadata(source, sample)
        geo = source.geometries[sample["geometry_id"]]
        n = meta["n_objects"]
        if n not in range(2, 7) or int(geo["n_objects"]) != n or geo["n_points"] != n * 2048:
            raise ValueError("평가 범위는 2~6물체, 물체당 2048점이어야 함")
        if len(meta["object_order"]) != n or not 0 <= meta["target_slot"] < n:
            raise ValueError("object 순서/target slot 불일치")
        if meta["object_order"][meta["target_slot"]] != str(sample["target_shape_id"]):
            raise ValueError("target slot의 원본 shape ID 불일치")
    if sample_limit > len(source.samples):
        raise ValueError("sample-limit이 전체 표본 수보다 큼")
    selected = source.samples[:sample_limit] if sample_limit else source.samples
    return selected, [row_metadata(source, s) for s in selected]


def diagnostic_metrics(prediction, truth, slots):
    """추가 forward 없이 target crop 공식 지표와 원시 확률 진단을 계산한다.

    GT>=0.5인 target affordance 점의 recall이며 물체 전체 recall이 아니다.
    예측>=0.5가 없는 경우 precision/share=0, no_prediction=True로 함께 기록한다.
    """
    import numpy as np
    from espresso.metrics import batch_metrics
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    if prediction.shape != truth.shape or prediction.ndim != 2:
        raise ValueError("예측/GT shape 불일치")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("예측/GT 비유한 값")
    crops, gt_crops, stats, no_prediction = [], [], [], []
    for pred, gt, slot in zip(prediction, truth, slots):
        mask = np.zeros(len(pred), dtype=bool)
        mask[int(slot)*2048:(int(slot)+1)*2048] = True
        if mask.sum() != 2048 or np.count_nonzero(gt[~mask]):
            raise ValueError("target GT 경계/순서 또는 distractor의 0 GT 규칙 불일치")
        target_pred, target_gt = pred[mask], gt[mask]
        positive = target_gt >= .5
        if not positive.any() or positive.all():
            raise ValueError("공식 target crop AUC를 계산할 양성·음성 GT가 필요함")
        active, target_active, distractor_active = pred >= .5, target_pred >= .5, pred[~mask] >= .5
        true_positive = int((target_active & positive).sum())
        crops.append(target_pred)
        gt_crops.append(target_gt)
        stats.append((float(distractor_active.mean()), true_positive / int(positive.sum()),
                      true_positive / max(int(target_active.sum()), 1), float(target_active.mean()),
                      int(distractor_active.sum()) / max(int(active.sum()), 1),
                      float(pred[~mask].sum(dtype=np.float64) / max(pred.sum(dtype=np.float64), 1e-12)),
                      float(target_pred.mean()), float(pred[~mask].mean())))
        no_prediction.append(not bool(active.any()))
    return (batch_metrics(np.stack(crops), np.stack(gt_crops)),
            np.asarray(stats, dtype=np.float64), np.asarray(no_prediction, dtype=np.bool_))


def grouped_metrics(values, crops, diagnostics, metadata):
    import numpy as np
    from espresso.metrics import summarize
    n = len(metadata)
    for array, width in ((values, 4), (crops, 4), (diagnostics, len(DIAGNOSTICS))):
        if array.shape != (n, width) or not np.isfinite(array).all():
            raise ValueError("metric shape 또는 finite 검사 실패")
        if (array < -1e-8).any() or (array > 1+1e-6).any():
            raise ValueError("metric 0~1 범위 위반")
    def summary(mask):
        return dict(overall=summarize(values[mask]), target_crop=summarize(crops[mask]),
                    diagnostics={key: float(diagnostics[mask, i].mean())
                                 for i, key in enumerate(DIAGNOSTICS)})
    result = summary(np.ones(n, dtype=bool))
    for field in ("n_objects", "layout", "permutation", "gap_key", "target_slot", "suite", "heldout"):
        labels = np.asarray([str(m[field]) for m in metadata])
        result["by_"+field] = {key: summary(labels == key) for key in sorted(set(labels))}
    labels = np.asarray([f"{m['suite']}|n{m['n_objects']}|{m['layout']}|{m['permutation']}|{m['gap_key']}"
                         for m in metadata])
    result["by_condition"] = {key: summary(labels == key) for key in sorted(set(labels))}
    return result


def evaluate_checked(model, source, samples, metadata, cache, neighbors, args, info):
    import numpy as np
    import torch
    from espresso.metrics import batch_metrics
    from experiments.train_scene_v3_ablation import CachedSamples, homogeneous_groups, loader, forward, neighbor_mode
    config = argparse.Namespace(microbatch=args.microbatch, workers=args.workers, seed=info["seed"])
    dataset = CachedSamples(source, cache, samples, neighbor_cache=neighbors,
                            neighbor_mode=neighbor_mode(info["variant"]), neighbor_seed=info["seed"])
    n = len(samples)
    values, crops = [np.full((n, 4), np.nan, dtype=np.float64) for _ in range(2)]
    diagnostics = np.full((n, len(DIAGNOSTICS)), np.nan, dtype=np.float64)
    no_prediction, written = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader(dataset, homogeneous_groups(samples, args.microbatch), config)):
            indices = np.asarray(batch["indices"], dtype=np.int64)
            if written[indices].any() or len(set(indices)) != len(indices):
                raise ValueError("동일 표본 중복 채점")
            if list(batch["sample_ids"]) != [samples[i]["sample_id"] for i in indices]:
                raise ValueError("DataLoader sample_id 순서 불일치")
            if not torch.isfinite(batch["xyz"]).all():
                raise ValueError("비유한 좌표")
            logits, target = forward(model, batch)  # xyz/text/features/이웃만 모델 입력.
            if logits.shape != target.shape or not torch.isfinite(logits).all():
                raise ValueError("모델 출력 shape/finite 검사 실패")
            pred, gt = logits.sigmoid().float().cpu().numpy(), target.float().cpu().numpy()
            if (gt < 0).any() or (gt > 1).any():
                raise ValueError("soft GT 범위 위반")
            values[indices] = batch_metrics(pred, gt)
            crops[indices], diagnostics[indices], no_prediction[indices] = diagnostic_metrics(
                pred, gt, [metadata[i]["target_slot"] for i in indices])
            written[indices] = True
            if batch_number % 20 == 0 or written.all():
                elapsed, count = time.perf_counter()-started, int(written.sum())
                atomic_json(args.out/"status.json", dict(done=False, phase="evaluating", updated_at=now(),
                    completed_samples=count, total_samples=n, manifest_total_samples=len(source.samples),
                    full_evaluation=n == len(source.samples), elapsed_seconds=elapsed,
                    eta_seconds=elapsed*(n-count)/count, checkpoint_sha256=info["checkpoint_sha256"]))
                print(json.dumps(dict(completed_samples=count, total_samples=n, elapsed_seconds=elapsed)), flush=True)
    if not written.all():
        raise ValueError("채점되지 않은 표본 존재")
    return values, crops, diagnostics, no_prediction, time.perf_counter()-started


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "feature-cache", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--neighbor-cache", type=Path)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--allow-cache-subset", action="store_true",
                        help="기존 전체 cache에서 동일 geometry의 부분집합을 읽음")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    if min(args.microbatch, args.cpu_threads) < 1 or min(args.workers, args.sample_limit) < 0:
        parser.error("batch/threads는 양수, workers/limit은 0 이상이어야 함")
    if args.expected_checkpoint_sha256 and (len(args.expected_checkpoint_sha256) != 64 or
            any(c not in "0123456789abcdefABCDEF" for c in args.expected_checkpoint_sha256)):
        parser.error("checkpoint SHA256은 64자리 16진수여야 함")
    return args


def cache_marker_hashes(cache):
    """일반 cache와 기존/신규 특징을 묶은 bundle의 모든 완료 기록을 고정한다."""
    directory = Path(cache.directory)
    if hasattr(cache, "parts"):
        result = {str((directory/"cache_bundle.json").resolve()): digest(directory/"cache_bundle.json")}
        for part in cache.parts:
            result.update(cache_marker_hashes(part))
        return result
    if not cache.metadata.get("all_features_finite"):
        raise ValueError("완료 cache의 전체 finite 검사 표식이 없음")
    return {str((directory/name).resolve()): digest(directory/name)
            for name in ("complete.json", "index.json")}


def run(args):
    import numpy as np
    import torch
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.cache_count_layout_v4 import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    started = time.perf_counter()
    info = checkpoint_info(args.checkpoint, args.setting, args.expected_checkpoint_sha256)
    source = SceneDatasetV3(args.manifest)
    samples, metadata = validate_samples(source, args.sample_limit)
    sample_ids = [m["sample_id"] for m in metadata]
    cache = SceneFeatureCache(args.feature_cache, source, checkpoint_sha256=info["source_checkpoint_sha256"],
                              allow_subset=args.allow_cache_subset)
    marker_hashes = cache_marker_hashes(cache)
    neighbors = None
    if info["variant"] != "none" and args.neighbor_cache:
        neighbors = LocalNeighborCache(args.neighbor_cache, source, mode="nearest", view="scene",
                                       allow_subset=args.allow_cache_subset)
    if info["variant"] not in ("none", "full"):
        raise ValueError("이번 count/layout 비교는 기존 구조 또는 고정한 full local만 허용함")
    files = [Path(__file__), ROOT/"experiments/evaluate_scene_v3_test.py",
             ROOT/"experiments/train_scene_v3_ablation.py", ROOT/"experiments/train_scene_v3_frozen.py",
             ROOT/"experiments/train_scene_subset_ablation_v3.py", ROOT/"experiments/scene_dataset_v3.py",
             ROOT/"experiments/cache_scene_v3_training.py", ROOT/"experiments/cache_count_layout_v4.py",
             ROOT/"experiments/cache_local_neighbors_v3.py",
             ROOT/"experiments/local_field_ablation.py", ROOT/"experiments/evaluate_scene_rule_baseline.py",
             ROOT/"espresso/espresso/model.py", ROOT/"espresso/espresso/metrics.py"]
    if info["source_format"] in LOADERS:
        files.append(ROOT/(LOADERS[info["source_format"]].replace(".", "/")+".py"))
    if info["protocol_version"] == "count_layout_v4":
        files.append(ROOT/"experiments/train_count_layout_v4.py")
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in set(files)}
    marker_paths = []
    if neighbors:
        marker_paths.extend([args.neighbor_cache/"complete.json", args.neighbor_cache/"index.json"])
    marker_hashes.update({str(p.resolve()): digest(p) for p in marker_paths})
    args.out.mkdir(parents=True, exist_ok=True)
    selection_path = args.out/"selection.json"
    selection_sha = None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        for key in ("checkpoint_sha256", "setting", "selected_epoch"):
            if selection.get(key) != info[key]:
                raise ValueError(f"사전 선택 기록과 {key}가 다름")
        if selection.get("selection_uses_test") is not False:
            raise ValueError("사전 선택 기록의 Test 미사용 확인 실패")
        selection_sha = digest(selection_path)
    identity = dict(**info, manifest=str(args.manifest.resolve()), manifest_sha256=digest(args.manifest),
                    cache_identity=cache.identity, cache_markers_sha256=marker_hashes,
                    neighbors_identity=neighbors.identity if neighbors else None,
                    sample_ids_sha256=hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
                    sample_limit=args.sample_limit, allow_cache_subset=args.allow_cache_subset,
                    microbatch=args.microbatch, workers=args.workers,
                    cpu_threads=args.cpu_threads, selection_sha256=selection_sha, source_sha256=hashes)
    protocol_path = args.out/"protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())["identity"] != identity:
            raise ValueError("기존 결과와 checkpoint/manifest/cache/코드가 다름")
        if (args.out/"results.json").exists():
            previous = json.loads((args.out/"results.json").read_text())
            if not previous.get("done") or not previous.get("finished") or previous["metrics_sha256"] != digest(args.out/"sample_metrics.npz"):
                raise ValueError("완료 결과/metric 파일 불일치")
            return previous
    elif any(p.name != "selection.json" for p in args.out.iterdir()):
        raise FileExistsError("기존 출력 파일을 덮어쓰지 않음")
    protocol = dict(identity=identity, started_at=now(), training_run=False, selection_uses_test=False,
        n_samples=len(samples), manifest_total_samples=len(source.samples), full_evaluation=len(samples)==len(source.samples),
        ground_truth_policy="GT/target slot은 forward 이후 채점에만 사용; 모델 입력은 전체 xyz/text/feature/이웃",
        checkpoint_policy="Val로 선택한 고정 checkpoint; Test를 이용한 재선택 없음",
        diagnostic_policy="원시 sigmoid 확률>=0.5; target recall의 정답은 GT>=0.5 affordance 부위",
        crop_policy="전체 장면 forward의 target 점만 crop하여 공식 지표 재계산; GT 분리 추론 아님",
        precision="BF16 decoder, FP16 cached PartField; online 경로와 bitwise 동일성을 주장하지 않음",
        performance_policy="평가 루프 시간에는 CPU metric/I/O 포함; cache 추출 비용 제외; 반복 benchmark 아님",
        command=[sys.executable, *sys.argv])
    atomic_json(protocol_path, protocol)
    args._started_recording = True
    physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if physical_gpu not in ("0", "1", "2") or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES는 허용한 GPU 0/1/2 중 한 개여야 함")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(info["seed"])
    np.random.seed(info["seed"])
    torch.manual_seed(info["seed"])
    torch.cuda.manual_seed_all(info["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    model = load_model(info)
    values, crops, diagnostic, no_prediction, inference_seconds = evaluate_checked(
        model, source, samples, metadata, cache, neighbors, args, info)
    summaries = grouped_metrics(values, crops, diagnostic, metadata)
    checks = {str(args.checkpoint): info["checkpoint_sha256"], str(args.manifest): identity["manifest_sha256"],
              info["source_checkpoint"]: info["source_checkpoint_sha256"], **marker_hashes,
              **{str(ROOT/p): sha for p, sha in hashes.items()}}
    if selection_sha:
        checks[str(selection_path)] = selection_sha
    if any(digest(path) != sha for path, sha in checks.items()):
        raise RuntimeError("평가 중 checkpoint/manifest/cache marker/코드 변경 감지")
    output = args.out/"sample_metrics.npz"
    arrays = dict(metrics=values, target_crop_metrics=crops, diagnostic_metrics=diagnostic,
        diagnostic_names=np.asarray(DIAGNOSTICS), no_prediction=no_prediction,
        sample_ids=np.asarray(sample_ids), geometry_ids=np.asarray([m["geometry_id"] for m in metadata]),
        n_objects=np.asarray([m["n_objects"] for m in metadata]), heldout=np.asarray([m["heldout"] for m in metadata]),
        source_annotation_indices=np.asarray([m["source_annotation_index"] for m in metadata]),
        target_slot=np.asarray([m["target_slot"] for m in metadata]),
        object_order=np.asarray([json.dumps(m["object_order"], separators=(",", ":")) for m in metadata]))
    for field in ("layout", "permutation", "gap_key", "suite", "pair_id"):
        arrays[field] = np.asarray([m[field] for m in metadata])
    atomic_npz(output, **arrays)
    result = dict(**info, **summaries, label=args.label, done=True, finished=True, split="test",
        full_evaluation=len(samples)==len(source.samples), partial=len(samples)!=len(source.samples),
        n_samples=len(samples), manifest_total_samples=len(source.samples), training_run=False, selection_uses_test=False,
        manifest=str(args.manifest.resolve()), manifest_sha256=identity["manifest_sha256"],
        sample_ids_sha256=identity["sample_ids_sha256"], selection_sha256=selection_sha,
        metrics_file=str(output), metrics_sha256=digest(output), metric_order=["aIoU","AUC","SIM","MAE"],
        stored_metric_units="all raw 0~1 per sample", diagnostic_names=list(DIAGNOSTICS),
        n_no_prediction=int(no_prediction.sum()), inference_seconds=inference_seconds,
        elapsed_seconds=time.perf_counter()-started, peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        gpu=torch.cuda.get_device_name(0), cuda_visible_devices=physical_gpu, finished_at=now(),
        protocol_file=str(protocol_path))
    atomic_json(args.out/"results.json", result)
    atomic_json(args.out/"status.json", dict(done=True, phase="complete" if result["full_evaluation"] else "partial_complete",
        full_evaluation=result["full_evaluation"], completed_samples=len(samples), total_samples=len(samples),
        manifest_total_samples=len(source.samples), elapsed_seconds=result["elapsed_seconds"], updated_at=now()))
    print(json.dumps({k:result[k] for k in ("setting","label","overall","full_evaluation","n_samples")}), flush=True)
    return result


if __name__ == "__main__":
    args_ = arguments()
    try:
        run(args_)
    except BaseException:
        if getattr(args_, "_started_recording", False):
            atomic_json(args_.out/"error.json", dict(at=now(), traceback=traceback.format_exc()))
        raise

"""Val로 미리 선택한 v3 checkpoint의 전체 Test를 공통 feature cache로 평가한다.

학습·모델 선택을 하지 않는다. 원본 full baseline, C compact, local compact,
추가 feature 및 장면 subset compact를 각각 원래 loader로 복원한다. 모든
조건은 source PartField SHA가 일치하는 Test cache와 공식 NumPy metric을 쓴다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from experiments.repro_paths import resolve_source_checkpoint, validate_output_path
EXPECTED_SAMPLES = 14496
COMPACT_LOADERS = {
    "frozen_partfield_object_conditioning_v3": "experiments.train_object_conditioning_v3",
    "frozen_partfield_text_decoder_v1": "experiments.train_scene_v3_frozen",
    "frozen_partfield_local_ablation_v1": "experiments.train_scene_v3_ablation",
    "frozen_partfield_local_feature_ablation_v3": "experiments.train_local_feature_ablation_v3",
    "frozen_partfield_scene_subset_ablation_v3": "experiments.train_scene_subset_ablation_v3",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checkpoint_info(path, setting, expected_sha=None):
    """GPU 생성 전에 형식·출처·선택 epoch를 고정한다."""
    import torch
    path = Path(path).resolve()
    sha = digest(path)
    if expected_sha is not None and sha != expected_sha.lower():
        raise ValueError("사전 선택한 checkpoint SHA256과 다름")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != setting or saved.get("incomplete_epoch", False):
        raise ValueError("checkpoint setting 또는 완료 epoch 상태가 잘못됨")
    kind = saved.get("format")
    if kind != "frozen_partfield_object_conditioning_v3":
        raise ValueError(f"이 평가기는 새 대상 조건화 checkpoint만 지원함: {kind}")
    if "model" not in saved or not isinstance(saved["model"], dict):
        raise ValueError("checkpoint model state가 없음")
    if kind is None:
        if not any(key.startswith("vision.") for key in saved["model"]):
            raise ValueError("full baseline에 PartField 가중치가 없음")
        source, source_sha = path, sha
    else:
        source = resolve_source_checkpoint(saved["source_checkpoint"], saved["source_checkpoint_sha256"])
        source_sha = saved["source_checkpoint_sha256"]
        if digest(source) != source_sha:
            raise ValueError("compact checkpoint의 source PartField SHA256이 다름")
        if any(key.startswith("vision.") for key in saved["model"]):
            raise ValueError("compact checkpoint에 예상하지 않은 vision 가중치가 있음")
    info = dict(checkpoint=str(path), checkpoint_sha256=sha,
                source_checkpoint=str(source), source_checkpoint_sha256=source_sha,
                source_format=kind or "original_full_checkpoint", setting=setting,
                selected_epoch=int(saved["epoch"]), variant=saved.get("variant", "none"),
                train_domain=saved.get("train_domain", "scene" if kind else "no_additional_training"),
                scene_subset=saved.get("scene_subset"),
                seed=int(saved.get("identity", {}).get("training", {}).get("seed", 42)))
    if info["selected_epoch"] < 0:
        raise ValueError("선택 epoch가 음수임")
    del saved
    return info


def load_model(info):
    """원래 loader의 strict state 검사를 유지하고 추론 시 vision을 제거한다."""
    import torch
    from experiments.train_scene_v3_frozen import UnavailableVision
    kind = info["source_format"]
    if kind == "original_full_checkpoint":
        from experiments.evaluate_scene_rule_baseline import build_model
        model, epoch = build_model(info["checkpoint"], info["setting"])
        model.vision = UnavailableVision()
    else:
        module = importlib.import_module(COMPACT_LOADERS[kind])
        model, metadata = module.load_scene_v3_checkpoint(
            info["checkpoint"], setting=info["setting"], with_vision=False)
        epoch = metadata["epoch"]
    if int(epoch) != info["selected_epoch"]:
        raise ValueError("loader가 다른 epoch를 읽었음")
    model.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("평가 모델에 학습 가능한 parameter가 남음")
    if any(name.startswith("vision.") for name, _ in model.named_parameters()):
        raise ValueError("cache 평가 모델에 vision parameter가 남음")
    gc.collect()
    torch.cuda.empty_cache()
    return model


def validate_samples(source):
    from collections import Counter
    if source.manifest["source_split"] != "test" or source.manifest.get("part") != "test":
        raise ValueError("전체 Test manifest만 허용함")
    samples = source.samples
    if len(samples) != EXPECTED_SAMPLES:
        raise ValueError(f"전체 Test 표본 수 불일치: {len(samples)} != {EXPECTED_SAMPLES}")
    ids = [row["sample_id"] for row in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("중복 sample_id")
    counts = Counter((int(row["n_objects"]), row["gap_key"]) for row in samples)
    expected = {(n, gap): 2416 for n in (2, 3) for gap in ("touch", "close", "moderate")}
    if counts != expected:
        raise ValueError("Test 물체 수·간격별 6조건 표본 구성이 다름")
    return ids


def validate_selection_file(out, info, manifest_sha256):
    """wrapper가 먼저 작성한 사전 선택 기록을 확인한다. 새 선택은 하지 않는다."""
    path = Path(out) / "selection.json"
    if not path.exists():
        return None
    selection = json.loads(path.read_text())
    for key in ("checkpoint_sha256", "setting", "selected_epoch"):
        if selection.get(key) != info[key]:
            raise ValueError(f"selection.json의 {key}가 실제 checkpoint와 다름")
    if selection.get("selection_uses_test") is not False:
        raise ValueError("Test 미사용 사전 선택 기록이 아님")
    if Path(selection.get("checkpoint", "")).resolve() != Path(info["checkpoint"]).resolve():
        raise ValueError("selection.json의 checkpoint 경로가 다름")
    if selection.get("test_manifest_sha256") != manifest_sha256:
        raise ValueError("selection.json의 Test manifest SHA256이 다름")
    for key in ("source_checkpoint_sha256",):
        if key in selection and selection[key] != info[key]:
            raise ValueError("selection.json의 source checkpoint SHA256이 다름")
    return digest(path)


def validate_initial_output(out):
    """최초 실행은 빈 폴더 또는 검증한 selection.json만 있는 폴더를 허용한다."""
    out = Path(out)
    if not (out / "protocol.json").exists():
        unexpected = [p.name for p in out.iterdir() if p.name != "selection.json"]
        if unexpected:
            raise FileExistsError(f"protocol 없는 기존 출력 파일을 보존함: {unexpected}")


def grouped_metrics(values, samples, heldout, counts, sample_ids):
    """입력 순서를 manifest sample_id와 대조하고 동일 sample 평균을 집계한다."""
    import numpy as np
    from espresso.metrics import summarize
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray([row["sample_id"] for row in samples])
    if values.shape != (len(samples), 4) or not np.isfinite(values).all():
        raise ValueError("metric shape 불일치 또는 비유한 metric")
    if not np.array_equal(ids, np.asarray(sample_ids)) or len(set(ids)) != len(ids):
        raise ValueError("metric sample_id 순서가 manifest와 다름")
    expected_counts = np.asarray([int(row["n_objects"]) for row in samples])
    expected_heldout = np.asarray([bool(row["heldout"]) for row in samples])
    if not np.array_equal(counts, expected_counts) or not np.array_equal(heldout, expected_heldout):
        raise ValueError("metric 물체 수/heldout 정보가 manifest와 다름")
    if (values < -1e-8).any() or (values > 1 + 1e-6).any():
        raise ValueError("raw metric 범위가 0~1을 벗어남")
    gaps = np.asarray([row["gap_key"] for row in samples])
    return dict(overall=summarize(values),
                groups={f"n{n}": summarize(values[counts == n]) for n in sorted(set(counts))},
                by_gap={gap: summarize(values[gaps == gap]) for gap in sorted(set(gaps))},
                by_n_objects_gap={f"n{n}_{gap}": summarize(values[(counts == n) & (gaps == gap)])
                    for n in sorted(set(counts)) for gap in sorted(set(gaps))
                    if ((counts == n) & (gaps == gap)).any()},
                heldout=summarize(values[heldout]) if heldout.any() else None,
                observed=summarize(values[~heldout]) if (~heldout).any() else None)


def evaluate_checked(model, source, cache, neighbors, args, info):
    """학습기와 같은 CachedSamples/loader/forward, 공식 batch_metrics를 재사용한다."""
    import numpy as np
    import torch
    from espresso.metrics import batch_metrics
    from experiments.train_object_conditioning_v3 import (
        CachedSamples, homogeneous_groups, loader, forward, neighbor_mode, object_statistics)
    config = argparse.Namespace(microbatch=args.microbatch, workers=args.workers, seed=info["seed"])
    data = CachedSamples(source, cache, source.samples, neighbor_cache=neighbors,
                         neighbor_mode=neighbor_mode(info["variant"]), neighbor_seed=info["seed"])
    batches = homogeneous_groups(source.samples, args.microbatch)
    count = len(source.samples)
    values = np.full((count, 4), np.nan, dtype=np.float64)
    object_values = np.full((count, 3), np.nan, dtype=np.float64)
    heldout = np.empty(count, dtype=np.bool_)
    n_objects = np.empty(count, dtype=np.int64)
    written = np.zeros(count, dtype=np.bool_)
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader(data, batches, config)):
            indices = np.asarray(batch["indices"], dtype=np.int64)
            if written[indices].any() or len(np.unique(indices)) != len(indices):
                raise ValueError("같은 Test 표본을 두 번 채점하려 함")
            # 고정 feature 전체의 finite 검사는 cache writer 완료 표식으로 확인한다.
            # 동일 geometry의 448D 배열을 질문마다 CPU에서 반복 검사하지 않는다.
            if not torch.isfinite(batch["xyz"]).all():
                raise ValueError("비유한 입력 좌표")
            logits, target, object_logits, object_target = forward(model, batch)
            if logits.shape != target.shape or not torch.isfinite(logits).all():
                raise ValueError("모델 출력 shape 또는 finite 검사 실패")
            if not torch.isfinite(target).all() or (target < 0).any() or (target > 1).any():
                raise ValueError("soft GT 범위 또는 finite 검사 실패")
            prediction = logits.sigmoid().float().cpu().numpy()
            truth = target.cpu().numpy()
            values[indices] = batch_metrics(prediction, truth)
            object_values[indices] = object_statistics(object_logits, object_target).cpu().numpy()
            heldout[indices], n_objects[indices] = batch["heldout"], batch["n_objects"]
            written[indices] = True
            if batch_number % 20 == 0 or written.all():
                elapsed = time.perf_counter() - started
                completed = int(written.sum())
                atomic_json(args.out / "status.json", dict(done=False, phase="evaluating_test",
                    setting=args.setting, completed_samples=completed, total_samples=count,
                    elapsed_seconds=elapsed, eta_seconds=elapsed * (count-completed)/completed,
                    updated_at=now(), checkpoint_sha256=info["checkpoint_sha256"]))
                print(json.dumps(dict(completed_samples=completed, total_samples=count,
                                      elapsed_seconds=elapsed)), flush=True)
    if not written.all():
        raise ValueError("일부 Test 표본이 채점되지 않음")
    return values, heldout, n_objects, object_values, time.perf_counter()-started


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "feature-cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--neighbor-cache", type=Path)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--expected-checkpoint-sha256")
    args = parser.parse_args(argv)
    if min(args.microbatch, args.cpu_threads) < 1 or args.workers < 0:
        parser.error("microbatch/threads는 양수, workers는 0 이상이어야 함")
    if args.expected_checkpoint_sha256 is not None and (
            len(args.expected_checkpoint_sha256) != 64 or
            any(c not in "0123456789abcdefABCDEF" for c in args.expected_checkpoint_sha256)):
        parser.error("expected checkpoint SHA256은 64자리 16진수여야 함")
    return args


def run(args):
    import numpy as np
    import torch
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2"):
        raise RuntimeError("사용자 지시: 물리 GPU 0/1/2 한 개만 허용하며 GPU3은 사용 금지")
    started = time.perf_counter()
    validate_output_path(args.out)
    info = checkpoint_info(args.checkpoint, args.setting, args.expected_checkpoint_sha256)
    source = SceneDatasetV3(args.manifest)
    sample_ids = validate_samples(source)
    cache = SceneFeatureCache(args.feature_cache, source,
                              checkpoint_sha256=info["source_checkpoint_sha256"])
    if not cache.metadata.get("all_features_finite"):
        raise ValueError("Test feature cache의 전체 finite 검사 완료 표식이 없음")
    neighbors = None
    if info["variant"] not in ("none", "random") and args.neighbor_cache is not None:
        neighbors = LocalNeighborCache(args.neighbor_cache, source, mode="nearest", view="scene")
    neighbor_policy = ("fixed random compute_neighbors fallback; seed from checkpoint; nearest cache ignored"
                       if info["variant"] == "random" else
                       "unused" if info["variant"] == "none" else
                       "verified nearest cache" if neighbors is not None else "nearest compute_neighbors fallback")
    files = [Path(__file__), ROOT / "experiments/train_scene_v3_ablation.py",
             ROOT / "experiments/train_object_conditioning_v3.py",
             ROOT / "experiments/object_conditioning_v3.py",
             ROOT / "experiments/train_scene_v3_frozen.py", ROOT / "experiments/train_local_feature_ablation_v3.py",
             ROOT / "experiments/train_scene_subset_ablation_v3.py", ROOT / "experiments/evaluate_scene_rule_baseline.py",
             ROOT / "experiments/local_field_ablation.py", ROOT / "experiments/local_feature_ablation_v3.py",
             ROOT / "experiments/cache_local_neighbors_v3.py", ROOT / "espresso/espresso/model.py",
             ROOT / "espresso/espresso/metrics.py"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
    args.out.mkdir(parents=True, exist_ok=True)
    selection_sha = validate_selection_file(args.out, info, digest(args.manifest))
    validate_initial_output(args.out)
    identity = dict(**info, manifest=str(args.manifest.resolve()), manifest_sha256=digest(args.manifest),
                    feature_cache=str(args.feature_cache.resolve()), feature_cache_identity=cache.identity,
                    neighbor_cache=str(args.neighbor_cache.resolve()) if neighbors is not None else None,
                    neighbor_identity=neighbors.identity if neighbors is not None else None,
                    neighbor_policy=neighbor_policy, microbatch=args.microbatch, selection_sha256=selection_sha,
                    sample_ids_sha256=hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(), source_sha256=hashes)
    old_path = args.out / "protocol.json"
    if old_path.exists():
        if json.loads(old_path.read_text())["identity"] != identity:
            raise ValueError("기존 Test 출력의 checkpoint/cache/설정과 다름")
        result_path = args.out / "results.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if not previous.get("finished") or previous["metrics_sha256"] != digest(args.out/"sample_metrics.npz"):
                raise ValueError("기존 Test 완료 결과 또는 metric 파일이 변함")
            print(json.dumps(dict(already_finished=True, out=str(args.out)), ensure_ascii=False))
            return previous
    protocol = dict(identity=identity, split="test", training_run=False, selection_uses_test=False,
                    checkpoint_policy="Val에서 미리 선택된 checkpoint 고정; Test로 재선택하지 않음",
                    started_at=now(), n_samples=len(sample_ids), precision="BF16 decoder, FP16 cached PartField",
                    precision_audit=dict(cache_parity=cache.metadata.get("parity"),
                        cache_parity_source=str(args.feature_cache / "complete.json"),
                        policy="모든 조건 A 포함 같은 source의 cache를 공유. online PartField와 bitwise 동일성은 주장하지 않음.",
                        tolerance_scope="측정 parity 값은 해당 probe의 오차이며 전체 Test 예측의 상한이나 통계적 동등성 기준이 아님.",
                        acceptance="cache provenance/shape/finite 검증; 기존 online 수치를 동일 조건 성능표에 혼합하지 않음"),
                    command=[sys.executable, *sys.argv])
    atomic_json(old_path, protocol)
    args._started_recording = True
    atomic_json(args.out / "status.json", dict(done=False, phase="loading_model", total_samples=EXPECTED_SAMPLES,
                completed_samples=0, updated_at=now(), checkpoint_sha256=info["checkpoint_sha256"]))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 GPU 한 개를 지정해야 함")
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
    values, heldout, counts, object_values, inference_seconds = evaluate_checked(model, source, cache, neighbors, args, info)
    summaries = grouped_metrics(values, source.samples, heldout, counts, sample_ids)
    if summaries["overall"]["n"] != EXPECTED_SAMPLES:
        raise ValueError("최종 전체 Test 표본 수 불일치")
    if digest(args.checkpoint) != info["checkpoint_sha256"] or digest(args.manifest) != identity["manifest_sha256"]:
        raise RuntimeError("평가 도중 checkpoint 또는 Test manifest 변경 감지")
    if digest(info["source_checkpoint"]) != info["source_checkpoint_sha256"]:
        raise RuntimeError("평가 도중 source checkpoint 변경 감지")
    if any(digest(ROOT/rel) != sha for rel, sha in hashes.items()):
        raise RuntimeError("평가 도중 모델/평가 코드 변경 감지")
    if validate_selection_file(args.out, info, identity["manifest_sha256"]) != selection_sha:
        raise RuntimeError("평가 도중 사전 선택 기록 변경 감지")
    output = args.out / "sample_metrics.npz"
    atomic_npz(output, metrics=values, object_metrics=object_values, sample_ids=np.asarray(sample_ids), heldout=heldout,
               n_objects=counts, gap_key=np.asarray([s["gap_key"] for s in source.samples]),
               source_annotation_indices=np.asarray([s["source_annotation_index"] for s in source.samples]),
               geometry_ids=np.asarray([s["geometry_id"] for s in source.samples]))
    result = dict(**info, **summaries, finished=True, done=True, split="test", training_run=False,
                  object_metrics=dict(zip(("IoU", "recall", "distractor_positive_rate"),
                                          (object_values.mean(0) * 100).tolist())),
                  selection_uses_test=False, n_samples=EXPECTED_SAMPLES,
                  manifest=str(args.manifest), manifest_sha256=identity["manifest_sha256"],
                  selection_sha256=selection_sha,
                  metrics_file=str(output), metrics_sha256=digest(output),
                  metric_order=["aIoU", "AUC", "SIM", "MAE"],
                  stored_metric_units="all raw 0~1 per sample", metric_units="aIoU/AUC/SIM percent; MAE raw",
                  precision_audit=protocol["precision_audit"], neighbor_policy=neighbor_policy,
                  inference_seconds=inference_seconds, elapsed_seconds=time.perf_counter()-started,
                  peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                  gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  finished_at=now(), protocol_file=str(old_path))
    atomic_json(args.out / "results.json", result)
    atomic_json(args.out / "status.json", dict(done=True, phase="complete", completed_samples=EXPECTED_SAMPLES,
                total_samples=EXPECTED_SAMPLES, elapsed_seconds=result["elapsed_seconds"], updated_at=now()))
    print(json.dumps(dict(finished=True, setting=args.setting, variant=info["variant"],
                         overall=result["overall"], elapsed_seconds=result["elapsed_seconds"])), flush=True)
    return result


if __name__ == "__main__":
    args_ = arguments()
    try:
        run(args_)
    except BaseException:
        if getattr(args_, "_started_recording", False):
            atomic_json(args_.out / "error.json", dict(at=now(), traceback=traceback.format_exc()))
        raise

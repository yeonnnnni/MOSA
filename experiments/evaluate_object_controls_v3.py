"""Val에서 선택한 대상 조건화 모델의 전체 Test 크기·위치 대조군 평가.

기존 단독/장면 PartField cache를 읽기만 하며 특징을 새로 추출하지 않는다.
GT 경계는 단독 진단 입력 구성과 사후 target crop 채점에만 사용한다.
실제 전체 장면 forward에는 GT, 물체 ID, target mask를 전달하지 않는다.
GPU 0/1/2 중 하나만 허용한다. --cpu-check는 CUDA를 초기화하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import resolve_source_checkpoint
from experiments.evaluate_test_controls_v3 import (
    VIEWS, array_sha, coordinates, cpu_audit, predict,
)
from experiments.evaluate_scene_v3_test import (
    atomic_json, atomic_npz, digest, grouped_metrics, now, validate_samples,
)

DATA_ROOT = Path("/4T/data/affordance")
CONTROL_CACHE_ROOT = DATA_ROOT / "runs/scene_v3_test_controls_20261208_1620"
LOADERS = {
    "frozen_partfield_object_conditioning_v3": "experiments.train_object_conditioning_v3",
    "frozen_partfield_object_followup_v3": "experiments.train_object_followup_v3",
}
ALL_VIEWS = (*VIEWS, "target", "scene")


def read_json(path):
    return json.loads(Path(path).read_text())


def checkpoint_info(path, setting, expected_sha=None):
    """고정된 선택 checkpoint의 출처를 CPU에서 검사한다."""
    import torch
    path = Path(path).resolve()
    sha = digest(path)
    if expected_sha is not None and sha != expected_sha.lower():
        raise ValueError("선택 checkpoint SHA256 불일치")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    kind = saved.get("format")
    if kind not in LOADERS:
        raise ValueError(f"지원하지 않는 checkpoint 형식: {kind}")
    if saved.get("setting") != setting or saved.get("incomplete_epoch", False):
        raise ValueError("checkpoint setting/완료 epoch 불일치")
    if not isinstance(saved.get("model"), dict) or not saved["model"]:
        raise ValueError("모델 state가 없음")
    if any(name.startswith("vision.") for name in saved["model"]):
        raise ValueError("compact checkpoint에 vision 가중치가 있음")
    source = resolve_source_checkpoint(saved["source_checkpoint"], saved["source_checkpoint_sha256"])
    source_sha = saved["source_checkpoint_sha256"]
    if digest(source) != source_sha:
        raise ValueError("source PartField checkpoint SHA256 불일치")
    if not isinstance(saved.get("object_configuration"), dict):
        raise ValueError("대상 조건화 설정이 없음")
    info = dict(checkpoint=str(path), checkpoint_sha256=sha,
        source_checkpoint=str(source), source_checkpoint_sha256=source_sha,
        source_format=kind, setting=setting, selected_epoch=int(saved["epoch"]),
        variant=saved["variant"], train_domain=saved.get("train_domain", "scene"),
        scene_subset=saved.get("scene_subset"),
        selection_count=saved.get("selection_count"), selection_gap=saved.get("selection_gap"),
        seed=int(saved.get("identity", {}).get("training", {}).get("seed", 42)),
        object_configuration=saved["object_configuration"],
        local_configuration=saved.get("local_configuration"))
    if info["selected_epoch"] < 0 or digest(path) != sha:
        raise ValueError("checkpoint epoch 오류 또는 읽는 동안 변경됨")
    return info


def validate_reference(path, source, info, eval_batch):
    """먼저 완료한 동일 모델의 정식 Test와 비교할 값만 읽는다."""
    path = Path(path).resolve()
    result = read_json(path)
    if (result.get("done") is not True or result.get("finished") is not True
            or result.get("split") != "test" or result.get("n_samples") != 14496
            or result.get("selection_uses_test") is not False):
        raise ValueError("참조 파일이 완료한 전체 Test 결과가 아님")
    for key in ("setting", "checkpoint_sha256", "source_checkpoint_sha256", "selected_epoch"):
        if result.get(key) != info[key]:
            raise ValueError(f"참조 Test의 {key}가 선택 모델과 다름")
    if result.get("manifest_sha256") != digest(source.manifest_path):
        raise ValueError("참조 Test manifest SHA256 불일치")
    protocol_path = Path(result.get("protocol_file", path.parent / "protocol.json"))
    protocol = read_json(protocol_path)
    identity = protocol["identity"]
    for key in ("checkpoint_sha256", "source_checkpoint_sha256", "manifest_sha256"):
        if identity.get(key) != result[key]:
            raise ValueError(f"참조 Test protocol의 {key}가 결과와 다름")
    if identity.get("microbatch") != eval_batch:
        raise ValueError("전체 장면 parity를 위해 참조 Test와 eval-batch가 같아야 함")
    metric_path = Path(result["metrics_file"])
    if digest(metric_path) != result["metrics_sha256"]:
        raise ValueError("참조 Test sample metrics SHA256 불일치")
    with np.load(metric_path, allow_pickle=False) as stored:
        values = stored["metrics"]
        sample_ids = stored["sample_ids"]
        grouped_metrics(values, source.samples, stored["heldout"], stored["n_objects"], sample_ids)
    if not np.array_equal(sample_ids, [s["sample_id"] for s in source.samples]):
        raise ValueError("참조 Test sample 순서 불일치")
    selection_path = path.parent / "selection.json"
    selection_sha = result.get("selection_sha256")
    if selection_sha is not None:
        if digest(selection_path) != selection_sha:
            raise ValueError("참조 Test 사전 선택 기록 SHA256 불일치")
        selection = read_json(selection_path)
        if (selection.get("checkpoint_sha256") != info["checkpoint_sha256"]
                or selection.get("selection_uses_test") is not False):
            raise ValueError("참조 Test 사전 선택 기록 불일치")
    return values, dict(results_file=str(path), results_sha256=digest(path),
        metrics_file=str(metric_path), metrics_sha256=result["metrics_sha256"],
        protocol_file=str(protocol_path), protocol_sha256=digest(protocol_path),
        selection_file=str(selection_path) if selection_sha is not None else None,
        selection_sha256=selection_sha, microbatch=eval_batch)


def validate_control_cache(directory, source, info):
    """기존 13,455개 특징을 읽기만 하며 내용·점 순서·좌표를 검사한다."""
    directory = Path(directory).resolve()
    protocol_path = directory / "protocol.json"
    complete_path = directory / "complete.json"
    probes_path = directory / "probes.json"
    protocol, complete, probes = map(read_json, (protocol_path, complete_path, probes_path))
    old = protocol["identity"]
    if (complete.get("finished") is not True or complete.get("identity") != protocol
            or old.get("setting") != info["setting"] or old.get("smoke") is not False
            or old.get("manifest_sha256") != digest(source.manifest_path)
            or old.get("n_samples") != 14496):
        raise ValueError("단독 cache 완료/setting/Test identity 불일치")
    if protocol != dict(protocol, feature_dtype="float16", feature_shape=[2048, 448]):
        raise ValueError("단독 cache dtype/shape 계약 불일치")
    source_shas = {i["source_checkpoint_sha256"] for i in old["checkpoint_info"].values()}
    if source_shas != {info["source_checkpoint_sha256"]}:
        raise ValueError("단독 cache의 PartField source가 새 모델과 다름")
    if old.get("source_code_sha256") != digest(ROOT / "experiments/evaluate_test_controls_v3.py"):
        raise ValueError("기존 단독 cache 생성 코드 변경 감지")
    geometry_ids = sorted(source.samples_by_geometry)
    shape_ids = sorted({s["target_shape_id"] for s in source.samples})
    index = dict(isolated=shape_ids, centered=geometry_ids, matched=geometry_ids)
    if (protocol.get("index") != index or old.get("geometry_ids") != geometry_ids
            or len(shape_ids) != 1035 or len(geometry_ids) != 6210
            or complete.get("units") != 13455):
        raise ValueError("단독 cache의 전체 Test index가 다름")
    for view in VIEWS:
        probe = probes.get(view, {})
        if (probe.get("actual_pvcnn_input_exactly_matches_fixed_coordinates") is not True
                or probe.get("normalized_identity_max_error") != 0.0
                or probe.get("input_sha256") != array_sha(coordinates(source, view, index[view][0]))):
            raise ValueError("단독 PartField 재정규화 우회 감사 불일치")
    batch_size = int(protocol["batch_size"])
    if batch_size < 1:
        raise ValueError("기존 cache batch size 오류")
    records, stamps = [], []
    started = time.perf_counter()
    for view, keys in index.items():
        for start in range(0, len(keys), batch_size):
            stop = min(start + batch_size, len(keys))
            path = directory / view / f"{start:06d}_{stop:06d}.npz"
            stamp_path = path.with_suffix(".json")
            stamp = read_json(stamp_path)
            expected_keys = keys[start:stop]
            if (stamp.get("finished") is not True or stamp.get("keys") != expected_keys
                    or stamp.get("sha256") != digest(path)):
                raise ValueError(f"단독 cache chunk SHA256/완료 표식 불일치: {path}")
            with np.load(path, allow_pickle=False) as stored:
                features, xyz = stored["features"], stored["xyz"]
                if (stored["keys"].tolist() != expected_keys or features.dtype != np.float16
                        or features.shape != (stop-start, 2048, 448)
                        or xyz.dtype != np.float32 or xyz.shape != (stop-start, 2048, 3)
                        or not np.isfinite(features).all() or not np.isfinite(xyz).all()):
                    raise ValueError("단독 cache 점 순서/shape/dtype/finite 검사 실패")
                if array_sha(xyz) != stamp.get("xyz_sha256") or array_sha(features) != stamp.get("feature_sha256"):
                    raise ValueError("단독 cache 배열 fingerprint 불일치")
                expected_xyz = np.stack([coordinates(source, view, key) for key in expected_keys])
                if not np.array_equal(xyz, expected_xyz):
                    raise ValueError("단독 cache 좌표가 원본 Test의 고정 좌표와 다름")
            records.append(dict(view=view, start=start, stop=stop, path=str(path),
                                keys=expected_keys, sha256=stamp["sha256"]))
            stamps.append(dict(path=str(stamp_path), sha256=digest(stamp_path)))
        print(json.dumps(dict(phase="validate_read_only_cache", view=view, chunks=len(records),
                              elapsed_seconds=time.perf_counter()-started)), flush=True)
    audit = dict(directory=str(directory), protocol_sha256=digest(protocol_path),
        complete_sha256=digest(complete_path), probes_sha256=digest(probes_path),
        n_shapes=len(shape_ids), n_geometries=len(geometry_ids), units=13455,
        chunks=len(records), full_chunk_sha_checked=True, all_features_finite=True,
        exact_coordinates_checked=True, point_order_checked=True, writes_performed=False,
        source_checkpoint_sha256=info["source_checkpoint_sha256"],
        index_sha256=hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest(),
        chunk_stamps_sha256=hashlib.sha256(json.dumps(stamps, sort_keys=True).encode()).hexdigest())
    return records, audit


def load_model(info):
    module = importlib.import_module(LOADERS[info["source_format"]])
    model, metadata = module.load_scene_v3_checkpoint(
        info["checkpoint"], setting=info["setting"], with_vision=False)
    if (int(metadata["epoch"]) != info["selected_epoch"]
            or metadata.get("source_checkpoint_sha256") != info["source_checkpoint_sha256"]):
        raise ValueError("모델 loader의 epoch/source 불일치")
    model.eval().requires_grad_(False)
    if (not hasattr(model, "object_conditioning")
            or any(name.startswith("vision.") for name, _ in model.named_parameters())):
        raise ValueError("모델에 대상 조건화가 없거나 vision parameter가 남음")
    return model


def neighbor_mode(info):
    return None if info["variant"] == "none" else ("random" if info["variant"] == "random" else "nearest")


def save_chunk(path, **payload):
    path.with_suffix(".json").unlink(missing_ok=True)
    atomic_npz(path, **payload)
    atomic_json(path.with_suffix(".json"), dict(finished=True, sha256=digest(path)))


def read_chunk(path):
    """재개 시 완료 표식 없는 부분 파일은 다시 계산한다."""
    stamp = path.with_suffix(".json")
    if not path.exists() or not stamp.exists():
        return None
    record = read_json(stamp)
    if record.get("finished") is not True or record.get("sha256") != digest(path):
        raise ValueError("이전 예측 chunk 변경 감지")
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def status(args, phase, completed, total, started):
    elapsed = time.perf_counter() - started
    atomic_json(args.out / "status.json", dict(done=False, phase=phase, setting=args.setting,
        completed=completed, total=total, elapsed_seconds=elapsed,
        eta_seconds=elapsed*(total-completed)/max(completed, 1), updated_at=now()))


def score_controls(args, source, records, model, info):
    import torch
    from espresso.metrics import batch_metrics
    from experiments.cache_local_neighbors_v3 import compute_neighbors
    samples = source.samples
    by_key = {view: defaultdict(list) for view in VIEWS}
    unique = {s["source_annotation_index"]: s for s in samples}
    for row in samples:
        for view in ("centered", "matched"):
            by_key[view][row["geometry_id"]].append(row)
    for row in unique.values():
        by_key["isolated"][row["target_shape_id"]].append(row)
    index_by_id = {s["sample_id"]: i for i, s in enumerate(samples)}
    values = {view: np.full((len(samples), 4), np.nan) for view in VIEWS}
    originals = {}
    directory = args.out / "control_predictions"
    directory.mkdir(exist_ok=True)
    frame_path = args.out / "decoder_frame_audit.json"
    if frame_path.exists():
        model.control_frame_audit = read_json(frame_path)
    mode = neighbor_mode(info)
    compute = partial(compute_neighbors, mode=mode, seed=info["seed"])
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        for number, record in enumerate(records):
            view = record["view"]
            rows, positions = [], []
            for index, key in enumerate(record["keys"]):
                for sample in by_key[view][key]:
                    rows.append(sample)
                    positions.append(index)
            ids = np.asarray([r["sample_id"] for r in rows])
            path = directory / f"{view}_{record['start']:06d}_{record['stop']:06d}.npz"
            block = read_chunk(path)
            if view not in getattr(model, "control_frame_audit", {}):
                # chunk 저장 직후 중단되어 hook 감사만 빠진 경우 첫 chunk를 다시 계산한다.
                block = None
            if block is not None:
                if not np.array_equal(block["sample_ids"], ids):
                    raise ValueError("단독 재개 sample 순서 불일치")
                metrics = block["metrics"]
                if metrics.shape != (len(rows), 4) or not np.isfinite(metrics).all():
                    raise ValueError("단독 재개 metric shape/finite 불일치")
            else:
                if digest(record["path"]) != record["sha256"]:
                    raise ValueError("평가 도중 단독 cache chunk 변경 감지")
                with np.load(record["path"], allow_pickle=False) as stored:
                    xyz, features = stored["xyz"], stored["features"]
                pairs = list(pool.map(compute, xyz)) if mode is not None else None
                truth = np.stack([source.annotations[r["source_annotation_index"]]["mask"] for r in rows]).astype(np.float32)
                collected, predictions = [], []
                for start in range(0, len(rows), args.eval_batch):
                    stop = min(start+args.eval_batch, len(rows))
                    indices = positions[start:stop]
                    points = torch.from_numpy(xyz[indices]).cuda()
                    feature = torch.from_numpy(features[indices]).cuda().float()
                    neighbors = (tuple(torch.from_numpy(np.stack([pairs[i][j] for i in indices])).cuda()
                                       for j in range(2)) if pairs is not None else None)
                    prediction = predict(model, points, feature, [s["query_en"] for s in rows[start:stop]],
                        neighbors=neighbors, fixed_frame=True, frame_label=view)
                    collected.append(batch_metrics(prediction, truth[start:stop]))
                    predictions.append(prediction)
                metrics = np.concatenate(collected)
                save_chunk(path, sample_ids=ids, metrics=metrics, predictions=np.concatenate(predictions))
            for row, metric in zip(rows, metrics):
                if view == "isolated":
                    originals[row["source_annotation_index"]] = metric
                else:
                    values[view][index_by_id[row["sample_id"]]] = metric
            if number % 20 == 0 or number+1 == len(records):
                # 중간 중단 뒤 재개하더라도 고정 좌표 forward 감사가 남는다.
                old = read_json(args.out/"decoder_frame_audit.json") if (args.out/"decoder_frame_audit.json").exists() else {}
                atomic_json(args.out/"decoder_frame_audit.json", {**old, **getattr(model, "control_frame_audit", {})})
                status(args, "controls", number+1, len(records), started)
    values["isolated"] = np.stack([originals[s["source_annotation_index"]] for s in samples])
    return values


def score_scenes(args, source, cache, neighbors, model, info):
    import torch
    from espresso.metrics import batch_metrics
    module = importlib.import_module(LOADERS[info["source_format"]])
    dataset = module.CachedSamples(source, cache, source.samples, neighbor_cache=neighbors,
                            neighbor_mode=neighbor_mode(info), neighbor_seed=info["seed"])
    options = argparse.Namespace(microbatch=args.eval_batch, workers=args.workers, seed=info["seed"])
    batches = module.homogeneous_groups(source.samples, args.eval_batch)
    values = {view: np.full((len(source.samples), 4), np.nan) for view in ("scene", "target")}
    directory = args.out / "scene_predictions"
    directory.mkdir(exist_ok=True)
    written = np.zeros(len(source.samples), dtype=bool)
    started = time.perf_counter()
    for number, batch in enumerate(module.loader(dataset, batches, options)):
        indices = np.asarray(batch["indices"])
        ids = np.asarray(batch["sample_ids"])
        if written[indices].any():
            raise ValueError("같은 장면 Test 표본을 중복 채점하려 함")
        path = directory / f"{number:06d}.npz"
        block = read_chunk(path)
        if block is not None:
            if not np.array_equal(block["indices"], indices) or not np.array_equal(block["sample_ids"], ids):
                raise ValueError("장면 재개 sample 순서 불일치")
        else:
            # object_target/GT는 model 인자에 포함하지 않는다.
            pair = tuple(v.cuda() for v in batch["neighbors"]) if "neighbors" in batch else None
            prediction = predict(model, batch["xyz"].cuda(), batch["features"].cuda().float(),
                                 batch["texts"], neighbors=pair)
            truth = batch["gt"].numpy()
            slices = [slice(int(source.geometries[source.samples[i]["geometry_id"]]["target_object_index"])*2048,
                            (int(source.geometries[source.samples[i]["geometry_id"]]["target_object_index"])+1)*2048)
                      for i in indices]
            target = np.stack([p[sl] for p, sl in zip(prediction, slices)])
            target_gt = np.stack([gt[sl] for gt, sl in zip(truth, slices)])
            block = dict(indices=indices, sample_ids=ids, predictions=prediction,
                         scene=batch_metrics(prediction, truth), target=batch_metrics(target, target_gt))
            save_chunk(path, **block)
        for view in values:
            if block[view].shape != (len(indices), 4) or not np.isfinite(block[view]).all():
                raise ValueError("장면 metric shape/finite 오류")
            values[view][indices] = block[view]
        written[indices] = True
        if number % 20 == 0 or number+1 == len(batches):
            status(args, "scenes", int(written.sum()), len(source.samples), started)
    if not written.all():
        raise ValueError("전체 Test의 일부 장면을 채점하지 않음")
    return values


def compare_parity(actual, expected):
    if actual.shape != expected.shape or actual.shape != (14496, 4):
        raise ValueError("전체 Test parity shape 오류")
    delta = np.abs(actual-expected)
    return dict(n_samples=14496, metric_order=["aIoU", "AUC", "SIM", "MAE"],
        metric_units="raw 0~1", exactly_equal=bool(np.array_equal(actual, expected)),
        max_absolute_metric_difference=delta.max(0).tolist(),
        mean_absolute_metric_difference=delta.mean(0).tolist(),
        policy="동일 checkpoint/feature/cache/좌표/text batch/순서의 전체 sample metric 비교")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-test-results", type=Path,
                        help="먼저 완료한 동일 선택 checkpoint의 전체 Test results.json; GPU 평가에 필수")
    parser.add_argument("--manifest", type=Path, default=DATA_ROOT/"datasets/laso_scene_v3_20261208/test.json")
    parser.add_argument("--control-feature-cache", type=Path, help="기본값: 기존 controls/<setting>/feature_cache")
    parser.add_argument("--feature-cache", type=Path, help="기본값: 기존 scene_v3 cache/<setting>/test")
    parser.add_argument("--neighbor-cache", type=Path, default=DATA_ROOT/"cache/scene_v3_neighbors_20261208/test")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cpu-check", action="store_true", help="전체 Test와 기존 cache만 읽기 검증; 출력 파일/모델/GPU 생성 없음")
    args = parser.parse_args(argv)
    if min(args.eval_batch, args.cpu_threads) < 1 or args.workers < 0:
        parser.error("batch/CPU thread는 양수, worker는 0 이상이어야 함")
    if not args.cpu_check and args.reference_test_results is None:
        parser.error("GPU 평가에는 --reference-test-results가 필요함")
    args.out = args.out.resolve()
    args.control_feature_cache = args.control_feature_cache or CONTROL_CACHE_ROOT/args.setting/"feature_cache"
    args.feature_cache = args.feature_cache or DATA_ROOT/"cache/scene_v3_20261208"/args.setting/"test"
    return args


def run(args):
    import torch
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    started = time.perf_counter()
    torch.set_num_threads(args.cpu_threads)
    info = checkpoint_info(args.checkpoint, args.setting, args.expected_checkpoint_sha256)
    source = SceneDatasetV3(args.manifest)
    sample_ids = validate_samples(source)
    geometry_audit = cpu_audit(source, sorted(source.samples_by_geometry))
    scene_cache = SceneFeatureCache(args.feature_cache, source, info["source_checkpoint_sha256"])
    if not scene_cache.metadata.get("all_features_finite"):
        raise ValueError("장면 feature cache의 전체 finite 검사 표식이 없음")
    records, cache_audit = validate_control_cache(args.control_feature_cache, source, info)
    reference = reference_info = None
    if args.reference_test_results is not None:
        reference, reference_info = validate_reference(args.reference_test_results, source, info, args.eval_batch)
    if args.cpu_check:
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU 검사에서 CUDA가 초기화됨")
        result = dict(cpu_check_passed=True, geometry=geometry_audit, cache=cache_audit,
            checkpoint=info, reference_checked=reference_info is not None, gpu_initialized=False,
            elapsed_seconds=time.perf_counter()-started)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2"):
        raise RuntimeError("GPU 0/1/2 중 한 개만 허용하며 GPU3은 사용 금지")
    if not args.out.is_relative_to(DATA_ROOT) or args.out == DATA_ROOT:
        raise ValueError("출력은 /4T/data/affordance의 새 하위 폴더여야 함")
    protected = [args.control_feature_cache.resolve().parent, args.feature_cache.resolve(),
                 args.reference_test_results.resolve().parent, args.checkpoint.resolve().parent]
    if any(args.out == p or args.out.is_relative_to(p) or p.is_relative_to(args.out) for p in protected):
        raise ValueError("원본 cache/checkpoint/Test 폴더와 출력 경로가 겹침")
    neighbors = (LocalNeighborCache(args.neighbor_cache, source, mode="nearest", view="scene")
                 if neighbor_mode(info) == "nearest" else None)
    files = [Path(__file__), ROOT/"experiments/evaluate_test_controls_v3.py",
        ROOT/"experiments/evaluate_scene_v3_test.py", ROOT/"experiments/scene_dataset_v3.py",
        ROOT/"experiments/object_conditioning_v3.py", ROOT/"experiments/train_object_conditioning_v3.py",
        ROOT/"experiments/local_field_ablation.py", ROOT/"experiments/local_feature_ablation_v3.py",
        ROOT/"experiments/cache_local_neighbors_v3.py", ROOT/"experiments/cache_scene_v3_training.py",
        ROOT/"experiments/evaluate_scene_dataset_v3.py", ROOT/"espresso/espresso/model.py",
        ROOT/"espresso/espresso/metrics.py", ROOT/(LOADERS[info["source_format"]].replace(".", "/")+".py")]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
    identity = dict(checkpoint_info=info, manifest=str(args.manifest.resolve()), manifest_sha256=digest(args.manifest),
        sample_ids_sha256=hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        source_sha256=hashes, control_cache_audit=cache_audit, scene_cache_identity=scene_cache.identity,
        reference=reference_info, neighbor_mode=neighbor_mode(info),
        neighbor_identity=neighbors.identity if neighbors is not None else None,
        eval_batch=args.eval_batch, n_samples=14496, training=False, selection_uses_test=False,
        policy="단독은 GT 경계 기반 원인 진단; 전체 장면 forward에는 GT/target mask 미입력",
        normalization="단독 PF cache는 고정 좌표; decoder PE normalize도 우회하고 실제 입력 hook 검사",
        feature_policy="기존 float16 cache 읽기 전용; PartField 특징 재추출 없음")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out/"protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path)["identity"] != identity:
            raise ValueError("기존 평가 출력의 고정 identity가 다름")
        if (args.out/"results.json").exists():
            previous = read_json(args.out/"results.json")
            if (previous.get("done") and previous.get("finished")
                    and previous.get("metrics_sha256") == digest(args.out/"sample_metrics.npz")
                    and previous.get("scene_parity", {}).get("exactly_equal")):
                print(json.dumps(dict(already_finished=True, out=str(args.out))), flush=True)
                return previous
            raise ValueError("기존 완료 결과 또는 metric 파일 불일치")
    elif list(args.out.iterdir()):
        raise ValueError("protocol 없는 기존 출력 폴더를 보존함")
    else:
        atomic_json(protocol_path, dict(identity=identity, started_at=now(), command=[sys.executable, *sys.argv]))
    args._owns_output = True
    atomic_json(args.out/"cpu_audit.json", geometry_audit)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 사용 가능한 GPU 한 개를 지정해야 함")
    torch.set_num_interop_threads(1)
    random.seed(info["seed"])
    np.random.seed(info["seed"])
    torch.manual_seed(info["seed"])
    torch.cuda.manual_seed_all(info["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    model = load_model(info)
    from experiments.evaluate_scene_dataset_v3 import install_text_cache
    original_text, _ = install_text_cache(model, [s["query_en"] for s in source.samples])
    controls = score_controls(args, source, records, model, info)
    frame_audit = read_json(args.out/"decoder_frame_audit.json")
    if any(frame_audit.get(view, {}).get("actual_pe_input_exactly_matches_fixed_coordinates") is not True for view in VIEWS):
        raise ValueError("단독 3조건 decoder 재정규화 우회 감사가 완료되지 않음")
    # 전체 장면은 기존 Test와 text batch/순서를 맞춰 정확한 parity를 확인한다.
    model.text.forward = original_text
    scenes = score_scenes(args, source, scene_cache, neighbors, model, info)
    parity = compare_parity(scenes["scene"], reference)
    atomic_json(args.out/"scene_parity.json", parity)
    if not parity["exactly_equal"]:
        raise ValueError("동일 선택 모델의 기존 전체 Test와 sample metric 불일치; 완료 처리하지 않음")
    heldout = np.asarray([s["heldout"] for s in source.samples])
    counts = np.asarray([s["n_objects"] for s in source.samples])
    raw = {**controls, **scenes}
    output = {view: grouped_metrics(raw[view], source.samples, heldout, counts, sample_ids) for view in ALL_VIEWS}
    arrays = dict(sample_ids=np.asarray(sample_ids), n_objects=counts, heldout=heldout,
        source_annotation_indices=np.asarray([s["source_annotation_index"] for s in source.samples]),
        geometry_ids=np.asarray([s["geometry_id"] for s in source.samples]),
        gap_key=np.asarray([s["gap_key"] for s in source.samples]), **raw)
    for path, sha in ((args.checkpoint, info["checkpoint_sha256"]),
            (info["source_checkpoint"], info["source_checkpoint_sha256"]),
            (args.manifest, identity["manifest_sha256"]),
            (reference_info["results_file"], reference_info["results_sha256"]),
            (reference_info["metrics_file"], reference_info["metrics_sha256"]),
            (reference_info["protocol_file"], reference_info["protocol_sha256"])):
        if digest(path) != sha:
            raise ValueError("평가 도중 checkpoint/manifest/참조 Test 변경 감지")
    if any(digest(ROOT/rel) != sha for rel, sha in hashes.items()):
        raise ValueError("평가 도중 코드 변경 감지")
    for name in ("protocol", "complete", "probes"):
        if digest(args.control_feature_cache/f"{name}.json") != cache_audit[f"{name}_sha256"]:
            raise ValueError("평가 도중 기존 단독 feature cache metadata 변경 감지")
    atomic_npz(args.out/"sample_metrics.npz", **arrays)
    result = dict(**info, finished=True, done=True, split="test", views=output,
        training_run=False, selection_uses_test=False, n_samples=14496,
        n_unique_annotations=len({s["source_annotation_index"] for s in source.samples}),
        n_shapes=cache_audit["n_shapes"], n_geometries=cache_audit["n_geometries"],
        manifest=str(args.manifest), manifest_sha256=identity["manifest_sha256"],
        reference_test=reference_info, scene_parity=parity, decoder_frame_audit=frame_audit,
        feature_cache_reused_read_only=True, partfield_features_extracted=0,
        metrics_file=str(args.out/"sample_metrics.npz"), metrics_sha256=digest(args.out/"sample_metrics.npz"),
        protocol_file=str(protocol_path), protocol_sha256=digest(protocol_path),
        metric_order=["aIoU", "AUC", "SIM", "MAE"], metric_units="aIoU/AUC/SIM percent; MAE raw",
        stored_metric_units="all raw 0~1 per sample", elapsed_seconds=time.perf_counter()-started,
        peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), finished_at=now())
    lines = ["# 대상 조건화 모델의 전체 Test 크기·위치 진단", "",
        f"{args.setting}, 선택 epoch {info['selected_epoch']}, 전체 Test 14,496개. Test로 checkpoint를 재선택하지 않음.", "",
        "| 일반 단독 | 크기만 축소 단독 | 크기·위치 유지 단독 | 장면 대상 crop | 장면 전체 |",
        "|---:|---:|---:|---:|---:|", "| " + " | ".join(f"{output[v]['overall']['aIoU']:.4f}" for v in ALL_VIEWS) + " |", "",
        "수치는 aIoU(%). 단독 조건과 장면 대상 crop은 같은 대상의 2,048개 점과 soft GT를 비교함.",
        "일반 단독은 고유 annotation 2,416개를 장면 6조건에 동일하게 대응함. 축소 조건은 전체 14,496개를 평가함.",
        "단독은 GT 경계를 이용한 원인 진단임. 전체 장면은 GT 입력 없이 예측하고, 대상 crop은 예측 이후 채점 범위만 제한함.",
        "기존 PartField cache를 읽기만 했으며 추가 feature 추출은 0회임. 단독에서 PartField 및 decoder PE 재정규화 우회를 검사함.",
        "동일 checkpoint의 기존 전체 Test와 14,496개 sample의 4지표가 정확히 일치함.",
        "단독 text cache는 BF16 text batch 차이에 따른 미세 수치 차이가 있을 수 있음. 장면 parity와 단독 비교의 bitwise 동일성은 별개임.",
        "물체 수·간격·heldout별 표는 results.json의 views에 기록함. 원본 단독→축소 단독은 크기, 축소→크기·위치는 위치, 크기·위치→장면 대상 crop은 주변 물체 효과를 진단함."]
    report_tmp = args.out/"report.md.tmp"
    report_tmp.write_text("\n".join(lines)+"\n")
    report_tmp.replace(args.out/"report.md")
    atomic_json(args.out/"results.json", result)
    atomic_json(args.out/"status.json", dict(done=True, finished=True, phase="complete", updated_at=now(),
        elapsed_seconds=result["elapsed_seconds"], total_samples=14496, completed_samples=14496))
    print(json.dumps(dict(finished=True, setting=args.setting, views={v: output[v]["overall"] for v in ALL_VIEWS}), ensure_ascii=False), flush=True)
    del model
    gc.collect()
    return result


if __name__ == "__main__":
    arguments_ = arguments()
    try:
        run(arguments_)
    except Exception as error:
        if getattr(arguments_, "_owns_output", False):
            atomic_json(arguments_.out/"status.json", dict(done=False, failed=True,
                phase="failed", error=str(error), updated_at=now()))
        raise

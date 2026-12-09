"""최종 Espresso snapshot으로 LASO 합성 다중 물체 장면 feature를 추출한다.

PartField에는 장면 전체 2,048점을 한 번에 넣는다. 물체 ID·target mask·GT는
encoder 입력에 사용하지 않으며 학습과 분석용 배열로 별도 보존한다. 각 batch만
생성하고 feature/좌표/GT를 mmap에 바로 기록하여 전체 장면 배열을 RAM에 쌓지 않는다.

--out에는 setting별 cache root를 지정한다. 출력은 그 아래 train_clean,
train_augmented 또는 val_clean이다. 완료 cache는 정확한 identity 일치 시에만
재사용하고 부분 결과는 덮어쓰지 않는다. GPU UUID 한 개의 독점 실행만 허용한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.cache_espresso_snapshot import (
    atomic_new_json, checked_features, digest, load_snapshot, now,
)
from experiments.geometry_robustness import transform_points

AUGMENTATIONS = ("rotate_z_m45", "rotate_z45", "rotate_x45", "rotate_x_m45", "anisotropic_train")
ARRAYS = dict(features=(np.dtype("float16"), (2048, 448)),
              xyz=(np.dtype("float32"), (2048, 3)),
              heatmap=(np.dtype("float32"), (2048,)),
              target_mask=(np.dtype("bool"), (2048,)),
              object_index=(np.dtype("int8"), (2048,)))
ITEM_FIELDS = ("text", "scene_id", "n_objects", "layout", "heldout", "source_pair_index",
               "source_shape_id", "object_ids", "object_classes", "target_objects", "target_class",
               "affordance", "family_id", "geometry", "sampling", "gt_sampling")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--condition", choices=("clean", "augmented"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--n-scenes", type=int, default=None, help="validation 고정 subset만 허용; 기본 전체")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-cap-gib", type=float, default=40)
    parser.add_argument("--dry-run", action="store_true", help="GPU 초기화·파일 생성 없이 계획만 확인")
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error("고정한 최종 checkpoint 파일이 필요함")
    if args.split == "val" and args.condition != "clean":
        parser.error("validation cache는 clean만 허용함")
    if args.split == "train" and args.n_scenes is not None:
        parser.error("train은 annotation 전체를 사용하며 n-scenes 축소를 허용하지 않음")
    if args.n_scenes is not None and args.n_scenes < 1:
        parser.error("n-scenes는 양수여야 함")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size와 threads는 양수여야 함")
    if not math.isfinite(args.memory_cap_gib) or args.memory_cap_gib <= 0:
        parser.error("memory-cap-gib는 유한한 양수여야 함")
    return args


def augmentation_for_scene(seed, index):
    """같은 seed/index의 장면은 모든 epoch에서 같은 증강 view를 가진다."""
    number = (int(seed) + 1) * 7_000_003 + int(index)
    return AUGMENTATIONS[random.Random(number).randrange(len(AUGMENTATIONS))]


def source_hashes():
    paths = [Path(__file__).resolve()]
    paths += [ROOT / name for name in (
        "experiments/final_scene_data.py", "experiments/cache_espresso_snapshot.py",
        "experiments/geometry_robustness.py", "espresso/espresso/model.py", "espresso/espresso/data.py",
    )]
    paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"JSON으로 보존할 수 없는 metadata: {type(value).__name__}")


def array_contract(count):
    return {name: dict(shape=[count, *shape], dtype=str(dtype),
                       data_bytes=int(count * np.prod(shape) * dtype.itemsize))
            for name, (dtype, shape) in ARRAYS.items()}


def cache_identity(args, dataset, checkpoint_sha, sources):
    protocol = plain(dataset.protocol())
    for name in ("data_sha256", "source_sha256", "scene_order_sha256"):
        if name not in protocol:
            raise ValueError(f"장면 dataset protocol에 필수 identity가 없음: {name}")
    if not isinstance(protocol["scene_order_sha256"], str) or len(protocol["scene_order_sha256"]) != 64:
        raise ValueError("scene_order_sha256은 전체 scene_id 순서의 SHA256이어야 함")
    combined_sources = dict(sources)
    for name, sha256 in protocol["source_sha256"].items():
        if name in combined_sources and combined_sources[name] != sha256:
            raise ValueError(f"dataset 생성 이후 소스가 변경됨: {name}")
        combined_sources[name] = sha256
    return dict(schema_version=1, checkpoint_sha256=checkpoint_sha,
        setting=args.setting, split=args.split, condition=args.condition,
        n_scenes=len(dataset), n_points=2048, array_shape=[len(dataset), 2048, 448],
        array_dtype="float16", arrays=array_contract(len(dataset)),
        seed=args.seed, batch_size=args.batch_size,
        source_sha256=combined_sources, data_sha256=protocol["data_sha256"],
        scene_order_sha256=protocol["scene_order_sha256"], dataset_protocol=protocol,
        augmentation=dict(enabled=args.condition == "augmented", conditions=list(AUGMENTATIONS),
            selection="random.Random((seed + 1) * 7000003 + scene_index).randrange(5)",
            point_order_preserved=True, views_per_augmented_scene=1,
            training_policy="train에서 clean 50%와 같은 scene의 고정 augmented view 50%를 선택"),
        encoder_input="전체 장면 xyz[2048,3]만 전달; GT/instance/target 정보는 encoder에 전달하지 않음",
        precision=dict(encoder_autocast="bfloat16", encoder_return="float32", stored="float16",
                       tf32_matmul=True, tf32_cudnn=True))


def validate_completed(directory, identity):
    directory = Path(directory)
    if not directory.exists():
        return None
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("cache 경로는 실제 디렉터리여야 함")
    metadata_path = directory / "complete.json"
    if not metadata_path.is_file():
        raise FileExistsError(f"부분 cache는 덮어쓰거나 자동 재개하지 않음: {directory}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("identity") != identity:
        raise ValueError(f"완료 cache의 checkpoint/장면/소스/수치 설정이 다름: {directory}")
    for name, contract in identity["arrays"].items():
        path = directory / f"{name}.npy"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"완료 cache 배열이 없거나 symlink임: {path}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(values.shape) != contract["shape"] or str(values.dtype) != contract["dtype"]:
            raise ValueError(f"완료 cache 배열 shape/dtype 불일치: {name}")
        if path.stat().st_size != metadata["files"][name]["bytes"]:
            raise ValueError(f"완료 cache 파일 크기 불일치: {name}")
        probe = np.ascontiguousarray(values[:min(3, len(values))])
        if hashlib.sha256(probe.tobytes()).hexdigest() != metadata["files"][name]["first_scenes_sha256"]:
            raise ValueError(f"완료 cache의 첫 장면 내용이 변경됨: {name}")
        if name == "features":
            checked_features(probe, len(probe))
    items_path = directory / "items.json"
    if items_path.is_symlink() or digest(items_path) != metadata["items_sha256"]:
        raise ValueError("완료 cache items metadata가 변경됨")
    items = json.loads(items_path.read_text())
    if len(items) != identity["n_scenes"]:
        raise ValueError("items 개수와 scene 수가 다름")
    if hashlib.sha256("\n".join(item["scene_id"] for item in items).encode()).hexdigest() != identity["scene_order_sha256"]:
        raise ValueError("items의 scene 순서가 dataset protocol과 다름")
    return metadata


def checked_item(item, index, split, condition, seed):
    xyz = np.asarray(item["xyz"], dtype=np.float32)
    heatmap = np.asarray(item["heatmap"], dtype=np.float32)
    target = np.asarray(item["target_mask"], dtype=bool)
    object_index = np.asarray(item["object_index"])
    if xyz.shape != (2048, 3) or any(array.shape != (2048,) for array in (heatmap, target, object_index)):
        raise ValueError(f"scene {index}의 점/GT 배열 shape가 다름")
    if not np.isfinite(xyz).all() or not np.isfinite(heatmap).all():
        raise FloatingPointError(f"scene {index}에 유한하지 않은 좌표/GT가 있음")
    if np.any(heatmap < 0) or np.any(heatmap > 1) or np.any(heatmap[~target] != 0):
        raise ValueError(f"scene {index}의 heatmap 범위 또는 distractor GT가 잘못됨")
    if not np.issubdtype(object_index.dtype, np.integer) or not target.any():
        raise ValueError(f"scene {index}의 object_index/target mask가 잘못됨")
    n_objects = int(item["n_objects"])
    if not 2 <= n_objects <= 127 or not np.array_equal(np.unique(object_index), np.arange(n_objects)):
        raise ValueError(f"scene {index}의 물체 수/instance index 범위가 잘못됨")
    if len(np.unique(object_index[target])) != 1:
        raise ValueError(f"scene {index}의 target이 한 물체가 아님")
    if split == "train" and int(item["source_pair_index"]) != index:
        raise ValueError("train scene 순서가 필터링한 LASO annotation 순서와 다름")
    if not isinstance(item["text"], str) or not item["text"] or not isinstance(item["scene_id"], str):
        raise ValueError("scene text/scene_id가 유효하지 않음")
    transform = augmentation_for_scene(seed, index) if condition == "augmented" else "clean"
    if transform != "clean":
        xyz = transform_points(xyz, transform)
    arrays = dict(xyz=np.ascontiguousarray(xyz, dtype=np.float32),
                  heatmap=np.ascontiguousarray(heatmap, dtype=np.float32),
                  target_mask=np.ascontiguousarray(target, dtype=bool),
                  object_index=np.ascontiguousarray(object_index, dtype=np.int8))
    # 배열을 JSON list로 복제하면 items 전체 로딩이 수 GB가 될 수 있다.
    # 장면 재생성용 index와 작은 의미 정보만 보존하고, 추가 점 배열/변환은 hash로 남긴다.
    metadata = {key: plain(item[key]) for key in ITEM_FIELDS if key in item}
    omitted_arrays = {}
    for name, value in item.items():
        if name not in ARRAYS and name not in ITEM_FIELDS and isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            omitted_arrays[name] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                        sha256=hashlib.sha256(array.tobytes()).hexdigest())
    metadata["omitted_array_digests"] = omitted_arrays
    metadata.update(cache_index=index, augmentation=transform)
    for required in ("heldout", "layout", "source_pair_index"):
        if required not in metadata:
            raise ValueError(f"scene metadata에 {required}가 없음")
    return arrays, metadata


def exclusive_gpu_guard(cap_gib):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("CUDA_VISIBLE_DEVICES에 물리 GPU UUID 한 개를 지정해야 함")
    def query(fields, scope):
        output = subprocess.check_output(["nvidia-smi", f"--id={visible}",
            f"--query-{scope}={fields}", "--format=csv,noheader,nounits"], text=True)
        return [[part.strip() for part in row] for row in csv.reader(io.StringIO(output)) if row]
    rows = query("uuid,name,memory.free,memory.total", "gpu")
    if len(rows) != 1 or rows[0][0] != visible:
        raise RuntimeError("지정 GPU UUID를 확인하지 못함")
    apps = query("gpu_uuid,pid,used_memory", "compute-apps")
    for row in apps:
        if len(row) != 3 or row[0] != visible or int(row[1]) != os.getpid():
            raise RuntimeError(f"독점 추출 GPU에 다른 compute process가 있음: {row}")
    free_gib = float(rows[0][2]) / 1024
    if free_gib < cap_gib + 2:
        raise RuntimeError(f"GPU 여유 메모리가 cap+2GiB보다 작음: {free_gib:.2f}GiB")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA GPU가 정확히 한 개 보여야 함")
    return dict(uuid=visible, name=rows[0][1], free_gib=free_gib,
                total_gib=float(rows[0][3]) / 1024, exclusive_at_start=True,
                memory_cap_gib=cap_gib, checked_at_utc=now())


def write_cache(dataset, directory, identity, infer, provenance):
    """추론 함수만 주입해 실제 GPU 없이 배열/metadata 저장 계약을 검사할 수 있다."""
    ready = validate_completed(directory, identity)
    if ready is not None:
        print(f"[reuse] {directory}", flush=True)
        return ready
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    atomic_new_json(directory / "protocol.json", dict(identity=identity, **provenance))
    count, batch_size = identity["n_scenes"], identity["batch_size"]
    banks = {name: np.lib.format.open_memmap(directory / f"{name}.partial.npy", mode="w+",
        dtype=np.dtype(contract["dtype"]), shape=tuple(contract["shape"]))
        for name, contract in identity["arrays"].items()}
    hashes = {name: hashlib.sha256() for name in banks}
    items, first_features, repeated_features = [], [], []
    transforms, layouts = Counter(), Counter()
    first_batches = []
    started = time.perf_counter()
    build_seconds = infer_seconds = write_seconds = 0.0
    try:
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            stage = time.perf_counter()
            extracted = [checked_item(dataset[index], index, identity["split"],
                identity["condition"], identity["seed"]) for index in range(start, stop)]
            batch = {name: np.stack([arrays[name] for arrays, _ in extracted])
                     for name in ("xyz", "heatmap", "target_mask", "object_index")}
            build_elapsed = time.perf_counter() - stage
            build_seconds += build_elapsed
            stage = time.perf_counter()
            # 장면 전체 좌표만 encoder에 전달한다.
            features = checked_features(infer(torch.from_numpy(batch["xyz"])), stop - start)
            infer_elapsed = time.perf_counter() - stage
            infer_seconds += infer_elapsed
            if start < 3:
                repeated = checked_features(infer(torch.from_numpy(batch["xyz"])), stop - start)
                n_probe = min(3 - start, stop - start)
                first_features.append(features[:n_probe].copy())
                repeated_features.append(repeated[:n_probe].copy())
            batch["features"] = features
            stage = time.perf_counter()
            for name, array in batch.items():
                banks[name][start:stop] = array
                hashes[name].update(np.ascontiguousarray(array).tobytes())
            for _, metadata in extracted:
                items.append(metadata)
                transforms[metadata["augmentation"]] += 1
                layouts[str(metadata["layout"])] += 1
            write_elapsed = time.perf_counter() - stage
            write_seconds += write_elapsed
            if len(first_batches) < 3:
                first_batches.append(dict(start=start, stop=stop, scene_build_seconds=build_elapsed,
                    encoder_seconds=infer_elapsed, write_seconds=write_elapsed,
                    encoder_scenes_per_second=(stop - start) / max(infer_elapsed, 1e-12)))
                if len(first_batches) == min(3, math.ceil(count / batch_size)):
                    atomic_new_json(directory / "initial_timing.json", dict(batches=first_batches,
                        total_scenes=count, batch_size=batch_size,
                        note="초기 배치의 장면 생성·encoder·쓰기 시간이며 전체 종료 시간과 다름"))
            if start == 0 or stop == count or start % (batch_size * 25) == 0:
                elapsed = time.perf_counter() - started
                record = dict(event="scene_cache", setting=identity["setting"], split=identity["split"],
                    condition=identity["condition"], completed=stop, total=count,
                    elapsed_seconds=elapsed, scenes_per_second=stop / max(elapsed, 1e-12),
                    estimated_remaining_seconds=elapsed / stop * (count - stop),
                    scene_build_seconds=build_seconds, encoder_seconds=infer_seconds,
                    write_seconds=write_seconds)
                print(json.dumps(record, ensure_ascii=False), flush=True)
                with (directory / "progress.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        for values in banks.values():
            values.flush()
    finally:
        banks.clear()
    order_sha = hashlib.sha256("\n".join(item["scene_id"] for item in items).encode()).hexdigest()
    if order_sha != identity["scene_order_sha256"]:
        raise RuntimeError("실제로 생성된 장면 순서가 dataset protocol과 다름")
    for name in identity["arrays"]:
        (directory / f"{name}.partial.npy").replace(directory / f"{name}.npy")
    atomic_new_json(directory / "items.json", items)
    files = {}
    for name in identity["arrays"]:
        path = directory / f"{name}.npy"
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        files[name] = dict(bytes=path.stat().st_size, data_sha256=hashes[name].hexdigest(),
            first_scenes_sha256=hashlib.sha256(np.ascontiguousarray(values[:min(3, count)]).tobytes()).hexdigest())
        del values
    first = np.concatenate(first_features).astype(np.float64)
    repeated = np.concatenate(repeated_features).astype(np.float64)
    error = first - repeated
    repeatability = dict(scenes=len(first), all_finite=True, nonzero_per_scene=True,
        bitwise_equal=bool(np.array_equal(first, repeated)),
        max_absolute_error=float(np.abs(error).max()),
        relative_rms=float(np.sqrt(np.mean(error * error)) /
                           max(float(np.sqrt(np.mean(first * first))), 1e-30)),
        interpretation="같은 배치 반복 수치 진단이며 임의 허용 오차로 통과 판정하지 않음")
    elapsed = time.perf_counter() - started
    metadata = dict(identity=identity, completed_at_utc=now(), files=files,
        items_sha256=digest(directory / "items.json"), scene_order_sha256=order_sha,
        source_pair_index_order_sha256=hashlib.sha256(
            "\n".join(str(item["source_pair_index"]) for item in items).encode()).hexdigest(),
        augmentation_counts=dict(transforms), layout_counts=dict(layouts),
        repeatability_first_scenes=repeatability, initial_timing=first_batches,
        elapsed_seconds=elapsed, scenes_per_second=count / max(elapsed, 1e-12),
        stage_seconds=dict(scene_build=build_seconds, encoder=infer_seconds, write=write_seconds),
        completion="모든 장면의 finite/nonzero/GT 대응과 순서 검사 후 배열·items·완료 metadata 확정")
    atomic_new_json(directory / "complete.json", metadata)
    return metadata


def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from experiments.final_scene_data import FinalLASOSceneDataset
    dataset = FinalLASOSceneDataset(args.data_root, split=args.split, setting=args.setting,
        seed=args.seed, n_scenes=args.n_scenes, n_points=2048)
    expected = 16120 if args.setting == "seen" else 11558
    if args.split == "train" and len(dataset) != expected:
        raise ValueError("train scene 수가 전체 LASO annotation 수와 다름")
    if args.split == "val" and args.n_scenes is None and len(dataset) != 1215:
        raise ValueError("전체 validation scene 수가 1,215개가 아님")
    weights, selection = load_snapshot(args.checkpoint, args.setting)
    checkpoint_sha = digest(args.checkpoint)
    sources = source_hashes()
    identity = cache_identity(args, dataset, checkpoint_sha, sources)
    sources = identity["source_sha256"]
    directory = args.out / f"{args.split}_{args.condition}"
    ready = validate_completed(directory, identity)
    plan = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
        selection=selection, directory=str(directory.resolve()), n_scenes=len(dataset),
        split=args.split, setting=args.setting, condition=args.condition,
        arrays=identity["arrays"], total_array_data_bytes=sum(value["data_bytes"] for value in identity["arrays"].values()),
        scene_order_sha256=identity["scene_order_sha256"], batch_size=args.batch_size,
        threads=args.threads, seed=args.seed, memory_cap_gib=args.memory_cap_gib,
        completed_cache_reused=ready is not None, dry_run=args.dry_run,
        cpu_memory_policy="dataset와 현재 batch만 유지; 전체 feature/xyz/GT는 mmap에 기록")
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run or ready is not None:
        return plan
    probe_parent = args.out
    while not probe_parent.exists():
        probe_parent = probe_parent.parent
    needed = plan["total_array_data_bytes"] + 2 * 2**30
    if shutil.disk_usage(probe_parent).free < needed:
        raise RuntimeError("cache 배열과 2GiB 여유를 기록할 디스크 공간이 부족함")
    gpu = exclusive_gpu_guard(args.memory_cap_gib)
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_cap_gib * 2**30 / capacity))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    from espresso.model import PartFieldEncoder
    model = PartFieldEncoder(None)
    model.load_state_dict(weights, strict=True)
    del weights
    model.cuda().requires_grad_(False).eval()
    if any(parameter.requires_grad for parameter in model.parameters()) or any(module.training for module in model.modules()):
        raise RuntimeError("PartField가 완전히 freeze/eval 상태가 아님")
    provenance = dict(created_at_utc=now(), checkpoint=str(args.checkpoint.resolve()),
        selection=selection, command=[sys.executable, *sys.argv], gpu=gpu,
        frozen=True, eval_statistics=True, normal_encoder_calls_per_scene=1,
        initial_repeatability_probe_extra_forward=True,
        inference_input="xyz only; 전체 장면 2048점", instance_gt_used_by_encoder=False,
        text_encoder_used=False, environment=dict(python=sys.version, torch=torch.__version__,
            numpy=np.__version__, cuda=torch.version.cuda, cpu_threads=torch.get_num_threads()))

    @torch.no_grad()
    def infer(xyz):
        return model(xyz.cuda(non_blocking=True)).half().cpu().numpy()

    result = write_cache(dataset, directory, identity, infer, provenance)
    if {name: digest(ROOT / name) for name in sources} != sources or digest(args.checkpoint) != checkpoint_sha:
        raise RuntimeError("추출 중 source 또는 고정 checkpoint가 변경됨. 결과 사용 전 확인 필요")
    print(json.dumps(dict(status="complete", directory=str(directory),
        elapsed_seconds=result["elapsed_seconds"], scenes_per_second=result["scenes_per_second"],
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30), ensure_ascii=False), flush=True)
    return plan


if __name__ == "__main__":
    main()

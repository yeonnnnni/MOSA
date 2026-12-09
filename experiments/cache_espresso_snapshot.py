"""고정한 Espresso checkpoint의 학습된 PartField로 LASO feature를 추출한다.

train/val만 지원한다. 기존 공식 encoder cache를 재사용하지 않으며, 같은
checkpoint·데이터·소스·수치 설정의 완료 cache만 재사용한다. 부분 cache는
자동 재개하거나 덮어쓰지 않는다. GPU 배정과 기존 작업 보호는 실행자가 담당한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.geometry_robustness import transform_points

CONDITIONS = ("clean", "rotate_z_m45", "rotate_z45", "rotate_x45",
              "rotate_x_m45", "anisotropic_train")
N_POINTS, FEATURE_DIM = 2048, 448
SCHEMA_VERSION = 1


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_new_json(path, value):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"기존 메타데이터를 덮어쓰지 않음: {path}")
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["clean"])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-cap-gib", type=float, default=32)
    parser.add_argument("--dry-run", action="store_true", help="GPU 초기화·파일 생성 없이 계획 확인")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size와 threads는 양수여야 함")
    if not math.isfinite(args.memory_cap_gib) or args.memory_cap_gib <= 0:
        parser.error("memory-cap-gib는 유한한 양수여야 함")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("conditions에 중복이 있음")
    if not args.checkpoint.is_file():
        parser.error("고정한 checkpoint 파일이 필요함")
    return args


def source_hashes():
    paths = [Path(__file__).resolve()]
    paths += [ROOT / name for name in (
        "experiments/geometry_robustness.py", "experiments/train_espresso_baseline.py",
        "espresso/espresso/model.py", "espresso/espresso/data.py",
    )]
    paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def load_snapshot(path, setting):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("setting") != setting or saved.get("incomplete_epoch", False):
        raise ValueError("checkpoint setting이 다르거나 완료 epoch의 checkpoint가 아님")
    if not isinstance(saved.get("model"), dict):
        raise ValueError("model state_dict가 없는 checkpoint임")
    weights = {key.removeprefix("vision."): value for key, value in saved["model"].items()
               if key.startswith("vision.")}
    if not weights or not any(key.startswith("pvcnn.") for key in weights) or not any(
            key.startswith("triplane_transformer.") for key in weights):
        raise ValueError("학습된 PartField vision state_dict를 찾지 못함")
    selection = dict(epoch=int(saved["epoch"]), step=int(saved["step"]),
                     setting=setting, validation=saved.get("validation"),
                     best_val_aIoU=saved.get("best"),
                     vision_state_keys=len(weights),
                     vision_state_elements=sum(value.numel() for value in weights.values()))
    return weights, selection


def cache_identity(args, dataset, condition, checkpoint_sha, sources, data_hashes):
    shape_ids = [str(value) for value in dataset.shape_ids]
    if not shape_ids or shape_ids != sorted(shape_ids) or len(shape_ids) != len(set(shape_ids)):
        raise ValueError("shape_ids는 정렬된 고유 목록이어야 함")
    return dict(schema_version=SCHEMA_VERSION, checkpoint_sha256=checkpoint_sha,
                setting=args.setting, split=args.split, condition=condition,
                shape_ids=shape_ids,
                shapes_sha256=hashlib.sha256("\n".join(shape_ids).encode()).hexdigest(),
                pair_count=len(dataset), unique_shapes=len(shape_ids),
                array_shape=[len(shape_ids), N_POINTS, FEATURE_DIM], array_dtype="float16",
                seed=args.seed, batch_size=args.batch_size,
                source_sha256=sources, data_sha256=data_hashes,
                geometry="LASO pc_normalize 후 transform_points; PartField 내부 bbox 정규화",
                precision=dict(encoder_autocast="bfloat16", encoder_return="float32",
                               stored="float16", tf32_matmul=True, tf32_cudnn=True))


def transformed_batch(dataset, start, stop, condition):
    xyz = dataset.points[start:stop].numpy()
    if condition != "clean":
        xyz = np.stack([transform_points(points, condition) for points in xyz])
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    if xyz.shape != (stop - start, N_POINTS, 3) or not np.isfinite(xyz).all():
        raise ValueError("좌표 shape 또는 유한성 검사 실패")
    return torch.from_numpy(xyz)


def checked_features(value, count):
    value = np.asarray(value)
    if value.shape != (count, N_POINTS, FEATURE_DIM) or value.dtype != np.float16:
        raise ValueError(f"feature shape/dtype 불일치: {value.shape}/{value.dtype}")
    if not np.isfinite(value).all():
        raise FloatingPointError("유한하지 않은 feature가 있음")
    if not np.all(np.any(value != 0, axis=(1, 2))):
        raise FloatingPointError("모든 feature 값이 0인 shape가 있음")
    return np.ascontiguousarray(value)


def validate_completed(directory, identity):
    """완료 identity 및 배열 계약이 같은 cache만 재사용한다."""
    directory = Path(directory)
    if not directory.exists():
        return None
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"cache 디렉터리가 유효하지 않음: {directory}")
    metadata_path, array_path = directory / "complete.json", directory / "features.npy"
    if not metadata_path.is_file() or not array_path.is_file():
        raise FileExistsError(f"부분 cache는 자동 재개하지 않음: {directory}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("identity") != identity:
        raise ValueError(f"완료 cache의 checkpoint/데이터/소스/설정이 다름: {directory}")
    values = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if list(values.shape) != identity["array_shape"] or values.dtype != np.float16:
        raise ValueError(f"완료 cache 배열 shape/dtype 불일치: {directory}")
    if array_path.stat().st_size != metadata["array_file_bytes"]:
        raise ValueError(f"완료 cache 파일 크기가 변경됨: {directory}")
    probe = np.ascontiguousarray(values[:min(3, len(values))])
    if hashlib.sha256(probe.tobytes()).hexdigest() != metadata["first_shapes_sha256"]:
        raise ValueError(f"완료 cache 첫 shape 내용이 변경됨: {directory}")
    checked_features(probe, len(probe))
    return metadata


def write_condition(dataset, out, identity, infer, provenance):
    """추론 함수를 주입해 CPU에서도 저장·완료·재사용 계약을 검사할 수 있다."""
    directory = Path(out) / f"{identity['split']}_{identity['condition']}"
    ready = validate_completed(directory, identity)
    if ready is not None:
        print(f"[reuse] {directory}", flush=True)
        return ready
    directory.mkdir(parents=True, exist_ok=False)
    atomic_new_json(directory / "protocol.json", dict(identity=identity, **provenance))
    partial = directory / "features.partial.npy"
    destination = directory / "features.npy"
    values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16,
                                      shape=tuple(identity["array_shape"]))
    started = time.perf_counter()
    first_probes, repeated_probes = [], []
    probe_batch_sizes = []
    content_hash = hashlib.sha256()
    batch_size = identity["batch_size"]
    count = identity["unique_shapes"]
    try:
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            xyz = transformed_batch(dataset, start, stop, identity["condition"])
            features = checked_features(infer(xyz), stop - start)
            if start < 3:
                # 같은 배치로 재추론한다. 배치 크기 차이의 BF16 효과를 섞지 않는다.
                repeated = checked_features(infer(xyz), stop - start)
                probe_count = min(3 - start, len(features))
                first_probes.append(features[:probe_count].copy())
                repeated_probes.append(repeated[:probe_count].copy())
                probe_batch_sizes.append(len(features))
            values[start:stop] = features
            content_hash.update(features.tobytes())
            if start == 0 or stop == count or start % (batch_size * 25) == 0:
                print(f"[cache] {identity['setting']}/{identity['split']}/{identity['condition']} "
                      f"{stop}/{count} shapes elapsed={time.perf_counter() - started:.1f}s", flush=True)
        values.flush()
    finally:
        del values
    # 배열 파일을 확정한 뒤에만 완료 메타데이터를 기록한다.
    partial.replace(destination)
    with destination.open("rb") as stream:
        os.fsync(stream.fileno())
    first_probe = np.concatenate(first_probes)
    first = first_probe.astype(np.float64)
    other = np.concatenate(repeated_probes).astype(np.float64)
    error = other - first
    repeatability = dict(shapes=len(first), source_batch_sizes=probe_batch_sizes,
        bitwise_equal=bool(np.array_equal(first, other)),
        max_absolute_error=float(np.abs(error).max()),
        relative_rms=float(np.sqrt(np.mean(error * error)) /
                           max(float(np.sqrt(np.mean(first * first))), 1e-30)),
        minimum=float(first.min()), maximum=float(first.max()),
        all_finite=True, nonzero_per_shape=True,
        interpretation="같은 checkpoint·입력·배치의 반복 수치 진단. 임의 허용 오차로 성공 판정하지 않음")
    metadata = dict(identity=identity, completed_at_utc=now(),
                    elapsed_seconds=time.perf_counter() - started,
                    array_file_bytes=destination.stat().st_size,
                    feature_data_sha256=content_hash.hexdigest(),
                    first_shapes_sha256=hashlib.sha256(first_probe.tobytes()).hexdigest(),
                    repeatability_first_shapes=repeatability,
                    completion="모든 shape의 finite/nonzero 검사 후 배열과 완료 메타데이터 확정")
    atomic_new_json(directory / "complete.json", metadata)
    return metadata


def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from experiments.train_espresso_baseline import EpochLASO
    dataset = EpochLASO(args.data_root, args.split, args.setting, args.seed)
    expected = 1215 if args.split == "val" else (16120 if args.setting == "seen" else 11558)
    if len(dataset) != expected:
        raise ValueError(f"LASO pair 개수 불일치: {len(dataset)} != {expected}")
    weights, selection = load_snapshot(args.checkpoint, args.setting)
    checkpoint_sha = digest(args.checkpoint)
    sources = source_hashes()
    data_hashes = {name: digest(args.data_root / name) for name in (
        f"anno_{args.split}.pkl", f"objects_{args.split}.pkl", "Affordance-Question.csv")}
    identities = {condition: cache_identity(args, dataset, condition, checkpoint_sha, sources, data_hashes)
                  for condition in args.conditions}
    reuse = {condition: validate_completed(args.out / f"{args.split}_{condition}", identity)
             for condition, identity in identities.items()}
    plan = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
                selection=selection, out=str(args.out.resolve()), split=args.split,
                setting=args.setting, conditions=args.conditions, pairs=len(dataset),
                unique_shapes=len(dataset.shape_ids), batch_size=args.batch_size,
                seed=args.seed, threads=args.threads, memory_cap_gib=args.memory_cap_gib,
                bytes_per_view=len(dataset.shape_ids) * N_POINTS * FEATURE_DIM * 2,
                source_sha256=sources,
                completed_reused=[key for key, value in reuse.items() if value is not None],
                generate=[key for key, value in reuse.items() if value is None],
                dry_run=args.dry_run)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run or not plan["generate"]:
        return plan
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("실행자가 CUDA_VISIBLE_DEVICES로 GPU 한 개를 지정해야 함")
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
    if any(parameter.requires_grad for parameter in model.parameters()) or any(
            module.training for module in model.modules()):
        raise RuntimeError("PartField가 완전히 freeze/eval 상태가 아님")
    provenance = dict(created_at_utc=now(), checkpoint=str(args.checkpoint.resolve()),
        selection=selection, command=[sys.executable, *sys.argv],
        initialization="snapshot model의 vision.*를 strict load; 공식 초기 가중치나 text encoder를 사용하지 않음",
        frozen=True, eval_statistics=True, point_order_preserved=True,
        ground_truth_masks_used=False, test_data_used=False,
        environment=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
            cuda_visible_devices=visible, cpu_threads=torch.get_num_threads(),
            memory_cap_gib=args.memory_cap_gib))

    @torch.no_grad()
    def infer(xyz):
        return model(xyz.cuda(non_blocking=True)).half().cpu().numpy()

    results = {}
    for condition in args.conditions:
        results[condition] = write_condition(dataset, args.out, identities[condition], infer, provenance)
    if source_hashes() != sources or digest(args.checkpoint) != checkpoint_sha:
        raise RuntimeError("추출 중 source 또는 snapshot 파일이 변경됨. 결과 사용 전 확인 필요")
    print(json.dumps(dict(status="complete", conditions=list(results),
                          peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30),
                     ensure_ascii=False), flush=True)
    return plan


if __name__ == "__main__":
    main()

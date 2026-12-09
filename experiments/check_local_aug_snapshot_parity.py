"""train 증강 cache 완료를 기다리지 않고 snapshot의 전체 validation parity를 검사한다.

실제 추가 학습기의 좌표·feature·text cache·forward·평가 함수를 재사용한다.
val 1,215개만 읽으며 optimizer를 생성하거나 원본 checkpoint를 수정하지 않는다.
--out은 새 JSON 파일 경로이고, 기존 결과나 부분 파일을 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from experiments.train_local_aug_snapshot import (
    Espresso3D, FeatureCache, UnavailableVision, ViewLASO, digest,
    evaluate, make_loader, make_text_cache, state_digest, trainable_state,
)

TOLERANCE = dict(aIoU=.05, AUC=.05, SIM=.05, MAE=.0005)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cache-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-cap-gib", type=float, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.workers < 0:
        parser.error("threads는 양수, workers는 음수가 아니어야 함")
    if not math.isfinite(args.memory_cap_gib) or args.memory_cap_gib <= 0:
        parser.error("memory-cap-gib는 유한한 양수여야 함")
    if not args.checkpoint.is_file():
        parser.error("고정 snapshot checkpoint가 필요함")
    args.batch_size = 64
    args.microbatch = 32
    return args


def compare_metrics(actual, source):
    if actual["overall"]["n"] != 1215 or source["overall"]["n"] != 1215:
        raise ValueError("전체 validation 1,215개 지표끼리 비교해야 함")
    delta = {}
    for key in TOLERANCE:
        before, after = float(source["overall"][key]), float(actual["overall"][key])
        if not math.isfinite(before) or not math.isfinite(after):
            raise FloatingPointError(f"유한하지 않은 validation 지표: {key}")
        delta[key] = after - before
    return dict(absolute_tolerance=TOLERANCE, delta=delta,
                passed=all(abs(delta[key]) <= bound for key, bound in TOLERANCE.items()),
                metric_units="aIoU/AUC/SIM 차이는 percentage points, MAE는 원래 단위")


def sources():
    paths = [Path(__file__).resolve()]
    paths += [ROOT / name for name in (
        "experiments/train_local_aug_snapshot.py", "experiments/train_espresso_baseline.py",
        "experiments/geometry_robustness.py", "espresso/espresso/model.py",
        "espresso/espresso/data.py", "espresso/espresso/metrics.py",
    )]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def write_new_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    if path.exists() or path.is_symlink() or temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"기존 결과 또는 부분 파일을 덮어쓰지 않음: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # 같은 destination이 실행 도중 생성돼도 덮어쓰지 않는 원자적 완료 표시.
    os.link(temporary, path)
    temporary.unlink()


def run(args):
    temporary = args.out.with_name(args.out.name + ".partial")
    if args.out.exists() or args.out.is_symlink() or temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"기존 결과 또는 부분 파일을 덮어쓰지 않음: {args.out}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 GPU 한 개만 지정해야 함")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_cap_gib * 2**30 / capacity))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.perf_counter()
    source_sha = sources()
    checkpoint_sha = digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != args.setting or saved.get("incomplete_epoch", False):
        raise ValueError("snapshot setting 또는 완료 epoch 상태가 다름")
    source_validation = saved.get("validation")
    if not source_validation or source_validation["overall"]["n"] != 1215:
        raise ValueError("snapshot의 전체 validation 기준 지표가 없음")
    source_epoch, source_step = int(saved["epoch"]), int(saved["step"])
    dataset = ViewLASO(args.data_root, "val", args.setting, args.seed, augmented=False)
    if len(dataset) != 1215:
        raise ValueError("validation 전체 sample 수가 다름")
    cache = FeatureCache(args.cache_root, dataset, args.setting, checkpoint_sha, ("clean",), args.data_root)
    model = Espresso3D(None)
    model.load_state_dict(saved["model"], strict=True)
    initial = {key: value for key, value in saved["model"].items()
               if not key.startswith(("vision.", "text."))}
    for key, value in trainable_state(model).items():
        if not torch.equal(value.cpu(), initial[key]):
            raise AssertionError(f"공통 decoder 초기화 불일치: {key}")
    initial_hash = state_digest(initial)
    model.vision.requires_grad_(False).eval()
    model.vision = UnavailableVision()
    model.text = make_text_cache(model.text, [dataset])
    del saved, initial
    model.cuda().requires_grad_(False).eval()
    torch.cuda.empty_cache()
    if any(parameter.requires_grad for parameter in model.parameters()) or any(
            module.training for module in model.modules()):
        raise AssertionError("평가 모델이 완전히 freeze/eval 상태가 아님")
    loader = make_loader(dataset, args)
    result = evaluate(model, loader, cache, args.microbatch)
    parity = compare_metrics(result, source_validation)
    if digest(args.checkpoint) != checkpoint_sha or sources() != source_sha:
        raise RuntimeError("검사 중 snapshot 또는 실행 소스가 변경됨")
    payload = dict(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
        setting=args.setting, source_checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=checkpoint_sha, source_epoch=source_epoch, source_step=source_step,
        initial_decoder_sha256=initial_hash, source_validation=source_validation,
        cached_validation=result, cache_parity=parity, config=vars(args),
        train_accessed=False, test_accessed=False, optimizer_created=False,
        local_adapter_used=False, vision_frozen=True, text_frozen=True,
        text_cache_queries=len(model.text.lookup),
        text_cache_scope="validation Question0만 추출. 전체 trainer의 train+val text cache와 배치 구성은 다를 수 있음",
        feature_cache_metadata=cache.metadata, source_sha256=source_sha,
        elapsed_seconds=time.perf_counter() - started,
        peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_cuda_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        cuda_visible_devices=visible, gpu=torch.cuda.get_device_name(0))
    write_new_json(args.out, payload)
    print(json.dumps(dict(out=str(args.out), setting=args.setting, source_epoch=source_epoch,
                          overall=result["overall"], cache_parity=parity,
                          elapsed_seconds=payload["elapsed_seconds"],
                          peak_cuda_allocated_gib=payload["peak_cuda_allocated_gib"]),
                     ensure_ascii=False, indent=2), flush=True)
    return parity["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if run(arguments()) else 2)

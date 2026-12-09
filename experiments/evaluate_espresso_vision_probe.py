"""학습 중 validation 최고 checkpoint를 고정해 실패 분석과 중간 재현 확인에 사용한다.

Validation 예측은 실패 분석용이고 test는 중간 재현 수치 확인용이다.
여러 후보를 test로 선별하지 않는다. 기존 학습 파일이나 결과는 수정하지 않는다.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.train_espresso_vision_finetune import (
    EspressoVisionFinetune, EpochLASO, evaluate_online, loader_for, atomic_json,
)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    paths = [Path(__file__).resolve()]
    paths += [ROOT / name for name in (
        "experiments/train_espresso_vision_finetune.py",
        "experiments/train_espresso_vision_parallel.py",
        "experiments/espresso_parallel_gradients.py",
        "experiments/train_espresso_baseline.py",
        "espresso/espresso/model.py", "espresso/espresso/data.py", "espresso/espresso/metrics.py",
    )]
    paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def gpu_guard(uuid, allowed_pid, cap_gib, reserve_gib):
    """시작 시 UUID, 공유를 허용한 PID, 여유 메모리를 검사한다."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("CUDA_VISIBLE_DEVICES에 지정한 GPU UUID 한 개만 설정해야 함")
    def query(fields, scope="gpu"):
        command = ["nvidia-smi", f"--id={uuid}", f"--query-{scope}={fields}",
                   "--format=csv,noheader,nounits"]
        output = subprocess.check_output(command, text=True)
        return [[field.strip() for field in row] for row in csv.reader(io.StringIO(output)) if row]
    devices = query("uuid,name,memory.free,memory.total")
    if len(devices) != 1 or devices[0][0] != uuid:
        raise RuntimeError("요청한 단일 GPU UUID를 확인하지 못함")
    _, name, free_mib, total_mib = devices[0]
    apps = query("gpu_uuid,pid,used_memory", "compute-apps")
    observed = []
    for fields in apps:
        if len(fields) != 3 or fields[0] != uuid:
            raise RuntimeError("지정 GPU의 compute process 목록을 해석하지 못함")
        pid = int(fields[1])
        if allowed_pid is None or pid != allowed_pid:
            raise RuntimeError(f"명시적으로 허용하지 않은 GPU process가 있음: PID {pid}")
        observed.append(dict(pid=pid, used_memory_mib=fields[2]))
    free_gib = float(free_mib) / 1024
    if free_gib < cap_gib + reserve_gib:
        raise RuntimeError(f"GPU 여유 메모리 {free_gib:.3f} GiB가 cap+reserve {cap_gib + reserve_gib:.3f} GiB보다 작음")
    return dict(observed_at_utc=now(), uuid=uuid, name=name, free_gib=free_gib,
                total_gib=float(total_mib) / 1024, allowed_training_pid=allowed_pid,
                observed_compute_apps=observed, memory_cap_gib=cap_gib,
                reserve_gib=reserve_gib, sharing_explicitly_allowed=allowed_pid is not None,
                reserve_policy="시작 시 관측한 free >= cap + reserve 검사이며 학습 process의 이후 사용량을 예약하거나 변경하지 않음")


def validate_selection(saved, rows):
    if not rows:
        raise RuntimeError("완료된 validation 기록이 없음")
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, max(epochs) + 1)):
        raise RuntimeError("validation 완료 기록이 연속된 전체 epoch가 아님")
    if any(not math.isfinite(float(row["overall"]["aIoU"])) or row["overall"]["n"] != 1215 for row in rows):
        raise RuntimeError("전체 validation 기록에 유효하지 않은 최고 점수 또는 표본 수가 있음")
    if saved.get("incomplete_epoch", False):
        raise RuntimeError("완료 epoch checkpoint만 평가할 수 있음")
    best = max(rows, key=lambda row: row["overall"]["aIoU"])
    if int(saved["epoch"]) != int(best["epoch"]):
        raise RuntimeError("고정 checkpoint와 읽어 둔 전체 validation 최고 epoch가 다름. 새 best 저장 중이면 추론 없이 종료함")
    selected = next(row for row in rows if int(row["epoch"]) == int(saved["epoch"]))
    if int(saved["step"]) != int(selected["step"]):
        raise RuntimeError("checkpoint와 validation의 step이 다름")
    for group in ("overall", "heldout", "observed"):
        for metric in ("aIoU", "AUC", "SIM", "MAE", "n"):
            a, b = float(saved["validation"][group][metric]), float(selected[group][metric])
            if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10):
                raise RuntimeError(f"checkpoint와 validation 기록 불일치: {group}/{metric}")
    if selected["overall"]["n"] != 1215:
        raise RuntimeError("선정 validation이 전체 1,215쌍 평가가 아님")
    if not math.isclose(float(saved["best"]), float(best["overall"]["aIoU"]), rel_tol=1e-12, abs_tol=1e-10):
        raise RuntimeError("checkpoint의 best 값과 전체 validation 최고 점수가 다름")
    return dict(completed_training_epochs=max(epochs), selected_epoch=int(saved["epoch"]),
                selected_step=int(saved["step"]), selected_val_aIoU=float(best["overall"]["aIoU"]),
                validation_rows_checked=len(rows), selected_validation=selected)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--allowed-training-pid", type=int)
    parser.add_argument("--memory-cap-gib", type=float, default=32)
    parser.add_argument("--reserve-gib", type=float, default=16)
    parser.add_argument("--threads", type=int, choices=(2, 4), default=2)
    parser.add_argument("--workers", type=int, choices=(0, 1, 2, 4), default=2)
    args = parser.parse_args()
    if (not args.gpu_uuid.startswith("GPU-") or args.memory_cap_gib <= 0 or args.reserve_gib < 0
            or not math.isfinite(args.memory_cap_gib + args.reserve_gib)
            or (args.allowed_training_pid is not None and args.allowed_training_pid < 1)):
        parser.error("GPU UUID, 메모리 설정 또는 허용 PID가 유효하지 않음")
    return args


def main():
    user = arguments()
    run, out = user.run.resolve(), user.out.resolve()
    if out.exists() or user.out.is_symlink():
        raise RuntimeError("기존 또는 부분 probe 결과를 덮어쓰지 않음")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != user.gpu_uuid:
        raise RuntimeError("지정한 GPU UUID 한 개만 노출해야 함")
    protocol_raw = (run / "protocol.json").read_bytes()
    protocol_read_at = now()
    protocol = json.loads(protocol_raw)
    config = protocol["config"]
    if config.get("setting") not in ("seen", "unseen") or not config.get("online_vision"):
        raise RuntimeError("LASO seen/unseen online vision 실행만 지원함")
    if config.get("batch_size") != 64 or config.get("microbatch") != 32:
        raise RuntimeError("global64/micro32 원본 실행만 지원함")
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    checkpoint = out / "ckpt/best.pt"
    snapshot_started_at = now()
    os.link(run / "ckpt/best.pt", checkpoint)
    snapshot_fixed_at = now()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    checkpoint_loaded_at = now()
    checkpoint_sha = digest(checkpoint)
    val_raw = (run / "val_log.jsonl").read_bytes()
    val_read_at = now()
    rows = [json.loads(line) for line in val_raw.splitlines() if line.strip()]
    selected = validate_selection(saved, rows)
    saved_config = saved["protocol"]["config"]
    if any(saved_config[key] != config[key] for key in ("setting", "seed", "epochs", "batch_size", "microbatch")):
        raise RuntimeError("현재 protocol과 checkpoint의 평가 조건이 다름")
    current_status_raw = (run / "status.json").read_bytes()
    status_read_at = now()
    hashes = source_hashes()
    gpu = gpu_guard(user.gpu_uuid, user.allowed_training_pid, user.memory_cap_gib, user.reserve_gib)
    selection = dict(
        **selected, evaluation_kind="interim probe; not final 50-epoch result",
        selected_by="validation aIoU only", configured_training_epochs=config["epochs"],
        full_training_completed=False, user_requested_interim_evaluation=True,
        source_run=str(run), source_checkpoint_path=str(run / "ckpt/best.pt"),
        frozen_checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
        snapshot_started_at_utc=snapshot_started_at, snapshot_fixed_at_utc=snapshot_fixed_at,
        checkpoint_loaded_at_utc=checkpoint_loaded_at,
        selection_fixed_at_utc=now(), protocol_read_at_utc=protocol_read_at,
        protocol_sha256=hashlib.sha256(protocol_raw).hexdigest(),
        validation_log_read_at_utc=val_read_at, validation_log_sha256=hashlib.sha256(val_raw).hexdigest(),
        status_read_at_utc=status_read_at, status_at_selection=json.loads(current_status_raw),
        status_sha256=hashlib.sha256(current_status_raw).hexdigest(),
        checkpoint_parallel_history=saved.get("parallel_history", []),
        evaluation_source_sha256=hashes, gpu_at_selection=gpu,
        evaluation_config=dict(batch_size=64, microbatch=32, threads=user.threads,
                               interop_threads=1, workers=user.workers, seed=config["seed"],
                               question="Question0", online_vision=True, num_votes=1),
        purposes=dict(val="실패 case 분석과 가설 수립", test="현재 고정 checkpoint의 중간 재현 수치 확인"),
        test_policy="여러 후보를 test로 선별하지 않음. 이후 후보 비교와 checkpoint 선정은 validation으로 수행함",
        snapshot_note="원 trainer가 best를 atomic 교체하므로 원본 best의 이후 SHA는 검사하지 않고 고정 hardlink만 검사함",
    )
    # 모든 선정·입력·소스 기록을 dataset 생성 및 GPU 추론보다 먼저 저장한다.
    atomic_json(out / "source_protocol.json", protocol)
    atomic_json(out / "checkpoint_protocol.json", saved["protocol"])
    atomic_json(out / "selection_before_evaluation.json", selection)
    print(json.dumps({"selection_record": str(out / "selection_before_evaluation.json"),
                      "selected_epoch": selected["selected_epoch"],
                      "completed_training_epochs": selected["completed_training_epochs"],
                      "checkpoint_sha256": checkpoint_sha}, ensure_ascii=False), flush=True)
    torch.set_num_threads(user.threads)
    torch.set_num_interop_threads(1)
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("지정한 단일 CUDA GPU를 확인하지 못함")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(user.memory_cap_gib * 2**30 /
                                               torch.cuda.get_device_properties(0).total_memory, 0)
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    model = EspressoVisionFinetune(assets["partfield"]["files"]["model_objaverse.ckpt"])
    model.load_state_dict(saved["model"], strict=True)
    model = model.cuda()
    args = argparse.Namespace(**config)
    args.batch_size, args.microbatch, args.workers = 64, 32, user.workers
    for split, count in (("val", 1215), ("test", 2416)):
        data = EpochLASO(Path(args.data_root), split, args.setting, args.seed)
        if len(data) != count:
            raise RuntimeError(f"LASO {split} 쌍 수가 {count}개가 아님")
        started = time.perf_counter()
        output = out / f"evaluation_{split}_probe"
        result = evaluate_online(model, loader_for(data, args), 32, output.with_suffix(".npz"))
        if digest(checkpoint) != checkpoint_sha or source_hashes() != hashes:
            raise RuntimeError("평가 중 고정 checkpoint 또는 평가 소스가 변경됨")
        result.update(split=split, setting=args.setting, checkpoint=str(checkpoint),
                      checkpoint_sha256=checkpoint_sha, selected_epoch=selected["selected_epoch"],
                      completed_training_epochs=selected["completed_training_epochs"],
                      configured_training_epochs=config["epochs"], full_training_completed=False,
                      selected_by="validation aIoU only", evaluation_kind="interim probe",
                      purpose=selection["purposes"][split], test_policy=selection["test_policy"],
                      selection_record=str(out / "selection_before_evaluation.json"),
                      parallel_history=saved.get("parallel_history", []),
                      evaluation_source_sha256=hashes, evaluation_config=selection["evaluation_config"],
                      reproduction_options=saved["protocol"]["reproduction_options"],
                      condition=saved["protocol"]["condition"], evaluation_gpu=gpu, num_votes=1,
                      peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      evaluation_seconds=time.perf_counter() - started, finished_at_utc=now())
        atomic_json(output.with_suffix(".json"), result)
        print(json.dumps({"split": split, "overall": result["overall"], "output": str(output)},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

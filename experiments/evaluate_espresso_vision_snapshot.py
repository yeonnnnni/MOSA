"""Validation으로 고른 PartField 미세조정 중간 checkpoint를 별도 snapshot에서 평가한다.

전체 학습 완료를 요구하거나 가장하지 않는다. 평가 전에 선택과 학습 진행 상태를
기록하며 test 결과는 이후 학습 설정이나 checkpoint 선택에 사용하지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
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

GPU_UUID = "GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    paths = (
        Path(__file__).resolve(),
        ROOT / "experiments/train_espresso_vision_finetune.py",
        ROOT / "experiments/train_espresso_baseline.py",
        ROOT / "espresso/espresso/model.py",
        ROOT / "espresso/espresso/data.py",
        ROOT / "espresso/espresso/metrics.py",
    )
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    for path in sorted((ROOT / "espresso/partfield").rglob("*.py")):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    return hashes


def check_idle_gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError("지정한 GPU 3 UUID만 CUDA_VISIBLE_DEVICES에 설정해야 함")
    command = ["nvidia-smi", f"--id={GPU_UUID}",
               "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
               "--format=csv,noheader,nounits"]
    fields = subprocess.check_output(command, text=True).strip().split(", ")
    if fields[1] != GPU_UUID or int(fields[3]) > 256 or int(fields[5]) != 0:
        raise RuntimeError(f"평가용 GPU가 유휴 상태가 아님: {fields}")
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    if any(line.startswith(GPU_UUID + ",") for line in apps.splitlines()):
        raise RuntimeError("지정한 GPU에 기존 compute process가 있음")
    return dict(index=int(fields[0]), uuid=fields[1], name=fields[2],
                memory_used_mib=int(fields[3]), utilization_percent=int(fields[5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--completed-epochs", type=int, required=True)
    user = parser.parse_args()
    run, out = user.run.resolve(), user.out.resolve()
    if out.exists() or out.is_symlink():
        raise RuntimeError("기존 snapshot 결과를 덮어쓰지 않음")
    protocol_path = run / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    config = protocol["config"]
    required = dict(setting="seen", batch_size=64, microbatch=32, workers=4,
                    threads=4, interop_threads=1, online_vision=True)
    if any(config.get(key) != value for key, value in required.items()):
        raise RuntimeError("요청한 원본 online 평가 설정과 protocol이 다름")
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    val_rows = [row for row in metrics if "val/aIoU" in row and
                row["epoch"] <= user.completed_epochs]
    if [int(row["epoch"]) for row in val_rows] != list(range(1, user.completed_epochs + 1)):
        raise RuntimeError("완료 epoch까지 연속된 validation 기록을 확인하지 못함")
    best_row = max(val_rows, key=lambda row: row["val/aIoU"])
    source = run / "ckpt/best.pt"
    hashes = source_hashes()
    gpu = check_idle_gpu()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    checkpoint = out / "ckpt/best.pt"
    os.link(source, checkpoint)
    checkpoint_sha = digest(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("incomplete_epoch", False) or int(saved["epoch"]) != int(best_row["epoch"]):
        raise RuntimeError("snapshot checkpoint와 validation 선정 epoch가 다름")
    if abs(float(saved["validation"]["overall"]["aIoU"]) - best_row["val/aIoU"]) > 1e-10:
        raise RuntimeError("snapshot checkpoint와 validation 선정 점수가 다름")
    if int(saved["epoch"]) > user.completed_epochs:
        raise RuntimeError("아직 완료되지 않은 epoch의 checkpoint임")
    selection = dict(
        evaluation_kind="interim test; not completed 50-epoch training",
        selected_at_utc=datetime.now(timezone.utc).isoformat(),
        user_explicitly_requested_interim_test=True,
        request="사용자가 현재 최고 checkpoint의 중간 test 평가를 명시적으로 요청함",
        source_run=str(run), source_protocol_sha256=digest(protocol_path),
        source_status_at_selection=json.loads((run / "status.json").read_text()),
        completed_training_epochs=user.completed_epochs,
        configured_training_epochs=config["epochs"],
        full_training_completed=False, selected_by="validation aIoU only",
        selected_epoch=int(saved["epoch"]), selected_step=int(saved["step"]),
        selected_val_aIoU=best_row["val/aIoU"],
        source_checkpoint=str(source), frozen_checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_sha,
        snapshot_method="hardlink; source trainer writes future checkpoints by atomic replacement",
        test_not_used_for_selection=True,
        test_must_not_change_future_training_or_checkpoint_selection=True,
        test_split="test", expected_test_pairs=2416, question="Question0",
        batch_size=64, microbatch=32, workers=4, threads=4, interop_threads=1,
        evaluation_source_sha256=hashes, gpu_idle_before_evaluation=gpu,
    )
    # test dataset 생성과 GPU 모델 추론보다 먼저 선정 근거를 고정한다.
    atomic_json(out / "selection_before_test.json", selection)
    atomic_json(out / "source_protocol.json", protocol)
    print(json.dumps({"selection_record": str(out / "selection_before_test.json"),
                      "selected_epoch": saved["epoch"],
                      "completed_epochs": user.completed_epochs,
                      "checkpoint_sha256": checkpoint_sha}, ensure_ascii=False), flush=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("단일 GPU CUDA 환경을 확인하지 못함")
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    model = EspressoVisionFinetune(assets["partfield"]["files"]["model_objaverse.ckpt"])
    model.load_state_dict(saved["model"], strict=True)
    model = model.cuda()
    args = argparse.Namespace(**config)
    data = EpochLASO(Path(args.data_root), "test", args.setting, args.seed)
    if len(data) != 2416:
        raise RuntimeError("LASO test 쌍 수가 2,416이 아님")
    start = time.perf_counter()
    output = out / "evaluation_test_interim"
    result = evaluate_online(model, loader_for(data, args), args.microbatch,
                             output.with_suffix(".npz"))
    if source_hashes() != hashes:
        raise RuntimeError("평가 중 소스가 변경되어 일관된 provenance를 확정할 수 없음")
    if digest(checkpoint) != checkpoint_sha:
        raise RuntimeError("평가 중 고정 checkpoint가 변경됨")
    result.update(
        split="test", setting=args.setting, checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_sha, selected_epoch=int(saved["epoch"]),
        selected_step=int(saved["step"]), selected_by="validation aIoU only",
        completed_training_epochs=user.completed_epochs,
        configured_training_epochs=config["epochs"], full_training_completed=False,
        evaluation_kind="interim test", num_votes=1,
        selection_record=str(out / "selection_before_test.json"),
        reproduction_options=protocol["reproduction_options"],
        condition=protocol["condition"], evaluation_source_sha256=hashes,
        test_used_for_future_training_or_selection=False,
        evaluation_gpu=gpu, evaluation_seconds=time.perf_counter() - start,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    atomic_json(output.with_suffix(".json"), result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

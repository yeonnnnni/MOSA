"""50 epoch 완료 후 validation 최고 snapshot과 최종 local_aug 비교용 cache를 준비한다.

CPU에서만 실행한다. Test 지표는 checkpoint 선택에 쓰지 않는다. 이전 중간
snapshot과 최종 가중치가 같을 때 검증된 완료 feature cache만 hardlink로
재사용하며, control/aug/local/local_aug 학습은 최종 실행 디렉터리에서 새로 한다.
원본·중간 실행을 수정하지 않으며 서로 다른 준비 결과를 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.cache_espresso_snapshot import (
    CONDITIONS, cache_identity, digest, source_hashes, validate_completed,
)
from experiments.evaluate_espresso_vision_probe import validate_selection


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def keep_bytes(path, content):
    """새 기록 또는 기존 내용 일치 확인만 수행한다."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"symlink 메타데이터는 허용하지 않음: {path}")
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise ValueError(f"기존 고정 메타데이터가 다름: {path}")
        return
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def keep_json(path, value):
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    keep_bytes(path, encoded)


def final_source(source_run, setting):
    if (source_run / "failure.json").exists():
        raise RuntimeError("원본 실행에 failure.json이 있어 자동 최종 준비를 진행하지 않음")
    status = read_json(source_run / "status.json")
    if status.get("done") is not True or status.get("epoch") != 50 or status.get("stop_reason") != "maximum_epochs":
        raise RuntimeError("원본 학습이 정상 50 epoch 완료 상태가 아님")
    protocol_raw = (source_run / "protocol.json").read_bytes()
    protocol = json.loads(protocol_raw)
    if protocol.get("config", {}).get("setting") != setting or protocol["config"].get("epochs") != 50:
        raise ValueError("원본 protocol의 setting/50 epoch 설정이 다름")
    if protocol["config"].get("online_vision") is not True:
        raise ValueError("원본 protocol이 PartField online vision 학습 실행이 아님")
    checkpoint = source_run / "ckpt/best.pt"
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != setting:
        raise ValueError("원본 best checkpoint의 setting이 다름")
    state = saved.get("model")
    if (not isinstance(state, dict) or not any(key.startswith("vision.") for key in state)
            or not any(key.startswith("text.") for key in state)):
        raise ValueError("원본 checkpoint에 전체 vision/text 가중치가 모두 있어야 함")
    rows = [json.loads(line) for line in (source_run / "val_log.jsonl").read_text().splitlines() if line.strip()]
    if [int(row["epoch"]) for row in rows] != list(range(1, 51)):
        raise ValueError("완료 validation 기록이 정확히 epoch 1..50이어야 함")
    selected = validate_selection(saved, rows)
    if int(status.get("step", -1)) != int(rows[-1]["step"]):
        raise ValueError("최종 status의 step과 epoch 50 validation step이 다름")
    if not math.isclose(float(status["best_val_aIoU"]), selected["selected_val_aIoU"], rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError("최종 status의 최고 validation 값이 다름")
    checkpoint_sha = digest(checkpoint)
    evaluation_raw = (source_run / "evaluation_val_best.json").read_bytes()
    evaluation = json.loads(evaluation_raw)
    if (evaluation.get("checkpoint_sha256") != checkpoint_sha
            or int(evaluation.get("selected_epoch", -1)) != selected["selected_epoch"]
            or evaluation.get("overall", {}).get("n") != 1215
            or evaluation.get("split") != "val" or evaluation.get("setting") != setting
            or evaluation.get("selected_by") != "validation aIoU"):
        raise ValueError("최종 validation 평가와 최고 checkpoint의 provenance가 다름")
    evaluated_checkpoint = Path(evaluation.get("checkpoint", ""))
    if not evaluated_checkpoint.is_absolute() or evaluated_checkpoint.resolve() != checkpoint.resolve():
        raise ValueError("최종 validation이 참조한 checkpoint 경로가 원본 ckpt/best.pt와 다름")
    for metric in ("aIoU", "AUC", "SIM", "MAE"):
        if not math.isfinite(float(evaluation["overall"][metric])):
            raise ValueError("최종 validation 평가 지표가 유한하지 않음")
    # 마지막 재평가와 학습 중 최고 점수의 작은 수치 차이를 동일값으로 강제하지 않는다.
    del saved
    return dict(checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha, selection=selected,
                protocol_raw=protocol_raw, protocol=protocol, evaluation_raw=evaluation_raw,
                final_validation=evaluation)


def hardlink_checkpoint(source, destination, checkpoint_sha):
    if destination.is_symlink():
        raise ValueError("snapshot checkpoint는 symlink일 수 없음")
    if destination.exists():
        if not destination.is_file() or digest(destination) != checkpoint_sha:
            raise ValueError("기존 snapshot과 최종 validation 최고 가중치가 다름")
    else:
        os.link(source, destination)
        if digest(destination) != checkpoint_sha:
            raise ValueError("hardlink 생성 중 원본 checkpoint가 변경됨")


def reuse_directory(source, destination, identity, previous_root):
    """검증된 배열·메타데이터를 hardlink하고 마지막에 디렉터리를 확정한다."""
    metadata = validate_completed(source, identity)
    if metadata is None:
        raise FileNotFoundError(source)
    if source.is_symlink():
        raise ValueError("이전 cache 디렉터리는 symlink일 수 없음")
    for name in ("features.npy", "complete.json", "protocol.json"):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"재사용할 cache 파일이 없거나 symlink임: {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".reuse.partial")
    intent = dict(source=str(source.resolve()), destination=str(destination.resolve()),
                  checkpoint_sha256=identity["checkpoint_sha256"], identity=identity)
    if staging.exists():
        if staging.is_symlink() or not staging.is_dir() or read_json(staging / "reuse_intent.json") != intent:
            raise ValueError(f"이전 staging의 재사용 binding이 다름: {staging}")
    else:
        staging.mkdir()
        keep_json(staging / "reuse_intent.json", intent)
    for name in ("features.npy", "protocol.json", "complete.json"):
        target = staging / name
        original = source / name
        if target.exists():
            if target.is_symlink() or not os.path.samefile(original, target):
                raise ValueError(f"staging 파일이 원본 hardlink가 아님: {target}")
        else:
            os.link(original, target)
    receipt_path = staging / "reuse_receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("source") != str(source.resolve()) or receipt.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
            raise ValueError("기존 재사용 receipt가 다름")
    else:
        receipt = dict(reused_at_utc=now(), source=str(source.resolve()),
            previous_root=str(previous_root), destination=str(destination.resolve()),
            checkpoint_sha256=identity["checkpoint_sha256"], method="hardlink files; no directory symlink",
            identity_verified=True, files=["features.npy", "protocol.json", "complete.json"],
            training_reused=False, reason="같은 최종 encoder feature만 재사용하며 네 조건 학습은 새로 수행")
        keep_json(receipt_path, receipt)
    validate_completed(staging, identity)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"재사용 대상 cache가 실행 중 생겼음: {destination}")
    staging.rename(destination)
    return receipt


def prepare(args, *, dataset_factory=None, source_hasher=source_hashes):
    if torch.cuda.is_initialized():
        raise RuntimeError("준비 helper는 CUDA를 초기화하지 않은 CPU process에서 실행해야 함")
    source_run, previous_root, out_root = (Path(getattr(args, key)).resolve()
                                          for key in ("source_run", "previous_root", "out_root"))
    if out_root in (source_run, previous_root):
        raise ValueError("최종 결과 root는 원본/중간 root와 달라야 함")
    final = final_source(source_run, args.setting)
    checkpoint_sha = final["checkpoint_sha256"]
    binding = dict(setting=args.setting, source_run=str(source_run), previous_root=str(previous_root),
                   out_root=str(out_root), checkpoint_sha256=checkpoint_sha)
    directory = out_root / "snapshots" / args.setting
    if directory.is_symlink():
        raise ValueError("snapshot 디렉터리는 symlink일 수 없음")
    directory.mkdir(parents=True, exist_ok=True)
    preparation_path = directory / "preparation.json"
    if preparation_path.exists():
        previous = read_json(preparation_path)
        if any(previous.get(key) != value for key, value in binding.items()):
            raise ValueError("기존 preparation binding이 다름")
    snapshot = directory / "best.pt"
    hardlink_checkpoint(final["checkpoint"], snapshot, checkpoint_sha)
    keep_bytes(directory / "source_protocol.json", final["protocol_raw"])
    keep_bytes(directory / "source_evaluation_val_best.json", final["evaluation_raw"])
    selection = dict(final["selection"], **binding, snapshot=str(snapshot),
        completed_training_epochs=50, selected_by="validation aIoU only", test_used=False)
    selection_path = directory / "selection.json"
    if selection_path.exists():
        old = read_json(selection_path)
        if any(old.get(key) != value for key, value in selection.items()):
            raise ValueError("기존 selection과 최종 선택 정보가 다름")
        selection = old
    else:
        selection["frozen_at"] = now()
        keep_json(selection_path, selection)
    selection_root_path = out_root / "snapshot_selection.json"
    if selection_root_path.exists():
        combined = read_json(selection_root_path)
        if combined.get("test_used") is not False or combined.get("selection") != "validation aIoU only":
            raise ValueError("기존 전체 selection 정책이 다름")
    else:
        combined = dict(created_at=now(), purpose="50 epoch 최종 baseline에서 네 조건을 새로 학습하여 비교",
                        selection="validation aIoU only", test_used=False, settings={})
    if args.setting in combined["settings"] and combined["settings"][args.setting] != selection:
        raise ValueError("기존 전체 selection의 setting 기록이 다름")
    combined["settings"][args.setting] = selection
    atomic_json(selection_root_path, combined)

    old_snapshot = previous_root / "snapshots" / args.setting / "best.pt"
    same_checkpoint = old_snapshot.is_file() and digest(old_snapshot) == checkpoint_sha
    if same_checkpoint:
        old_selection = read_json(old_snapshot.parent / "selection.json")
        if old_selection.get("checkpoint_sha256") != checkpoint_sha or old_selection.get("setting") != args.setting:
            raise ValueError("이전 snapshot selection의 SHA/setting이 다름")
    if dataset_factory is None:
        from experiments.train_espresso_baseline import EpochLASO
        dataset_factory = EpochLASO
    data_root = Path(final["protocol"]["config"]["data_root"]).resolve()
    sources = source_hasher()
    cache_root = out_root / "cache" / args.setting
    ready, missing, reused, skipped = [], [], [], []
    for split in ("train", "val"):
        dataset = dataset_factory(data_root, split, args.setting, 42)
        expected = 1215 if split == "val" else (16120 if args.setting == "seen" else 11558)
        if len(dataset) != expected:
            raise ValueError(f"{split} LASO pair 수가 다름")
        data_hashes = {name: digest(data_root / name) for name in (
            f"anno_{split}.pkl", f"objects_{split}.pkl", "Affordance-Question.csv")}
        options = SimpleNamespace(setting=args.setting, split=split, seed=42, batch_size=16)
        for condition in (CONDITIONS if split == "train" else ("clean",)):
            identity = cache_identity(options, dataset, condition, checkpoint_sha, sources, data_hashes)
            destination = cache_root / f"{split}_{condition}"
            key = dict(split=split, condition=condition,
                       expected_bytes=len(dataset.shape_ids) * 2048 * 448 * 2)
            if destination.exists() or destination.is_symlink():
                validate_completed(destination, identity)
                ready.append(dict(key, destination=str(destination), reused=(destination / "reuse_receipt.json").is_file()))
                if (destination / "reuse_receipt.json").is_file():
                    receipt = read_json(destination / "reuse_receipt.json")
                    reused.append(dict(key, source=receipt["source"], destination=str(destination)))
                continue
            old_cache = previous_root / "cache" / args.setting / f"{split}_{condition}"
            if same_checkpoint and (old_cache / "complete.json").is_file() and (old_cache / "features.npy").is_file():
                receipt = reuse_directory(old_cache, destination, identity, previous_root)
                reused.append(dict(key, source=receipt["source"], destination=str(destination)))
                ready.append(dict(key, destination=str(destination), reused=True))
            else:
                missing.append(key)
                if same_checkpoint and old_cache.exists():
                    skipped.append(dict(key, source=str(old_cache), reason="이전 cache가 완료되지 않아 재사용하지 않음"))
        del dataset
    if source_hasher() != sources or digest(snapshot) != checkpoint_sha:
        raise RuntimeError("준비 중 cache 소스 또는 snapshot이 변경됨")
    result = dict(done=True, state="prepared", **binding, snapshot=str(snapshot), cache_root=str(cache_root),
        source_checkpoint_sha256=checkpoint_sha, same_checkpoint_as_previous=same_checkpoint,
        selection=selection, cache_missing=missing, cache_ready=ready, cache_reused=reused,
        cache_skipped=skipped, checked_at_utc=now(), test_used_for_selection=False,
        train_policy="control/aug/local/local_aug 모두 최종 root에서 새로 학습; 중간 학습 결과 재사용 없음",
        source_sha256={str(Path(__file__).resolve().relative_to(ROOT)): digest(Path(__file__))},
        cuda_initialized=torch.cuda.is_initialized())
    atomic_json(preparation_path, result)
    return result


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-run", "previous-root", "out-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(prepare(arguments()), ensure_ascii=False, indent=2))

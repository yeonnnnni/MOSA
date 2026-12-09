"""저장한 재현 후보를 고정하고 validation 또는 사전 선정된 최종 test를 평가한다."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.train_espresso_baseline import (
    ROOT, EpochLASO, atomic_json, cached_features, evaluate, loader_for,
)
from experiments.espresso_reproduction_variants import EspressoReproductionVariant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--cache-root", type=Path, help="validation cache 진단에만 사용")
    parser.add_argument("--output-prefix", type=Path, help="validation 진단 결과를 저장할 새 경로")
    user = parser.parse_args()
    directory = user.run.resolve()
    if user.cache_root or user.output_prefix:
        if user.split != "val" or user.cache_root is None or user.output_prefix is None:
            parser.error("cache 진단은 val과 --cache-root/--output-prefix를 함께 지정해야 함")
        user.output_prefix = user.output_prefix.resolve()
        if any(user.output_prefix.with_suffix(suffix).exists() for suffix in (".json", ".npz", ".cache_audit.json")):
            raise RuntimeError("기존 validation 진단 결과를 덮어쓰지 않음")
    checkpoint = directory / "ckpt" / f"{user.checkpoint}.pt"
    if user.split == "test":
        if user.selection is None:
            raise RuntimeError("test 평가 전에 validation에 따른 설정 선택을 기록해야 함")
        selection = json.loads(user.selection.read_text())
        if directory.name not in selection["selected_runs"]:
            raise RuntimeError("사전에 선정된 실행이 아님")
        selected_checkpoint = selection.get("selected_checkpoints", {}).get(directory.name)
        expected_digest = (selected_checkpoint or {}).get("sha256") or selection.get("checkpoint_sha256")
        if not expected_digest:
            raise RuntimeError("선정 기록에 checkpoint SHA256이 없음")
        if selected_checkpoint and Path(selected_checkpoint["path"]).resolve() != checkpoint:
            raise RuntimeError("선정한 checkpoint 경로와 평가할 checkpoint 경로가 다름")
        with checkpoint.open("rb") as stream:
            actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_digest != expected_digest:
            raise RuntimeError("선정 이후 checkpoint 내용이 변경됨")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("물리 GPU 한 개를 명시해야 함")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    protocol = json.loads((directory / "protocol.json").read_text())
    args = argparse.Namespace(**protocol["config"])
    if user.cache_root:
        if getattr(args, "online_vision", False):
            parser.error("online vision 실행에는 cache override를 적용할 수 없음")
        args.cache_root = user.cache_root.resolve()
    if user.split == "test":
        status = json.loads((directory / "status.json").read_text())
        if not status.get("done") or status.get("epoch", 0) < args.epochs:
            raise RuntimeError("설정한 전체 epoch를 완료한 실행만 최종 test를 평가함")
    for key in ("out", "data_root", "cache_root"):
        if hasattr(args, key):
            setattr(args, key, Path(getattr(args, key)))
    options = dict(freeze_text=False, query_mode="pooled_tokens", decoder_layers=3,
                   similarity="cosine", loss_kind="bce_dice")
    options.update(protocol.get("reproduction_options", {}))
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    online_vision = bool(protocol["config"].get("online_vision", False))
    if online_vision:
        from experiments.train_espresso_vision_finetune import EspressoVisionFinetune, evaluate_online
        model = EspressoVisionFinetune(assets["partfield"]["files"]["model_objaverse.ckpt"]).cuda()
    else:
        model = EspressoReproductionVariant(
            assets["partfield"]["files"]["model_objaverse.ckpt"],
            freeze_text=options["freeze_text"], query_mode=options["query_mode"],
            n_layers=options["decoder_layers"], similarity=options["similarity"],
        ).cuda()
    model.loss_kind = options["loss_kind"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(saved["model"], strict=online_vision)
    if unexpected or any(not name.startswith("vision.") for name in missing):
        raise RuntimeError("checkpoint와 모델 옵션이 다름")
    data = EpochLASO(args.data_root, user.split, args.setting, args.seed)
    audit = {}
    output = user.output_prefix or directory / f"evaluation_{user.split}_{user.checkpoint}"
    output.parent.mkdir(parents=True, exist_ok=True)
    if online_vision:
        result = evaluate_online(model, loader_for(data, args), args.microbatch, output.with_suffix(".npz"))
        audit[user.split] = {"method": "current checkpoint online vision", "stored_cache_used": False}
    else:
        features = cached_features(model, data, args, audit)
        result = evaluate(model, loader_for(data, args), features, output.with_suffix(".npz"))
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result.update(split=user.split, setting=args.setting, checkpoint=str(checkpoint),
                  checkpoint_sha256=digest, selected_epoch=saved["epoch"],
                  selected_by="validation aIoU" if user.checkpoint == "best" else "last epoch",
                  reproduction_options=options, num_votes=1,
                  selection_record=str(user.selection.resolve()) if user.selection else None,
                  condition="LASO-only; no Affogato pretraining")
    result["evaluation_source_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), ROOT / "espresso/espresso/model.py",
                     ROOT / "experiments/espresso_reproduction_variants.py",
                     ROOT / "experiments/train_espresso_baseline.py")
    }
    if online_vision:
        result.update(parallel_history=saved.get("parallel_history", []),
                      evaluation_vision_devices=1)
    if user.cache_root:
        result.update(cache_diagnostic=True, cache_root=str(args.cache_root),
                      original_protocol=str(directory / "protocol.json"))
    atomic_json(output.with_suffix(".json"), result)
    audit_output = (output.with_suffix(".cache_audit.json") if user.output_prefix else
                    directory / f"evaluation_{user.split}_cache_audit.json")
    atomic_json(audit_output, audit)
    if user.split == "test":
        from experiments.baseline_logging import BaselineLogger
        logger = BaselineLogger(directory, directory.name, vars(args), enabled=False)
        logger.log({"epoch": args.epochs,
                    **{f"test_final_50/{key}": value for key, value in result["overall"].items()}},
                   args.epochs * (((16120 if args.setting == "seen" else 11558) + args.batch_size - 1) // args.batch_size))
        logger.finish()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

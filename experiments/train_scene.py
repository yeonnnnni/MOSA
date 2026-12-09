"""캐시한 feature와 동결 teacher를 사용하는 decoder-only B1/M1 학습.

GPU 선택·feature/text 캐시는 호출자가 담당한다. 이 모듈 자체에는 실행 진입점이 없다.
checkpoint의 model 키에는 text/vision을 제외한 가중치만 저장한다.
"""
from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from espresso.metrics import bce_dice_loss

try:
    from .scene_metrics import sample_metrics, summarize_records, json_safe
except ImportError:
    from scene_metrics import sample_metrics, summarize_records, json_safe


def target_anchor_loss(prediction, teacher, target_mask):
    """각 샘플의 정답 물체 점에서 L1 평균을 낸 뒤 샘플 평균을 낸다.

    Teacher는 detach하여 gradient를 받지 않는다. Target 밖에는 anchor gradient가 없다.
    """
    if prediction.shape != teacher.shape or prediction.shape != target_mask.shape or prediction.ndim != 2:
        raise ValueError("prediction, teacher and target_mask must have the same (B,N) shape")
    mask = target_mask.to(device=prediction.device, dtype=prediction.dtype)
    counts = mask.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("every anchor sample must contain at least one target point")
    reference = teacher.detach().to(device=prediction.device, dtype=prediction.dtype)
    return (((prediction - reference).abs() * mask).sum(dim=1) / counts).mean()


def _decoder_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if not name.startswith(("text.", "vision."))}


def _set_train(model):
    model.train()
    for name in ("text", "vision"):
        encoder = getattr(model, name, None)
        if encoder is not None:
            encoder.eval()


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def _batch(cache, indices, device, with_teacher=False):
    names = ["xyz", "features", "gt", "target_mask"]
    if with_teacher:
        names.append("teacher")
    output = {}
    for name in names:
        tensor = cache[name]
        index = torch.as_tensor(indices, device=tensor.device, dtype=torch.long)
        output[name] = tensor.index_select(0, index).to(device=device, non_blocking=True)
        if name == "features":
            output[name] = output[name].float()
    output["texts"] = [cache["texts"][int(index)] for index in indices]
    return output


def _check_cache(cache, require_teacher):
    keys = ["xyz", "features", "gt", "target_mask", "texts", "items"]
    if require_teacher:
        keys.append("teacher")
    missing = [key for key in keys if key not in cache]
    if missing:
        raise ValueError(f"cache is missing {missing}")
    size = len(cache["texts"])
    if size == 0 or any(len(cache[key]) != size for key in keys):
        raise ValueError("all cache entries must have the same non-zero sample count")
    if cache["gt"].shape != cache["target_mask"].shape:
        raise ValueError("gt and target_mask shapes differ")
    if require_teacher and cache["teacher"].shape != cache["gt"].shape:
        raise ValueError("teacher and gt shapes differ")
    return size


@torch.no_grad()
def validate(model, cache, batch_size=16):
    """GT 기반 val scalar를 샘플별로 계산하고 평균낸다. Test는 사용하지 않는다."""
    size = _check_cache(cache, require_teacher=False)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    records = []
    for start in range(0, size, batch_size):
        indices = np.arange(start, min(start + batch_size, size))
        batch = _batch(cache, indices, device)
        with _autocast(device):
            logits = model(batch["xyz"], batch["texts"], point_feat=batch["features"])
        predictions = logits.float().sigmoid().cpu().numpy()
        gt = batch["gt"].float().cpu().numpy()
        target = batch["target_mask"].bool().cpu().numpy()
        for local, index in enumerate(indices):
            item = cache["items"][int(index)]
            object_index = item["object_index"]
            if torch.is_tensor(object_index):
                object_index = object_index.detach().cpu().numpy()
            metrics = sample_metrics(predictions[local], gt[local], object_index, target[local])
            metrics.update({"sample_id": item.get("scene_id", str(index)),
                            "n_objects": item["n_objects"], "layout": item["layout"]})
            records.append(metrics)
    if was_training:
        _set_train(model)
    return summarize_records(records, group_keys=())[0]


def _save_checkpoint(path, model, step, val):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": _decoder_state(model), "step": int(step), "val": json_safe(val)}, temporary)
    temporary.replace(path)


def train_one(model, train_cache, val_cache, init_state, out_dir, steps=300, batch_size=16,
              lr=1e-4, lambda_anchor=0, seed=0, eval_every=100):
    """같은 초기 가중치·seed·batch 순서로 B1 또는 M1 한 번을 학습한다.

    best는 step 0을 제외한 학습 candidate 중 val scene_aiou가 가장 높은 checkpoint다.
    종료 후 model에는 best decoder를 복원한다. 입력 cache의 teacher는 업데이트하지 않는다.
    """
    if steps < 1 or batch_size < 1 or eval_every < 1 or lr <= 0 or lambda_anchor < 0:
        raise ValueError("steps, batch_size, eval_every and lr must be positive; lambda_anchor must be nonnegative")
    size = _check_cache(train_cache, require_teacher=lambda_anchor > 0)
    _check_cache(val_cache, require_teacher=False)
    if any(name.startswith(("text.", "vision.")) for name in init_state):
        raise ValueError("init_state must contain decoder weights only")
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = np.random.default_rng(seed)
    device = next(model.parameters()).device
    incompatible = model.load_state_dict(init_state, strict=False)
    missing_decoder = [name for name in incompatible.missing_keys if not name.startswith(("text.", "vision."))]
    if missing_decoder or incompatible.unexpected_keys:
        raise ValueError(f"decoder initialization mismatch: missing={missing_decoder}, unexpected={incompatible.unexpected_keys}")
    for name in ("text", "vision"):
        encoder = getattr(model, name, None)
        if encoder is not None:
            encoder.requires_grad_(False)
    params = [parameter for name, parameter in model.named_parameters()
              if parameter.requires_grad and not name.startswith(("text.", "vision."))]
    if not params:
        raise ValueError("no trainable decoder parameters")
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=1e-3)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = {"steps": steps, "batch_size": batch_size, "lr": lr, "lambda_anchor": lambda_anchor,
            "seed": seed, "eval_every": eval_every, "warmup_steps": 20, "weight_decay": 1e-3,
            "grad_clip": 1.0, "trainable_modules": "decoder_only", "selection": "val_scene_aiou",
            "teacher": "frozen_initial_baseline_isolated_predictions", "n_train": size,
            "n_val": len(val_cache["texts"]), "anchor_reduction": "per_sample_target_mean_then_batch_mean"}
    (out_dir / "args.json").write_text(json.dumps(args, indent=2) + "\n")
    history_path = out_dir / "history.jsonl"
    best_path, last_path = out_dir / "best.pt", out_dir / "last.pt"
    best_score, best_step, best_val = -math.inf, None, None
    start_time = time.monotonic()
    last_val = None
    _set_train(model)
    with history_path.open("w") as history:
        for step in range(1, steps + 1):
            warmup = min(1.0, step / 20.0)
            cosine_progress = min(1.0, max(0.0, (step - 20) / max(steps - 20, 1)))
            step_lr = lr * warmup * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * cosine_progress)))
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            indices = generator.choice(size, size=min(batch_size, size), replace=False)
            batch = _batch(train_cache, indices, device, with_teacher=lambda_anchor > 0)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                logits = model(batch["xyz"], batch["texts"], point_feat=batch["features"])
            scene_loss, bce, dice = bce_dice_loss(logits.float(), batch["gt"].float())
            anchor = target_anchor_loss(logits.float().sigmoid(), batch["teacher"], batch["target_mask"]) \
                if lambda_anchor > 0 else scene_loss.new_zeros(())
            total = scene_loss + lambda_anchor * anchor
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"non-finite loss at step {step}")
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {"step": step, "loss": float(total.detach()), "scene_loss": float(scene_loss.detach()),
                      "bce": float(bce), "dice": float(dice), "anchor_loss": float(anchor.detach()),
                      "lr": step_lr, "grad_norm": float(grad_norm), "elapsed_seconds": time.monotonic() - start_time}
            if step % eval_every == 0 or step == steps:
                last_val = validate(model, val_cache, batch_size)
                record["val"] = last_val
                score = last_val.get("scene_aiou")
                if score is not None and math.isfinite(score) and score > best_score:
                    best_score, best_step, best_val = score, step, last_val
                    _save_checkpoint(best_path, model, step, last_val)
                _save_checkpoint(last_path, model, step, last_val)
                print(f"[train] step={step}/{steps} loss={record['loss']:.4f} val_scene_aiou={score} best_step={best_step}", flush=True)
            history.write(json.dumps(json_safe(record), allow_nan=False) + "\n")
            history.flush()
    if best_step is None:
        raise RuntimeError("no valid validation scene_aiou; best checkpoint was not selected")
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    result = {"best_step": best_step, "best_val": best_val, "best_checkpoint": str(best_path),
              "last_checkpoint": str(last_path), "history_path": str(history_path),
              "checkpoint": str(best_path), "elapsed_seconds": time.monotonic() - start_time}
    (out_dir / "train_summary.json").write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    return result

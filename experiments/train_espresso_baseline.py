"""LASO-only Espresso baseline: 공식 encoder 초기화, 독립 실행, 감사 가능한 설정과 재개 상태.

Espresso 저자 코드는 공개 경로에서 접근할 수 없어 decoder는 기존 paper 기반
재구현 모듈을 사용한다. Affogato 사전학습이나 LASO checkpoint를 초기화에 쓰지 않는다.
논문 미공개 설정은 protocol.json의 assumptions에 명시한다.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from espresso.data import LASO, collate_laso
from espresso.metrics import batch_metrics, summarize
from experiments.espresso_reproduction_variants import (
    EspressoReproductionVariant, reproduction_options, reproduction_loss, check_laso_focal_dice)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setting", choices=("seen", "unseen"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    p.add_argument("--cache-root", type=Path, default=ROOT / "runs/architecture_overnight/features")
    p.add_argument("--cache-rms-tolerance", type=float, default=float(torch.finfo(torch.bfloat16).eps),
                   help="bf16 machine epsilon(0.0078125) 이내 encoder parity 상대 RMS 한계")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--interop-threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--text-lr", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--freeze-text", action="store_true", help="Recap-CLIP 가중치와 eval 모드를 고정함")
    p.add_argument("--query-mode", choices=("pooled_tokens", "sentence_only"), default="pooled_tokens")
    p.add_argument("--decoder-layers", type=int, default=3)
    p.add_argument("--similarity", choices=("cosine", "dot", "scaled_dot"), default="cosine")
    p.add_argument("--loss-kind", choices=("bce_dice", "laso_focal_dice"), default="bce_dice")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--early-stop-min-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=0, help="0이면 조기 종료 없이 지정한 epoch까지 학습")
    p.add_argument("--min-delta", type=float, default=0.05, help="aIoU percentage points")
    p.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="offline")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-project", default="LASO-baseline")
    p.add_argument("--run-name", default=None)
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--save-final-val-predictions", action="store_true",
                   help="학습 종료 후 validation best의 validation 예측과 지표만 저장함")
    return p.parse_args()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


class EpochLASO(LASO):
    """공식 질문 분포를 유지하며 epoch 경계에서 정확히 재개할 수 있게 선택을 고정한다."""

    def __init__(self, root, split, setting, seed):
        super().__init__(str(root), split, setting)
        self.seed = seed
        self.shared_epoch = mp.Value("i", 0)
        # 반복적인 point normalization과 소규모 NumPy 연산의 CPU 비용을 없앤다.
        self.points = torch.stack([self.shape_points(sid) for sid in self.shape_ids])

    def __getitem__(self, i):
        annotation = self.anno[i]
        shape_idx = self.shape_index[str(annotation["shape_id"])]
        if self.split == "train":
            # worker 수와 resume 여부에 독립적인 균등 Question1..14 선택.
            number = (self.seed + 1) * 1_000_003 + self.shared_epoch.value * 1_000_033 + i
            qid = f"Question{random.Random(number).randrange(1, 15)}"
        else:
            qid = "Question0"
        from espresso.data import laso_is_heldout
        return dict(xyz=self.points[shape_idx],
                    heatmap=torch.as_tensor(np.asarray(annotation["mask"], dtype=np.float32)),
                    text=self.questions[(annotation["class"], annotation["affordance"])][qid],
                    cls=self.cls2idx[annotation["class"]], aff=self.aff2idx[annotation["affordance"]],
                    heldout=laso_is_heldout(annotation["class"], annotation["affordance"]),
                    shape_id=annotation["shape_id"], shape_idx=shape_idx)


def loader_for(dataset, args, shuffle=False, generator=None):
    # worker 초기화의 RNG 소비가 shuffle 순서를 바꾸지 않도록 generator를 분리한다.
    sampler = torch.utils.data.RandomSampler(dataset, generator=generator) if shuffle else None
    worker_generator = torch.Generator().manual_seed(args.seed + 123_457)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False, sampler=sampler,
                      num_workers=args.workers, pin_memory=True, collate_fn=collate_laso,
                      persistent_workers=args.workers > 0, drop_last=False, generator=worker_generator)


def check_official_metrics():
    """공식 eval 파일의 순수 함수만 읽어 local metric과 비교한다. 모델 import 불필요."""
    path = ROOT / "baselines/pointrefer/upstream/eval_lyc.py"
    if not path.exists():
        raise FileNotFoundError(f"공식 LASO 평가 소스가 필요함: {path}")
    namespace = {"np": np}
    from sklearn.metrics import roc_auc_score
    namespace["roc_auc_score"] = roc_auc_score
    names = ("calculate_batch_iou_auc", "calculate_batch_sim", "calculate_batch_mae")
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != 3:
        raise RuntimeError("공식 평가 함수 세 개를 확인하지 못함")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    rng = np.random.default_rng(317)
    gt = rng.random((16, 2048), dtype=np.float32)
    gt[0] = 0
    pred = rng.random((16, 2048), dtype=np.float32)
    pred[1] = 0.5  # AUC tie 처리도 비교한다.
    iou, auc = namespace[names[0]](pred, gt)
    reference = np.stack((iou, auc, namespace[names[1]](pred, gt), namespace[names[2]](pred, gt)), 1)
    result = batch_metrics(pred, gt)
    np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-7, equal_nan=True)
    return {"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "samples": len(gt), "maximum_absolute_error": float(np.nanmax(abs(result - reference)))}


@torch.no_grad()
def cached_features(model, dataset, args, audit):
    """seen 순서의 기존 clean cache를 identity와 실제 encoder 출력으로 검사한다."""
    split = dataset.split
    all_dataset = LASO(str(args.data_root), split, "seen")
    directory = args.cache_root / f"{split}_clean"
    meta_path = directory / "complete.json"
    feature_path = directory / "features.npy"
    expected_shape = (len(all_dataset.shape_ids), 2048, 448)
    if not (meta_path.exists() and feature_path.exists()):
        raise FileNotFoundError(f"검증할 clean PartField cache가 없음: {directory}")
    meta = json.loads(meta_path.read_text())
    objects = args.data_root / f"objects_{split}.pkl"
    manifest = ROOT / "runs/asset_manifest.json"
    expected = dict(split=split, condition="clean",
                    shapes_sha256=hashlib.sha256("\n".join(all_dataset.shape_ids).encode()).hexdigest(),
                    objects_bytes=objects.stat().st_size, objects_mtime_ns=objects.stat().st_mtime_ns,
                    assets_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    if meta != expected:
        raise RuntimeError(f"PartField cache identity 불일치: {directory}")
    values = np.load(feature_path, mmap_mode="r")
    if values.shape != expected_shape or values.dtype != np.float16:
        raise RuntimeError(f"PartField cache shape/dtype 불일치: {values.shape}/{values.dtype}")
    probes = [0, len(all_dataset.shape_ids) // 2, len(all_dataset.shape_ids) - 1]
    # 기존 cache의 추출 batch는 8이다. bf16 GEMM은 batch shape에 따라 수치가
    # 달라지므로 같은 shape로 검사하고 probe의 해당 행만 비교한다.
    live, repeated = [], []
    for index in probes:
        start = index // 8 * 8
        ids = all_dataset.shape_ids[start:start + 8]
        xyz = torch.stack([all_dataset.shape_points(sid) for sid in ids]).cuda()
        live.append(model.vision(xyz).half().cpu().numpy()[index - start])
        repeated.append(model.vision(xyz).half().cpu().numpy()[index - start])
    live = np.stack(live)
    repeated = np.stack(repeated).astype(np.float32)
    stored = np.array(values[probes])
    delta = np.abs(live.astype(np.float32) - stored.astype(np.float32))
    relative_rms = float(np.sqrt(np.mean(delta ** 2)) / max(np.sqrt(np.mean(stored.astype(np.float32) ** 2)), 1e-8))
    self_rms = float(np.sqrt(np.mean((live.astype(np.float32) - repeated) ** 2)) /
                     max(np.sqrt(np.mean(repeated ** 2)), 1e-8))
    if args.cache_rms_tolerance > float(torch.finfo(torch.bfloat16).eps):
        raise ValueError("cache parity 허용치를 bf16 machine epsilon보다 크게 설정할 수 없음")
    if not np.isfinite(live).all() or relative_rms > args.cache_rms_tolerance:
        raise RuntimeError(f"clean cache 실제 encoder parity 불일치: relative_rms={relative_rms}")
    all_index = {sid: i for i, sid in enumerate(all_dataset.shape_ids)}
    select = np.asarray([all_index[sid] for sid in dataset.shape_ids])
    result = torch.empty((len(select), 2048, 448), dtype=torch.float16, device="cuda")
    # 전체 NumPy 사본을 만들어 CPU RAM을 중복 점유하지 않는다.
    for start in range(0, len(select), 128):
        chunk = np.array(values[select[start:start + 128]], copy=True)
        result[start:start + len(chunk)].copy_(torch.from_numpy(chunk), non_blocking=False)
    audit[split] = dict(identity=meta, checked_indices=probes, extraction_batch_size=8,
                       parity_relative_rms_tolerance=args.cache_rms_tolerance, relative_rms=relative_rms,
                       bfloat16_epsilon=float(torch.finfo(torch.bfloat16).eps), self_repeat_relative_rms=self_rms,
                       self_repeat_max_absolute_error=float(np.abs(live.astype(np.float32) - repeated).max()),
                       max_absolute_error=float(delta.max()), cached_shapes=len(select),
                       original_shapes=len(all_dataset.shape_ids), dtype="float16")
    print(f"[cache] {split}: {len(select)} shapes, parity relative_rms={relative_rms:.3g}", flush=True)
    return result


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def run_batch(model, batch, cache):
    xyz = batch["xyz"].cuda(non_blocking=True)
    target = batch["heatmap"].cuda(non_blocking=True)
    point_feat = cache[batch["shape_idx"].cuda(non_blocking=True)].float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(xyz, batch["texts"], point_feat=point_feat)
    return logits, target


@torch.no_grad()
def evaluate(model, loader, cache, output=None):
    model.eval()
    metrics, heldout, predictions, losses = [], [], [], []
    for batch in loader:
        logits, target = run_batch(model, batch, cache)
        loss, _, _ = reproduction_loss(logits, target, getattr(model, "loss_kind", "bce_dice"))
        pred, truth = logits.sigmoid().float().cpu().numpy(), target.cpu().numpy()
        metrics.append(batch_metrics(pred, truth))
        heldout.append(batch["heldout"].numpy())
        losses.extend([float(loss)] * len(pred))
        if output is not None:
            predictions.append(pred)
    values, mask = np.concatenate(metrics), np.concatenate(heldout)
    result = dict(overall=summarize(values), heldout=summarize(values[mask]),
                  observed=summarize(values[~mask]), loss=float(np.mean(losses)))
    if output is not None:
        np.savez_compressed(output, predictions=np.concatenate(predictions), metrics=values, heldout=mask)
    model.train()
    return result


def main():
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ckpt").mkdir(exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("이 실행에는 CUDA_VISIBLE_DEVICES로 지정한 GPU 한 개가 필요함")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    partfield = assets["partfield"]["files"]["model_objaverse.ckpt"]
    metrics_audit = check_official_metrics()
    loss_audit = check_laso_focal_dice(ROOT / "baselines/pointrefer/upstream/utils/loss.py")
    model = EspressoReproductionVariant(partfield, n_layers=args.decoder_layers,
                                         freeze_text=args.freeze_text, query_mode=args.query_mode,
                                         similarity=args.similarity).cuda()
    model.loss_kind = args.loss_kind
    decoder, text = model.trainable_parameters()
    groups = [dict(params=decoder, lr=args.lr)]
    base_lrs = [args.lr]
    if text:
        groups.append(dict(params=text, lr=args.text_lr))
        base_lrs.append(args.text_lr)
    optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(groups, betas=(0.9, 0.999), weight_decay=args.weight_decay, fused=True)
    data = {split: EpochLASO(args.data_root, split, args.setting, args.seed) for split in ("train", "val")}
    expected = 16120 if args.setting == "seen" else 11558
    if len(data["train"]) != expected or len(data["val"]) != 1215:
        raise RuntimeError("LASO train/validation 수량이 공식 split과 다름")
    generator = torch.Generator()
    train_loader = loader_for(data["train"], args, True, generator)
    val_loader = loader_for(data["val"], args)
    total_steps = args.epochs * len(train_loader)
    protocol = dict(config=vars(args), model="Espresso-3D LASO-only paper-based reconstruction",
                    paper="https://arxiv.org/html/2506.12009v2",
                    condition="LASO-only; no Affogato pretraining; no LASO/scene warmstart",
                    initialization={key: assets[key] for key in ("partfield", "recap", "tokenizer")},
                    metrics_audit=metrics_audit,
                    loss_audit=loss_audit,
                    reproduction_options=reproduction_options(args),
                    source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (Path(__file__), ROOT / "experiments/espresso_reproduction_variants.py",
                                                ROOT / "espresso/espresso/model.py")},
                    counts={key: len(value) for key, value in data.items()},
                    parameters=dict(decoder=sum(x.numel() for x in decoder), text=sum(x.numel() for x in text)),
                    assumptions=[
                        "공식 Espresso 소스/가중치 미공개로 paper 기반 기존 모델 모듈을 사용함.",
                        "본문은 encoder finetune, Appendix B.2는 frozen PartField로 불일치하여 후자를 따름.",
                        f"미공개 decoder: dim256, {args.decoder_layers} layers, 8 heads, query={args.query_mode}, similarity={args.similarity}.",
                        f"Recap-CLIP text encoder {'frozen+eval' if args.freeze_text else 'finetune'}; PartField는 frozen+eval.",
                        "dot 옵션은 L2 정규화 없는 내적이며 별도 sqrt(dim) 보정 없이 기존 learned scale/bias를 유지함.",
                        "scaled_dot 옵션은 L2 정규화 없는 내적/sqrt(dim)이며 learned scale/bias는 사용하지 않음.",
                        f"미공개 optimizer/lr: {args.optimizer}, decoder{args.lr}/text{args.text_lr}, weight_decay{args.weight_decay}, warmup{args.warmup}+cosine.",
                        "adam은 coupled L2, adamw는 decoupled weight decay이며 같은 수치의 weight_decay를 사용함.",
                        f"batch64/최대50epoch, loss={args.loss_kind}, LASO 전 pair 사용(drop_last=False).",
                        "논문 Appendix B.2의 BCE+Dice와 공식 LASO HM_Loss의 focal(alpha.25,gamma2)+Dice 차이를 개별 옵션으로 검증함.",
                        "질문 선택 Question1..14는 seed/epoch/index로 결정하여 worker/resume에 독립적임.",
                        "clean frozen PartField cache는 identity/encoder 직접 출력 parity 확인 후 재사용함.",
                        "cache parity는 bf16 machine epsilon0.0078125를 한계로 사용하고 동일 입력 2회 추론 차이도 기록함.",
                        "TF32/bfloat16 및 pure PyTorch PartField 연산을 사용하여 원 논문 bitwise 재현은 보장하지 않음."])
    atomic_json(args.out / "protocol.json", protocol)
    print(f"[init] {args.setting}, train={expected}, steps/epoch={len(train_loader)}, device={torch.cuda.get_device_name()}", flush=True)
    audit = {}
    cache_started = time.perf_counter()
    caches = {split: cached_features(model, dataset, args, audit) for split, dataset in data.items()}
    atomic_json(args.out / "cache_audit.json", audit)
    print(f"[cache] ready in {time.perf_counter() - cache_started:.1f}s", flush=True)
    try:
        from experiments.baseline_logging import BaselineLogger
    except ImportError:
        if args.wandb_mode != "disabled":
            raise RuntimeError("공통 baseline_logging.py 준비 후 W&B 옵션을 사용해야 함")
        logger = None
    else:
        logger_config = dict(vars(args), model="Espresso-3D", pretraining="LASO-only",
                             train_pairs=expected, num_val=1215, partfield_frozen=True,
                             train_text=not args.freeze_text, text_frozen=args.freeze_text,
                             decoder_layers=args.decoder_layers, decoder_dim=256, decoder_heads=8,
                             loss=args.loss_kind, drop_last=False,
                             optimizer=optimizer_class.__name__, scheduler="warmup_cosine_steps", precision="bfloat16")
        logger = BaselineLogger(args.out, args.run_name or f"espresso-{args.setting}-s{args.seed}",
                                logger_config, enabled=args.wandb_mode != "disabled", entity=args.wandb_entity,
                                project=args.wandb_project, mode=args.wandb_mode)
    step, start_epoch, best, reference, stale, elapsed_previous = 0, 0, -1.0, -1.0, 0, 0.0
    if args.resume:
        state = torch.load(args.out / "ckpt/last.pt", map_location="cpu", weights_only=False)
        if state["setting"] != args.setting or state["seed"] != args.seed or state["total_steps"] != total_steps:
            raise RuntimeError("resume 설정/seed/scheduler 길이가 이전 실행과 다름")
        old_options = dict(freeze_text=False, query_mode="pooled_tokens", decoder_layers=3,
                           similarity="cosine", loss_kind="bce_dice", optimizer="adamw")
        old_options.update(state["protocol"].get("reproduction_options", {}))
        if old_options != reproduction_options(args):
            raise RuntimeError("resume 모델 옵션이 checkpoint와 다름")
        if state.get("optimizer_kind", state["protocol"]["config"].get("optimizer", "adamw")) != args.optimizer:
            raise RuntimeError("resume optimizer 종류가 checkpoint와 다름")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if unexpected or any(not name.startswith("vision.") for name in missing):
            raise RuntimeError("resume 모델 구조가 다름")
        optimizer.load_state_dict(state["optimizer"])
        step, start_epoch, best = state["step"], state["epoch"], state["best"]
        reference, stale, elapsed_previous = state["reference"], state["stale"], state["elapsed_seconds"]
        restore_rng(state["rng"])
        atomic_json(args.out / "status.json", dict(done=False, epoch=start_epoch, step=step,
                     best_val_aIoU=best, resumed=True, target_epochs=args.epochs,
                     early_stopping_enabled=args.patience > 0))
        print(f"[resume] completed epochs={start_epoch}, step={step}, best={best:.3f}", flush=True)
    started, interval_started = time.perf_counter(), time.perf_counter()
    smoothed_loss, interval_examples, interval_steps = 0.0, 0, 0
    timings = []
    stop_reason = "maximum_epochs"
    epoch_completed = start_epoch
    model.train()

    def checkpoint(full=True):
        result = dict(model=model.decoder_state_dict(), epoch=epoch_completed, step=step,
                      best=best, setting=args.setting, seed=args.seed, total_steps=total_steps,
                      optimizer_kind=args.optimizer, protocol=protocol)
        if full:
            result.update(optimizer=optimizer.state_dict(), rng=rng_state(), reference=reference,
                          stale=stale, elapsed_seconds=elapsed_previous + time.perf_counter() - started,
                          scheduler={"kind": "warmup_cosine", "step": step, "warmup": args.warmup,
                                     "total_steps": total_steps, "base_lrs": base_lrs,
                                     "optimizer": args.optimizer})
        return result

    try:
        for epoch in range(start_epoch, args.epochs):
            data["train"].shared_epoch.value = epoch
            generator.manual_seed(args.seed + epoch)
            epoch_started = time.perf_counter()
            for batch in train_loader:
                before = time.perf_counter()
                multiplier = min(1.0, (step + 1) / max(args.warmup, 1)) * (
                    0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / max(total_steps, 1))))
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * multiplier
                optimizer.zero_grad(set_to_none=True)
                logits, target = run_batch(model, batch, caches["train"])
                loss, point_loss, dice = reproduction_loss(logits, target, args.loss_kind)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"loss가 유한하지 않음, step={step}")
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(decoder + text, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                count = target.shape[0]
                smoothed_loss += float(loss.detach()) * count
                interval_examples += count
                interval_steps += 1
                if step <= 102:
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - before)
                if step % args.log_every == 0 or (args.smoke_steps and step >= args.smoke_steps):
                    seconds = (time.perf_counter() - interval_started) / interval_steps
                    rec = dict(step=step, epoch=step / len(train_loader),
                               train_loss=smoothed_loss / interval_examples, point_loss=float(point_loss), dice=float(dice),
                               gradient_norm=float(gradient), lr_decoder=optimizer.param_groups[0]["lr"],
                               lr_text=optimizer.param_groups[1]["lr"] if text else 0.0, seconds_per_step=seconds,
                               examples_per_second=interval_examples / (time.perf_counter() - interval_started),
                               peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                               elapsed_seconds=elapsed_previous + time.perf_counter() - started)
                    rec["bce" if args.loss_kind == "bce_dice" else "focal"] = float(point_loss)
                    append_json(args.out / "train_log.jsonl", rec)
                    atomic_json(args.out / "status.json", dict(done=False, best_val_aIoU=best, **rec))
                    if logger:
                        logger.log({f"train/{key}": value for key, value in rec.items()}, step)
                    print(f"[train] {args.setting} step={step} loss={rec['train_loss']:.4f} {seconds:.3f}s/step", flush=True)
                    smoothed_loss, interval_examples, interval_steps = 0.0, 0, 0
                    interval_started = time.perf_counter()
                if args.smoke_steps and step >= args.smoke_steps:
                    # 검증과 checkpoint I/O가 실제로 동작하는지 확인하고 정식 실행과 분리한다.
                    tiny = torch.utils.data.Subset(data["val"], range(min(128, len(data["val"]))))
                    val_started = time.perf_counter()
                    result = evaluate(model, loader_for(tiny, args), caches["val"])
                    atomic_checkpoint(args.out / "ckpt/smoke.pt", checkpoint(full=False))
                    model.eval()
                    probe = next(iter(loader_for(tiny, args)))
                    with torch.no_grad():
                        before_reload, _ = run_batch(model, probe, caches["val"])
                        saved = torch.load(args.out / "ckpt/smoke.pt", map_location="cpu", weights_only=False)
                        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
                        if unexpected or any(not key.startswith("vision.") for key in missing):
                            raise RuntimeError("smoke checkpoint 구조가 일치하지 않음")
                        after_reload, _ = run_batch(model, probe, caches["val"])
                        torch.testing.assert_close(before_reload, after_reload, rtol=0, atol=0)
                    benchmark = dict(steps=step, train_seconds_per_step=float(np.mean(timings[2:] or timings)),
                                     validation_examples=len(tiny), validation_seconds=time.perf_counter() - val_started,
                                     peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                     validation=result, parameter_gradients_finite=True,
                                     checkpoint_reload_max_absolute_error=float((before_reload - after_reload).abs().max()),
                                     decoder_gradient_nonzero=any(p.grad is not None and p.grad.abs().max() > 0 for p in decoder),
                                     text_gradient_nonzero=any(p.grad is not None and p.grad.abs().max() > 0 for p in text),
                                     text_frozen=args.freeze_text, text_training=model.text.training,
                                     reproduction_options=reproduction_options(args))
                    atomic_json(args.out / "benchmark.json", benchmark)
                    atomic_json(args.out / "status.json", dict(done=True, smoke=True, **benchmark))
                    print("[smoke] " + json.dumps(benchmark), flush=True)
                    return
            epoch_completed = epoch + 1
            validation_started = time.perf_counter()
            result = evaluate(model, val_loader, caches["val"])
            result.update(epoch=epoch_completed, step=step, validation_seconds=time.perf_counter() - validation_started,
                          epoch_seconds=time.perf_counter() - epoch_started)
            append_json(args.out / "val_log.jsonl", result)
            score = result["overall"]["aIoU"]
            if logger:
                logger.log({**{f"val/{key}": value for key, value in result["overall"].items()},
                            "val/loss": result["loss"], "epoch": epoch_completed}, step)
            if score > best:
                best = score
                atomic_checkpoint(args.out / "ckpt/best.pt", dict(checkpoint(full=False), validation=result))
            if score > reference + args.min_delta:
                reference, stale = score, 0
            else:
                stale += 1
            atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint())
            atomic_json(args.out / "status.json", dict(done=False, epoch=epoch_completed, step=step,
                         best_val_aIoU=best, last_validation=result, stale_epochs=stale,
                         elapsed_seconds=elapsed_previous + time.perf_counter() - started))
            print(f"[val] {args.setting} epoch={epoch_completed} aIoU={score:.3f} best={best:.3f} stale={stale}", flush=True)
            interval_started = time.perf_counter()
            if args.patience > 0 and epoch_completed >= args.early_stop_min_epochs and stale >= args.patience:
                stop_reason = "validation_plateau"
                break
        atomic_checkpoint(args.out / "ckpt/final.pt", checkpoint(full=False))
        final = dict(done=True, epoch=epoch_completed, step=step, stop_reason=stop_reason,
                     best_val_aIoU=best, elapsed_seconds=elapsed_previous + time.perf_counter() - started)
        if args.save_final_val_predictions:
            # 모델 선택과 모든 optimizer step이 끝난 뒤 수행한다. test는 불러오지 않는다.
            # 전역 RNG를 복원하여 이 선택 옵션이 후속 동작의 난수 상태를 바꾸지 않게 한다.
            saved_rng = rng_state()
            saved_loader_rng = val_loader.generator.get_state() if val_loader.generator is not None else None
            try:
                best_checkpoint = (args.out / "ckpt/best.pt").resolve()
                saved = torch.load(best_checkpoint, map_location="cpu", weights_only=False, mmap=True)
                missing, unexpected = model.load_state_dict(saved["model"], strict=False)
                if unexpected or any(not name.startswith("vision.") for name in missing):
                    raise RuntimeError("validation best checkpoint와 모델 옵션이 다름")
                output = args.out / "evaluation_val_best"
                result = evaluate(model, val_loader, caches["val"], output.with_suffix(".npz"))
                with best_checkpoint.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                result.update(split="val", setting=args.setting, checkpoint=str(best_checkpoint),
                              checkpoint_sha256=digest, selected_epoch=saved["epoch"],
                              selected_by="validation aIoU", reproduction_options=reproduction_options(args),
                              num_votes=1, selection_record=None,
                              condition="LASO-only; no Affogato pretraining")
                atomic_json(output.with_suffix(".json"), result)
                atomic_json(args.out / "evaluation_val_cache_audit.json", {"val": audit["val"]})
                final["validation_best_evaluation"] = str(output.with_suffix(".json"))
                print(f"[evaluation_val_best] epoch={saved['epoch']} aIoU={result['overall']['aIoU']:.3f}", flush=True)
            finally:
                restore_rng(saved_rng)
                if saved_loader_rng is not None:
                    val_loader.generator.set_state(saved_loader_rng)
        if not args.skip_test:
            # 모든 학습/모델 선택이 끝난 뒤에만 test를 불러온다.
            test_data = EpochLASO(args.data_root, "test", args.setting, args.seed)
            if len(test_data) != 2416:
                raise RuntimeError("LASO test 수량이 2416과 다름")
            test_cache = cached_features(model, test_data, args, audit)
            atomic_json(args.out / "cache_audit.json", audit)
            state = torch.load(args.out / "ckpt/best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=False)
            result = evaluate(model, loader_for(test_data, args), test_cache, args.out / "test_predictions.npz")
            result.update(selected_epoch=state["epoch"], selected_by="validation aIoU", setting=args.setting,
                          condition="LASO-only; no Affogato pretraining", num_votes=1,
                          voting_note="Espresso의 고정 cache와 eval-mode decoder는 결정적이어서 추가 voting 생략")
            atomic_json(args.out / "test_metrics.json", result)
            final["test"] = result
            if logger:
                logger.log({**{f"test/{key}": value for key, value in result["overall"].items()},
                            "epoch": epoch_completed}, step)
        atomic_json(args.out / "status.json", final)
        print("[done] " + json.dumps(final), flush=True)
    except BaseException as exc:
        atomic_json(args.out / "failure.json", dict(error=repr(exc), step=step, completed_epochs=epoch_completed))
        raise
    finally:
        if logger:
            logger.finish()


if __name__ == "__main__":
    main()

"""미세조정한 Espresso snapshot에서 LASO control/aug/local/local_aug를 동일 예산으로 비교.

PartField와 text는 snapshot의 가중치로 고정한다. PartField feature는 검증된 CPU
mmap에서 필요한 batch만 읽고, text는 한 번 추출해 CPU에 보관한다. Test는 읽지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from espresso.data import collate_laso
from espresso.metrics import batch_metrics, bce_dice_loss, summarize
from espresso.model import Espresso3D
from experiments.baseline_logging import BaselineLogger
from experiments.geometry_robustness import transform_points
from experiments.local_field import LocalFieldAdapter
from experiments.train_espresso_baseline import (
    EpochLASO, append_json, atomic_checkpoint, atomic_json, rng_state)

CONDITIONS = ("clean", "rotate_z45", "rotate_z_m45", "rotate_x45",
              "rotate_x_m45", "anisotropic_train")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cache-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--setting", choices=("seen", "unseen"), required=True)
    p.add_argument("--arm", choices=("control", "aug", "local", "local_aug"), required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--microbatch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--memory-cap-gib", type=float, default=28)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--smoke-val-samples", type=int, default=32)
    p.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    p.add_argument("--wandb-entity", default="ljy5786-")
    p.add_argument("--wandb-project", default="LASO-baseline")
    p.add_argument("--run-name")
    args = p.parse_args(argv)
    if args.batch_size != 64 or not 1 <= args.microbatch <= 64:
        p.error("비교 실험의 batch-size는 64이며 microbatch는 1..64이어야 함")
    if min(args.epochs, args.threads, args.log_every, args.smoke_val_samples) < 1:
        p.error("epochs/threads/log-every/smoke-val-samples는 양수여야 함")
    if min(args.workers, args.smoke_steps) < 0 or not 0 < args.memory_cap_gib < 96:
        p.error("workers/smoke-steps 또는 memory-cap-gib 설정이 잘못됨")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.weight_decay < 0:
        p.error("학습률과 weight decay 설정이 잘못됨")
    return args


class ViewLASO(EpochLASO):
    def __init__(self, root, split, setting, seed, augmented=False):
        super().__init__(root, split, setting, seed)
        self.augmented = augmented

    def __getitem__(self, index):
        item = super().__getitem__(index)
        condition = "clean"
        if self.augmented and self.split == "train":
            number = (self.seed + 1) * 7_000_003 + self.shared_epoch.value * 7_000_033 + index
            draw = random.Random(number).randrange(10)
            if draw >= 5:
                condition = CONDITIONS[draw - 4]
                item["xyz"] = torch.from_numpy(transform_points(item["xyz"].numpy(), condition))
        item["condition"] = condition
        return item


def collate_views(items):
    batch = collate_laso(items)
    batch["conditions"] = [item["condition"] for item in items]
    return batch


def make_loader(dataset, args, generator=None):
    sampler = RandomSampler(dataset, generator=generator) if generator is not None else None
    return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=True, drop_last=False, collate_fn=collate_views,
                      generator=torch.Generator().manual_seed(args.seed + 123_457))


class FeatureCache:
    def __init__(self, root, dataset, setting, checkpoint_sha, conditions, data_root):
        self.values, self.metadata = {}, {}
        data_hashes = {name: digest(data_root / name) for name in (
            f"anno_{dataset.split}.pkl", f"objects_{dataset.split}.pkl", "Affordance-Question.csv")}
        for condition in conditions:
            directory = root / f"{dataset.split}_{condition}"
            meta = json.loads((directory / "complete.json").read_text())
            identity = meta["identity"]
            expected = dict(schema_version=1, checkpoint_sha256=checkpoint_sha, setting=setting,
                            split=dataset.split, condition=condition,
                            shape_ids=list(map(str, dataset.shape_ids)), pair_count=len(dataset),
                            array_shape=[len(dataset.shape_ids), 2048, 448], array_dtype="float16")
            for key, value in expected.items():
                if identity.get(key) != value:
                    raise RuntimeError(f"cache identity 불일치: {directory}/{key}")
            if identity.get("data_sha256") != data_hashes:
                raise RuntimeError("cache와 현재 LASO 데이터 파일 hash 불일치")
            for name in ("experiments/geometry_robustness.py", "espresso/espresso/model.py",
                         "espresso/espresso/data.py", "experiments/train_espresso_baseline.py"):
                if identity["source_sha256"].get(name) != digest(ROOT / name):
                    raise RuntimeError(f"cache와 현재 좌표/encoder 구현 hash 불일치: {name}")
            if identity["shapes_sha256"] != hashlib.sha256("\n".join(expected["shape_ids"]).encode()).hexdigest():
                raise RuntimeError("cache shape 순서 hash 불일치")
            values = np.load(directory / "features.npy", mmap_mode="r", allow_pickle=False)
            if values.shape != tuple(expected["array_shape"]) or values.dtype != np.float16:
                raise RuntimeError("cache 배열 크기/dtype 불일치")
            if (directory / "features.npy").stat().st_size != meta["array_file_bytes"]:
                raise RuntimeError("cache 배열 파일 크기 불일치")
            self.values[condition], self.metadata[condition] = values, meta

    def gather(self, batch, start, stop):
        # 전체 cache의 GPU 적재나 매 batch 전체 사본을 만들지 않는다.
        values = np.empty((stop - start, 2048, 448), dtype=np.float16)
        indices = batch["shape_idx"][start:stop].numpy()
        conditions = np.asarray(batch["conditions"][start:stop])
        for condition in np.unique(conditions):
            positions = np.flatnonzero(conditions == condition)
            values[positions] = self.values[str(condition)][indices[positions]]
        if not np.isfinite(values).all():
            raise FloatingPointError("feature batch에 유한하지 않은 값이 있음")
        return torch.from_numpy(values).cuda().float()


class UnavailableVision(nn.Module):
    def train(self, mode=True):
        return super().train(False)

    def forward(self, xyz):
        raise RuntimeError("학습된 PartField snapshot feature cache를 반드시 전달해야 함")


class FrozenTextCache(nn.Module):
    """학습 가능한 state 없이 snapshot text 출력의 dtype까지 보존한다."""
    def __init__(self, texts, outputs, width, embed_dim):
        super().__init__()
        self.lookup = {text: index for index, text in enumerate(texts)}
        self.outputs = outputs  # CPU tensor이며 buffer로 등록하지 않음.
        self.width, self.embed_dim = width, embed_dim
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, texts, device):
        indices = torch.tensor([self.lookup[text] for text in texts], dtype=torch.long)
        return tuple(value.index_select(0, indices).to(device) for value in self.outputs)


@torch.no_grad()
def make_text_cache(encoder, datasets):
    texts = set()
    for dataset in datasets:
        for annotation in dataset.anno:
            row = dataset.questions[(annotation["class"], annotation["affordance"])]
            qids = range(1, 15) if dataset.split == "train" else (0,)
            texts.update(str(row[f"Question{index}"]) for index in qids)
    texts = sorted(texts)
    encoder.requires_grad_(False).eval().cuda()
    outputs = [[], [], []]
    for start in range(0, len(texts), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = encoder(texts[start:start + 32], torch.device("cuda"))
        for chunks, value in zip(outputs, values):
            chunks.append(value.detach().cpu())
    cache = FrozenTextCache(texts, tuple(torch.cat(chunks) for chunks in outputs),
                            encoder.width, encoder.embed_dim)
    print(f"[text] snapshot 질의 {len(texts)}개 CPU cache 완료", flush=True)
    return cache


def trainable_state(model):
    return {key: value for key, value in model.state_dict().items()
            if not key.startswith(("text.", "vision."))}


def forward_micro(model, cache, batch, start, stop, bypass_local=False):
    xyz = batch["xyz"][start:stop].cuda(non_blocking=True)
    target = batch["heatmap"][start:stop].cuda(non_blocking=True)
    feat = cache.gather(batch, start, stop)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if hasattr(model, "local_adapter") and not bypass_local:
            feat = model.local_adapter(xyz, feat)
        logits = model(xyz, batch["texts"][start:stop], point_feat=feat)
    return logits, target


@torch.no_grad()
def evaluate(model, loader, cache, microbatch, output=None):
    previous = model.training
    model.eval()
    metrics, heldout, predictions, metadata = [], [], [], []
    loss_sum, count = 0.0, 0
    for batch in loader:
        for start in range(0, len(batch["texts"]), microbatch):
            stop = min(start + microbatch, len(batch["texts"]))
            logits, target = forward_micro(model, cache, batch, start, stop)
            pred = logits.sigmoid().float().cpu().numpy()
            metrics.append(batch_metrics(pred, target.cpu().numpy()))
            heldout.append(batch["heldout"][start:stop].numpy())
            loss_sum += float(bce_dice_loss(logits, target)[0]) * (stop - start)
            count += stop - start
            if output is not None:
                predictions.append(pred)
                metadata.extend(batch["meta"][start:stop])
    values, mask = np.concatenate(metrics), np.concatenate(heldout)
    result = dict(overall=summarize(values), heldout=summarize(values[mask]),
                  observed=summarize(values[~mask]), loss=loss_sum / count)
    if output is not None:
        np.savez_compressed(output, predictions=np.concatenate(predictions), metrics=values,
                            heldout=mask, shape_ids=np.asarray([m[0] for m in metadata]),
                            labels=np.asarray([m[1] for m in metadata]))
    model.train(previous)
    return result


def run(args):
    if args.out.exists():
        raise FileExistsError(f"기존 실행을 덮어쓰지 않음: {args.out}")
    args.out.mkdir(parents=True)
    (args.out / "ckpt").mkdir()
    atomic_json(args.out / "status.json", dict(done=False, phase="initializing", arm=args.arm))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 정확히 GPU 한 개를 지정해야 함")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.memory_cap_gib * 2 ** 30 /
                                               torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    checkpoint_sha = digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != args.setting or saved.get("incomplete_epoch", False):
        raise ValueError("snapshot setting 또는 완료 epoch 상태가 다름")
    augmented = args.arm in ("aug", "local_aug")
    datasets = {split: ViewLASO(args.data_root, split, args.setting, args.seed,
                                augmented and split == "train") for split in ("train", "val")}
    expected = 16120 if args.setting == "seen" else 11558
    if len(datasets["train"]) != expected or len(datasets["val"]) != 1215:
        raise RuntimeError("전체 LASO train/validation sample 수가 다름")
    caches = {split: FeatureCache(args.cache_root, dataset, args.setting, checkpoint_sha,
                                 CONDITIONS if split == "train" and augmented else ("clean",), args.data_root)
              for split, dataset in datasets.items()}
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
    model.text = make_text_cache(model.text, list(datasets.values()))
    source_epoch, source_step = saved["epoch"], saved["step"]
    source_validation = saved.get("validation")
    del initial, saved
    if args.arm in ("local", "local_aug"):
        # 공통 decoder/text 초기화 RNG와 무관하며 두 local arm의 adapter는 동일하다.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 900_001)
            model.local_adapter = LocalFieldAdapter()
    model.cuda()
    torch.cuda.empty_cache()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if any(name.startswith(("text.", "vision.")) for name, p in model.named_parameters() if p.requires_grad):
        raise AssertionError("encoder에 학습 가능한 parameter가 남아 있음")
    generator = torch.Generator()
    train_loader = make_loader(datasets["train"], args, generator)
    val_data = (Subset(datasets["val"], range(min(args.smoke_val_samples, 1215)))
                if args.smoke_steps else datasets["val"])
    val_loader = make_loader(val_data, args)
    total_steps, warmup = len(train_loader) * args.epochs, len(train_loader)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    source_paths = [Path(__file__), ROOT / "experiments/local_field.py",
                    ROOT / "experiments/geometry_robustness.py", ROOT / "espresso/espresso/model.py",
                    ROOT / "experiments/train_espresso_baseline.py", ROOT / "espresso/espresso/data.py"]
    protocol = dict(config=vars(args), checkpoint_sha256=checkpoint_sha,
                    source_checkpoint=str(args.checkpoint.resolve()), source_epoch=source_epoch,
                    source_step=source_step, source_validation=source_validation, initial_decoder_sha256=initial_hash,
                    vision_frozen=True, text_frozen=True, trainable_parameters=sum(p.numel() for p in params),
                    train_pairs=expected, val_pairs=1215, test_accessed=False,
                    optimizer="AdamW", loss="bce_dice", scheduler="warmup_cosine", warmup_steps=warmup,
                    total_steps=total_steps, epoch_zero_eligible_for_best=True, gradient_clip_norm=1.0,
                    augmentation_probabilities=dict(zip(CONDITIONS, (.5, .1, .1, .1, .1, .1))),
                    augmentation_applied=augmented, question_policy="EpochLASO Question1..14; val Question0",
                    geometry_policy="LASO pc_normalize 후 transform_points; clean validation",
                    cache_policy="checkpoint SHA와 setting별 shape 순서 검증; CPU mmap batch gather",
                    text_cache_queries=len(model.text.lookup), precision="bfloat16 autocast; float16 feature cache",
                    source_sha256={str(path.relative_to(ROOT)): digest(path) for path in source_paths},
                    cache_metadata={split: cache.metadata for split, cache in caches.items()},
                    adapter=model.local_adapter.configuration() if hasattr(model, "local_adapter") else None)
    atomic_json(args.out / "protocol.json", protocol)
    if hasattr(model, "local_adapter"):
        model.eval()
        probe = next(iter(val_loader))
        stop = min(args.microbatch, len(probe["texts"]))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, feat = probe["xyz"][:stop].cuda(), caches["val"].gather(probe, 0, stop)
            adapted = model.local_adapter(xyz, feat)
            torch.testing.assert_close(adapted, feat, rtol=0, atol=0)
            before = model(xyz, probe["texts"][:stop], point_feat=feat)
            after = model(xyz, probe["texts"][:stop], point_feat=adapted)
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        atomic_json(args.out / "initial_adapter_parity.json", dict(feature_max_absolute_error=0,
                    logits_max_absolute_error=0, samples=stop))
        del probe, xyz, feat, adapted, before, after
    logger = BaselineLogger(args.out, args.run_name or f"snapshot-{args.setting}-{args.arm}",
                            dict(vars(args), model="Espresso-3D", architecture=args.arm,
                                 text_frozen=True, vision_frozen=True, train_pairs=expected),
                            enabled=args.wandb_mode != "disabled", entity=args.wandb_entity,
                            project=args.wandb_project, mode=args.wandb_mode)
    atomic_json(args.out / "wandb.json", dict(url=logger.url, mode=logger.mode))
    step, epoch_completed, best, best_epoch = 0, 0, -float("inf"), 0
    started = time.perf_counter()

    def checkpoint(validation):
        return dict(model=trainable_state(model), optimizer=optimizer.state_dict(), rng=rng_state(),
                    epoch=epoch_completed, step=step, best=best, best_epoch=best_epoch,
                    setting=args.setting, arm=args.arm, validation=validation,
                    source_checkpoint=protocol["source_checkpoint"], checkpoint_sha256=checkpoint_sha,
                    initial_decoder_sha256=initial_hash, total_steps=total_steps,
                    requires_source_snapshot=True, incomplete_epoch=bool(args.smoke_steps),
                    scheduler=dict(warmup=warmup, total_steps=total_steps, step=step),
                    protocol=protocol)

    def record_validation(result):
        nonlocal best, best_epoch
        improved = result["overall"]["aIoU"] > best
        if improved:
            best, best_epoch = result["overall"]["aIoU"], epoch_completed
        append_json(args.out / "val_log.jsonl", dict(epoch=epoch_completed, step=step, **result))
        logger.log({"epoch": epoch_completed, **{f"val/{k}": v for k, v in result["overall"].items()}}, step)
        atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint(result))
        if improved:
            atomic_checkpoint(args.out / "ckpt/best.pt", checkpoint(result))
        atomic_json(args.out / "status.json", dict(done=False, epoch=epoch_completed, step=step,
                    best_val_aIoU=best, best_epoch=best_epoch, target_epochs=args.epochs,
                    elapsed_seconds=time.perf_counter() - started, phase="training"))
        print(f"[val] {args.setting}/{args.arm} epoch={epoch_completed} aIoU={result['overall']['aIoU']:.4f} best={best:.4f}", flush=True)

    try:
        initial_result = evaluate(model, val_loader, caches["val"], args.microbatch)
        parity = dict(skipped=bool(args.smoke_steps), reason="smoke validation subset" if args.smoke_steps else None)
        if not args.smoke_steps:
            if not source_validation or source_validation["overall"]["n"] != 1215:
                raise RuntimeError("snapshot의 전체 validation 기준 지표가 없음")
            tolerance = dict(aIoU=.05, AUC=.05, SIM=.05, MAE=.0005)
            delta = {key: initial_result["overall"][key] - source_validation["overall"][key] for key in tolerance}
            parity.update(absolute_tolerance=tolerance, delta=delta,
                          passed=all(abs(delta[key]) <= bound for key, bound in tolerance.items()))
        atomic_json(args.out / "initial_val.json", dict(epoch=0, source_validation=source_validation,
                    cache_parity=parity, **initial_result))
        if not args.smoke_steps and not parity["passed"]:
            raise RuntimeError(f"초기 전체 validation snapshot/cache parity 허용치 초과: {parity['delta']}")
        record_validation(initial_result)
        for epoch in range(args.epochs):
            datasets["train"].shared_epoch.value = epoch
            generator.manual_seed(args.seed + epoch)
            model.train()
            assert not model.text.training and not model.vision.training
            interval_started, interval_loss, interval_count, interval_steps = time.perf_counter(), 0.0, 0, 0
            for batch in train_loader:
                multiplier = min(1., (step + 1) / warmup) * (.01 + .99 * .5 * (1 + math.cos(math.pi * step / total_steps)))
                optimizer.param_groups[0]["lr"] = args.lr * multiplier
                optimizer.zero_grad(set_to_none=True)
                count, total_loss = len(batch["texts"]), 0.0
                for start in range(0, count, args.microbatch):
                    stop = min(start + args.microbatch, count)
                    logits, target = forward_micro(model, caches["train"], batch, start, stop)
                    loss = bce_dice_loss(logits, target)[0] * ((stop - start) / count)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("학습 loss가 유한하지 않음")
                    loss.backward()
                    total_loss += float(loss.detach())
                gradient = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                interval_loss += total_loss * count
                interval_count += count
                interval_steps += 1
                if step % args.log_every == 0 or (args.smoke_steps and step >= args.smoke_steps):
                    record = dict(epoch=epoch + (step - epoch * len(train_loader)) / len(train_loader),
                                  step=step, train_loss=interval_loss / interval_count,
                                  seconds_per_step=(time.perf_counter() - interval_started) / interval_steps,
                                  gradient_norm=float(gradient), lr=optimizer.param_groups[0]["lr"],
                                  peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                  elapsed_seconds=time.perf_counter() - started)
                    append_json(args.out / "train_log.jsonl", record)
                    logger.log({"epoch": record["epoch"], **{f"train/{k}": v for k, v in record.items()}}, step)
                    atomic_json(args.out / "status.json", dict(done=False, best_val_aIoU=best,
                                best_epoch=best_epoch, target_epochs=args.epochs, phase="training", **record))
                    print(f"[train] {args.arm} step={step} loss={record['train_loss']:.4f} {record['seconds_per_step']:.3f}s/step", flush=True)
                    interval_started, interval_loss, interval_count, interval_steps = time.perf_counter(), 0.0, 0, 0
                if args.smoke_steps and step >= args.smoke_steps:
                    result = evaluate(model, val_loader, caches["val"], args.microbatch)
                    atomic_checkpoint(args.out / "ckpt/smoke.pt", checkpoint(result))
                    atomic_json(args.out / "status.json", dict(done=True, state="smoke_passed", status="smoke_passed", step=step,
                                epoch=0, full_training_completed=False, validation=result,
                                peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
                    return
            epoch_completed = epoch + 1
            record_validation(evaluate(model, val_loader, caches["val"], args.microbatch))
        selected = torch.load(args.out / "ckpt/best.pt", map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(selected["model"], strict=False)
        if missing or unexpected:
            raise RuntimeError(f"best checkpoint 복원 불일치: {missing}/{unexpected}")
        result = evaluate(model, val_loader, caches["val"], args.microbatch,
                          args.out / "validation_predictions.npz")
        if digest(args.checkpoint) != checkpoint_sha:
            raise RuntimeError("고정한 원본 snapshot 파일이 실행 도중 변경됨")
        atomic_json(args.out / "validation_metrics.json", dict(selected_epoch=best_epoch, **result))
        atomic_json(args.out / "final_val.json", dict(selected_epoch=best_epoch, **result))
        atomic_json(args.out / "status.json", dict(done=True, state="completed", status="completed", epoch=epoch_completed,
                    target_epochs=args.epochs, step=step, best_epoch=best_epoch, best_val_aIoU=best,
                    test_accessed=False, stop_reason="maximum_epochs", elapsed_seconds=time.perf_counter() - started,
                    peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
    finally:
        logger.finish()


if __name__ == "__main__":
    args = arguments()
    # 기존 결과가 있는 경우 실패 정보조차 덮어쓰지 않는다.
    existed = args.out.exists()
    try:
        run(args)
    except Exception as error:
        if not existed and args.out.exists():
            atomic_json(args.out / "failure.json", dict(error_type=type(error).__name__,
                        error=str(error), traceback=traceback.format_exc(), failed_at=time.time()))
            atomic_json(args.out / "status.json", dict(done=False, status="failed", error_type=type(error).__name__))
        raise

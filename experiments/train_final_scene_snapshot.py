"""최종 Espresso에서 단일 물체 GT와 합성 장면 GT를 함께 학습한다.

PartField/text는 최종 snapshot으로 고정한다. 물체 ID는 합성/정답/평가에만
사용하며 forward에는 xyz, text, 장면 전체에서 추출한 feature만 전달한다.
이전 local_aug의 teacher/anchor loss는 포함하지 않는 명시적인 새 실험이다.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from espresso.model import Espresso3D
from espresso.metrics import bce_dice_loss
from experiments.baseline_logging import BaselineLogger
from experiments.local_field import LocalFieldAdapter
from experiments.scene_metrics import sample_metrics, summarize_records, json_safe
from experiments.train_espresso_baseline import atomic_json, append_json, atomic_checkpoint, rng_state
from experiments.train_local_aug_snapshot import (
    CONDITIONS, ViewLASO, FeatureCache, UnavailableVision, FrozenTextCache,
    collate_views, evaluate, forward_micro, digest, state_digest, trainable_state)


class IndexedLASO(ViewLASO):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        value["pair_index"] = index
        return value


def collate_indexed(items):
    result = collate_views(items)
    result["pair_indices"] = np.asarray([v["pair_index"] for v in items], dtype=np.int64)
    return result


def loader(dataset, args, generator=None):
    return DataLoader(dataset, batch_size=64,
        sampler=RandomSampler(dataset, generator=generator) if generator is not None else None,
        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True,
        collate_fn=collate_indexed, generator=torch.Generator().manual_seed(args.seed + 123457))


class SceneBank:
    """mmap을 batch 단위로 읽으며 encoder cache의 출처를 검증한다."""
    def __init__(self, root, split, setting, checkpoint_sha, conditions, expected, data_root, seed):
        from experiments.cache_final_scenes import validate_completed
        self.arrays, self.metadata, self.items = {}, {}, None
        self.n = expected
        specifications = {"features": ((expected, 2048, 448), np.float16),
            "xyz": ((expected, 2048, 3), np.float32),
            "heatmap": ((expected, 2048), np.float32),
            "target_mask": ((expected, 2048), np.bool_),
            "object_index": ((expected, 2048), np.int8)}
        for condition in conditions:
            directory = root / f"{split}_{condition}"
            meta = json.loads((directory / "complete.json").read_text())
            identity = meta["identity"]
            for key, value in dict(setting=setting, split=split, condition=condition,
                                   checkpoint_sha256=checkpoint_sha, n_scenes=expected, seed=seed).items():
                if identity.get(key) != value:
                    raise ValueError(f"장면 cache 출처 불일치: {directory}/{key}")
            for path, value in identity["source_sha256"].items():
                if digest(ROOT / path) != value:
                    raise ValueError(f"장면 생성/추출 코드가 cache와 다름: {path}")
            for path, value in identity["data_sha256"].items():
                if digest(data_root / path) != value:
                    raise ValueError(f"장면 원본 데이터가 cache와 다름: {path}")
            validate_completed(directory, identity)
            items = json.loads((directory / "items.json").read_text())
            if len(items) != expected or any(v["source_pair_index"] != i for i, v in enumerate(items)):
                raise ValueError("장면과 단일 물체 annotation의 순서 불일치")
            if self.items is not None:
                for left, right in zip(self.items, items):
                    if any(left[k] != right[k] for k in ("text", "source_pair_index", "scene_id")):
                        raise ValueError("clean/augmented scene 대응이 다름")
            else:
                self.items = items
            arrays = {}
            for name, (shape, dtype) in specifications.items():
                values = np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                if values.shape != shape or values.dtype != dtype:
                    raise ValueError(f"scene cache shape/dtype 불일치: {directory}/{name}")
                arrays[name] = values
            self.arrays[condition], self.metadata[condition] = arrays, meta

    def batch(self, indices, conditions):
        output = {}
        conditions = np.asarray(conditions)
        for name in ("xyz", "features", "heatmap"):
            first = self.arrays["clean"][name]
            result = np.empty((len(indices), *first.shape[1:]), dtype=first.dtype)
            for condition in np.unique(conditions):
                positions = np.flatnonzero(conditions == condition)
                result[positions] = self.arrays[str(condition)][name][indices[positions]]
            if not np.isfinite(result).all():
                raise FloatingPointError(f"장면 batch {name}에 유한하지 않은 값")
            output[name] = torch.from_numpy(result).cuda().float()
        output["texts"] = [self.items[int(i)]["text"] for i in indices]
        return output


def scene_conditions(seed, epoch, indices, augmented):
    if not augmented:
        return ["clean"] * len(indices)
    return ["augmented" if random.Random((seed + 1) * 11000027 + epoch * 11000033 + int(i)).randrange(2)
            else "clean" for i in indices]


@torch.no_grad()
def text_cache(encoder, datasets, banks):
    texts = set()
    for dataset in datasets:
        for annotation in dataset.anno:
            row = dataset.questions[(annotation["class"], annotation["affordance"])]
            texts.update(str(row[f"Question{i}"]) for i in (range(1, 15) if dataset.split == "train" else (0,)))
    for bank in banks:
        texts.update(v["text"] for v in bank.items)
    texts = sorted(texts)
    encoder.requires_grad_(False).eval().cuda()
    chunks = [[], [], []]
    for start in range(0, len(texts), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = encoder(texts[start:start + 32], torch.device("cuda"))
        for group, value in zip(chunks, outputs):
            group.append(value.detach().cpu())
    return FrozenTextCache(texts, tuple(torch.cat(v) for v in chunks), encoder.width, encoder.embed_dim)


def scene_forward(model, bank, indices, conditions):
    batch = bank.batch(indices, conditions)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = batch["features"]
        if hasattr(model, "local_adapter"):
            features = model.local_adapter(batch["xyz"], features)
        logits = model(batch["xyz"], batch["texts"], point_feat=features)
    return logits, batch["heatmap"]


@torch.no_grad()
def evaluate_scene(model, bank, microbatch, limit=None, output=None):
    previous = model.training
    model.eval()
    records, predictions = [], []
    n = min(bank.n, limit or bank.n)
    for start in range(0, n, microbatch):
        indices = np.arange(start, min(n, start + microbatch))
        logits, target = scene_forward(model, bank, indices, ["clean"] * len(indices))
        pred, gt = logits.float().sigmoid().cpu().numpy(), target.cpu().numpy()
        for j, index in enumerate(indices):
            item = bank.items[int(index)]
            row = sample_metrics(pred[j], gt[j], bank.arrays["clean"]["object_index"][index],
                                 bank.arrays["clean"]["target_mask"][index])
            row.update({k: item[k] for k in ("scene_id", "n_objects", "layout", "heldout")})
            records.append(row)
        if output is not None:
            predictions.append(pred)
    result = dict(overall=summarize_records(records, group_keys=())[0],
                  groups=summarize_records(records, group_keys=("n_objects", "layout")))
    if output is not None:
        np.savez_compressed(output, predictions=np.concatenate(predictions))
        atomic_json(Path(output).with_suffix(".json"), json_safe(records))
    model.train(previous)
    return json_safe(result)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "single-cache-root", "scene-cache-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--setting", choices=("seen", "unseen"), required=True)
    p.add_argument("--arm", choices=("control", "aug", "local", "local_aug"), required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--scene-weight", type=float, default=1.0)
    p.add_argument("--microbatch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--smoke-val-samples", type=int, default=64)
    p.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    a = p.parse_args(argv)
    if not 1 <= a.microbatch <= 64 or a.epochs < 1 or a.lr <= 0 or a.scene_weight <= 0:
        p.error("microbatch/epochs/lr/scene-weight 설정 오류")
    return a


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    (args.out / "ckpt").mkdir()
    atomic_json(args.out / "status.json", dict(done=False, phase="initializing"))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 한 개를 명시해야 함")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    sha = digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("setting") != args.setting or saved.get("incomplete_epoch", False):
        raise ValueError("잘못된 source checkpoint")
    augmented = args.arm in ("aug", "local_aug")
    datasets = {split: IndexedLASO(args.data_root, split, args.setting, args.seed, augmented and split == "train")
                for split in ("train", "val")}
    expected = 16120 if args.setting == "seen" else 11558
    if len(datasets["train"]) != expected or len(datasets["val"]) != 1215:
        raise ValueError("LASO 전체 데이터 개수 불일치")
    single = {s: FeatureCache(args.single_cache_root, d, args.setting, sha,
              CONDITIONS if augmented and s == "train" else ("clean",), args.data_root) for s, d in datasets.items()}
    scene = {s: SceneBank(args.scene_cache_root, s, args.setting, sha,
             ("clean", "augmented") if augmented and s == "train" else ("clean",), len(d), args.data_root, args.seed)
             for s, d in datasets.items()}
    for split, bank in scene.items():
        for i, item in enumerate(bank.items):
            annotation = datasets[split].anno[i]
            # cache 생성 당시의 annotation 순서와 trainer의 순서를 대조한다.
            if (str(item["source_shape_id"]) != str(annotation["shape_id"])
                    or item["target_class"] != str(annotation["class"]).lower()
                    or item["affordance"] != annotation["affordance"]):
                raise ValueError("장면 target과 단일 물체 annotation이 다름")
    model = Espresso3D(None)
    model.load_state_dict(saved["model"], strict=True)
    initial_hash = state_digest(trainable_state(model))
    source_epoch, source_validation = saved["epoch"], saved["validation"]
    model.vision.requires_grad_(False).eval()
    model.vision = UnavailableVision()
    model.text = text_cache(model.text, list(datasets.values()), list(scene.values()))
    del saved
    if args.arm in ("local", "local_aug"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 900001)
            model.local_adapter = LocalFieldAdapter()
    model.cuda()
    torch.cuda.empty_cache()
    if hasattr(model, "local_adapter"):
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            probe = scene["val"].batch(np.arange(4), ["clean"] * 4)
            adapted = model.local_adapter(probe["xyz"], probe["features"])
            torch.testing.assert_close(adapted, probe["features"], rtol=0, atol=0)
        del probe, adapted
    params = [p for p in model.parameters() if p.requires_grad]
    if any(n.startswith(("text.", "vision.")) for n, p in model.named_parameters() if p.requires_grad):
        raise AssertionError("encoder 동결 실패")
    generator = torch.Generator()
    train_loader = loader(datasets["train"], args, generator)
    val_dataset = Subset(datasets["val"], range(args.smoke_val_samples)) if args.smoke_steps else datasets["val"]
    val_loader = loader(val_dataset, args)
    steps_per_epoch, step, epoch = len(train_loader), 0, 0
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    protocol = dict(config=vars(args), source_checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha, source_epoch=source_epoch, initial_decoder_sha256=initial_hash,
        train_single_pairs=expected, train_scene_pairs=expected, val_pairs=1215,
        batch_size=64, single_and_scene_examples_per_step=128,
        loss="BCE+Dice(single) + scene_weight*(BCE+Dice(scene))", scene_weight=args.scene_weight,
        teacher_loss=False, anchor_loss=False, vision_frozen=True, text_frozen=True,
        selection="validation scene_aiou; epoch0 included; single validation reported separately",
        geometry="2/4 objects, apart/touching; whole scene 2048 points; no GT separation in forward",
        scene_augmentation="train clean50%, per-scene fixed rotated/scaled view50%; val clean only",
        augmentation_applied=augmented, warmup_steps=steps_per_epoch, total_steps=total_steps,
        test_used_for_training_or_selection=False, benchmark_only=bool(args.smoke_steps),
        adapter=model.local_adapter.configuration() if hasattr(model, "local_adapter") else None,
        scene_cache_metadata={s: b.metadata for s, b in scene.items()},
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            ROOT / "experiments/train_local_aug_snapshot.py", ROOT / "experiments/local_field.py",
            ROOT / "espresso/espresso/model.py"]})
    atomic_json(args.out / "protocol.json", protocol)
    log = BaselineLogger(args.out, f"final-scene-{args.setting}-{args.arm}",
        dict(vars(args), model="Espresso-3D", architecture=args.arm, train_pairs=expected,
             vision_frozen=True, text_frozen=True), enabled=args.wandb_mode != "disabled",
        entity="ljy5786-", project="LASO-baseline", mode=args.wandb_mode)
    atomic_json(args.out / "wandb.json", dict(url=log.url, mode=log.mode))
    started = time.perf_counter()
    best, best_epoch = -float("inf"), 0

    def validate():
        nonlocal best, best_epoch
        sv = evaluate(model, val_loader, single["val"], args.microbatch)
        mv = evaluate_scene(model, scene["val"], args.microbatch,
                            args.smoke_val_samples if args.smoke_steps else None)
        result = dict(epoch=epoch, step=step, single=sv, scene=mv, elapsed_seconds=time.perf_counter() - started)
        score = mv["overall"]["scene_aiou"]
        if score is None or not math.isfinite(score):
            raise ValueError("유효한 장면 validation aIoU가 없음")
        improved = score > best
        if improved:
            best, best_epoch = score, epoch
        append_json(args.out / "val_log.jsonl", result)
        log.log({"epoch": epoch, "val/scene_aIoU": score * 100,
                 "val/single_aIoU": sv["overall"]["aIoU"]}, step)
        state = dict(model=trainable_state(model), optimizer=optimizer.state_dict(), rng=rng_state(),
            epoch=epoch, step=step, best_epoch=best_epoch, source_checkpoint=protocol["source_checkpoint"],
            checkpoint_sha256=sha, setting=args.setting, arm=args.arm, protocol=protocol,
            requires_source_snapshot=True, initial_decoder_sha256=initial_hash,
            incomplete_epoch=bool(args.smoke_steps), validation=result)
        atomic_checkpoint(args.out / "ckpt/last.pt", state)
        if improved:
            atomic_checkpoint(args.out / "ckpt/best.pt", state)
        print(f"[val] epoch={epoch} single={sv['overall']['aIoU']:.4f} scene={score * 100:.4f}", flush=True)
        return result

    try:
        initial = validate()
        if not args.smoke_steps or args.smoke_val_samples == 1215:
            delta = initial["single"]["overall"]["aIoU"] - source_validation["overall"]["aIoU"]
            if abs(delta) > .05:
                raise RuntimeError(f"초기 단일 물체 성능 parity 불일치: {delta}")
        atomic_json(args.out / "initial_val.json", initial)
        measurements, compute_measurements = [], []
        for e in range(args.epochs):
            datasets["train"].shared_epoch.value = e
            generator.manual_seed(args.seed + e)
            model.train()
            previous_wall = time.perf_counter()
            for batch in train_loader:
                tick = time.perf_counter()
                count = len(batch["texts"])
                factor = min(1., (step + 1) / steps_per_epoch) * (.01 + .99 * .5 * (1 + math.cos(math.pi * step / total_steps)))
                optimizer.param_groups[0]["lr"] = args.lr * factor
                optimizer.zero_grad(set_to_none=True)
                single_loss, scene_loss = 0., 0.
                for start in range(0, count, args.microbatch):
                    stop = min(start + args.microbatch, count)
                    logits, target = forward_micro(model, single["train"], batch, start, stop)
                    value = bce_dice_loss(logits, target)[0] * ((stop - start) / count)
                    if not torch.isfinite(value):
                        raise FloatingPointError("단일 물체 loss가 유한하지 않음")
                    value.backward()
                    single_loss += float(value.detach())
                    indices = batch["pair_indices"][start:stop]
                    logits, target = scene_forward(model, scene["train"], indices,
                        scene_conditions(args.seed, e, indices, augmented))
                    value = bce_dice_loss(logits, target)[0] * ((stop - start) / count)
                    if not torch.isfinite(value):
                        raise FloatingPointError("장면 loss가 유한하지 않음")
                    (value * args.scene_weight).backward()
                    scene_loss += float(value.detach())
                gradient = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
                optimizer.step()
                torch.cuda.synchronize()
                step += 1
                finished_step = time.perf_counter()
                seconds = finished_step - tick
                wall_seconds = finished_step - previous_wall
                previous_wall = finished_step
                measurements.append(wall_seconds)
                compute_measurements.append(seconds)
                record = dict(epoch=e + (step - e * steps_per_epoch) / steps_per_epoch, step=step,
                    single_loss=single_loss, scene_loss=scene_loss, loss=single_loss + args.scene_weight * scene_loss,
                    seconds_per_step=wall_seconds, compute_seconds_per_step=seconds,
                    gradient_norm=gradient, lr=optimizer.param_groups[0]["lr"],
                    elapsed_seconds=time.perf_counter() - started)
                append_json(args.out / "train_log.jsonl", record)
                if step % 25 == 0 or args.smoke_steps:
                    atomic_json(args.out / "status.json", dict(done=False, phase="training", best_scene_aIoU=best * 100,
                        best_epoch=best_epoch, **record))
                    log.log({"epoch": record["epoch"], "train/loss": record["loss"],
                             "train/seconds_per_step": wall_seconds}, step)
                if args.smoke_steps and step >= args.smoke_steps:
                    tail = measurements[min(5, len(measurements) // 2):]
                    atomic_json(args.out / "benchmark.json", dict(steps=step, warmup_steps_excluded=len(measurements)-len(tail),
                        median_seconds_per_step=float(np.median(tail)), mean_seconds_per_step=float(np.mean(tail)),
                        time_policy="wall interval includes previous logging and next batch loading; first warmup steps excluded",
                        mean_compute_seconds_per_step=float(np.mean(compute_measurements[len(measurements)-len(tail):])),
                        steps_per_epoch=steps_per_epoch, train_epoch_seconds_estimate=float(np.mean(tail))*steps_per_epoch,
                        estimated_train_12_epochs_seconds=float(np.mean(tail))*steps_per_epoch*12,
                        validation_and_startup_excluded_from_estimate=True,
                        initial_validation_seconds=initial["elapsed_seconds"], peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
                        full_training_completed=False, source_checkpoint_sha256=sha))
                    atomic_json(args.out / "status.json", dict(done=True, phase="benchmark_complete", step=step,
                                full_training_completed=False, elapsed_seconds=time.perf_counter()-started))
                    return
            epoch = e + 1
            result = validate()
            atomic_json(args.out / "status.json", dict(done=False, phase="training", epoch=epoch, step=step,
                        best_epoch=best_epoch, best_scene_aIoU=best*100, elapsed_seconds=time.perf_counter()-started))
        selected = torch.load(args.out / "ckpt/best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(selected["model"], strict=True)
        single_result = evaluate(model, val_loader, single["val"], args.microbatch, args.out/"single_val_predictions.npz")
        scene_result = evaluate_scene(model, scene["val"], args.microbatch, output=args.out/"scene_val_predictions.npz")
        atomic_json(args.out / "final_val.json", dict(selected_epoch=best_epoch, single=single_result, scene=scene_result))
        if digest(args.checkpoint) != sha:
            raise RuntimeError("고정 source checkpoint가 변경됨")
        atomic_json(args.out / "status.json", dict(done=True, phase="completed", epoch=epoch, step=step,
                    best_epoch=best_epoch, best_scene_aIoU=best*100, elapsed_seconds=time.perf_counter()-started))
    finally:
        log.finish()


if __name__ == "__main__":
    arguments_value = arguments()
    existed = arguments_value.out.exists()
    try:
        run(arguments_value)
    except Exception as error:
        if not existed and arguments_value.out.exists():
            atomic_json(arguments_value.out / "failure.json", dict(error=str(error), traceback=traceback.format_exc()))
            atomic_json(arguments_value.out / "status.json", dict(done=False, phase="failed", error=str(error)))
        raise

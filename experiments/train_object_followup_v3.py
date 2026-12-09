"""Val로 고른 대상 conditioning 구성을 고정한 후 local·데이터 조건을 비교한다.

실행 중인 기존 학습기와 독립된 후속 ablation이다. LocalField 9종과
LocalFeature 5종, local 없는 조건을 지원한다. annotation당 매 epoch 한 표본을
유지하고, count/gap 제한 시 같은 조건의 Quick Val로만 checkpoint를 선택한다.
단일 물체 학습도 B/D 비교와 같은 scene Quick Val 1200개로 선택한다. 이는
단일 물체 일반화 전용 선택 프로토콜이 아니며 별도 metadata에 명시한다.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import types

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import resolve_source_checkpoint, validate_output_path
from espresso.metrics import batch_metrics, bce_dice_loss, summarize
from experiments.baseline_logging import BaselineLogger
from experiments.evaluate_scene_rule_baseline import build_model, digest
from experiments.scene_dataset_v3 import SceneDatasetV3
from experiments.local_field_ablation import LocalFieldAblation, VARIANTS
from experiments.local_feature_ablation_v3 import LocalFeatureAblation, FEATURE_VARIANTS
from experiments.object_conditioning_v3 import attach_object_conditioning


CHECKPOINT_FORMAT = "frozen_partfield_object_followup_v3"
PARENT_TRAINER_SOURCE_SHA256 = "7419d9522c6584be3c3e02e06fa932125d2a28f6989365eb1beb96302b87bf05"
LOCAL_VARIANTS = ("none",) + VARIANTS + FEATURE_VARIANTS
SCENE_SUBSETS = {
    "all": tuple((n, gap) for n in (2, 3) for gap in ("touch", "close", "moderate")),
    "two_only": ((2, "touch"), (2, "close"), (2, "moderate")),
    "three_only": ((3, "touch"), (3, "close"), (3, "moderate")),
    "touch_only": ((2, "touch"), (3, "touch")),
    "close_only": ((2, "close"), (3, "close")),
    "moderate_only": ((2, "moderate"), (3, "moderate")),
}


def subset_epoch_samples(source, epoch, subset):
    """annotation을 줄이지 않고 허용 조건만 annotation당 한 번 순환한다."""
    if subset == "all":
        return source.epoch_samples(epoch)
    conditions = SCENE_SUBSETS[subset]
    return [sample for sample in source.samples if
            (sample["n_objects"], sample["gap_key"]) == conditions[
                (int(epoch) + sample["source_annotation_index"]) % len(conditions)]]


def selection_spec(subset, train_domain="scene"):
    if subset not in SCENE_SUBSETS:
        raise ValueError(f"지원하지 않는 scene subset: {subset}")
    if train_domain not in ("scene", "single"):
        raise ValueError("train_domain은 scene 또는 single이어야 함")
    if train_domain == "single" and subset != "all":
        raise ValueError("단일 물체 학습은 scene-subset all과 전체 scene Quick Val을 사용함")
    conditions = SCENE_SUBSETS[subset]
    counts = {n for n, _ in conditions}
    gaps = {gap for _, gap in conditions}
    return dict(selection_count=next(iter(counts)) if len(counts) == 1 else None,
                selection_gap=next(iter(gaps)) if len(gaps) == 1 else None,
                selection_n_samples=200 * len(conditions), selection_domain="scene",
                single_selection_policy=("B/D 비교를 위한 scene Quick Val 1200개; 원본 단독 Val 선택 아님"
                                         if train_domain == "single" else None))


def selection_samples(source, subset, limit=0):
    """조건을 먼저 제한한 뒤 smoke limit을 적용한다. 원본 source는 변경하지 않는다."""
    allowed = set(SCENE_SUBSETS[subset])
    selected = [sample for sample in source.samples
                if (int(sample["n_objects"]), sample["gap_key"]) in allowed]
    if not selected:
        raise ValueError(f"Quick Val에 {subset} 선택 표본이 없음")
    return selected[:limit] if limit else selected


def now():
    return datetime.now(timezone.utc).isoformat()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable(value), ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(serializable(value), ensure_ascii=False, allow_nan=False) + "\n")


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class UnavailableVision(nn.Module):
    def forward(self, xyz):
        raise RuntimeError("고정 PartField 특징 캐시를 반드시 전달해야 함")


def _local_forward(self, xyz, texts, obj_index=None, point_feat=None, neighbors=None):
    if point_feat is None:
        point_feat = self.vision(xyz)
    if neighbors is None:
        # 독립 평가에서도 학습과 같은 cKDTree 동률 규칙을 유지한다.
        from experiments.cache_local_neighbors_v3 import compute_neighbors
        mode = "random" if self.local_adapter.variant == "random" else "nearest"
        pairs = [compute_neighbors(points, mode=mode, seed=self.local_adapter.seed)
                 for points in xyz.detach().float().cpu().numpy()]
        neighbors = tuple(torch.from_numpy(np.stack([pair[i] for pair in pairs])).to(xyz.device)
                          for i in range(2))
    point_feat = self.local_adapter(xyz, point_feat, neighbors=neighbors)
    return type(self).forward(self, xyz, texts, obj_index=obj_index, point_feat=point_feat)


def attach_local(model, variant, seed=42, chunk_size=1024):
    """초기화가 기본 모델/학습의 RNG 상태를 바꾸지 않도록 보존한다."""
    if variant not in LOCAL_VARIANTS:
        raise ValueError(f"지원하지 않는 local variant: {variant}")
    if variant != "none":
        cls = LocalFeatureAblation if variant in FEATURE_VARIANTS else LocalFieldAblation
        # CPU에서 초기화한 뒤 옮기므로 GPU RNG나 금지된 장치를 열 필요가 없다.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model.local_adapter = cls(variant=variant, seed=seed, chunk_size=chunk_size).to(
                device=next(model.parameters()).device)
        model.forward = types.MethodType(_local_forward, model)
    return model


def load_scene_v3_checkpoint(checkpoint, *, setting=None, with_vision=True):
    """작은 text/decoder checkpoint와 검증한 원래 PartField를 결합한다.

    반환 모델은 eval/frozen이다. with_vision=False일 때는 학습 당시와 같은
    원본 checkpoint의 scene feature cache를 point_feat로 반드시 전달한다.
    """
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("지원하지 않는 합성 장면 checkpoint 형식")
    actual_setting = saved["setting"]
    if setting is not None and setting != actual_setting:
        raise ValueError("checkpoint Seen/Unseen 설정이 다름")
    source = resolve_source_checkpoint(saved["source_checkpoint"], saved["source_checkpoint_sha256"])
    if digest(source) != saved["source_checkpoint_sha256"]:
        raise ValueError("참조 PartField source checkpoint SHA256이 다름")
    if any(key.startswith("vision.") for key in saved["model"]):
        raise ValueError("작은 checkpoint에 예상하지 않은 PartField 가중치가 있음")
    model, source_epoch = build_model(source, actual_setting)
    local_config = saved.get("local_configuration") or {}
    attach_local(model, saved["variant"], saved["identity"]["training"]["seed"],
                 chunk_size=local_config.get("chunk_size", 1024))
    restored_local = model.local_adapter.configuration() if hasattr(model, "local_adapter") else None
    if restored_local != saved["local_configuration"]:
        raise ValueError("저장한 local variant/구조/설정과 복원 모델이 다름")
    attach_object_conditioning(model, **saved["object_configuration"])
    if not with_vision:
        model.vision = UnavailableVision()
        model.load_state_dict(saved["model"], strict=True)
    else:
        expected_missing = {key for key in model.state_dict() if key.startswith("vision.")}
        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
        if set(missing) != expected_missing or unexpected:
            raise ValueError("source PartField와 text/decoder checkpoint 구조가 다름")
    model.eval().requires_grad_(False)
    metadata = {key: saved[key] for key in ("setting", "epoch", "best_epoch", "best",
                 "source_checkpoint", "source_checkpoint_sha256", "format", "identity")}
    metadata.update(checkpoint=str(Path(checkpoint)), source_epoch=source_epoch,
                    vision_loaded=with_vision, variant=saved["variant"],
                    train_domain=saved["train_domain"], local_configuration=saved["local_configuration"],
                    object_configuration=saved["object_configuration"],
                    scene_subset=saved["scene_subset"], selection_count=saved["selection_count"],
                    selection_gap=saved["selection_gap"], selection_domain=saved["selection_domain"],
                    single_selection_policy=saved["single_selection_policy"],
                    selection_n_samples=saved["selection_n_samples"])
    return model, metadata


load_ablation_checkpoint = load_scene_v3_checkpoint
load_object_followup_checkpoint = load_scene_v3_checkpoint


class CachedSamples(Dataset):
    def __init__(self, source, cache, samples, epoch=None, domain="scene", neighbor_cache=None,
                 neighbor_mode=None, neighbor_seed=42):
        self.source, self.cache, self.samples, self.epoch = source, cache, samples, epoch
        self.domain, self.neighbor_cache = domain, neighbor_cache
        self.neighbor_mode, self.neighbor_seed = neighbor_mode, neighbor_seed
        self._computed_neighbors = OrderedDict()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.source.sample(self.samples[index], epoch=self.epoch)
        if self.domain == "single":
            feature = self.cache.feature_for_shape(row["target_shape_id"])
            row.update(xyz=self.cache.coordinates_for_shape(row["target_shape_id"]),
                       gt=row["target_gt"], n_points=2048, n_objects=1,
                       target_mask=np.ones(2048, dtype=np.bool_))
        else:
            feature = self.cache.feature_for_geometry(row["geometry_id"])
        if feature.shape != (row["n_points"], 448):
            raise ValueError("point 순서 또는 feature 크기가 manifest와 다름")
        if (np.asarray(row["xyz"]).shape != (row["n_points"], 3)
                or np.asarray(row["gt"]).shape != (row["n_points"],)
                or np.asarray(row["target_mask"]).shape != (row["n_points"],)):
            raise ValueError("좌표/affordance/whole-object target의 point 수가 다름")
        result = dict(xyz=row["xyz"], features=feature, gt=row["gt"], text=row["query_en"],
                    object_target=row["target_mask"].astype(np.float32),
                    sample_id=row["sample_id"], n_objects=row["n_objects"],
                    heldout=bool(row["heldout"]), index=index)
        if self.neighbor_cache is not None:
            result["neighbors"] = (self.neighbor_cache.for_shape(row["target_shape_id"])
                                   if self.domain == "single" else
                                   self.neighbor_cache.for_geometry(row["geometry_id"]))
        elif self.neighbor_mode is not None:
            from experiments.cache_local_neighbors_v3 import compute_neighbors
            key = row["target_shape_id"] if self.domain == "single" else row["geometry_id"]
            if key not in self._computed_neighbors:
                self._computed_neighbors[key] = compute_neighbors(
                    row["xyz"], mode=self.neighbor_mode, seed=self.neighbor_seed)
                if len(self._computed_neighbors) > 32:
                    self._computed_neighbors.popitem(last=False)
            self._computed_neighbors.move_to_end(key)
            result["neighbors"] = self._computed_neighbors[key]
        return result


def collate(items):
    if len({v["n_objects"] for v in items}) != 1:
        raise ValueError("다른 점 수의 장면을 padding으로 섞지 않음")
    result = dict(xyz=torch.from_numpy(np.stack([v["xyz"] for v in items])),
                features=torch.from_numpy(np.stack([v["features"] for v in items])),
                gt=torch.from_numpy(np.stack([v["gt"] for v in items])),
                object_target=torch.from_numpy(np.stack([v["object_target"] for v in items])),
                texts=[v["text"] for v in items], sample_ids=[v["sample_id"] for v in items],
                indices=np.asarray([v["index"] for v in items]),
                heldout=np.asarray([v["heldout"] for v in items]),
                n_objects=np.asarray([v["n_objects"] for v in items]))
    if "neighbors" in items[0]:
        result["neighbors"] = tuple(torch.from_numpy(np.stack([v["neighbors"][i] for v in items]))
                                    for i in range(2))
    return result


def homogeneous_groups(samples, batch_size, *, seed=None):
    """각 표본을 한 번 포함하는 동종 점 수 batch. 마지막 작은 batch도 보존한다."""
    generator = np.random.default_rng(seed) if seed is not None else None
    groups = []
    for count in sorted({int(s["n_objects"]) for s in samples}):
        indices = [i for i, s in enumerate(samples) if int(s["n_objects"]) == count]
        if generator is not None:
            generator.shuffle(indices)
        groups.extend(indices[i:i + batch_size] for i in range(0, len(indices), batch_size))
    if generator is not None:
        generator.shuffle(groups)
    return groups


def loader(dataset, groups, args, *, epoch=0):
    micros = [group[i:i + args.microbatch] for group in groups
              for i in range(0, len(group), args.microbatch)]
    options = dict(batch_sampler=micros, num_workers=args.workers, pin_memory=True,
                   collate_fn=collate, generator=torch.Generator().manual_seed(args.seed + 700001 + epoch))
    if args.workers:
        options.update(prefetch_factor=2, persistent_workers=False)
    return DataLoader(dataset, **options)


def forward(model, batch):
    xyz = batch["xyz"].cuda(non_blocking=True)
    target = batch["gt"].cuda(non_blocking=True)
    features = batch["features"].cuda(non_blocking=True).float()
    kwargs = {}
    if hasattr(model, "local_adapter") and "neighbors" in batch:
        kwargs["neighbors"] = tuple(value.cuda(non_blocking=True) for value in batch["neighbors"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, object_logits, token_weights = model(
            xyz, batch["texts"], point_feat=features, return_aux=True, **kwargs)
    object_target = batch["object_target"].cuda(non_blocking=True)
    return logits, target, object_logits, object_target


def objective(logits, target, object_logits, object_target, object_weight):
    """기존 loss 계수 1을 유지하여 loss 전체 배율과 비율 변화를 분리한다."""
    affordance, bce, dice = bce_dice_loss(logits, target)
    object_bce = torch.nn.functional.binary_cross_entropy_with_logits(
        object_logits.float(), object_target.float(), reduction="none").mean(dim=1).mean()
    return affordance + object_weight * object_bce, bce, dice, affordance, object_bce


def object_statistics(logits, target):
    prediction = logits.sigmoid() >= 0.5
    truth = target >= 0.5
    tp = (prediction & truth).sum(dim=1).float()
    union = (prediction | truth).sum(dim=1).float()
    return torch.stack((tp / union.clamp_min(1),
                        tp / truth.sum(dim=1).clamp_min(1),
                        (prediction & ~truth).sum(dim=1) / (~truth).sum(dim=1).clamp_min(1)), dim=1)


@torch.no_grad()
def evaluate(model, source, cache, args, *, limit=0, output=None, selection=False):
    previous = model.training
    model.eval()
    selected = (selection_samples(source, args.scene_subset, limit=limit) if selection
                else source.samples[:limit] if limit else source.samples)
    if selection and any((int(sample["n_objects"]), sample["gap_key"]) not in
                         SCENE_SUBSETS[args.scene_subset] for sample in selected):
        raise ValueError("선택 평가에 학습 범위 밖 조건이 섞임")
    dataset = CachedSamples(source, cache, selected, neighbor_cache=getattr(args, "_val_neighbors", None),
                            neighbor_mode=neighbor_mode(args.variant), neighbor_seed=args.seed)
    groups = homogeneous_groups(selected, args.microbatch)
    values = np.empty((len(selected), 4), dtype=np.float64)
    losses = np.empty(len(selected), dtype=np.float64)
    object_values = np.empty((len(selected), 3), dtype=np.float64)
    loss_parts = np.empty((len(selected), 2), dtype=np.float64)
    heldout = np.empty(len(selected), dtype=np.bool_)
    counts = np.empty(len(selected), dtype=np.int64)
    started = time.perf_counter()
    for batch in loader(dataset, groups, args):
        logits, target, object_logits, object_target = forward(model, batch)
        loss, _, _, aff_loss, obj_loss = objective(
            logits, target, object_logits, object_target, args.object_weight)
        prediction, truth = logits.sigmoid().float().cpu().numpy(), target.cpu().numpy()
        indices = batch["indices"]
        values[indices] = batch_metrics(prediction, truth)
        losses[indices] = float(loss)
        object_values[indices] = object_statistics(object_logits, object_target).cpu().numpy()
        loss_parts[indices] = [float(aff_loss), float(obj_loss)]
        heldout[indices], counts[indices] = batch["heldout"], batch["n_objects"]
    result = dict(overall=summarize(values), loss=float(np.mean(losses)),
                  affordance_loss=float(loss_parts[:, 0].mean()),
                  object_loss=float(loss_parts[:, 1].mean()),
                  object_metrics=dict(zip(("IoU", "recall", "distractor_positive_rate"),
                                          (object_values.mean(0) * 100).tolist())),
                  seconds=time.perf_counter() - started,
                  groups={f"n{n}": summarize(values[counts == n]) for n in sorted(set(counts))},
                  heldout=summarize(values[heldout]) if heldout.any() else None,
                  observed=summarize(values[~heldout]) if (~heldout).any() else None,
                  evaluation_role="checkpoint_selection" if selection else "final_full_val",
                  selection_count=args.selection_count if selection else None,
                  selection_gap=args.selection_gap if selection else None,
                  selection_domain="scene", scene_subset=args.scene_subset if selection else "all",
                  single_selection_policy=args.single_selection_policy,
                  n_samples=len(selected))
    if output is not None:
        np.savez_compressed(output, metrics=values, object_metrics=object_values,
                            heldout=heldout, n_objects=counts,
                            sample_ids=np.asarray([s["sample_id"] for s in selected]))
    model.train(previous)
    return result


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def neighbor_mode(variant):
    return None if variant == "none" else ("random" if variant == "random" else "nearest")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train-manifest", "quick-val-manifest", "val-manifest",
                 "train-cache", "val-cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--scene-subset", choices=tuple(SCENE_SUBSETS), default="all")
    parser.add_argument("--conditioning", choices=("none", "decoder", "product"), default="decoder")
    parser.add_argument("--object-weight", type=float, default=1.0)
    parser.add_argument("--attention-strength", type=float, default=1.0)
    parser.add_argument("--attention-floor", type=float, default=0.1)
    parser.add_argument("--variant", choices=LOCAL_VARIANTS, default="full")
    parser.add_argument("--train-domain", choices=("scene", "single"), default="scene")
    parser.add_argument("--single-cache", type=Path)
    parser.add_argument("--train-neighbor-cache", type=Path)
    parser.add_argument("--val-neighbor-cache", type=Path)
    parser.add_argument("--local-chunk-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--text-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--smoke-val-samples", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--wandb-entity", default="ljy5786-")
    parser.add_argument("--wandb-project", default="LASO-baseline")
    args = parser.parse_args(argv)
    if not (1 <= args.microbatch <= args.batch_size and 1 <= args.min_epochs <= args.epochs):
        parser.error("microbatch/batch-size/min-epochs/epochs 범위가 잘못됨")
    if (min(args.lr, args.text_lr, args.local_chunk_size) <= 0
            or min(args.workers, args.patience, args.warmup) < 0):
        parser.error("학습률은 양수이고 workers/patience/warmup은 0 이상이어야 함")
    if args.train_domain == "single" and args.single_cache is None:
        parser.error("단일 물체 추가 학습에는 --single-cache가 필요함")
    if args.train_domain == "single" and args.scene_subset != "all":
        parser.error("단일 학습은 --scene-subset all과 scene Quick Val 1200개를 사용함")
    if (not all(math.isfinite(x) for x in (args.object_weight, args.attention_strength, args.attention_floor))
            or args.object_weight < 0 or args.attention_strength < 0 or not 0 < args.attention_floor < 1):
        parser.error("object-weight/attention-strength는 0 이상, attention-floor는 (0,1)이어야 함")
    if not args.smoke_steps and (args.epochs != 12 or args.patience != 0 or args.seed != 42):
        parser.error("정식 후속 ablation은 seed42, 조기 종료 없는 12epoch를 사용함")
    if min(args.threads, args.log_every, args.smoke_val_samples) < 1 or args.smoke_steps < 0:
        parser.error("threads/log-every/smoke-val-samples는 양수이고 smoke-steps는 0 이상이어야 함")
    for name, value in selection_spec(args.scene_subset, args.train_domain).items():
        setattr(args, name, value)
    return args


def run(args):
    from experiments.cache_scene_v3_training import SceneFeatureCache

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2"):
        raise RuntimeError("사용자 지시: 물리 GPU 0/1/2 한 개만 허용하며 GPU3은 사용 금지")
    validate_output_path(args.out)
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise FileExistsError("기존 출력을 보존함. 이어서 실행하려면 --resume 지정")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ckpt").mkdir(exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 GPU 한 개를 지정해야 함")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    atomic_json(args.out / "status.json", dict(done=False, phase="initializing", at=now()))

    checkpoint_sha = digest(args.checkpoint)
    sources = {name: SceneDatasetV3(path) for name, path in (
        ("train", args.train_manifest), ("quick_val", args.quick_val_manifest), ("val", args.val_manifest))}
    if sources["train"].manifest["source_split"] != "train" or any(
            sources[name].manifest["source_split"] != "val" for name in ("quick_val", "val")):
        raise ValueError("Train/Val split 설정이 잘못됨. Test는 학습에서 사용하지 않음")
    expected = 16120 if args.setting == "seen" else 11558
    if not args.smoke_steps and (sources["train"].manifest["source_annotations"] != expected
            or len(sources["quick_val"]) != 1200 or len(sources["val"]) != 7290):
        raise ValueError("합의된 전체 Train/Quick Val/Val 크기와 다름")
    selection_rows = selection_samples(sources["quick_val"], args.scene_subset)
    selection_n_samples = len(selection_rows)
    if not args.smoke_steps and selection_n_samples != args.selection_n_samples:
        raise ValueError(f"{args.scene_subset} Quick Val 선택 표본은 {args.selection_n_samples}개여야 함")
    if not args.smoke_steps and {int(s["n_objects"]) for s in sources["val"].samples} != {2, 3}:
        raise ValueError("최종 전체 Val에는 2개/3개 물체 조건이 모두 있어야 함")
    caches = {
        "quick_val": SceneFeatureCache(args.val_cache, sources["quick_val"],
                                       checkpoint_sha256=checkpoint_sha, allow_subset=True),
        "val": SceneFeatureCache(args.val_cache, sources["val"], checkpoint_sha256=checkpoint_sha),
    }
    if args.train_domain == "single":
        from experiments.single_v3_ablation import SingleFeatureCache
        caches["train"] = SingleFeatureCache(args.single_cache, sources["train"],
                                              checkpoint_sha256=checkpoint_sha)
    else:
        caches["train"] = SceneFeatureCache(args.train_cache, sources["train"],
                                             checkpoint_sha256=checkpoint_sha)
    train_neighbors = val_neighbors = None
    if args.train_neighbor_cache or args.val_neighbor_cache:
        from experiments.cache_local_neighbors_v3 import LocalNeighborCache
        if args.train_neighbor_cache:
            train_neighbors = LocalNeighborCache(args.train_neighbor_cache, sources["train"],
                                                   mode=neighbor_mode(args.variant) or "nearest",
                                                   view=args.train_domain)
        if args.val_neighbor_cache:
            val_neighbors = LocalNeighborCache(args.val_neighbor_cache, sources["val"],
                                                 mode=neighbor_mode(args.variant) or "nearest", view="scene")
        for reader in (train_neighbors, val_neighbors):
            if reader is not None and args.variant == "random" and reader.identity["seed"] != args.seed:
                raise ValueError("무작위 이웃 캐시 seed가 학습 설정과 다름")
    epoch_samples = [subset_epoch_samples(sources["train"], epoch, args.scene_subset)
                     for epoch in range(args.epochs)]
    annotations = {sample["source_annotation_index"] for sample in sources["train"].samples}
    if any({sample["source_annotation_index"] for sample in rows} != annotations
           or any((int(sample["n_objects"]), sample["gap_key"]) not in
                  SCENE_SUBSETS[args.scene_subset] for sample in rows)
           for rows in epoch_samples):
        raise ValueError("조건 제한으로 원본 annotation이 누락되거나 허용 밖 조건이 포함됨")
    if args.train_domain == "single":
        epoch_samples = [[{**sample, "n_objects": 1, "n_points": 2048} for sample in rows]
                         for rows in epoch_samples]
    if any(len({s["source_annotation_index"] for s in rows}) != len(rows) for rows in epoch_samples):
        raise ValueError("한 epoch에 같은 원본 annotation이 중복됨")
    if not args.smoke_steps and any(len(rows) != expected for rows in epoch_samples):
        raise ValueError("epoch별 원본 annotation 수가 다름")
    plans = [homogeneous_groups(rows, args.batch_size, seed=args.seed + epoch)
             for epoch, rows in enumerate(epoch_samples)]
    total_steps = sum(len(plan) for plan in plans)
    if not total_steps:
        raise ValueError("학습할 표본이 없음")
    source_paths = [Path(__file__), ROOT / "experiments/scene_dataset_v3.py",
                    ROOT / "experiments/cache_scene_v3_training.py", ROOT / "espresso/espresso/model.py",
                    ROOT / "espresso/espresso/metrics.py", ROOT / "experiments/evaluate_scene_rule_baseline.py",
                    ROOT / "experiments/local_field_ablation.py",
                    ROOT / "experiments/local_feature_ablation_v3.py",
                    ROOT / "experiments/baseline_logging.py",
                    ROOT / "experiments/object_conditioning_v3.py"]
    if args.train_domain == "single":
        source_paths.append(ROOT / "experiments/single_v3_ablation.py")
    if args.variant != "none" or args.train_neighbor_cache or args.val_neighbor_cache:
        source_paths.append(ROOT / "experiments/cache_local_neighbors_v3.py")
    identity = dict(setting=args.setting, source_checkpoint_sha256=checkpoint_sha,
                    manifests={name: digest(value.manifest_path) for name, value in sources.items()},
                    code={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                    training={name: getattr(args, name) for name in (
                        "seed", "epochs", "min_epochs", "patience", "min_delta", "lr", "text_lr",
                        "weight_decay", "warmup", "batch_size", "microbatch", "variant", "train_domain",
                        "local_chunk_size", "conditioning", "object_weight",
                        "attention_strength", "attention_floor", "scene_subset", "selection_count",
                        "selection_gap", "selection_domain", "single_selection_policy")})
    identity["validation_selection"] = dict(
        scene_subset=args.scene_subset, selection_count=args.selection_count,
        selection_gap=args.selection_gap, selection_domain=args.selection_domain,
        single_selection_policy=args.single_selection_policy, selection_n_samples=selection_n_samples,
        selected_sample_ids_sha256=hashlib.sha256(json.dumps(
            [s["sample_id"] for s in selection_rows], separators=(",", ":")).encode()).hexdigest(),
        final_full_val_used_for_selection=False)
    identity["implementation_parent"] = dict(
        file="experiments/train_object_count_generalization_v3.py", sha256=PARENT_TRAINER_SOURCE_SHA256)
    identity["feature_cache"] = {"train": str(args.single_cache if args.train_domain == "single"
                                               else args.train_cache), "val": str(args.val_cache)}
    identity["feature_cache_complete_sha256"] = {
        "train": digest((args.single_cache if args.train_domain == "single" else args.train_cache) / "complete.json"),
        "val": digest(args.val_cache / "complete.json")}
    identity["epoch_sample_ids_sha256"] = [hashlib.sha256(json.dumps(
        [sample["sample_id"] for sample in rows], separators=(",", ":")).encode()).hexdigest()
        for rows in epoch_samples]
    identity["neighbors"] = {"mode": neighbor_mode(args.variant), "fallback": "CPU scipy cKDTree; worker LRU32",
                             "train": train_neighbors.identity if train_neighbors is not None else None,
                             "val": val_neighbors.identity if val_neighbors is not None else None}
    if args.train_domain == "single":
        identity["single_feature_cache_reuse"] = caches["train"].reuse_audit
    protocol = dict(created_at=now(), identity=identity, config=vars(args), total_steps=total_steps,
                    source_checkpoint=str(args.checkpoint), source_checkpoint_sha256=checkpoint_sha,
                    counts={**{name: len(ds) for name, ds in sources.items()},
                            "checkpoint_selection": selection_n_samples},
                    scene_subset=args.scene_subset, selection_count=args.selection_count,
                    selection_gap=args.selection_gap, selection_domain=args.selection_domain,
                    single_selection_policy=args.single_selection_policy,
                    selection_n_samples=selection_n_samples,
                    smoke=bool(args.smoke_steps), full_train_annotation_reference=expected,
                    epoch_train_samples=[len(rows) for rows in epoch_samples],
                    epoch_optimizer_steps=[len(plan) for plan in plans],
                    frozen="PartField 전체 및 eval 통계",
                    trainable="Recap-CLIP text, Espresso decoder, 선택한 local, 대상 head",
                    loss="기존 affordance BCE+양성/음성 Dice + object_weight*대상 BCE",
                    checkpoint_selection=f"scene {args.scene_subset} Quick Val {selection_n_samples}개 aIoU만 사용(epoch0 포함)",
                    final_evaluation="선택된 best checkpoint를 전체 Val에 한 번 평가; Test 사용 안 함",
                    geometry="전체 장면 feature, 원래 2048점/물체, 원래 모델의 전체 bbox 정규화",
                    sampling=(f"원본 annotation 전부 유지; {args.scene_subset} 허용 조건 {len(SCENE_SUBSETS[args.scene_subset])}개 순환; annotation당 1조건/epoch"
                              if args.train_domain == "scene" else "원본 단일 annotation당 1회/epoch; 장면 학습과 같은 질문 선택"),
                    allowed_train_conditions=SCENE_SUBSETS[args.scene_subset],
                    single_object_supervision=("2048점 전체 1; 단일 학습에는 distractor 음성 예시 없음"
                                               if args.train_domain == "single" else None),
                    query="Train Question1..14 결정적 선택; Val Question0",
                    augmentation="회전/추가 배율 변화 없음",
                    extra_losses="대상 물체 전체 mask BCE; affordance 계수1 + object_weight*object_BCE",
                    object_supervision="Train target_mask는 loss 정답으로만 사용; decoder에는 예측값만 전달",
                    text_target="전체 contextual token을 학습형 query로 pooling; GT class/LLM/명사 parser 없음",
                    alpha_equivalent=1.0 / (1.0 + args.object_weight),
                    alpha_note="alpha weighted sum을 alpha로 나누어 affordance 계수를 1로 유지",
                    variant=args.variant, train_domain=args.train_domain,
                    early_stopping=bool(args.patience), fixed_epoch6_checkpoint=True,
                    optimizer="AdamW betas=(0.9,0.999), warmup+cosine, clip_grad_norm=1",
                    accumulation="동일 점 수 batch를 microbatch로 나눠 micro_count/group_count로 loss 가중",
                    checkpoint_format="text+decoder만 저장; PartField는 source checkpoint SHA로 참조")
    if args.resume:
        old = json.loads((args.out / "protocol.json").read_text())
        if old["identity"] != identity:
            raise ValueError("resume 데이터/가중치/코드/학습 설정이 이전 실행과 다름")
        protocol = old
    else:
        atomic_json(args.out / "protocol.json", protocol)

    model, source_epoch = build_model(args.checkpoint, args.setting)
    model.vision = UnavailableVision()
    attach_local(model, args.variant, args.seed, args.local_chunk_size)
    attach_object_conditioning(model, conditioning=args.conditioning,
                              attention_strength=args.attention_strength,
                              attention_floor=args.attention_floor, seed=args.seed)
    model.requires_grad_(True)
    model.train()
    torch.cuda.empty_cache()
    decoder, text_parameters = model.trainable_parameters()
    if not decoder or not text_parameters or any(n.startswith("vision.") for n, _ in model.named_parameters()):
        raise ValueError("PartField 고정/text+decoder 학습 설정이 잘못됨")
    optimizer = torch.optim.AdamW([
        dict(params=decoder, lr=args.lr), dict(params=text_parameters, lr=args.text_lr)],
        betas=(0.9, 0.999), weight_decay=args.weight_decay, fused=True)
    parameters = decoder + text_parameters
    base_lrs = [args.lr, args.text_lr]
    epoch_index = next_group = step = completed_epochs = stale = best_epoch = 0
    best_score, reference = -float("inf"), -float("inf")
    elapsed_prior = 0.0
    initial_result = None
    if args.resume:
        saved = torch.load(args.out / "ckpt/last.pt", map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("resume checkpoint의 출처가 다름")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        epoch_index, next_group, step = saved["epoch_index"], saved["next_group"], saved["step"]
        completed_epochs, best_epoch = saved["epoch"], saved["best_epoch"]
        best_score, reference, stale = saved["best"], saved["reference"], saved["stale"]
        elapsed_prior = saved["elapsed_seconds"]
        initial_result = saved["initial_validation"]
        restore_rng(saved["rng"])
        del saved
    started = time.perf_counter()
    logger_config = dict(vars(args), model="Espresso-3D", dataset="LASO synthetic scene v3",
                         train_samples=len(epoch_samples[0]), val_samples=selection_n_samples,
                         final_val_samples=len(sources["val"]),
                         partfield_frozen=True, vision_frozen=True, text_frozen=False, train_text=True,
                         optimizer="AdamW", scheduler="warmup_cosine", loss="affordance_BCE+Dice+weighted_object_BCE",
                         gradient_accumulation=True, micro_batch_size=args.microbatch,
                         early_stop_min_epochs=args.min_epochs, clip_grad_norm=1.0, precision="bfloat16")
    logger = BaselineLogger(args.out, f"object-followup-v3-{args.train_domain}-{args.scene_subset}-{args.setting}-{args.conditioning}-w{args.object_weight:g}-{args.variant}-s{args.seed}", logger_config,
                            enabled=args.wandb_mode != "disabled", entity=args.wandb_entity,
                            project=args.wandb_project, mode=args.wandb_mode)
    atomic_json(args.out / "logging.json", dict(wandb_mode=logger.mode, url=logger.url))
    args._val_neighbors = val_neighbors
    local_configuration = model.local_adapter.configuration() if hasattr(model, "local_adapter") else None
    object_configuration = model.object_conditioning.configuration()
    atomic_json(args.out / "model_configuration.json", dict(variant=args.variant,
                train_domain=args.train_domain, scene_subset=args.scene_subset,
                selection_count=args.selection_count, selection_gap=args.selection_gap,
                selection_domain=args.selection_domain, single_selection_policy=args.single_selection_policy,
                selection_n_samples=selection_n_samples,
                local=local_configuration, object_conditioning=object_configuration,
                trainable_decoder_parameters=sum(p.numel() for p in decoder),
                trainable_text_parameters=sum(p.numel() for p in text_parameters),
                local_parameters=sum(p.numel() for p in model.local_adapter.parameters())
                                 if hasattr(model, "local_adapter") else 0,
                gpu_name=torch.cuda.get_device_name(0), dtype="bfloat16", partfield_frozen=True))

    def checkpoint(full=False):
        result = dict(model=model.state_dict(), identity=identity, source_checkpoint=str(args.checkpoint),
                      source_checkpoint_sha256=checkpoint_sha, source_epoch=source_epoch,
                      setting=args.setting, epoch=completed_epochs, best_epoch=best_epoch,
                      epoch_index=epoch_index, next_group=next_group, step=step,
                      best=best_score, reference=reference, stale=stale,
                      initial_validation=initial_result, format=CHECKPOINT_FORMAT,
                      variant=args.variant, train_domain=args.train_domain,
                      object_configuration=object_configuration,
                      local_configuration=local_configuration,
                      scene_subset=args.scene_subset, selection_count=args.selection_count,
                      selection_gap=args.selection_gap, selection_domain=args.selection_domain,
                      single_selection_policy=args.single_selection_policy,
                      selection_n_samples=selection_n_samples,
                      elapsed_seconds=elapsed_prior + time.perf_counter() - started)
        if full:
            result.update(optimizer=optimizer.state_dict(), rng=rng_state(),
                          scheduler=dict(kind="warmup_cosine", total_steps=total_steps,
                                         warmup=args.warmup, step=step, base_lrs=base_lrs))
        return result

    try:
        if initial_result is None:
            initial_result = evaluate(model, sources["quick_val"], caches["quick_val"], args,
                                      limit=args.smoke_val_samples if args.smoke_steps else 0, selection=True)
            best_score = reference = float(initial_result["overall"]["aIoU"])
            if not np.isfinite(best_score):
                raise ValueError("초기 Quick Val aIoU가 유한하지 않음")
            atomic_json(args.out / "initial_validation.json", initial_result)
            append_json(args.out / "val_log.jsonl", dict(epoch=0, step=0, **initial_result))
            logger.log(dict(epoch=0, **{f"val/{k}": v for k, v in initial_result["overall"].items()},
                            **{f"val/object_{k}": v for k, v in initial_result["object_metrics"].items()}), step=0)
            atomic_checkpoint(args.out / "ckpt/best.pt", checkpoint())
            atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint(full=True))
        print(f"[init] {args.setting} initial aIoU={initial_result['overall']['aIoU']:.4f}, "
              f"steps={step}/{total_steps}, text trainable, PartField cached", flush=True)
        steps_this_run = 0
        timings = []
        stop_reason = "maximum_epochs"
        while epoch_index < args.epochs:
            rows, plan = epoch_samples[epoch_index], plans[epoch_index]
            epoch_started = time.perf_counter()
            dataset = CachedSamples(sources["train"], caches["train"], rows, epoch=epoch_index,
                                    domain=args.train_domain, neighbor_cache=train_neighbors,
                                    neighbor_mode=neighbor_mode(args.variant), neighbor_seed=args.seed)
            remaining = plan[next_group:]
            data_loader = loader(dataset, remaining, args, epoch=epoch_index)
            iterator = iter(data_loader)
            model.train()
            for group in remaining:
                before = time.perf_counter()
                multiplier = min(1.0, (step + 1) / max(args.warmup, 1)) * (
                    0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / max(total_steps, 1))))
                for parameter_group, base in zip(optimizer.param_groups, base_lrs):
                    parameter_group["lr"] = base * multiplier
                optimizer.zero_grad(set_to_none=True)
                totals = np.zeros(5, dtype=np.float64)
                for _ in range(math.ceil(len(group) / args.microbatch)):
                    batch = next(iterator)
                    logits, target, object_logits, object_target = forward(model, batch)
                    loss, bce, dice, aff_loss, obj_loss = objective(
                        logits, target, object_logits, object_target, args.object_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"유한하지 않은 loss: step={step}")
                    weight = len(target) / len(group)
                    (loss * weight).backward()
                    totals += np.asarray([float(loss.detach()), float(bce), float(dice),
                                          float(aff_loss.detach()), float(obj_loss.detach())]) * weight
                gradient = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                next_group += 1
                steps_this_run += 1
                timings.append(time.perf_counter() - before)
                if step % args.log_every == 0 or steps_this_run <= 2 or (
                        args.smoke_steps and steps_this_run >= args.smoke_steps):
                    seconds_per_step = float(np.mean(timings[-min(20, len(timings)):]))
                    record = dict(epoch=epoch_index + next_group / max(len(plan), 1), step=step,
                                  loss=totals[0], bce=totals[1], dice=totals[2],
                                  affordance_loss=totals[3], object_loss=totals[4],
                                  weighted_object_loss=args.object_weight * totals[4],
                                  gradient_norm=float(gradient), seconds_per_step=seconds_per_step,
                                  samples_in_step=len(group), lr_decoder=optimizer.param_groups[0]["lr"],
                                  lr_text=optimizer.param_groups[1]["lr"],
                                  elapsed_seconds=elapsed_prior + time.perf_counter() - started,
                                  train_only_remaining_seconds=(total_steps - step) * seconds_per_step,
                                  peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                    append_json(args.out / "train_log.jsonl", record)
                    atomic_json(args.out / "status.json", dict(done=False, phase="training", at=now(),
                                best_val_aIoU=best_score, best_epoch=best_epoch, **record))
                    logger.log({f"train/{key}": value for key, value in record.items()}, step=step)
                    print(f"[train] {args.setting} epoch={record['epoch']:.3f} step={step} "
                          f"loss={totals[0]:.4f} seconds/step={seconds_per_step:.3f}", flush=True)
                if args.smoke_steps and steps_this_run >= args.smoke_steps:
                    smoke_val = evaluate(model, sources["quick_val"], caches["quick_val"], args,
                                         limit=args.smoke_val_samples, selection=True)
                    atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint(full=True))
                    probe_rows = selection_samples(sources["quick_val"], args.scene_subset, limit=args.smoke_val_samples)
                    probe_ds = CachedSamples(sources["quick_val"], caches["quick_val"], probe_rows,
                                             neighbor_cache=val_neighbors,
                                             neighbor_mode=neighbor_mode(args.variant), neighbor_seed=args.seed)
                    probe_groups = homogeneous_groups(probe_rows, args.microbatch)
                    probe = next(iter(loader(probe_ds, probe_groups[:1], args)))
                    model.eval()
                    with torch.no_grad():
                        before_reload, _, _, _ = forward(model, probe)
                        saved = torch.load(args.out / "ckpt/last.pt", map_location="cpu", weights_only=False)
                        model.load_state_dict(saved["model"], strict=True)
                        optimizer.load_state_dict(saved["optimizer"])
                        restore_rng(saved["rng"])
                        after_reload, _, _, _ = forward(model, probe)
                        torch.testing.assert_close(before_reload, after_reload, rtol=0, atol=0)
                        del saved
                    result = dict(done=True, smoke=True, step=step, validation=smoke_val,
                                  initial_validation=initial_result, source_checkpoint_sha256=checkpoint_sha,
                                  seconds_per_step=float(np.mean(timings)),
                                  decoder_gradient_nonzero=any(p.grad is not None and bool(p.grad.abs().max() > 0)
                                                               for p in decoder),
                                  text_gradient_nonzero=any(p.grad is not None and bool(p.grad.abs().max() > 0)
                                                            for p in text_parameters),
                                  local_gradient_nonzero=any(p.grad is not None and bool(p.grad.abs().max() > 0)
                                                            for p in model.local_adapter.parameters())
                                                            if hasattr(model, "local_adapter") else None,
                                  vision_parameters=0, checkpoint_reload_max_absolute_error=0.0,
                                  resume_saved=True, epoch_index=epoch_index, next_group=next_group,
                                  peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30, at=now())
                    atomic_json(args.out / "benchmark.json", result)
                    atomic_json(args.out / "status.json", result)
                    print("[smoke] " + json.dumps(serializable(result)), flush=True)
                    return result
            completed_epochs = epoch_index + 1
            result = evaluate(model, sources["quick_val"], caches["quick_val"], args, selection=True)
            result.update(epoch=completed_epochs, step=step, epoch_seconds=time.perf_counter() - epoch_started)
            score = float(result["overall"]["aIoU"])
            if not np.isfinite(score):
                raise ValueError("Quick Val aIoU가 유한하지 않음")
            improved = score > best_score
            if improved:
                best_score, best_epoch = score, completed_epochs
            if score > reference + args.min_delta:
                reference, stale = score, 0
            else:
                stale += 1
            epoch_index += 1
            next_group = 0
            append_json(args.out / "val_log.jsonl", result)
            logger.log(dict(epoch=completed_epochs,
                            **{f"val/{k}": v for k, v in result["overall"].items()},
                            **{f"val/object_{k}": v for k, v in result["object_metrics"].items()},
                            **{f"val/{k}": result[k] for k in ("affordance_loss", "object_loss")}), step=step)
            if improved:
                atomic_checkpoint(args.out / "ckpt/best.pt", checkpoint())
            atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint(full=True))
            if completed_epochs == 6:
                atomic_checkpoint(args.out / "ckpt/epoch06.pt", checkpoint())
            atomic_json(args.out / "status.json", dict(done=False, phase="epoch_complete", at=now(),
                        epoch=completed_epochs, step=step, best_val_aIoU=best_score, best_epoch=best_epoch,
                        stale=stale, latest_validation=result, target_epochs=args.epochs))
            print(f"[val] {args.setting} epoch={completed_epochs} aIoU={score:.4f} "
                  f"best={best_score:.4f} epoch={best_epoch}", flush=True)
            if args.patience and completed_epochs >= args.min_epochs and stale >= args.patience:
                stop_reason = "early_stopping"
                break

        best = torch.load(args.out / "ckpt/best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"], strict=True)
        del best
        atomic_json(args.out / "status.json", dict(done=False, phase="final_full_val", at=now(),
                    epoch=completed_epochs, best_epoch=best_epoch, best_val_aIoU=best_score))
        final = evaluate(model, sources["val"], caches["val"], args,
                         output=args.out / "best_full_val_metrics.npz", selection=False)
        result = dict(done=True, finished_at=now(), setting=args.setting, stop_reason=stop_reason,
                      variant=args.variant, train_domain=args.train_domain,
                      conditioning=args.conditioning, object_weight=args.object_weight,
                      object_configuration=object_configuration,
                      epochs_completed=completed_epochs, best_epoch=best_epoch, step=step,
                      best_quick_val_aIoU=best_score, initial_quick_validation=initial_result,
                      final_full_validation=final, test_used=False,
                      scene_subset=args.scene_subset, selection_count=args.selection_count,
                      selection_gap=args.selection_gap, selection_domain=args.selection_domain,
                      single_selection_policy=args.single_selection_policy,
                      selection_n_samples=selection_n_samples,
                      final_full_val_used_for_selection=False,
                      source_checkpoint=str(args.checkpoint), source_checkpoint_sha256=checkpoint_sha,
                      best_checkpoint=str(args.out / "ckpt/best.pt"),
                      peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                      gpu_name=torch.cuda.get_device_name(0),
                      elapsed_seconds=elapsed_prior + time.perf_counter() - started)
        atomic_json(args.out / "results.json", result)
        atomic_json(args.out / "status.json", result)
        logger.log(dict(epoch=completed_epochs,
                        **{f"validation/{k}": v for k, v in final["overall"].items()}), step=step)
        print("[done] " + json.dumps(serializable(result)), flush=True)
        return result
    finally:
        logger.finish()


if __name__ == "__main__":
    arguments_ = arguments()
    try:
        run(arguments_)
    except Exception:
        if arguments_.out.exists():
            atomic_json(arguments_.out / "error.json", dict(at=now(), traceback=traceback.format_exc()))
        raise


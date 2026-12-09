"""장면 속 크기·위치를 보존한 단독 학습 S_n과 기존 다중 학습 M_n을 비교한다.

학습만 대상 2,048점 및 고정 좌표 frame을 사용한다. 표본 순서·microbatch·
optimizer update는 M_n을 유지하고 checkpoint는 동일한 전체 장면 n-Val로
선택한다. Test 및 기존 E checkpoint는 변경하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, Counter
from contextlib import nullcontext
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
from unittest.mock import patch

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
from experiments.local_field_ablation import LocalFieldAblation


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
    if variant != "none":
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            model.local_adapter = LocalFieldAblation(variant=variant, seed=seed,
                                                     chunk_size=chunk_size).to(
                device=next(model.parameters()).device)
        model.forward = types.MethodType(_local_forward, model)
    return model


def load_scene_v3_checkpoint(checkpoint, *, setting=None, with_vision=True):
    """작은 text/decoder checkpoint와 검증한 원래 PartField를 결합한다.

    반환 모델은 eval/frozen이다. with_vision=False일 때는 학습 당시와 같은
    원본 checkpoint의 scene feature cache를 point_feat로 반드시 전달한다.
    """
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("format") != "frozen_partfield_local_ablation_v1":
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
                    train_domain=saved["train_domain"], local_configuration=saved["local_configuration"])
    return model, metadata


load_ablation_checkpoint = load_scene_v3_checkpoint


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
        fixed_frame = self.domain == "matched_single"
        if fixed_frame:
            gid = row["geometry_id"]
            feature = self.cache.feature_for_geometry(gid)
            xyz = np.asarray(self.cache.coordinates_for_geometry(gid), dtype=np.float32)
            slot = int(row["target_object_index"])
            expected_xyz = row["normalized_xyz"][slot * 2048:(slot + 1) * 2048]
            if xyz.shape != (2048, 3) or not np.array_equal(xyz, expected_xyz):
                raise ValueError("단독 cache 좌표가 장면의 대상 크기·위치와 다름")
            # n_objects는 M_n과 같은 microbatch 계획을 위한 source scene count임.
            row.update(xyz=xyz, gt=row["target_gt"], n_points=2048)
        else:
            feature = self.cache.feature_for_geometry(row["geometry_id"])
        if feature.shape != (row["n_points"], 448):
            raise ValueError("point 순서 또는 feature 크기가 manifest와 다름")
        result = dict(xyz=row["xyz"], features=feature, gt=row["gt"], text=row["query_en"],
                    sample_id=row["sample_id"], n_objects=row["n_objects"],
                    heldout=bool(row["heldout"]), index=index, fixed_frame=fixed_frame)
        if fixed_frame and hasattr(self.cache, "neighbors_for_geometry"):
            result["neighbors"] = self.cache.neighbors_for_geometry(row["geometry_id"])
            indices, distances = result["neighbors"]
            if (indices.shape != (2048, 24) or distances.shape != (2048, 24)
                    or int(indices.max()) >= 2048 or not np.isfinite(distances).all()):
                raise ValueError("단독 cache 이웃이 대상 2,048점과 맞지 않음")
        elif self.neighbor_cache is not None:
            if fixed_frame:
                raise ValueError("전체 장면 이웃 cache를 단독 학습에 사용할 수 없음")
            result["neighbors"] = self.neighbor_cache.for_geometry(row["geometry_id"])
        elif self.neighbor_mode is not None:
            from experiments.cache_local_neighbors_v3 import compute_neighbors
            key = row["geometry_id"]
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
    if len({v["fixed_frame"] for v in items}) != 1:
        raise ValueError("단독 학습 frame과 전체 장면 frame을 섞을 수 없음")
    result = dict(xyz=torch.from_numpy(np.stack([v["xyz"] for v in items])),
                features=torch.from_numpy(np.stack([v["features"] for v in items])),
                gt=torch.from_numpy(np.stack([v["gt"] for v in items])),
                texts=[v["text"] for v in items], sample_ids=[v["sample_id"] for v in items],
                indices=np.asarray([v["index"] for v in items]),
                heldout=np.asarray([v["heldout"] for v in items]),
                n_objects=np.asarray([v["n_objects"] for v in items]),
                fixed_frame=items[0]["fixed_frame"])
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


def micro_groups(samples, group, args):
    """macro batch 내부에서만 점 수별로 나누며 annotation 가중치를 보존한다."""
    buckets = defaultdict(list)
    for index in group:
        buckets[int(samples[index]["n_objects"])].append(index)
    result = []
    for count in sorted(buckets):
        size = max(1, min(args.microbatch, args.max_microbatch_points // (count * 2048)))
        indices = buckets[count]
        result.extend(indices[i:i + size] for i in range(0, len(indices), size))
    return result


def training_groups(samples, batch_size, *, seed):
    """물체 수 조건의 개수와 무관하게 ceil(annotation수/batch_size) 업데이트."""
    order = np.random.default_rng(seed).permutation(len(samples)).tolist()
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def loader(dataset, groups, args, *, epoch=0):
    micros = [micro for group in groups for micro in micro_groups(dataset.samples, group, args)]
    options = dict(batch_sampler=micros, num_workers=args.workers, pin_memory=True,
                   collate_fn=collate, generator=torch.Generator().manual_seed(args.seed + 700001 + epoch))
    if args.workers:
        options.update(prefetch_factor=2, persistent_workers=False)
    return DataLoader(dataset, **options)


def predict_in_frame(model, xyz, texts, features, kwargs, *, fixed_frame=False):
    """train-only frame context. 복원한 checkpoint의 기본 scene forward는 바꾸지 않는다."""
    from espresso.model import PartFieldEncoder
    frame = patch.object(PartFieldEncoder, "normalize", staticmethod(lambda x: x)) if fixed_frame else nullcontext()
    audit_key = "matched_single_train" if fixed_frame else "scene_validation"
    if not hasattr(model, "normalization_frame_audit"):
        model.normalization_frame_audit = {}
    observed = []
    handle = (model.pos.register_forward_pre_hook(lambda _module, inputs: observed.append(inputs[0].detach()))
              if audit_key not in model.normalization_frame_audit else None)
    try:
        with frame:
            logits = model(xyz, texts, point_feat=features, **kwargs)
        if handle is not None:
            expected = xyz if fixed_frame else PartFieldEncoder.normalize(xyz.float())
            if len(observed) != 1 or not torch.equal(observed[0], expected):
                raise ValueError("decoder PE가 요청한 단독/장면 좌표 frame을 보존하지 않음")
            model.normalization_frame_audit[audit_key] = dict(
                pe_input_exact=True, fixed_frame=fixed_frame,
                n_points=int(xyz.shape[1]), partfield_online=False,
                note="PartField는 matched cache의 고정 입력 provenance로 확인; decoder PE 실제 입력을 hook으로 검사")
        return logits
    finally:
        if handle is not None:
            handle.remove()


def forward(model, batch):
    xyz = batch["xyz"].cuda(non_blocking=True)
    target = batch["gt"].cuda(non_blocking=True)
    features = batch["features"].cuda(non_blocking=True).float()
    kwargs = {}
    if hasattr(model, "local_adapter") and "neighbors" in batch:
        kwargs["neighbors"] = tuple(value.cuda(non_blocking=True) for value in batch["neighbors"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = predict_in_frame(model, xyz, batch["texts"], features, kwargs,
                                  fixed_frame=bool(batch.get("fixed_frame", False)))
    return logits, target


@torch.no_grad()
def evaluate(model, source, cache, args, *, limit=0, output=None):
    previous = model.training
    model.eval()
    eligible = validation_samples(source, args.train_counts)
    selected = eligible[:limit] if limit else eligible
    dataset = CachedSamples(source, cache, selected, neighbor_cache=getattr(args, "_val_neighbors", None),
                            neighbor_mode=neighbor_mode(args.variant), neighbor_seed=args.seed)
    groups = homogeneous_groups(selected, args.microbatch)
    values = np.empty((len(selected), 4), dtype=np.float64)
    losses = np.empty(len(selected), dtype=np.float64)
    heldout = np.empty(len(selected), dtype=np.bool_)
    counts = np.empty(len(selected), dtype=np.int64)
    started = time.perf_counter()
    for batch in loader(dataset, groups, args):
        logits, target = forward(model, batch)
        loss, _, _ = bce_dice_loss(logits, target)
        prediction, truth = logits.sigmoid().float().cpu().numpy(), target.cpu().numpy()
        indices = batch["indices"]
        values[indices] = batch_metrics(prediction, truth)
        losses[indices] = float(loss)
        heldout[indices], counts[indices] = batch["heldout"], batch["n_objects"]
    result = dict(overall=summarize(values), loss=float(np.mean(losses)),
                  seconds=time.perf_counter() - started,
                  groups={f"n{n}": summarize(values[counts == n]) for n in sorted(set(counts))},
                  heldout=summarize(values[heldout]) if heldout.any() else None,
                  observed=summarize(values[~heldout]) if (~heldout).any() else None)
    if output is not None:
        np.savez_compressed(output, metrics=values, heldout=heldout, n_objects=counts,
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


def parse_counts(value):
    try:
        counts = tuple(sorted(set(int(item) for item in value.split(","))))
    except ValueError as error:
        raise argparse.ArgumentTypeError("물체 수는 4 또는 2,3,4 형태여야 함") from error
    if not counts or any(count < 2 or count > 5 for count in counts):
        raise argparse.ArgumentTypeError("허용하는 학습 물체 수 범위는 2~5임")
    return counts


def training_conditions(source, counts):
    """manifest에 모든 annotation의 허용 물체 수 × 세 간격이 있는지 검사한다."""
    allowed = set(counts)
    # 기존 v3의 annotation+epoch 순환 순서를 유지하며 전역 CONDITIONS는 사용하지 않음.
    conditions = [(n, gap) for n in sorted(allowed) for gap in ("touch", "close", "moderate")]
    by_annotation = defaultdict(dict)
    for sample in source.samples:
        key = (int(sample["n_objects"]), str(sample["gap_key"]))
        if key[0] not in allowed:
            continue
        if key not in conditions:
            raise ValueError("manifest의 간격 이름이 알려진 세 조건과 다름")
        annotation = int(sample["source_annotation_index"])
        if key in by_annotation[annotation]:
            raise ValueError("같은 annotation·물체 수·간격에 여러 학습 배치가 있음")
        by_annotation[annotation][key] = sample
    for rows in by_annotation.values():
        if set(rows) != set(conditions):
            raise ValueError("일부 annotation에 허용 물체 수 또는 세 간격 조건이 빠짐")
    if len(by_annotation) != int(source.manifest["source_annotations"]):
        raise ValueError("Train의 일부 원본 annotation이 선택 조건에서 빠짐")
    return conditions, by_annotation


def count_epoch_samples(source, epoch, counts, prepared=None):
    """annotation별 물체 수 × 세 간격을 index+epoch로 균등 순환한다."""
    conditions, by_annotation = prepared or training_conditions(source, counts)
    return [by_annotation[index][conditions[(int(epoch) + index) % len(conditions)]]
            for index in sorted(by_annotation)]


def validation_samples(source, counts):
    """외삽 물체 수는 모델 선택을 위한 forward/metric에도 사용하지 않는다."""
    if source.manifest["source_split"] != "val":
        raise ValueError("checkpoint 선택은 Val만 허용함")
    allowed = set(counts)
    selected = [sample for sample in source.samples if int(sample["n_objects"]) in allowed]
    if {int(sample["n_objects"]) for sample in selected} != allowed:
        raise ValueError("Val에 요청한 학습 물체 수가 누락됨")
    identifiers = [sample["sample_id"] for sample in selected]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Val sample_id가 중복됨")
    return selected


def validate_paired_protocol(args, sources, selection_samples, epoch_samples, plans, checkpoint_sha):
    """기존 M_n과 S_n의 표본·선택·학습 예산이 같음을 실행 전에 검사한다."""
    path = args.paired_scene_run / "protocol.json"
    paired = json.loads(path.read_text())
    identity = paired["identity"]
    if identity["source_checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("짝지은 M_n의 출발 checkpoint가 다름")
    if paired["train_counts"] != args.train_counts:
        raise ValueError("짝지은 M_n의 물체 수가 다름")
    compared = ("seed", "epochs", "min_epochs", "patience", "min_delta", "lr", "text_lr", "weight_decay", "warmup", "batch_size",
                "microbatch", "variant", "local_chunk_size", "train_counts", "max_microbatch_points")
    for key in compared:
        if serializable(identity["training"][key]) != serializable(getattr(args, key)):
            raise ValueError(f"짝지은 M_n과 학습 설정이 다름: {key}")
    for name, source in sources.items():
        if identity["manifests"][name] != digest(source.manifest_path):
            raise ValueError(f"짝지은 M_n과 원본 {name} manifest가 다름")
    lengths = [len(rows) for rows in epoch_samples]
    updates = [len(plan) for plan in plans]
    if paired["epoch_train_samples"] != lengths or paired["epoch_optimizer_steps"] != updates:
        raise ValueError("짝지은 M_n과 annotation 노출/optimizer update가 다름")
    counts = {name: len(rows) for name, rows in selection_samples.items()}
    if paired["selection_sample_counts"] != counts:
        raise ValueError("짝지은 M_n과 전체 장면 Val 선택 조건이 다름")
    return dict(paired_scene_run=str(args.paired_scene_run), protocol_sha256=digest(path),
                compared_training_keys=list(compared), annotations_per_epoch=lengths,
                optimizer_updates_per_epoch=updates, selection_sample_counts=counts,
                selection_frame="shared full-scene n-Val; training input alone is matched single",
                microbatch_policy="원본 scene n×2048점으로 cap 계산; 실제 single 2048점이어도 분할 변경 없음",
                rng_caveat="sample/질문/macro/micro 분할 및 seed 일치; 입력점 수 차이에 따른 dropout RNG 소비·수치의 비트 동일성은 주장하지 않음")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "train-manifest", "val-manifest", "train-cache", "val-cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--quick-val-manifest", type=Path,
                        help="미지정 시 val-manifest 사용. 허용 train-counts만 내부에서 선택")
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--train-counts", type=parse_counts, required=True)
    parser.add_argument("--paired-scene-run", type=Path,
                        help="기존 M_n run. 생략하면 count_layout_v4_20261208_1920의 해당 E_countn run")
    parser.add_argument("--variant", choices=("full",), default="full")
    parser.add_argument("--train-domain", choices=("matched_single",), default="matched_single")
    parser.add_argument("--train-neighbor-cache", "--train-neighbors", type=Path, dest="train_neighbor_cache")
    parser.add_argument("--val-neighbor-cache", "--val-neighbors", type=Path, dest="val_neighbor_cache")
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
    parser.add_argument("--max-microbatch-points", type=int, default=131072,
                        help="microbatch당 총 점 수 상한; 기본 n2/3/4/5의 최대 batch 32/21/16/12")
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
    args.quick_val_manifest = args.quick_val_manifest or args.val_manifest
    args.train_counts = list(args.train_counts)
    if len(args.train_counts) != 1:
        parser.error("S_n paired 대조군은 물체 수 하나만 지정해야 함")
    args.paired_scene_run = args.paired_scene_run or Path(
        "/4T/data/affordance/runs/count_layout_v4_20261208_1920/training") / f"E_count{args.train_counts[0]}_{args.setting}"
    args.scene_subset = "matched_single_from_count_" + str(args.train_counts[0])
    if args.train_neighbor_cache and args.train_neighbor_cache.resolve() != args.train_cache.resolve():
        parser.error("--train-neighbors는 target-only 이웃을 포함한 --train-cache와 같은 경로여야 함")
    if not (1 <= args.microbatch <= args.batch_size and 1 <= args.min_epochs <= args.epochs):
        parser.error("microbatch/batch-size/min-epochs/epochs 범위가 잘못됨")
    if (min(args.lr, args.text_lr, args.local_chunk_size, args.threads, args.log_every) <= 0
            or min(args.workers, args.patience, args.warmup, args.smoke_steps) < 0):
        parser.error("양수 및 0 이상인 인자의 범위를 확인해야 함")
    if args.max_microbatch_points < 2048 * max(args.train_counts):
        parser.error("max-microbatch-points가 가장 큰 한 장면보다 작음")
    if args.smoke_val_samples < 1:
        parser.error("smoke-val-samples는 양수여야 함")
    return args


def run(args):
    from experiments.cache_count_layout_v4 import SceneFeatureCache
    from experiments.cache_matched_single_count_v6 import MatchedSingleFeatureCache

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1", "2"):
        raise RuntimeError("물리 GPU 0/1/2 중 한 개만 사용 가능; GPU 3 금지")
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
    if not args.smoke_steps and sources["train"].manifest["source_annotations"] != expected:
        raise ValueError("기존 Seen/Unseen 원본 Train annotation 수와 다름")
    selection_samples = {name: validation_samples(sources[name], args.train_counts)
                         for name in ("quick_val", "val")}
    if {s["sample_id"] for s in selection_samples["quick_val"]} - {
            s["sample_id"] for s in selection_samples["val"]}:
        raise ValueError("Quick Val이 전체 Val의 부분집합이 아님")
    caches = {
        "quick_val": SceneFeatureCache(args.val_cache, sources["quick_val"],
                                       checkpoint_sha256=checkpoint_sha, allow_subset=True),
        "val": SceneFeatureCache(args.val_cache, sources["val"], checkpoint_sha256=checkpoint_sha),
        "train": MatchedSingleFeatureCache(args.train_cache, sources["train"], checkpoint_sha256=checkpoint_sha),
    }
    if not hasattr(caches["train"], "neighbors_for_geometry"):
        raise ValueError("matched cache에는 실제 단독 좌표로 계산한 이웃이 필요함")
    matched_identity, matched_metadata = caches["train"].identity, caches["train"].metadata
    if (matched_identity.get("schema") != "matched_single_count_v6"
            or matched_identity.get("view") != "matched_size_position_single"
            or matched_identity.get("actual_input_points") != 2048
            or not matched_identity.get("partfield_normalization_bypassed")):
        raise ValueError("matched cache의 PartField 입력 frame 계약이 잘못됨")
    for flag in ("actual_pvcnn_input_exactly_matches_fixed_coordinates", "all_features_finite",
                 "all_coordinates_match_scene_target", "neighbors_computed_from_exact_matched_coordinates"):
        if not matched_metadata.get(flag):
            raise ValueError(f"matched cache 검증 기록이 없음: {flag}")
    train_neighbors = val_neighbors = None
    if args.train_neighbor_cache or args.val_neighbor_cache:
        from experiments.cache_local_neighbors_v3 import LocalNeighborCache
        if args.val_neighbor_cache:
            val_neighbors = LocalNeighborCache(args.val_neighbor_cache, sources["val"],
                                                 mode=neighbor_mode(args.variant) or "nearest", view="scene",
                                                 allow_subset=True)
        for reader in (train_neighbors, val_neighbors):
            if reader is not None and args.variant == "random" and reader.identity["seed"] != args.seed:
                raise ValueError("무작위 이웃 캐시 seed가 학습 설정과 다름")
    prepared = training_conditions(sources["train"], args.train_counts)
    epoch_samples = [count_epoch_samples(sources["train"], epoch, args.train_counts, prepared)
                     for epoch in range(args.epochs)]
    if any(len({s["source_annotation_index"] for s in rows}) != len(rows) for rows in epoch_samples):
        raise ValueError("한 epoch에 같은 원본 annotation이 중복됨")
    if not args.smoke_steps and any(len(rows) != expected for rows in epoch_samples):
        raise ValueError("epoch별 원본 annotation 수가 다름")
    plans = [training_groups(rows, args.batch_size, seed=args.seed + epoch)
             for epoch, rows in enumerate(epoch_samples)]
    total_steps = sum(len(plan) for plan in plans)
    if not total_steps:
        raise ValueError("학습할 표본이 없음")
    paired_audit = validate_paired_protocol(args, sources, selection_samples, epoch_samples,
                                           plans, checkpoint_sha)
    source_paths = [Path(__file__), ROOT / "experiments/scene_dataset_v3.py",
                    ROOT / "experiments/cache_count_layout_v4.py", ROOT / "espresso/espresso/model.py",
                    ROOT / "espresso/espresso/metrics.py", ROOT / "experiments/evaluate_scene_rule_baseline.py",
                    ROOT / "experiments/local_field_ablation.py"]
    source_paths.append(ROOT / "experiments/cache_matched_single_count_v6.py")
    if args.variant != "none" or args.train_neighbor_cache or args.val_neighbor_cache:
        source_paths.append(ROOT / "experiments/cache_local_neighbors_v3.py")
    identity = dict(setting=args.setting, source_checkpoint_sha256=checkpoint_sha,
                    manifests={name: digest(value.manifest_path) for name, value in sources.items()},
                    code={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                    training={name: getattr(args, name) for name in (
                        "seed", "epochs", "min_epochs", "patience", "min_delta", "lr", "text_lr",
                        "weight_decay", "warmup", "batch_size", "microbatch", "variant", "train_domain",
                        "local_chunk_size", "train_counts", "max_microbatch_points")})
    identity["feature_cache"] = {"train": str(args.train_cache), "val": str(args.val_cache)}
    identity["matched_train_cache_identity"] = caches["train"].identity
    identity["paired_scene_protocol_sha256"] = paired_audit["protocol_sha256"]
    identity["neighbors"] = {"mode": neighbor_mode(args.variant), "fallback": "CPU scipy cKDTree; worker LRU32",
                             "train": {"provider": "matched feature cache", "coordinates": "exact matched target 2048 points"},
                             "val": val_neighbors.identity if val_neighbors is not None else None}
    protocol = dict(created_at=now(), identity=identity, config=vars(args), total_steps=total_steps,
                    source_checkpoint=str(args.checkpoint), source_checkpoint_sha256=checkpoint_sha,
                    counts={name: len(ds) for name, ds in sources.items()},
                    smoke=bool(args.smoke_steps), full_train_annotation_reference=expected,
                    epoch_train_samples=[len(rows) for rows in epoch_samples],
                    epoch_optimizer_steps=[len(plan) for plan in plans],
                    frozen="PartField 전체 및 eval 통계", trainable="Recap-CLIP text, Espresso decoder, 선택한 local",
                    loss="원래 BCE + 양성/음성 Dice, 단독 표본별 동일 가중치. distractor 음성점과 문맥 제거는 의도한 대조군 차이",
                    checkpoint_selection="M_n과 동일한 전체 장면 n-Val 평균 aIoU; 단독으로 학습하지만 scene Val을 공유함; Test 미사용",
                    final_evaluation="선택된 best checkpoint를 같은 전체 장면 n-Val에 평가; Test 미사용",
                    geometry="scene normalized_xyz의 target 2048점 그대로; train PF cache와 decoder PE 모두 재정규화 우회; Val은 표준 scene normalize",
                    sampling="epoch별 원본 annotation당 1조건; 허용 물체 수 × 세 간격을 annotation index+epoch로 순환",
                    train_counts=args.train_counts, allowed_train_conditions=prepared[0],
                    selection_sample_counts={name: len(rows) for name, rows in selection_samples.items()},
                    epoch_condition_counts=[dict(Counter(f'n{s["n_objects"]}_{s["gap_key"]}' for s in rows))
                                            for rows in epoch_samples],
                    extrapolation_counts_used_for_selection=False, main_ours_checkpoint_unchanged=True,
                    actual_train_input_objects=1, source_scene_counts=args.train_counts,
                    paired_scene_control=paired_audit, selection_uses_full_scene=True,
                    interpretation="크기·위치를 맞춘 단독 학습 vs 다중 학습. 문맥과 distractor 음성점 loss 구성은 함께 바뀌므로 순수 문맥 효과로 단정하지 않음",
                    query="Train Question1..14 결정적 선택; Val Question0",
                    augmentation="회전/추가 배율 변화 없음",
                    extra_losses="추가 loss 없음",
                    variant=args.variant, train_domain=args.train_domain,
                    early_stopping=bool(args.patience), fixed_epoch6_checkpoint=True,
                    optimizer="AdamW betas=(0.9,0.999), warmup+cosine, clip_grad_norm=1",
                    accumulation="고정 macro batch64 내부의 점 수별 microbatch; micro_count/macro_count로 loss 가중",
                    checkpoint_format="text+decoder만 저장; PartField는 source checkpoint SHA로 참조")
    if args.resume:
        old = json.loads((args.out / "protocol.json").read_text())
        if old["identity"] != identity:
            raise ValueError("resume 데이터/가중치/코드/학습 설정이 이전 실행과 다름")
        protocol = old
    else:
        atomic_json(args.out / "protocol.json", protocol)
    atomic_json(args.out / "paired_protocol_audit.json", paired_audit)

    model, source_epoch = build_model(args.checkpoint, args.setting)
    model.vision = UnavailableVision()
    attach_local(model, args.variant, args.seed, args.local_chunk_size)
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
                         train_samples=len(epoch_samples[0]), val_samples=len(selection_samples["quick_val"]),
                         partfield_frozen=True, vision_frozen=True, text_frozen=False, train_text=True,
                         optimizer="AdamW", scheduler="warmup_cosine", loss="BCE+Dice",
                         gradient_accumulation=True, micro_batch_size=args.microbatch,
                         early_stop_min_epochs=args.min_epochs, clip_grad_norm=1.0, precision="bfloat16")
    logger = BaselineLogger(args.out, f"v6-{args.setting}-{args.scene_subset}-{args.variant}-s{args.seed}", logger_config,
                            enabled=args.wandb_mode != "disabled", entity=args.wandb_entity,
                            project=args.wandb_project, mode=args.wandb_mode)
    atomic_json(args.out / "logging.json", dict(wandb_mode=logger.mode, url=logger.url))
    args._val_neighbors = val_neighbors
    local_configuration = model.local_adapter.configuration() if hasattr(model, "local_adapter") else None
    atomic_json(args.out / "model_configuration.json", dict(variant=args.variant,
                train_domain=args.train_domain, train_counts=args.train_counts, local=local_configuration,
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
                      incomplete_epoch=bool(next_group),
                      best=best_score, reference=reference, stale=stale,
                      initial_validation=initial_result, format="frozen_partfield_local_ablation_v1",
                      variant=args.variant, train_domain=args.train_domain, scene_subset=args.scene_subset,
                      train_counts=args.train_counts, protocol_version="matched_single_count_v6",
                      selection_uses_test=False, selection_counts=args.train_counts,
                      selection_uses_full_scene=True, actual_train_input_objects=1,
                      source_scene_counts=args.train_counts, paired_scene_control=paired_audit,
                      normalization_frame_audit=getattr(model, "normalization_frame_audit", {}),
                      local_configuration=local_configuration,
                      elapsed_seconds=elapsed_prior + time.perf_counter() - started)
        if full:
            result.update(optimizer=optimizer.state_dict(), rng=rng_state(),
                          scheduler=dict(kind="warmup_cosine", total_steps=total_steps,
                                         warmup=args.warmup, step=step, base_lrs=base_lrs))
        return result

    try:
        if initial_result is None:
            initial_result = evaluate(model, sources["quick_val"], caches["quick_val"], args,
                                      limit=args.smoke_val_samples if args.smoke_steps else 0)
            best_score = reference = float(initial_result["overall"]["aIoU"])
            if not np.isfinite(best_score):
                raise ValueError("초기 Quick Val aIoU가 유한하지 않음")
            atomic_json(args.out / "initial_validation.json", initial_result)
            paired_result_path = args.paired_scene_run / "initial_validation.json"
            if paired_result_path.exists() and not args.smoke_steps:
                paired_initial = json.loads(paired_result_path.read_text())["overall"]
                differences = {k: float(initial_result["overall"][k]) - float(paired_initial[k])
                               for k in ("aIoU", "AUC", "SIM", "MAE")}
                atomic_json(args.out / "initial_paired_validation_audit.json", dict(
                    paired_initial_validation=str(paired_result_path),
                    paired_initial_sha256=digest(paired_result_path), differences=differences,
                    exact_metric_match=all(v == 0 for v in differences.values()),
                    note="같은 출발 모델·전체장면 Val의 초기 4지표 비교. GPU smoke 검토용; Test 미사용"))
            append_json(args.out / "val_log.jsonl", dict(epoch=0, step=0, **initial_result))
            logger.log(dict(epoch=0, **{f"val/{k}": v for k, v in initial_result["overall"].items()}), step=0)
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
                totals = np.zeros(3, dtype=np.float64)
                for _ in micro_groups(rows, group, args):
                    batch = next(iterator)
                    logits, target = forward(model, batch)
                    loss, bce, dice = bce_dice_loss(logits, target)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"유한하지 않은 loss: step={step}")
                    weight = len(target) / len(group)
                    (loss * weight).backward()
                    totals += np.asarray([float(loss.detach()), float(bce), float(dice)]) * weight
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
                                         limit=args.smoke_val_samples)
                    atomic_checkpoint(args.out / "ckpt/last.pt", checkpoint(full=True))
                    probe_rows = selection_samples["quick_val"][:args.smoke_val_samples]
                    probe_ds = CachedSamples(sources["quick_val"], caches["quick_val"], probe_rows,
                                             neighbor_cache=val_neighbors,
                                             neighbor_mode=neighbor_mode(args.variant), neighbor_seed=args.seed)
                    probe_groups = homogeneous_groups(probe_rows, args.microbatch)
                    probe = next(iter(loader(probe_ds, probe_groups[:1], args)))
                    model.eval()
                    with torch.no_grad():
                        before_reload, _ = forward(model, probe)
                        saved = torch.load(args.out / "ckpt/last.pt", map_location="cpu", weights_only=False)
                        model.load_state_dict(saved["model"], strict=True)
                        optimizer.load_state_dict(saved["optimizer"])
                        restore_rng(saved["rng"])
                        after_reload, _ = forward(model, probe)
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
                    atomic_json(args.out / "normalization_frame_audit.json", model.normalization_frame_audit)
                    atomic_json(args.out / "status.json", result)
                    print("[smoke] " + json.dumps(serializable(result)), flush=True)
                    return result
            completed_epochs = epoch_index + 1
            result = evaluate(model, sources["quick_val"], caches["quick_val"], args)
            atomic_json(args.out / "normalization_frame_audit.json", model.normalization_frame_audit)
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
                            **{f"val/{k}": v for k, v in result["overall"].items()}), step=step)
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
                         output=args.out / "best_full_val_metrics.npz")
        result = dict(done=True, finished_at=now(), setting=args.setting, stop_reason=stop_reason,
                      variant=args.variant, train_domain=args.train_domain, train_counts=args.train_counts,
                      scene_subset=args.scene_subset, selection_uses_test=False,
                      selection_counts=args.train_counts, main_ours_checkpoint_unchanged=True,
                      selection_uses_full_scene=True, actual_train_input_objects=1,
                      source_scene_counts=args.train_counts, paired_scene_control=paired_audit,
                      epochs_completed=completed_epochs, best_epoch=best_epoch, step=step,
                      best_quick_val_aIoU=best_score, initial_quick_validation=initial_result,
                      final_full_validation=final, test_used=False,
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

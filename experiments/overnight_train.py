"""전체 LASO·공간 decoder·형상 증강의 검증 기반 비교."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from espresso.data import LASO
from espresso.metrics import bce_dice_loss, batch_metrics, summarize
from .overnight_cache import check_gpu, feature_cache, load_base
from .run_pilot import ROOT, build_scene_cache, dump, install_text_cache
from .scene_data import LASOSceneDataset
from .scene_metrics import sample_metrics, summarize_records
from .train_scene import target_anchor_loss


@dataclass(frozen=True)
class Run:
    name: str
    architecture: str = "base"
    epochs: int = 12
    seed: int = 0
    lr: float = 1e-4
    scene_weight: float = 1.
    teacher_weight: float = 0.5
    gt_weight: float = 1.
    anchor: float = 1.
    augment: bool = False


SCREEN = [
    Run("full_laso_gt", scene_weight=0, teacher_weight=0, anchor=0),
    Run("joint_gt", teacher_weight=0, anchor=0),
    Run("joint_distill"),
    Run("full_replay_distill", gt_weight=0, teacher_weight=1.),
    Run("rotation_scale_aug", augment=True),
    Run("fine_coarse", architecture="fine_coarse"),
    Run("coarse_only", architecture="coarse_only"),
    Run("local_partfield", architecture="local"),
    Run("radial_partfield", architecture="radial_local"),
    Run("radial_position", architecture="radial"),
    Run("fine_coarse_aug", architecture="fine_coarse", augment=True),
    Run("local_aug", architecture="local", augment=True),
    Run("fine_coarse_local", architecture="fine_coarse_local"),
]
VAL_SINGLE = ("clean", "rotate_z90", "rotate_x90", "anisotropic_xz")
TEST_SINGLE = (*VAL_SINGLE, "uniform_scale_0.5", "uniform_scale_2")
AUG_SINGLE = ("clean", "rotate_z_m45", "rotate_z45", "rotate_x45", "rotate_x_m45", "anisotropic_train")
TRAIN_SCENE_TRANSFORMS = ("object_scale_train", "object_rotate_z_train")
VAL_SCENE = ("clean", "object_scale", "object_rotate_z")
TEST_SCENE = (*VAL_SCENE, "rotate_z90", "anisotropic_xz", "uniform_scale_2", "combined")


class Deadline(Exception):
    """기한에 도달한 실험을 완료한 epoch까지 보존한다."""


def atomic_json(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    dump(temp, payload)
    temp.replace(path)


def log_stage(out, stage, **fields):
    data = {"at": datetime.now().astimezone().isoformat(), "stage": stage, **fields}
    atomic_json(out / "status.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)


class RadialPosition(nn.Module):
    """기존 Fourier 위치에 회전 독립적인 거리 표현을 더한다."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.radial = copy.deepcopy(original)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, xyz):
        centered = xyz.float() - xyz.float().mean(dim=1, keepdim=True)
        distance = centered.norm(dim=-1, keepdim=True)
        radius = distance.amax(dim=1, keepdim=True).clamp_min(1e-6)
        rms = distance.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        radial = torch.cat((distance / radius, distance / (2 * rms), rms.expand_as(distance)), dim=-1)
        return self.original(xyz) + self.gate.tanh() * self.radial(radial)


class LocalEspresso(nn.Module):
    def __init__(self, decoder, kind="knn"):
        super().__init__()
        from .local_field import LocalFieldAdapter
        self.decoder = decoder
        self.local = LocalFieldAdapter(kind=kind)

    def forward(self, xyz, texts, obj_index=None, point_feat=None):
        if point_feat is None:
            point_feat = self.decoder.vision(xyz)
        return self.decoder(xyz, texts, obj_index=obj_index, point_feat=self.local(xyz, point_feat))


def make_model(base, architecture):
    if architecture.startswith(("fine_coarse", "coarse_only")):
        from .spatial_attention import build_spatial_model
        core = build_spatial_model(base, kind=architecture.removesuffix("_local"))
    else:
        core = copy.deepcopy(base, {id(base.vision): base.vision, id(base.text): base.text})
    if architecture == "radial":
        core.pos = RadialPosition(core.pos)
    model = LocalEspresso(core, kind="radial" if architecture == "radial_local" else "knn") \
        if architecture.endswith("local") else core
    for name, value in model.named_parameters():
        value.requires_grad_(not name.startswith(("vision.", "text.", "decoder.vision.", "decoder.text.")))
    return model.cuda()


def decoder_state(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if not name.startswith(("vision.", "text.", "decoder.vision.", "decoder.text."))}


def load_selection(base, record):
    model = make_model(base, record["architecture"])
    model.load_state_dict(torch.load(record["checkpoint"], map_location="cpu", weights_only=True)["model"],
                          strict=False)
    return model.eval()


def transform_array(xyz, condition):
    if condition == "clean":
        return xyz
    from .geometry_robustness import transform_points
    return np.stack([transform_points(cloud, condition) for cloud in xyz])


class SingleData:
    def __init__(self, dataset):
        self.dataset = dataset
        self.xyz = np.stack([dataset.shape_points(sid).numpy() for sid in dataset.shape_ids])
        self.gt = np.stack([np.asarray(row["mask"], dtype=np.float32) for row in dataset.anno])
        self.ids = np.array([dataset.shape_index[str(row["shape_id"])] for row in dataset.anno])
        self.texts = list(dataset.texts) if hasattr(dataset, "texts") else [
            dataset.question(row["class"], row["affordance"]) for row in dataset.anno
        ]
        self.arrays = {}
        self.teachers = {}

    def prepare(self, model, out, conditions):
        for geometry in conditions:
            if geometry in self.arrays:
                continue
            xyz = transform_array(self.xyz, geometry)
            feature = feature_cache(model, self.dataset, out / "features", geometry)
            self.arrays[geometry] = xyz, feature

    def batch(self, indices, geometry):
        xyz, feat = self.arrays[geometry]
        shape_indices = self.ids[indices]
        return (torch.from_numpy(xyz[shape_indices]).cuda(),
                [self.texts[i] for i in indices],
                torch.from_numpy(feat[shape_indices]).cuda().float(),
                torch.from_numpy(self.gt[indices]).cuda())


@torch.no_grad()
def predict_single(model, source, condition, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(source.ids), batch_size):
        indices = np.arange(start, min(start + batch_size, len(source.ids)))
        xyz, texts, feat, _ = source.batch(indices, condition)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(xyz, texts, point_feat=feat).sigmoid().cpu().numpy()
        predictions.append(prediction)
    return np.concatenate(predictions)


@torch.no_grad()
def make_teacher(base, train, out, batch):
    path = out / "single_teacher.npy"
    meta = path.with_suffix(".json")
    sha = hashlib.sha256("\n".join(train.texts).encode()).hexdigest()
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("text_sha256") == sha:
        return np.load(path, mmap_mode="r")
    probs = predict_single(base, train, "clean", batch).astype(np.float16)
    np.save(path, probs)
    atomic_json(meta, {"text_sha256": sha, "n_pairs": len(train.ids)})
    return np.load(path, mmap_mode="r")


def scene_batch(cache, indices):
    idx = torch.from_numpy(indices)
    return (cache["xyz"][idx].cuda(),
            [cache["texts"][i] for i in indices],
            cache["features"][idx].cuda().float(),
            cache["gt"][idx].cuda(),
            cache["target_mask"][idx].cuda(),
            cache["teacher"][idx].cuda())


@torch.no_grad()
def scene_predictions(model, cache, batch_size=24):
    model.eval()
    results = []
    for start in range(0, len(cache["texts"]), batch_size):
        indices = np.arange(start, min(start + batch_size, len(cache["texts"])))
        xyz, texts, feat, *_ = scene_batch(cache, indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            results.append(model(xyz, texts, point_feat=feat).sigmoid().cpu().numpy())
    return np.concatenate(results)


def scene_metrics(predictions, cache):
    rows = [sample_metrics(prediction, row["heatmap"], row["object_index"], row["target_mask"])
            for prediction, row in zip(predictions, cache["items"], strict=True)]
    return summarize_records(rows, group_keys=())[0]


@torch.no_grad()
def evaluate(model, single, scenes, single_keys, scene_keys, batch, out=None):
    results = {"single": {}, "scene": {}}
    for condition in single_keys:
        p = predict_single(model, single, condition, batch)
        results["single"][condition] = summarize(batch_metrics(p, single.gt))
        if out is not None:
            np.save(out / f"single_{condition}.npy", p)
    for condition in scene_keys:
        p = scene_predictions(model, scenes[condition])
        results["scene"][condition] = scene_metrics(p, scenes[condition])
        if out is not None:
            np.save(out / f"scene_{condition}.npy", p)
    return results


def score(metrics, baseline):
    s = metrics["single"]
    v = metrics["scene"]
    clean = s["clean"]["aIoU"]
    retention = clean >= baseline["single"]["clean"]["aIoU"] - 1
    scene_gain = np.mean([100 * (v[k]["scene_aiou"] - baseline["scene"][k]["scene_aiou"]) for k in VAL_SCENE])
    robust_gain = np.mean([s[k]["aIoU"] - baseline["single"][k]["aIoU"] for k in VAL_SINGLE[1:]])
    return {"eligible": bool(retention), "objective": float(0.65 * scene_gain + 0.35 * robust_gain),
            "scene_aiou_gain_pp": float(scene_gain), "robust_single_aiou_gain_pp": float(robust_gain),
            "clean_single_aiou": clean}


class SceneView:
    def __init__(self, source, geometry):
        self.source, self.geometry = source, geometry
        self.n_points = source.n_points

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        item = self.source[i]
        if self.geometry != "clean":
            from .geometry_robustness import transform_scene
            if self.geometry.endswith("_train"):
                item = transform_scene(item, self.geometry.removesuffix("_train"), seed=20261204,
                                       object_scale_range=(0.85, 1.15), object_angles=(-60, -30, 30, 60))
            else:
                item = transform_scene(item, self.geometry)
        return item


def scenes_for(base, dataset, keys, root, split):
    prepared = {}
    for key in keys:
        name = f"{split}_{key}"
        fp = root / f"cache/{name}.pt"
        prepared[key] = (torch.load(fp, weights_only=False, map_location="cpu") if fp.is_file() else
                         build_scene_cache(base, SceneView(dataset, key), 8, root, name))
    return prepared


def train_run(spec, out, base, train, val, train_scenes, val_scenes, baseline, batch_size, stop):
    run = out / "methods" / f"{spec.name}_s{spec.seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "done.json").exists():
        return json.loads((run / "done.json").read_text())
    atomic_json(run / "config.json", asdict(spec) | {"batch": batch_size, "train_pairs": len(train.ids)})
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    scene_rng = np.random.default_rng(spec.seed + 20261202)
    geom_rng = np.random.default_rng(spec.seed + 903)
    model = make_model(base, spec.architecture)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=1e-3)
    best_file = run / "best.json"
    best = None
    start_epoch = 1
    if (run / "latest.pt").exists():
        saved = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=False)
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state, scene_rng.bit_generator.state, geom_rng.bit_generator.state = saved["rng"]
        start_epoch = saved["epoch"] + 1
        best = json.loads(best_file.read_text()) if best_file.exists() else None
        if start_epoch > spec.epochs:
            if best is None:
                raise RuntimeError(f"missing best validation record: {run}")
            atomic_json(run / "done.json", best)
            return best
    completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, spec.epochs + 1):
        if time.time() >= stop:
            break
        model.train()
        base.vision.eval()
        base.text.eval()
        n_seen = 0
        losses = []
        order = rng.permutation(len(train.ids))
        for start in range(0, len(order), batch_size):
            if time.time() >= stop:
                return best
            indices = order[start:start + batch_size]
            geometry = "clean"
            if spec.augment:
                geometry = geom_rng.choice(AUG_SINGLE, p=[.50, .10, .10, .10, .10, .10]).item()
            xyz, texts, feat, gt = train.batch(indices, geometry)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xyz, texts, point_feat=feat)
            loss = pred.sum() * 0
            if spec.gt_weight:
                loss = loss + spec.gt_weight * bce_dice_loss(pred.float(), gt)[0]
            if spec.teacher_weight:
                soft = torch.from_numpy(np.asarray(train.teachers["clean"][indices])).cuda().float()
                loss = loss + spec.teacher_weight * F.binary_cross_entropy_with_logits(pred.float(), soft)
            loss.backward()
            if spec.scene_weight:
                scene_key = geom_rng.choice(list(train_scenes)).item() if spec.augment and geom_rng.random() < 0.40 else "clean"
                cache = train_scenes[scene_key]
                sidx = scene_rng.choice(len(cache["texts"]), size=16, replace=False)
                sx, sq, sf, sy, target, anchor_teacher = scene_batch(cache, sidx)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sp = model(sx, sq, point_feat=sf).float()
                scene_loss = bce_dice_loss(sp, sy)[0]
                if spec.anchor:
                    scene_loss = scene_loss + spec.anchor * target_anchor_loss(sp.sigmoid(), anchor_teacher, target)
                (spec.scene_weight * scene_loss).backward()
                loss = loss.detach() + spec.scene_weight * scene_loss.detach()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"nonfinite loss: {spec.name} epoch {epoch}")
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            progress = ((epoch - 1) + start / len(order)) / spec.epochs
            opt.param_groups[0]["lr"] = spec.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)
            opt.step()
            n_seen += len(indices)
            losses.append(loss.item())
        if n_seen != len(train.ids):
            raise AssertionError("full train did not cover each pair")
        metrics = evaluate(model, val, val_scenes, VAL_SINGLE, VAL_SCENE, 48)
        quality = score(metrics, baseline)
        selected = best is None or (quality["eligible"], quality["objective"]) > (
            best["eligible"], best["objective"])
        row = {"method": spec.name, "seed": spec.seed, "architecture": spec.architecture,
               "epoch": epoch, "train_pairs_seen": n_seen, "mean_loss": float(np.mean(losses)),
               **quality, "validation": metrics, "checkpoint": str(run / "best.pt")}
        if selected:
            save_checkpoint(run / "best.pt", {"model": decoder_state(model)})
            atomic_json(best_file, row)
            best = row
        save_checkpoint(run / "latest.pt", {"model": decoder_state(model), "optimizer": opt.state_dict(),
                        "epoch": epoch, "rng": [g.bit_generator.state for g in (rng, scene_rng, geom_rng)]})
        with (run / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        log_stage(out, "epoch", method=spec.name, epoch=epoch, epochs=spec.epochs, seed=spec.seed,
                  seen_pairs=n_seen, eligible=quality["eligible"], objective=quality["objective"],
                  single_aiou=quality["clean_single_aiou"], selected=selected)
        completed_epoch = epoch
    if best is not None and completed_epoch == spec.epochs:
        atomic_json(run / "done.json", best)
    return best


def ranked(rows):
    return sorted(rows, key=lambda x: (x["eligible"], x["objective"]), reverse=True)


def final_test(base, test, test_scenes, rows, out, deadline):
    ordered = ranked(rows)
    diverse = {}
    for row in ordered:
        diverse.setdefault(row["architecture"], row)
    selected = list(diverse.values())[:8]
    selected += [row for row in ordered if row not in selected][:8 - len(selected)]
    previous = ROOT / "runs/alternatives_20261202_clean/replay_distill_seed2/selected.pt"
    reference = {"method": "previous_replay_distill", "architecture": "base", "seed": 2,
                 "checkpoint": str(previous), "reference": "earlier validation-selected decoder"}
    compare = [None] + ([reference] if previous.is_file() else []) + selected
    atomic_json(out / "locked_test_selection.json", compare)
    results = []
    for row in compare:
        if time.time() >= deadline:
            break
        label = "original" if row is None else f"{row['method']}_s{row['seed']}"
        directory = out / "test" / label
        directory.mkdir(parents=True, exist_ok=True)
        model = base if row is None else load_selection(base, row)
        data = evaluate(model, test, test_scenes, TEST_SINGLE, TEST_SCENE, 48, directory)
        results.append({"method": label, "metrics": data, "selection": row})
        atomic_json(directory / "metrics.json", data)
        atomic_json(out / "test_results.json", results)
        log_stage(out, "tested", method=label, single_clean=data["single"]["clean"]["aIoU"],
                  scene_clean=data["scene"]["clean"]["scene_aiou"])
    return results, len(compare)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/architecture_overnight")
    parser.add_argument("--deadline", default="2026-12-03T10:21:00+09:00")
    parser.add_argument("--screen-epochs", type=int, default=12)
    parser.add_argument("--bootstrap-only", action="store_true")
    args = parser.parse_args()
    check_gpu()
    torch.manual_seed(20261202)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    if deadline <= time.time():
        raise SystemExit("정해진 종료 시각이 지났습니다.")
    log_stage(out, "prepare", deadline=args.deadline)
    from .full_laso import FullLASOTrain
    data_root = ROOT / "data/LASO_dataset"
    official = {"train": FullLASOTrain(data_root, seed=20261202)}
    official.update({split: LASO(str(data_root), split, "seen") for split in ("val", "test")})
    for ds in official.values():
        ds.cache_data_root = str(data_root)
    if tuple(len(official[k]) for k in ("train", "val", "test")) != (16120, 1215, 2416):
        raise ValueError("original LASO counts differ")
    single = {split: SingleData(ds) for split, ds in official.items()}
    log_stage(out, "data", pairs={key: len(ds) for key, ds in official.items()},
              objects={key: len(ds.shape_ids) for key, ds in official.items()})
    prior = ROOT / "runs/pilot_20261202"
    previous_scene_tests = [prior / "manifests/test_scenes.json",
                            ROOT / "runs/alternatives_20261202_clean/manifests/new_test_scenes.json"]
    excluded = {str(sid) for fp in previous_scene_tests for row in json.loads(fp.read_text()) for sid in row["object_ids"]}
    sources = {
        "train": LASOSceneDataset(data_root, split="train", n_scenes=2048, seed=20261205,
                                  target_mode="mixed", negative_policy="class_constraint"),
        "val": LASOSceneDataset(data_root, split="val", n_scenes=256, seed=20261205,
                                target_mode="mixed", negative_policy="class_constraint"),
        "test": LASOSceneDataset(data_root, split="test", n_scenes=512, seed=20261205,
            target_mode="mixed", negative_policy="class_constraint", exclude_object_ids=excluded),
    }
    sources_to_hash = [Path(__file__), *[Path(__file__).with_name(name) for name in (
        "overnight_cache.py", "full_laso.py", "geometry_robustness.py", "spatial_attention.py", "local_field.py")]]
    atomic_json(out / "protocol.json", {"deadline": args.deadline, "train_pairs": 16120,
                "scene_counts": {name: len(ds) for name, ds in sources.items()},
                "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources_to_hash},
                "test_excluded_previous_scene_source_ids": sorted(excluded),
                "validation_primary": "0.65 × 평균 장면 aIoU 변화 + 0.35 × 평균 변형 LASO aIoU 변화",
                "retention": "공식 LASO val aIoU >= 원본 모델 공식 val aIoU −1%p",
                "augmentation_single": list(AUG_SINGLE),
                "augmentation_scene": list(TRAIN_SCENE_TRANSFORMS),
                "screen": [asdict(replace(spec, epochs=args.screen_epochs)) for spec in SCREEN]})
    base = load_base()
    base.requires_grad_(False)
    texts = {text for data in single.values() for text in data.texts}
    texts.update(source[i]["text"] for source in sources.values() for i in range(len(source)))
    install_text_cache(base, texts)
    single["train"].prepare(base, out, ("clean",))
    single["train"].teachers["clean"] = make_teacher(base, single["train"], out, 64)
    single["val"].prepare(base, out, VAL_SINGLE)
    val_scenes = scenes_for(base, sources["val"], VAL_SCENE, out, "val")
    baseline = evaluate(base, single["val"], val_scenes, VAL_SINGLE, VAL_SCENE, 48)
    atomic_json(out / "baseline_val.json", baseline)
    train_scenes = scenes_for(base, sources["train"], ("clean",), out, "train")
    if args.bootstrap_only:
        spec = Run("full_train_smoke", epochs=1)
        train_run(spec, out, base, single["train"], single["val"], train_scenes, val_scenes, baseline,
                  32, deadline)
        return
    tune_stop = deadline - 1200
    rows = []
    for original in SCREEN:
        if time.time() >= tune_stop:
            break
        spec = replace(original, epochs=args.screen_epochs)
        if spec.augment:
            single["train"].prepare(base, out, AUG_SINGLE)
            if TRAIN_SCENE_TRANSFORMS[0] not in train_scenes:
                train_scenes.update(scenes_for(base, sources["train"], TRAIN_SCENE_TRANSFORMS, out, "train"))
        try:
            row = train_run(spec, out, base, single["train"], single["val"], train_scenes, val_scenes,
                            baseline, 32, tune_stop)
            if row:
                rows.append(row)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            atomic_json(out / f"error_{spec.name}.json", {"type": type(exc).__name__, "message": str(exc)})
            print(f"method failed {spec.name}: {exc}", flush=True)
            torch.cuda.empty_cache()
        atomic_json(out / "validation_ranking.json", ranked(rows))

    # 동일 validation에서 PCA 좌표 추정과 여러 방향 평균을 별도로 비교한다.
    inference_path = out / "val_inference_robustness.json"
    inference_module = Path(__file__).with_name("overnight_inference.py")
    if inference_module.is_file() and not inference_path.is_file() and time.time() < tune_stop - 900:
        log_stage(out, "geometry_inference_validation")
        try:
            result = subprocess.run([sys.executable, "-m", "experiments.overnight_inference",
                                     "--run", str(out), "--split", "val", "--deadline", args.deadline],
                                    check=False, timeout=720)
            if result.returncode:
                atomic_json(out / "error_geometry_inference.json", {"returncode": result.returncode})
        except subprocess.TimeoutExpired:
            atomic_json(out / "error_geometry_inference.json", {"timeout_seconds": 720})

    # 검증 순위에 따라 독립 seed 재실행 및 긴 학습을 하며 최종 평가는 보류한다.
    screen_by_name = {spec.name: spec for spec in SCREEN}
    winners = [row for row in ranked(rows) if row["eligible"]][:4] or ranked(rows)[:2]
    trials = [
        (seed, epochs, lr_factor, row["method"])
        for seed, epochs, lr_factor in [(1, 24, 1.), (2, 24, 1.), (0, 40, .5), (3, 40, 1.),
                                         (4, 56, .5), (5, 64, .3), (6, 72, .5), (7, 88, .3)]
        for row in winners
    ]
    for seed, epochs, factor, name in trials:
        if time.time() >= tune_stop:
            break
        template = screen_by_name[name]
        spec = replace(template, name=f"{name}_e{epochs}", seed=seed, epochs=epochs, lr=template.lr * factor)
        try:
            row = train_run(spec, out, base, single["train"], single["val"], train_scenes, val_scenes,
                            baseline, 32, tune_stop)
            if row:
                rows.append(row)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            atomic_json(out / f"error_{spec.name}_s{seed}.json", {"type": type(exc).__name__, "message": str(exc)})
            print(f"method failed {spec.name}: {exc}", flush=True)
            torch.cuda.empty_cache()
        atomic_json(out / "validation_ranking.json", ranked(rows))
    log_stage(out, "test_prep", selections=len(rows))
    single["test"].prepare(base, out, TEST_SINGLE)
    test_scenes = scenes_for(base, sources["test"], TEST_SCENE, out, "test")
    tested, expected = final_test(base, single["test"], test_scenes, rows, out, deadline)
    atomic_json(out / "completed.json", {"n_validation_runs": len(rows), "n_tested": len(tested),
                "n_expected_tests": expected, "status": "complete" if len(tested) == expected else "time_limit",
                "finished_at": datetime.now().astimezone().isoformat(), "deadline": args.deadline})
    log_stage(out, "complete" if len(tested) == expected else "time_limit", n_tested=len(tested), expected=expected)


if __name__ == "__main__":
    main()

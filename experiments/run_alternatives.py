"""동일 장면에서 단일 물체 성능 유지 전략을 비교한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from espresso.data import LASO
from espresso.metrics import bce_dice_loss
from espresso.model import load_espresso

from .alternative_split import build_alternative_test
from .residual_adapter import SceneResidualAdapter
from .retention_replay import select_replay_data
from .run_pilot import (
    GPU_UUID, ROOT, build_laso_cache, build_scene_cache, dump, evaluate_laso,
    evaluate_scene, install_text_cache, status,
)
from .scene_metrics import summarize_records
from .train_scene import _batch, target_anchor_loss, validate


TRAINED_METHODS = {
    "replay_gt": {"replay": "gt", "anchor": 0.0, "lr": 1e-4},
    "replay_anchor": {"replay": "gt", "anchor": 1.0, "lr": 1e-4},
    "replay_distill": {"replay": "distill", "anchor": 1.0, "lr": 1e-4},
    "scene_residual": {"replay": None, "anchor": 0.0, "lr": 1e-3},
}
OLD_METHODS = ("B1", "M1")
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def decoder_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith(("vision.", "text."))}


def adapter_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith("base.")}


def restore(model, state):
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint keys: {result.unexpected_keys}")


def freeze_encoders(model, decoder_trainable):
    model.requires_grad_(decoder_trainable)
    model.vision.requires_grad_(False).eval()
    model.text.requires_grad_(False).eval()


def evaluate_single(model, dataset, features):
    result = evaluate_laso(model, dataset, features)
    result["protocol"] = f"official LASO {dataset.split} split, frozen cached PartField"
    return result


def mix_decoder(initial, trained, fraction):
    if initial.keys() != trained.keys():
        raise ValueError("Checkpoint tensors differ")
    return {key: initial[key].lerp(trained[key], fraction) for key in initial}


def choose_candidate(candidates, minimum):
    """보존 기준을 만족한 checkpoint끼리 장면 aIoU로 비교한다."""
    eligible = [candidate for candidate in candidates if candidate["laso"]["aIoU"] >= minimum]
    pool = eligible or candidates
    return max(pool, key=lambda candidate: (candidate["scene"]["scene_aiou"],
                                            candidate["laso"]["aIoU"])), bool(eligible)


@torch.no_grad()
def prepare_replay(model, dataset, features, batch_size):
    rows = [dataset[i] for i in range(len(dataset))]
    xyz = torch.stack([row["xyz"] for row in rows])
    gt = torch.stack([row["heatmap"] for row in rows])
    texts = [row["text"] for row in rows]
    shape_index = torch.tensor([row["shape_idx"] for row in rows])
    point_features = features.index_select(0, shape_index)
    teacher = []
    for start in range(0, len(rows), batch_size):
        batch = slice(start, start + batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xyz[batch].cuda(), texts[batch], point_feat=point_features[batch].float().cuda())
        teacher.append(logits.sigmoid().cpu())
    return {"xyz": xyz, "gt": gt, "texts": texts, "features": point_features,
            "teacher": torch.cat(teacher), "target_mask": torch.ones_like(gt, dtype=torch.bool)}


def train_method(base, initial, scene, scene_val, replay, laso_val, laso_val_features,
                 method, seed, steps, batch_size, retention_min, directory):
    config = TRAINED_METHODS[method]
    restore(base, initial)
    torch.manual_seed(seed)
    freeze_encoders(base, decoder_trainable=True)
    use_adapter = method == "scene_residual"
    model = SceneResidualAdapter(base).cuda() if use_adapter else base
    get_state = adapter_state if use_adapter else decoder_state
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=1e-3)
    scene_rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed + 14531)
    candidates = []
    directory.mkdir(parents=True, exist_ok=True)
    dump(directory / "args.json", dict(config, seed=seed, steps=steps, batch_size=batch_size,
                                       validation_min_laso_aiou=retention_min,
                                       trainable_parameters=sum(p.numel() for p in params)))
    device = torch.device("cuda")
    with (directory / "history.jsonl").open("w") as history:
        for step in range(1, steps + 1):
            model.train()
            base.vision.eval()
            base.text.eval()
            progress = max(0.0, (step - 20) / max(steps - 20, 1))
            optimizer.param_groups[0]["lr"] = config["lr"] * min(1.0, step / 20) * (
                0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2
            )
            idx = scene_rng.choice(len(scene["texts"]), size=batch_size, replace=False)
            batch = _batch(scene, idx, device, with_teacher=config["anchor"] > 0)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch["xyz"], batch["texts"], point_feat=batch["features"])
            scene_loss, _, _ = bce_dice_loss(logits.float(), batch["gt"].float())
            anchor_loss = scene_loss.new_zeros(())
            if config["anchor"]:
                anchor_loss = target_anchor_loss(logits.float().sigmoid(), batch["teacher"], batch["target_mask"])
            replay_loss = scene_loss.new_zeros(())
            if config["replay"]:
                ridx = replay_rng.choice(len(replay["texts"]), size=batch_size, replace=False)
                single = _batch(replay, ridx, device, with_teacher=config["replay"] == "distill")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    single_logits = base(single["xyz"], single["texts"], point_feat=single["features"])
                if config["replay"] == "gt":
                    replay_loss, _, _ = bce_dice_loss(single_logits.float(), single["gt"].float())
                else:
                    replay_loss = F.binary_cross_entropy_with_logits(single_logits.float(), single["teacher"])
            loss = scene_loss + config["anchor"] * anchor_loss + replay_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss in {method} seed {seed} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            row = {"step": step, "loss": loss.detach().item(), "scene_loss": scene_loss.detach().item(),
                   "anchor_loss": anchor_loss.detach().item(), "replay_loss": replay_loss.detach().item()}
            if step in {50, 100, 200, steps}:
                candidate = {"step": step, "scene": validate(model, scene_val, batch_size),
                             "laso": evaluate_single(base, laso_val, laso_val_features),
                             "state": get_state(model)}
                candidates.append(candidate)
                row["validation"] = {key: value for key, value in candidate.items() if key != "state"}
                print(f"{method} seed={seed} step={step} scene aIoU={candidate['scene']['scene_aiou']:.4f} "
                      f"LASO aIoU={candidate['laso']['aIoU']:.4f}", flush=True)
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
    chosen, eligible = choose_candidate(candidates, retention_min)
    checkpoint = directory / "selected.pt"
    torch.save({"model": chosen["state"], "adapter": use_adapter}, checkpoint)
    result = {key: value for key, value in chosen.items() if key != "state"}
    result.update(method=method, seed=seed, validation_eligible=eligible,
                  checkpoint=str(checkpoint), adapter=use_adapter)
    dump(directory / "selected.json", result)
    return result


def load_candidate(model, initial, row):
    restore(model, initial)
    freeze_encoders(model, decoder_trainable=False)
    if row["checkpoint"] is None:
        return model
    artifact = torch.load(row["checkpoint"], weights_only=True, map_location="cpu")
    if row["adapter"]:
        wrapper = SceneResidualAdapter(model).cuda()
        restore(wrapper, artifact["model"])
        return wrapper
    restore(model, artifact["model"])
    return model


def interpolation(base, initial, choices, scene_val, laso_val, laso_features, minimum, directory):
    possible = []
    directory.mkdir(parents=True, exist_ok=True)
    for previous in choices:
        trained = torch.load(previous["checkpoint"], weights_only=True, map_location="cpu")["model"]
        for fraction in FRACTIONS:
            state = mix_decoder(initial, trained, fraction)
            restore(base, state)
            possible.append({"parent": previous["method"], "fraction": fraction, "state": state,
                             "scene": validate(base, scene_val),
                             "laso": evaluate_single(base, laso_val, laso_features)})
    chosen, eligible = choose_candidate(possible, minimum)
    checkpoint = directory / "selected.pt"
    torch.save({"model": chosen["state"]}, checkpoint)
    dump(directory / "grid.json", [{k: v for k, v in row.items() if k != "state"} for row in possible])
    result = {key: value for key, value in chosen.items() if key != "state"}
    result.update(method="interpolate", seed=choices[0]["seed"], validation_eligible=eligible,
                  checkpoint=str(checkpoint), adapter=False)
    dump(directory / "selected.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/alternatives_20261202")
    parser.add_argument("--prior-run", default="runs/pilot_20261202")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--replay-size", type=int, default=768)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID or torch.cuda.device_count() != 1:
        raise RuntimeError("물리 GPU 2번만 노출된 환경에서 실행해야 합니다.")
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or args.replay_size < 16:
        parser.error("양수 step, 서로 다른 seed, 16개 이상의 replay 예제가 필요합니다.")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    prior = ROOT / args.prior_run
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    data_root = ROOT / "data/LASO_dataset"
    val = LASO(str(data_root), "val", "seen")
    test = LASO(str(data_root), "test", "seen")
    replay_data = select_replay_data(data_root, limit=args.replay_size)
    new_test, split_audit = build_alternative_test(data_root, prior)
    dump(out / "split_audit.json", split_audit)
    dump(out / "replay_audit.json", replay_data.replay_audit)
    caches = {split: torch.load(prior / f"cache/{split}.pt", weights_only=False, map_location="cpu")
              for split in ("train", "val")}
    sources = ("run_alternatives.py", "alternative_split.py", "retention_replay.py", "scene_data.py",
               "residual_adapter.py", "train_scene.py", "run_pilot.py", "scene_metrics.py")
    source_hashes = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                     for name in sources}
    dump(out / "config.json", vars(args) | {"gpu_uuid": GPU_UUID, "methods": TRAINED_METHODS,
         "batch_size": 16, "replay_weight": 1.0, "interpolation_fractions": FRACTIONS,
         "source_sha256": source_hashes,
         "validation_steps": [step for step in sorted({50, 100, 200, args.steps}) if step <= args.steps],
         "selection": "maximize scene validation aIoU with LASO validation loss at most 1 percentage point; "
                      "log eligibility separately if only unconstrained selection is possible", "assets": assets})
    status(out, "load_model")
    weights = assets["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    partfield = assets["partfield"]["files"]["model_objaverse.ckpt"]
    base = load_espresso(weights, partfield).cuda().eval()
    initial = decoder_state(base)
    texts = [text for cache in caches.values() for text in cache["texts"]]
    texts += [new_test[i]["text"] for i in range(len(new_test))]
    texts += [ds.question(row["class"], row["affordance"]) for ds in (val, test, replay_data) for row in ds.anno]
    install_text_cache(base, texts)
    val_features = build_laso_cache(base, val, 8, out, "val")
    baseline_val = evaluate_single(base, val, val_features)
    minimum = baseline_val["aIoU"] - 1.0
    scene_val = caches["val"]
    selections = [{"method": "B0", "seed": None, "scene": validate(base, scene_val), "laso": baseline_val,
                   "validation_eligible": True, "checkpoint": None, "adapter": False}]
    features = build_laso_cache(base, replay_data, 8, out, "replay_train")
    replay = prepare_replay(base, replay_data, features, 32)
    del features
    for seed in args.seeds:
        old = []
        for method in OLD_METHODS:
            path = prior / f"{method}_seed{seed}/best.pt"
            restore(base, torch.load(path, weights_only=True, map_location="cpu")["model"])
            single = evaluate_single(base, val, val_features)
            old.append({"method": method, "seed": seed, "scene": validate(base, scene_val), "laso": single,
                        "validation_eligible": single["aIoU"] >= minimum, "checkpoint": str(path), "adapter": False})
        selections.extend(old)
        selections.append(interpolation(base, initial, old, scene_val, val, val_features, minimum,
                                       out / f"interpolate_seed{seed}"))
        for method in TRAINED_METHODS:
            status(out, "train", method=method, seed=seed)
            selections.append(train_method(base, initial, caches["train"], scene_val, replay, val, val_features,
                                           method, seed, args.steps, 16, minimum, out / f"{method}_seed{seed}"))
        dump(out / "validation_progress.json", selections)

    # 예측을 열기 전에 모든 방법의 checkpoint와 우선 후보를 고정한다.
    eligible_methods = []
    for method in ("interpolate", *TRAINED_METHODS):
        rows = [row for row in selections if row["method"] == method]
        if all(row["validation_eligible"] for row in rows):
            eligible_methods.append((method, float(np.mean([row["scene"]["scene_aiou"] for row in rows]))))
    eligible_methods.sort(key=lambda row: row[1], reverse=True)
    dump(out / "locked_selection.json", {"val_laso_min_aiou": minimum,
         "validation_priority": eligible_methods, "rows": selections})
    restore(base, initial)
    base.eval()
    test_cache = build_scene_cache(base, new_test, 4, out, "new_test")
    laso_features = build_laso_cache(base, test, 8, out, "official_test")
    results = []
    for row in selections:
        method, seed = row["method"], row["seed"]
        status(out, "evaluate", method=method, seed=seed)
        model = load_candidate(base, initial, row)
        records, predictions = evaluate_scene(model, test_cache, method, seed)
        single = evaluate_single(base, test, laso_features)
        directory = out / (method if seed is None else f"{method}_seed{seed}")
        directory.mkdir(exist_ok=True)
        dump(directory / "test_records.json", records)
        np.save(directory / "test_predictions.npy", predictions)
        result = {"method": method, "seed": seed, "scene": summarize_records(records, group_keys=())[0],
                  "laso": single, "validation_eligible": row["validation_eligible"]}
        results.append(result)
        dump(out / "test_results.json", results)
    dump(out / "completed.json", {"results": len(results), "training_runs": len(args.seeds) * len(TRAINED_METHODS),
         "elapsed_seconds": time.monotonic() - start, "peak_mib": torch.cuda.max_memory_allocated() / 2**20})
    status(out, "complete", results=len(results))


if __name__ == "__main__":
    main()

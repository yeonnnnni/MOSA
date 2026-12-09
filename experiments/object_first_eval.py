"""같은 local_aug checkpoint의 장면 전체·GT 분리·예측 분리 추론."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from unittest.mock import patch
import warnings

import numpy as np
import torch
from torch import nn

from espresso import model as espresso_model
from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder, sample_triplane_feat
from partfield.model.triplane import TriplaneTransformer

from .overnight_train import LocalEspresso


ROOT = Path(__file__).resolve().parents[1]
OVERNIGHT = ROOT / "runs/architecture_overnight"
OUT = ROOT / "runs/object_first_laso"
CHECKPOINT = OVERNIGHT / "methods/local_aug_e24_s1/best.pt"
SEED = 20261206
_WORKER = None


class CPUPartField(espresso_model.PartFieldEncoder):
    """GPU 구현과 같은 가중치·정규화·연산을 쓰는 CPU 추론."""

    def __init__(self, ckpt_path):
        nn.Module.__init__(self)
        self.pvcnn = TriPlanePC2Encoder(
            espresso_model._partfield_pvcnn_cfg(), device="cpu",
            shape_min=-1, shape_length=2, use_2d_feat=False,
        )
        self.triplane_transformer = TriplaneTransformer(
            input_dim=256, transformer_dim=1024, transformer_layers=6, transformer_heads=8,
            triplane_low_res=32, triplane_high_res=128, triplane_dim=512,
        )
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        state = state.get("state_dict", state)
        self.load_state_dict({
            key: value for key, value in state.items()
            if key.startswith(("pvcnn.", "triplane_transformer."))
        })
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, xyz):
        points = self.normalize(xyz.float())
        planes = self.triplane_transformer(self.pvcnn(points, points))
        return sample_triplane_feat(planes[:, :, 64:], points)


def load_candidate(device):
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    weights = assets["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    partfield = assets["partfield"]["files"]["model_objaverse.ckpt"]
    if device == "cpu":
        with patch.object(espresso_model, "PartFieldEncoder", CPUPartField):
            base = espresso_model.load_espresso(weights, partfield)
    else:
        base = espresso_model.load_espresso(weights, partfield)
    model = LocalEspresso(base)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    missing, unexpected = model.load_state_dict(saved, strict=False)
    if unexpected or any(not key.startswith(("decoder.text.", "decoder.vision.")) for key in missing):
        raise ValueError(f"checkpoint 불일치: {missing}, {unexpected}")
    return model.to(device).requires_grad_(False).eval()


def init_worker(stage, split, out, device, threads, cache_path):
    global _WORKER
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(threads)
    warnings.filterwarnings("ignore", message="CUDA is not available or torch_xla is imported.")
    warnings.filterwarnings("ignore", message="The reduce argument of torch.scatter with Tensor src is deprecated")
    scene_cache = torch.load(cache_path, mmap=True, map_location="cpu", weights_only=False)
    predicted_instances = np.load(out / f"split_{split}.npy", mmap_mode="r") if stage == "learned" else None
    if predicted_instances is not None and predicted_instances.shape != tuple(scene_cache["xyz"].shape[:2]):
        raise ValueError("예측 인스턴스 배열이 장면 점 배열과 일치하지 않습니다.")
    splitter_report = out / "split_metrics.json"
    if predicted_instances is not None and splitter_report.is_file():
        recorded_ids = json.loads(splitter_report.read_text()).get(f"{split}_scene_ids")
        if recorded_ids is not None and recorded_ids != [item["scene_id"] for item in scene_cache["items"]]:
            raise ValueError("예측 인스턴스의 장면 순서가 입력 장면과 다릅니다.")
    model = load_candidate(device)
    text = model.decoder.text
    encode_text = text.forward
    text_cache = {}

    def cached_text(queries, text_device):
        query = queries[0]
        if query not in text_cache:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                text_cache[query] = encode_text(queries, text_device)
        return text_cache[query]

    text.forward = cached_text
    _WORKER = (scene_cache, predicted_instances, model, out, split, stage, device)


def groups(labels):
    return [np.flatnonzero(labels == label) for label in np.unique(labels) if label >= 0]


def crop_key(indices):
    return hashlib.sha256(np.ascontiguousarray(indices, dtype=np.int64).tobytes()).hexdigest()


def atomic_npz(path, **payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)


def shard_path(out, split, stage, scene_index):
    return out / f"scene_results_{split}" / f"{stage}_{scene_index:04d}.npz"


@torch.inference_mode()
def infer(scene_index):
    cache, predicted_instances, model, out, split, stage, device = _WORKER
    dest = shard_path(out, split, stage, scene_index)
    if dest.is_file():
        return scene_index
    xyz = cache["xyz"][scene_index].to(device)
    query = [cache["texts"][scene_index]]
    payload = {}
    reuse = {}
    if stage == "oracle":
        labels = cache["items"][scene_index]["object_index"]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            if "features" in cache:
                scene_features = cache["features"][scene_index:scene_index + 1].to(device, torch.float32)
            else:
                scene_features = model.decoder.vision(xyz.unsqueeze(0))
                payload["scene_features"] = scene_features[0].half().cpu().numpy()
            payload["whole"] = model(xyz.unsqueeze(0), query, point_feat=scene_features).sigmoid().cpu().numpy()[0]
        key = "gt_split"
    else:
        labels = predicted_instances[scene_index]
        with np.load(shard_path(out, split, "oracle", scene_index)) as prev:
            reuse = {str(key): prev["gt_split"] for key in prev["crop_keys"]}
        key = "learned_split"
    scores = np.zeros(len(xyz), dtype=np.float32)
    keys = []
    n_forward = 0
    for indices in groups(labels):
        if len(indices) < 2:
            continue
        key_i = crop_key(indices)
        keys.append(key_i)
        if key_i in reuse:
            scores[indices] = reuse[key_i][indices]
            continue
        cropped = xyz[torch.from_numpy(indices).to(device)].unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            scores[indices] = model(cropped, query).sigmoid().cpu().numpy()[0]
        n_forward += 1
    if not np.isfinite(scores).all() or ("whole" in payload and not np.isfinite(payload["whole"]).all()):
        raise ValueError(f"유효하지 않은 점수: {stage}/{scene_index}")
    atomic_npz(dest, **payload, **{key: scores}, crop_keys=np.array(keys, dtype="U64"), crop_forwards=n_forward)
    return scene_index


def lock_selection(cache_path, destination, n_families, device):
    if destination.exists():
        prior = json.loads(destination.read_text())
        if prior["requested_families"] != n_families:
            raise ValueError("이미 고정한 평가 가족 수가 다릅니다.")
        if "input_path" in prior and prior["input_path"] != str(cache_path.resolve()):
            raise ValueError("이미 고정한 입력 캐시와 다른 경로입니다.")
        if "device" in prior and prior["device"] != device:
            raise ValueError("이미 시작한 실행과 장치 설정이 다릅니다.")
        return prior["scene_indices"]
    cache = torch.load(cache_path, mmap=True, map_location="cpu", weights_only=False)
    by_family = {}
    for i, item in enumerate(cache["items"]):
        by_family.setdefault(item["family_id"], []).append(i)
    rng = np.random.default_rng(SEED)
    buckets = {}
    for family, ids in sorted(by_family.items()):
        buckets.setdefault(cache["items"][ids[0]]["target_mode"], []).append(family)
    if n_families is None:
        chosen = list(by_family)
    else:
        if n_families < len(buckets):
            raise ValueError("모든 정답 물체 수 조건을 포함할 수 있도록 가족 수를 늘려야 합니다.")
        chosen = []
        for names, count in zip(buckets.values(), np.array_split(np.arange(n_families), len(buckets))):
            chosen.extend(rng.choice(names, len(count), replace=False).tolist())
    indices = sorted(i for family in chosen for i in by_family[family])
    protocol = dict(
        requested_families=n_families, seed=SEED, families=sorted(chosen), scene_indices=indices,
        checkpoint=str(CHECKPOINT.relative_to(ROOT)), input_path=str(cache_path.resolve()), device=device,
        selection="GT 점수와 무관하게 정답 물체 수 조건별로 장면 가족을 추출",
        whole="장면 전체를 같은 PartField와 decoder로 추론. 입력에 저장된 장면 feature가 있으면 재사용",
        crops="각 물체의 원래 장면 점으로 PartField·local adapter·decoder를 다시 추론",
        merge="동일 질의를 모든 물체에 독립 적용, 원 장면 점 순서 복원, 미할당 점 0",
    )
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(destination)
    return indices


def assemble(indices, out, split):
    prediction = {"whole": [], "gt_split": [], "learned_split": []}
    total_forwards = 0
    for scene_index in indices:
        for stage, keys in (("oracle", ("whole", "gt_split")), ("learned", ("learned_split",))):
            with np.load(shard_path(out, split, stage, scene_index)) as shard:
                for key in keys:
                    prediction[key].append(shard[key])
                total_forwards += int(shard["crop_forwards"])
    final = out / f"predictions_{split}.npz"
    atomic_npz(final, scene_indices=indices, **{key: np.stack(values) for key, values in prediction.items()})
    print(f"{final}: {len(indices)} scenes, {total_forwards} fresh PartField crop passes", flush=True)


def export_scene_features(cache_path, indices, out, split):
    """새 장면의 원본 점과 PartField 특징을 물체 분리기에 전달한다."""
    cache = torch.load(cache_path, mmap=True, map_location="cpu", weights_only=False)
    if indices != list(range(len(cache["items"]))):
        raise ValueError("분리기에 전달할 장면과 특징을 모두 만들려면 --all로 실행해야 합니다.")
    features = []
    for index in indices:
        with np.load(shard_path(out, split, "oracle", index)) as result:
            features.append(result["scene_features"])
    cache["features"] = torch.from_numpy(np.stack(features))
    if cache["features"].shape != (*cache["xyz"].shape[:2], 448) or not torch.isfinite(cache["features"]).all():
        raise ValueError("PartField 특징 배열의 크기 또는 값이 유효하지 않습니다.")
    destination = out / f"cache/{split}_clean.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    torch.save(cache, temporary)
    temporary.replace(destination)
    print(f"{destination}: {len(indices)} scene features", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--stage", choices=("oracle", "learned", "feature-cache", "assemble"), required=True)
    parser.add_argument("--families", type=int, default=16)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--scene-cache", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.scene_cache or OVERNIGHT / f"cache/{args.split}_clean.pt"
    indices = lock_selection(cache_path,
                             args.out / f"protocol_{args.split}.json",
                             None if args.all else args.families, args.device)
    if args.stage == "assemble":
        assemble(indices, args.out, args.split)
        return
    if args.stage == "feature-cache":
        export_scene_features(cache_path, indices, args.out, args.split)
        return
    (args.out / f"scene_results_{args.split}").mkdir(exist_ok=True)
    pending = [i for i in indices if not shard_path(args.out, args.split, args.stage, i).is_file()]
    print(f"{args.split}/{args.stage}: {len(indices) - len(pending)}/{len(indices)} saved", flush=True)
    if not pending:
        return
    initargs = (args.stage, args.split, args.out, args.device, args.threads, cache_path)
    if args.workers == 1:
        init_worker(*initargs)
        for done, i in enumerate(pending, start=1):
            infer(i)
            print(f"{args.stage} {done}/{len(pending)} scene={i}", flush=True)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=init_worker, initargs=initargs) as pool:
            for done, i in enumerate(pool.map(infer, pending), start=1):
                print(f"{args.stage} {done}/{len(pending)} scene={i}", flush=True)


if __name__ == "__main__":
    main()

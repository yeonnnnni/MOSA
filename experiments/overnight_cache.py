"""전체 LASO의 고정 encoder feature를 물체 단위로 캐시한다."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from espresso.data import LASO
from espresso.model import load_espresso

from .run_pilot import GPU_UUID, ROOT, dump


def check_gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID or torch.cuda.device_count() != 1:
        raise RuntimeError("물리 GPU 2번만 보이는 환경이 필요합니다.")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True


def load_base():
    assets = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    weights = assets["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    partfield = assets["partfield"]["files"]["model_objaverse.ckpt"]
    return load_espresso(weights, partfield).cuda().eval()


def _identity(dataset, condition):
    shapes = hashlib.sha256("\n".join(dataset.shape_ids).encode()).hexdigest()
    root = Path(dataset.cache_data_root)
    objects = root / f"objects_{dataset.split}.pkl"
    manifest = ROOT / "runs/asset_manifest.json"
    return {"split": dataset.split, "condition": condition, "shapes_sha256": shapes,
            "objects_bytes": objects.stat().st_size, "objects_mtime_ns": objects.stat().st_mtime_ns,
            "assets_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}


@torch.no_grad()
def feature_cache(model, dataset, cache_root, condition="clean", batch_size=8):
    """완료된 배열만 재사용한다. 배열 인덱스는 dataset.shape_ids 순서다."""
    directory = Path(cache_root) / f"{dataset.split}_{condition}"
    directory.mkdir(parents=True, exist_ok=True)
    meta = directory / "complete.json"
    dest = directory / "features.npy"
    identity = _identity(dataset, condition)
    arrayshape = (len(dataset.shape_ids), 2048, 448)
    if meta.exists() and dest.exists():
        if json.loads(meta.read_text()) != identity:
            raise ValueError(f"cache metadata differs: {directory}")
        ready = np.load(dest, mmap_mode="r")
        if ready.shape != arrayshape or ready.dtype != np.float16:
            raise ValueError(f"cache array differs: {directory}")
        return ready
    if condition != "clean":
        from .geometry_robustness import transform_points
    temporary = directory / "features.partial.npy"
    features = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=arrayshape)
    for start in range(0, len(dataset.shape_ids), batch_size):
        ids = dataset.shape_ids[start:start + batch_size]
        xyz = torch.stack([dataset.shape_points(sid) for sid in ids]).numpy()
        if condition != "clean":
            xyz = np.stack([transform_points(points, condition) for points in xyz])
        result = model.vision(torch.from_numpy(xyz).cuda()).half().cpu().numpy()
        features[start:start + len(ids)] = result
        if start % (batch_size * 50) == 0:
            print(f"cache {dataset.split}/{condition}: {start + len(ids)}/{len(dataset.shape_ids)}", flush=True)
    features.flush()
    del features
    temporary.replace(dest)
    dump(meta, identity)
    return np.load(dest, mmap_mode="r")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/architecture_overnight/features")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--conditions", nargs="+", default=["clean"])
    args = parser.parse_args()
    check_gpu()
    model = load_base()
    root = ROOT / "data/LASO_dataset"
    for split in args.splits:
        dataset = LASO(str(root), split, "seen")
        dataset.cache_data_root = str(root)
        for condition in args.conditions:
            feature_cache(model, dataset, ROOT / args.cache, condition)


if __name__ == "__main__":
    main()

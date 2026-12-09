"""공식 PartField만으로 LASO clean feature cache를 새로 생성한다.

기본 동작은 CPU에서 계획과 개수만 확인하는 dry-run이다. 실제 생성에는
--execute와 존재하지 않는 --output-root가 필요하다. CLIP이나 기존 Espresso
checkpoint를 생성하거나 읽지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from espresso.data import LASO

ASSET_MANIFEST = ROOT / "runs/asset_manifest.json"
BATCH_SIZE = 8
SEED = 42
N_POINTS = 2048
FEATURE_DIM = 448


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="존재하지 않는 새 출력 디렉터리; 기존/부분 결과 재사용 없음")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--execute", action="store_true", help="지정한 GPU 하나에서 실제 cache 생성")
    args = parser.parse_args(argv)
    if len(set(args.splits)) != len(args.splits):
        parser.error("같은 split을 여러 번 지정할 수 없음")
    return args


def require_new_root(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"기존 또는 부분 생성 출력 root를 덮어쓰지 않음: {path}")


def cache_identity(dataset, data_root, asset_manifest=ASSET_MANIFEST):
    """train_espresso_baseline.cached_features의 identity와 같은 여섯 필드."""
    objects = Path(data_root) / f"objects_{dataset.split}.pkl"
    return dict(split=dataset.split, condition="clean",
                shapes_sha256=hashlib.sha256("\n".join(dataset.shape_ids).encode()).hexdigest(),
                objects_bytes=objects.stat().st_size, objects_mtime_ns=objects.stat().st_mtime_ns,
                assets_sha256=hashlib.sha256(Path(asset_manifest).read_bytes()).hexdigest())


def atomic_new_json(path, value):
    """새 디렉터리 안에서도 기존 완료 표시나 임시 표시의 덮어쓰기를 거부한다."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"기존 메타데이터를 덮어쓰지 않음: {path}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def write_split_cache(dataset, output_root, identity, infer):
    """정렬된 shape_ids 순서, batch 8로 쓰고 완료 표시는 가장 마지막에 만든다.

    infer는 CPU xyz tensor를 받아 (B,2048,448) float16 NumPy 배열을 반환한다.
    CPU 검증에서는 이 경계에 가짜 추론을 주입해 파일 저장 계약을 검사할 수 있다.
    """
    if not dataset.shape_ids or dataset.shape_ids != sorted(dataset.shape_ids):
        raise ValueError("cache shape_ids는 정렬된 비어 있지 않은 목록이어야 함")
    directory = Path(output_root) / f"{dataset.split}_clean"
    directory.mkdir(exist_ok=False)
    partial = directory / "features.partial.npy"
    destination = directory / "features.npy"
    shape = (len(dataset.shape_ids), N_POINTS, FEATURE_DIM)
    values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)
    try:
        for start in range(0, len(dataset.shape_ids), BATCH_SIZE):
            ids = dataset.shape_ids[start:start + BATCH_SIZE]
            xyz = torch.stack([dataset.shape_points(sid) for sid in ids])
            if tuple(xyz.shape) != (len(ids), N_POINTS, 3):
                raise ValueError(f"LASO point shape가 예상과 다름: {tuple(xyz.shape)}")
            features = np.asarray(infer(xyz))
            if features.shape != (len(ids), N_POINTS, FEATURE_DIM) or features.dtype != np.float16:
                raise ValueError(f"PartField feature shape/dtype 불일치: {features.shape}/{features.dtype}")
            if not np.isfinite(features).all():
                raise FloatingPointError("PartField cache에 유한하지 않은 feature가 있음")
            values[start:start + len(ids)] = features
            if start % (BATCH_SIZE * 50) == 0 or start + len(ids) == len(dataset.shape_ids):
                print(f"[cache] {dataset.split}: {start + len(ids)}/{len(dataset.shape_ids)} shapes", flush=True)
        values.flush()
    finally:
        # 예외가 나면 partial만 남고 features.npy/complete.json은 만들지 않는다.
        del values
    partial.replace(destination)
    atomic_new_json(directory / "complete.json", identity)
    return destination


def source_digests():
    paths = [Path(__file__).resolve(), ROOT / "espresso/espresso/model.py", ROOT / "espresso/espresso/data.py"]
    paths.extend(sorted((ROOT / "espresso/partfield").rglob("*.py")))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def main(argv=None):
    args = arguments(argv)
    require_new_root(args.output_root)
    assets = json.loads(ASSET_MANIFEST.read_text())
    # 다른 manifest 항목의 경로나 파일은 사용하지 않는다.
    weights = Path(assets["partfield"]["files"]["model_objaverse.ckpt"])
    if not weights.is_file():
        raise FileNotFoundError(f"공식 PartField 초기 가중치를 찾지 못함: {weights}")
    datasets = {split: LASO(str(args.data_root), split, "seen") for split in args.splits}
    identities = {split: cache_identity(dataset, args.data_root) for split, dataset in datasets.items()}
    plan = dict(execute=args.execute, output_root=str(args.output_root.resolve()), seed=SEED,
                batch_size=BATCH_SIZE, condition="clean", dtype="float16",
                initialization=assets["partfield"],
                splits={split: dict(pairs=len(dataset), unique_shapes=len(dataset.shape_ids),
                                    shape=[len(dataset.shape_ids), N_POINTS, FEATURE_DIM],
                                    array_data_bytes=len(dataset.shape_ids) * N_POINTS * FEATURE_DIM * 2,
                                    identity=identities[split]) for split, dataset in datasets.items()})
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if not args.execute:
        # CUDA API/모델 생성/출력 디렉터리 생성은 dry-run에서 호출하지 않는다.
        return plan
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("실제 생성에는 CUDA_VISIBLE_DEVICES로 GPU 하나를 지정해야 함")
    from espresso.model import PartFieldEncoder
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with weights.open("rb") as stream:
        weight_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    model = PartFieldEncoder(str(weights)).cuda().eval()
    # 계획 후 다른 프로세스가 같은 root를 만든 경우도 거부한다.
    require_new_root(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=False)
    provenance = dict(created_at=datetime.now(timezone.utc).isoformat(), plan=plan,
                      encoder="PartFieldEncoder", text_encoder_used=False,
                      supervision="none; shape_points만 추론하며 mask/loss/optimizer를 사용하지 않음",
                      initialization_weights_sha256=weight_sha256,
                      source_sha256=source_digests(),
                      precision=dict(encoder_autocast="bfloat16", encoder_return="float32", stored="float16",
                                     tf32_matmul=True, tf32_cudnn=True),
                      command=[sys.executable, *sys.argv],
                      environment=dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                                       numpy=np.__version__, cuda=torch.version.cuda,
                                       gpu=torch.cuda.get_device_name(0), cpu_threads=torch.get_num_threads(),
                                       variables={name: os.environ.get(name) for name in (
                                           "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CONDA_DEFAULT_ENV",
                                           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "HF_HUB_OFFLINE")}),
                      completion_contract="각 split의 features.npy와 complete.json이 모두 존재해야 완료된 cache임")
    atomic_new_json(args.output_root / "provenance.json", provenance)

    @torch.no_grad()
    def infer(xyz):
        return model(xyz.cuda(non_blocking=True)).half().cpu().numpy()

    for split, dataset in datasets.items():
        write_split_cache(dataset, args.output_root, identities[split], infer)
    print("[done] 모든 지정 split의 complete.json 저장 완료", flush=True)
    return plan


if __name__ == "__main__":
    main()

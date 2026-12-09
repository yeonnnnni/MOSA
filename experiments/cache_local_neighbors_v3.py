"""고정 좌표의 24개 이웃을 CPU에서 한 번 계산하는 독립 cache.

GT·query·PartField 가중치를 사용하지 않는다. 기본 cKDTree와 torch.topk는 거리
동률에서 선택한 점이 다를 수 있으므로 cache 알고리즘을 모든 variant에 통일한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "espresso"))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.local_field_ablation import fixed_random_indices
from espresso.data import pc_normalize


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def normalized_numpy(xyz):
    # 기존 adapter와 동일한 torch float32 연산 순서다.
    points = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32)).unsqueeze(0)
    centered = points - points.mean(dim=1, keepdim=True)
    radius = centered.square().sum(-1).mean(dim=1, keepdim=True).sqrt().unsqueeze(-1)
    return (centered / radius.clamp_min(1e-6))[0].numpy()


def compute_neighbors(xyz, mode="nearest", seed=42):
    normalized = normalized_numpy(xyz)
    n, k = len(normalized), min(24, len(normalized)-1)
    if n > np.iinfo(np.uint16).max:
        raise ValueError("현재 이웃 cache는 65,535점 이하 입력만 지원합니다.")
    if not k:
        return np.empty((n, 0), np.uint16), np.empty((n, 0), np.float32)
    if mode == "nearest":
        _, candidates = cKDTree(normalized).query(normalized, k=k+1, workers=1)
        # 동일 좌표가 많으면 self가 k+1 범위 밖일 수도 있다. self를 끝으로 보내고 k개 선택.
        self_mask = candidates == np.arange(n)[:, None]
        order = np.argsort(self_mask, axis=1, kind="stable")
        indices = np.take_along_axis(candidates, order, axis=1)[:, :k]
    elif mode == "random":
        indices = fixed_random_indices(n, k, seed)
    else:
        raise ValueError(mode)
    # 저장 거리는 float32 입력에서 실제 torch 연산으로 계산한다.
    points = torch.from_numpy(normalized)
    difference = points[torch.from_numpy(np.ascontiguousarray(indices))] - points[:, None]
    distances = difference.square().sum(-1).sqrt().numpy()
    order = np.argsort(distances, axis=1, kind="stable")
    return (np.take_along_axis(indices, order, axis=1).astype(np.uint16),
            np.take_along_axis(distances, order, axis=1).astype(np.float32))


class LocalNeighborCache:
    def __init__(self, directory, dataset=None, allow_subset=False, mode=None, view=None):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "complete.json").read_text())
        if not self.metadata.get("finished"):
            raise ValueError("완료하지 않은 이웃 cache")
        self.identity = self.metadata["identity"]
        self.mode, self.view = self.identity["mode"], self.identity["view"]
        self.index = json.loads((self.directory / "index.json").read_text())
        if _hash(self.index) != self.identity["index_sha256"]:
            raise ValueError("이웃 cache index 변경 감지")
        if mode is not None and self.identity["mode"] != mode:
            raise ValueError("이웃 cache nearest/random 모드 불일치")
        if view is not None and self.identity["view"] != view:
            raise ValueError("이웃 cache scene/single 입력 불일치")
        if dataset is not None:
            if self.identity["source_sha256"] != dataset.manifest["source_sha256"]:
                raise ValueError("이웃 cache 원본 데이터 변경 감지")
            if not allow_subset and self.identity["manifest_sha256"] != digest(dataset.manifest_path):
                raise ValueError("이웃 cache manifest 불일치")
            if self.identity["view"] == "scene":
                for gid in dataset.samples_by_geometry:
                    if gid not in self.index or self.index[gid]["geometry_sha256"] != _hash(dataset.geometries[gid]):
                        raise ValueError(f"이웃 cache geometry 불일치: {gid}")
            else:
                for sid in {str(s["target_shape_id"]) for s in dataset.samples}:
                    if sid not in self.index or self.index[sid]["geometry_sha256"] != _array_hash(dataset.objects[sid]):
                        raise ValueError(f"이웃 cache 단일 물체 불일치: {sid}")
        self.arrays = {}
        for n, shape in self.identity["shapes"].items():
            pair = []
            for name, dtype in (("indices", np.uint16), ("distances", np.float32)):
                path = self.directory / f"{name}_n{n}.npy"
                value = np.load(path, mmap_mode="r", allow_pickle=False)
                if list(value.shape) != shape or value.dtype != dtype:
                    raise ValueError("이웃 cache 배열 shape/dtype 불일치")
                key = f"{name}_n{n}"
                if path.stat().st_size != self.metadata["file_bytes"][key]:
                    raise ValueError("이웃 cache 배열 크기 변경 감지")
                if _array_hash(value[0]) != self.metadata["probes"][key]["first"] or _array_hash(value[-1]) != self.metadata["probes"][key]["last"]:
                    raise ValueError("이웃 cache probe 변경 감지")
                pair.append(value)
            self.arrays[int(n)] = pair

    def for_geometry(self, geometry_id):
        item = self.index[str(geometry_id)]
        return tuple(array[item["index"]] for array in self.arrays[item["n_points"]])

    def for_shape(self, shape_id):
        return self.for_geometry(str(shape_id))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("nearest", "random"), default="nearest")
    parser.add_argument("--view", choices=("scene", "single"), default="scene")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-geometries", type=int, default=0)
    parser.add_argument("--flush-every", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "cache.lock").open("w")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = SceneDatasetV3(args.manifest)
    if args.view == "scene":
        ids = sorted(source.samples_by_geometry)
    else:
        ids = sorted({str(s["target_shape_id"]) for s in source.samples})
    if args.max_geometries:
        ids = ids[:args.max_geometries]
    index, counts = {}, Counter()
    for gid in ids:
        n = source.geometries[gid]["n_points"] if args.view == "scene" else len(source.objects[gid])
        geometry_hash = _hash(source.geometries[gid]) if args.view == "scene" else _array_hash(source.objects[gid])
        index[gid] = dict(n_points=n, index=counts[n], geometry_sha256=geometry_hash)
        counts[n] += 1
    shapes = {str(n): [count, n, min(24, n-1)] for n, count in counts.items()}
    identity = dict(schema=1, mode=args.mode, view=args.view, seed=args.seed,
        manifest_sha256=digest(source.manifest_path), source_sha256=source.manifest["source_sha256"],
        index_sha256=_hash(index), shapes=shapes, normalization="torch float32 mean center/RMS radius",
        single_coordinates="LASO pc_normalize 후 RMS 정규화",
        source_code_sha256={str(Path(__file__).relative_to(ROOT)): digest(__file__),
            "experiments/local_field_ablation.py": digest(ROOT / "experiments/local_field_ablation.py"),
            "experiments/scene_dataset_v3.py": digest(ROOT / "experiments/scene_dataset_v3.py"),
            "espresso/espresso/data.py": digest(ROOT / "espresso/espresso/data.py")},
        nearest_algorithm="scipy cKDTree exact query, self excluded, float32 distance recomputed and sorted",
        random_algorithm="geometry-specific fixed seed, uniform unique nonself 24 sample then distance sort",
        tie_caveat="같은 거리 cutoff에서 torch.topk와 선택한 이웃이 다를 수 있음; 모든 조건은 같은 cache 사용")
    protocol = out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("기존 이웃 cache identity 불일치; 새 출력 디렉터리 필요")
    _write(protocol, identity)
    _write(out / "index.json", index)
    if (out / "complete.json").exists():
        LocalNeighborCache(out, None if args.max_geometries else source)
        print(json.dumps({"finished": True, "already_complete": True, "out": str(out)}), flush=True)
        return
    arrays = {}
    for n, shape in shapes.items():
        pair = []
        for name, dtype in (("indices", np.uint16), ("distances", np.float32)):
            path = out / f"{name}_n{n}.npy"
            pair.append(np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=dtype, shape=tuple(shape)))
        arrays[int(n)] = pair
    journal_path = out / "commits.jsonl"
    done = set()
    if journal_path.exists():
        raw = journal_path.read_bytes()
        valid = raw[:raw.rfind(b"\n")+1]
        if valid != raw:
            journal_path.write_bytes(valid)
        for line in valid.splitlines():
            record = json.loads(line)
            for item in record["items"]:
                gid = item["geometry_id"]
                entry = index[gid]
                values = arrays[entry["n_points"]]
                if any(_array_hash(a[entry["index"]]) != expected for a, expected in zip(values, item["sha256"])):
                    raise ValueError(f"완료한 이웃 cache 변경 감지: {gid}")
                done.add(gid)
    todo = [gid for gid in ids if gid not in done]
    started = time.monotonic()
    pending_commits = []

    def compute(gid):
        xyz = (source.geometry(gid)["xyz"] if args.view == "scene" else
               np.ascontiguousarray(pc_normalize(source.objects[gid]), dtype=np.float32))
        geometry_seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{gid}".encode()).digest()[:8], "little")
        return gid, *compute_neighbors(xyz, args.mode, geometry_seed)

    def commit():
        if not pending_commits:
            return
        for pair in arrays.values():
            for array in pair:
                array.flush()
        with journal_path.open("a") as stream:
            stream.write(json.dumps({"items": pending_commits}, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        done.update(item["geometry_id"] for item in pending_commits)
        pending_commits.clear()
        elapsed = time.monotonic()-started
        progress = dict(finished=False, completed=len(done), total=len(ids), elapsed_seconds=elapsed,
                        updated_at=datetime.now(timezone.utc).isoformat(), mode=args.mode, view=args.view)
        _write(out / "status.json", progress)
        print(json.dumps(progress), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        iterator = iter(todo)
        pending = {}
        for _ in range(args.workers*2):
            gid = next(iterator, None)
            if gid is not None:
                pending[pool.submit(compute, gid)] = gid
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.pop(future)
                gid, indices, distances = future.result()
                entry = index[gid]
                target = arrays[entry["n_points"]]
                target[0][entry["index"]] = indices
                target[1][entry["index"]] = distances
                pending_commits.append(dict(geometry_id=gid, sha256=[_array_hash(indices), _array_hash(distances)]))
                new_gid = next(iterator, None)
                if new_gid is not None:
                    pending[pool.submit(compute, new_gid)] = new_gid
            if len(pending_commits) >= args.flush_every:
                commit()
        commit()
    file_bytes, probes = {}, {}
    for n, pair in arrays.items():
        for name, array in zip(("indices", "distances"), pair):
            key = f"{name}_n{n}"
            file_bytes[key] = (out / f"{key}.npy").stat().st_size
            probes[key] = {"first": _array_hash(array[0]), "last": _array_hash(array[-1])}
    complete = dict(finished=True, completed=len(done), total=len(ids), elapsed_seconds=time.monotonic()-started,
                    updated_at=datetime.now(timezone.utc).isoformat(), identity=identity,
                    file_bytes=file_bytes, probes=probes)
    _write(out / "complete.json", complete)
    _write(out / "status.json", complete)
    print(json.dumps({"finished": True, "completed": len(done), "elapsed_seconds": complete["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

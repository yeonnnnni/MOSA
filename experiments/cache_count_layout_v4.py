"""합의된 v3 전체 장면의 고정 PartField 특징을 geometry별 한 번 추출한다.

가변 물체 수를 서로 다른 배열로 저장하여 padding을 피한다. 원본 좌표와 점 순서를
보존하고 encoder 내부 정규화를 그대로 사용한다. 같은 identity의 부분 캐시는
완료한 구간의 SHA256을 검사한 뒤 재개한다. GT와 질문은 encoder에 넣지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import validate_output_path
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.cache_espresso_snapshot import load_snapshot

FEATURE_DIM = 448
SCHEMA_VERSION = 4


def now():
    return datetime.now(timezone.utc).isoformat()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_hashes():
    paths = [Path(__file__), ROOT / "experiments/scene_dataset_v3.py",
             ROOT / "experiments/cache_espresso_snapshot.py", ROOT / "espresso/espresso/model.py"]
    paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def build_index(dataset, max_geometries=0):
    ids = sorted(dataset.samples_by_geometry)
    if max_geometries:
        by_n = {n: [g for g in ids if dataset.geometries[g]["n_objects"] == n]
                for n in sorted({dataset.geometries[g]["n_objects"] for g in ids})}
        selected = []
        position = 0
        while len(selected) < min(max_geometries, len(ids)):
            for values in by_n.values():
                if position < len(values) and len(selected) < max_geometries:
                    selected.append(values[position])
            position += 1
        ids = sorted(selected)
    counts = Counter()
    mapping = {}
    for geometry_id in ids:
        geometry = dataset.geometries[geometry_id]
        n = int(geometry["n_objects"])
        assert 1 <= n <= 6 and geometry["n_points"] == n * 2048
        mapping[geometry_id] = dict(n_objects=n, index=counts[n],
                                   geometry_sha256=json_digest(geometry))
        counts[n] += 1
    return dict(geometry_index=mapping, array_shapes={str(n): [counts[n], 2048*n, FEATURE_DIM]
                                                    for n in sorted(counts)})


def identity_for(dataset, checkpoint_sha, setting, index, batch_size):
    return dict(schema_version=SCHEMA_VERSION, setting=setting,
        checkpoint_sha256=checkpoint_sha, manifest_sha256=digest(dataset.manifest_path),
        source_sha256=source_hashes(), data_sha256=dataset.manifest["source_sha256"],
        source_split=dataset.manifest["source_split"], source_root=str(dataset.source_root.resolve()),
        geometry_index_sha256=json_digest(index), array_shapes=index["array_shapes"],
        array_dtype="float16", feature_dim=FEATURE_DIM, batch_size=batch_size,
        normalization="원본 xyz의 PartField 내부 bbox 중심·최장변 1.8 정규화",
        precision=dict(encoder="bfloat16 autocast, float32 output", stored="float16",
                       tf32=True), padding=False)


class GeometryInputs(Dataset):
    def __init__(self, dataset, geometry_ids):
        self.dataset, self.ids = dataset, geometry_ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        xyz = np.ascontiguousarray(self.dataset.geometry(self.ids[index])["xyz"], dtype=np.float32)
        if not np.isfinite(xyz).all():
            raise ValueError("유한하지 않은 입력 좌표")
        return torch.from_numpy(xyz)


def checked_features(values, count, n):
    values = np.asarray(values)
    if values.shape != (count, n*2048, FEATURE_DIM) or values.dtype != np.float16:
        raise ValueError(f"특징 shape/dtype 불일치: {values.shape}, {values.dtype}")
    if not np.isfinite(values).all() or not np.all(np.any(values != 0, axis=(1, 2))):
        raise FloatingPointError("유한하지 않거나 모두 0인 특징")
    return values


class StoredSceneFeatureCache:
    """완료된 캐시 reader. quick_val은 allow_subset=True로 val 캐시를 공유한다."""
    def __init__(self, directory, dataset, checkpoint_sha256=None, allow_subset=False):
        self.directory = Path(directory)
        complete = json.loads((self.directory / "complete.json").read_text())
        if not complete.get("finished"):
            raise ValueError("완료하지 않은 캐시")
        identity = complete["identity"]
        index = json.loads((self.directory / "index.json").read_text())
        if json_digest(index) != identity["geometry_index_sha256"]:
            raise ValueError("geometry index 변경 감지")
        if checkpoint_sha256 is not None and checkpoint_sha256 != identity["checkpoint_sha256"]:
            raise ValueError("캐시 checkpoint가 다름")
        if source_hashes() != identity["source_sha256"]:
            raise ValueError("PartField/데이터 로더 소스 변경 감지")
        if dataset.manifest["source_sha256"] != identity["data_sha256"]:
            raise ValueError("캐시 원본 데이터 fingerprint가 다름")
        if not allow_subset and digest(dataset.manifest_path) != identity["manifest_sha256"]:
            raise ValueError("캐시 manifest가 다름")
        if dataset.manifest["source_split"] != identity["source_split"]:
            raise ValueError("캐시 source split이 다름")
        self.geometry_index = index["geometry_index"]
        for geometry_id in dataset.samples_by_geometry:
            entry = self.geometry_index.get(geometry_id)
            if entry is None or entry["geometry_sha256"] != json_digest(dataset.geometries[geometry_id]):
                raise ValueError(f"없는 geometry 또는 변경된 geometry: {geometry_id}")
        self.arrays = {}
        for n, shape in identity["array_shapes"].items():
            path = self.directory / f"features_n{n}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(array.shape) != shape or array.dtype != np.float16:
                raise ValueError("캐시 배열 계약 불일치")
            if path.stat().st_size != complete["array_file_bytes"][n]:
                raise ValueError("캐시 배열 파일 크기 변경 감지")
            for key, idx in (("first", 0), ("last", -1)):
                if array_digest(array[idx]) != complete["probes"][n][key]:
                    raise ValueError("캐시 배열 probe hash 변경 감지")
            self.arrays[int(n)] = array
        self.identity, self.metadata = identity, complete

    def feature_for_geometry(self, geometry_id):
        entry = self.geometry_index[geometry_id]
        return self.arrays[entry["n_objects"]][entry["index"]]

    def __getitem__(self, geometry_id):
        return self.feature_for_geometry(geometry_id)


class CombinedSceneFeatureCache:
    """검증한 기존 cache와 새 count cache를 복사 없이 함께 읽는다."""
    def __init__(self, directory, dataset, checkpoint_sha256=None, allow_subset=False):
        self.directory = Path(directory)
        bundle = json.loads((self.directory / "cache_bundle.json").read_text())
        if bundle["schema"] != "scene_feature_bundle_v4":
            raise ValueError("bundle schema 불일치")
        if not allow_subset and bundle["manifest_sha256"] != digest(dataset.manifest_path):
            raise ValueError("bundle manifest 불일치")
        requested = set(dataset.samples_by_geometry)
        self.parts, self.routing, self.geometry_index = [], {}, {}
        part_identities = []
        for part in bundle["components"]:
            path = Path(part["directory"])
            if digest(path / "complete.json") != part["complete_sha256"]:
                raise ValueError("bundle component 완료 기록 변경")
            index = json.loads((path / "index.json").read_text())["geometry_index"]
            covered = requested & set(index)
            if not covered:
                continue
            if covered & set(self.routing):
                raise ValueError("bundle 중복 geometry")
            subset = copy.copy(dataset)
            subset.samples_by_geometry = {g: dataset.samples_by_geometry[g] for g in covered}
            subset.samples = [r for r in dataset.samples if r["geometry_id"] in covered]
            cache = SceneFeatureCache(path, subset, checkpoint_sha256, allow_subset=True)
            position = len(self.parts)
            self.parts.append(cache)
            for gid in covered:
                self.routing[gid] = position
                self.geometry_index[gid] = cache.geometry_index[gid]
            part_identities.append(cache.identity)
        if set(self.routing) != requested:
            raise ValueError(f"bundle에 없는 geometry {len(requested-set(self.routing))}개")
        self.identity = dict(schema="scene_feature_bundle_v4", bundle_sha256=digest(self.directory / "cache_bundle.json"),
            checkpoint_sha256=checkpoint_sha256 or self.parts[0].identity["checkpoint_sha256"],
            manifest_sha256=bundle["manifest_sha256"], components=part_identities)
        if len({p.identity["checkpoint_sha256"] for p in self.parts}) != 1:
            raise ValueError("bundle의 PartField source가 서로 다름")
        self.metadata = dict(finished=True, identity=self.identity,
                             parity={str(i): p.metadata.get("parity", {}) for i,p in enumerate(self.parts)})

    def feature_for_geometry(self, geometry_id):
        return self.parts[self.routing[geometry_id]].feature_for_geometry(geometry_id)

    def __getitem__(self, geometry_id):
        return self.feature_for_geometry(geometry_id)


def SceneFeatureCache(directory, dataset, checkpoint_sha256=None, allow_subset=False):
    directory = Path(directory)
    if (directory / "cache_bundle.json").exists():
        return CombinedSceneFeatureCache(directory, dataset, checkpoint_sha256, allow_subset)
    metadata = json.loads((directory / "complete.json").read_text())
    if metadata["identity"]["schema_version"] == SCHEMA_VERSION:
        return StoredSceneFeatureCache(directory, dataset, checkpoint_sha256, allow_subset)
    from experiments.cache_scene_v3_training import SceneFeatureCache as OriginalSceneFeatureCache
    return OriginalSceneFeatureCache(directory, dataset, checkpoint_sha256, allow_subset)


def write_bundle(directory, manifest, components):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    value = dict(schema="scene_feature_bundle_v4", manifest=str(Path(manifest).resolve()),
        manifest_sha256=digest(manifest), components=[dict(directory=str(Path(p).resolve()),
        complete_sha256=digest(Path(p) / "complete.json")) for p in components])
    path = directory / "cache_bundle.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("기존 bundle 덮어쓰기 거부")
    write_json(path, value)
    dataset = SceneDatasetV3(manifest)
    SceneFeatureCache(directory, dataset)
    return value


def load_journal(directory, arrays):
    """fsync 후 기록된 연속 구간만 인정하고, 끝의 미완성 한 줄은 제거한다."""
    journal = directory / "commits.jsonl"
    counts = {int(n): 0 for n in arrays}
    if not journal.exists():
        return counts, []
    raw = journal.read_bytes()
    valid_length = len(raw) if raw.endswith(b"\n") else raw.rfind(b"\n") + 1
    records = [json.loads(line) for line in raw[:valid_length].splitlines()]
    for row in records:
        n, start, stop = row["n_objects"], row["start"], row["stop"]
        if start != counts[n] or not start < stop <= len(arrays[n]):
            raise ValueError("캐시 commit 구간이 연속적이지 않음")
        block = arrays[n][start:stop]
        checked_features(block, stop-start, n)
        if array_digest(block) != row["sha256"]:
            raise ValueError("완료 구간 캐시 내용 변경 감지")
        counts[n] = stop
    if valid_length != len(raw):
        with journal.open("r+b") as stream:
            stream.truncate(valid_length)
            stream.flush()
            os.fsync(stream.fileno())
    return counts, records


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dataset = SceneDatasetV3(args.manifest)
    index = build_index(dataset, args.max_geometries)
    checkpoint_sha = digest(args.checkpoint)
    identity = identity_for(dataset, checkpoint_sha, args.setting, index, args.batch_size)
    total = len(index["geometry_index"])
    bytes_needed = sum(np.prod(shape, dtype=np.int64).item()*2 for shape in index["array_shapes"].values())
    plan = dict(setting=args.setting, geometries=total, array_shapes=index["array_shapes"],
                feature_gib=bytes_needed / 2**30, out=str(args.out), batch_size=args.batch_size,
                workers=args.workers, manifest=str(args.manifest), checkpoint_sha256=checkpoint_sha)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run:
        return plan
    validate_output_path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())["identity"] != identity:
            raise ValueError("기존 캐시와 checkpoint/manifest/코드/설정이 다름")
        if (args.out / "complete.json").exists():
            if args.max_geometries:
                dataset.samples_by_geometry = {g: dataset.samples_by_geometry[g] for g in index["geometry_index"]}
            SceneFeatureCache(args.out, dataset, checkpoint_sha)
            print("[reuse] 완료 캐시가 유효함", flush=True)
            return plan
    else:
        if any(p.name != ".writer.lock" for p in args.out.iterdir()):
            raise ValueError("protocol이 없는 기존 파일을 덮어쓰지 않음")
        write_json(args.out / "index.json", index)
        write_json(protocol_path, dict(identity=identity, created_at=now(),
            checkpoint=str(args.checkpoint.resolve()), manifest=str(args.manifest.resolve()),
            frozen=True, point_order_preserved=True, ground_truth_input=False,
            command=[sys.executable, *sys.argv]))
    if json_digest(json.loads((args.out / "index.json").read_text())) != identity["geometry_index_sha256"]:
        raise ValueError("기존 index 변경 감지")
    arrays = {}
    for n, shape in index["array_shapes"].items():
        path = args.out / f"features_n{n}.npy"
        if path.exists():
            array = np.load(path, mmap_mode="r+", allow_pickle=False)
            if list(array.shape) != shape or array.dtype != np.float16:
                raise ValueError("부분 캐시 배열 계약 불일치")
        else:
            array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=tuple(shape))
        arrays[int(n)] = array
    counts, records = load_journal(args.out, arrays)
    initial_count = sum(counts.values())
    print(f"[resume] {initial_count}/{total} geometry SHA256 확인", flush=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 GPU 한 개 지정 필요")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    weights, selection = load_snapshot(args.checkpoint, args.setting)
    from espresso.model import PartFieldEncoder
    model = PartFieldEncoder(None)
    model.load_state_dict(weights, strict=True)
    del weights
    model.cuda().requires_grad_(False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    assert not any(m.training for m in model.modules())
    start_time = time.perf_counter()
    parity_path = args.out / "parity.json"
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else {}
    throughputs = {}
    for n, array in arrays.items():
        ids = sorted((g for g, e in index["geometry_index"].items() if e["n_objects"] == n),
                     key=lambda g: index["geometry_index"][g]["index"])
        start = counts[n]
        if start == len(ids):
            continue
        inputs = GeometryInputs(dataset, ids[start:])
        loader = DataLoader(inputs, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0,
                            **({"prefetch_factor": 2} if args.workers else {}))
        pending = []
        timing = []
        for batch_index, xyz in enumerate(loader):
            t = time.perf_counter()
            with torch.inference_mode():
                live = model(xyz.cuda(non_blocking=True))
                features = checked_features(live.half().cpu().numpy(), len(xyz), n)
                if args.parity and str(n) not in parity:
                    # float16 저장 양자화와 동일 배치 재추론 오차를 구분한다.
                    repeat = model(xyz.cuda(non_blocking=True)).float().cpu().numpy()
                    original = live.float().cpu().numpy()
                    single = model(xyz[:1].cuda(non_blocking=True)).float().cpu().numpy()
                    quant = features.astype(np.float32)
                    parity[str(n)] = dict(geometry_id=ids[start], batch_size=len(xyz),
                        float16_max_abs_error=float(np.max(np.abs(quant-original))),
                        float16_relative_rms=float(np.sqrt(np.mean((quant-original)**2)) /
                            max(float(np.sqrt(np.mean(original**2))), 1e-30)),
                        repeat_max_abs_error=float(np.max(np.abs(repeat-original))),
                        repeat_relative_rms=float(np.sqrt(np.mean((repeat-original)**2)) /
                            max(float(np.sqrt(np.mean(original**2))), 1e-30)),
                        batch1_max_abs_error=float(np.max(np.abs(single-original[:1]))),
                        batch1_relative_rms=float(np.sqrt(np.mean((single-original[:1])**2)) /
                            max(float(np.sqrt(np.mean(original[:1]**2))), 1e-30)),
                        note="오차 수치 기록. 임의 허용값으로 동등성 판정하지 않음")
                    write_json(parity_path, parity)
                del live
            stop = start + len(features)
            array[start:stop] = features
            pending.append(dict(n_objects=n, start=start, stop=stop, sha256=array_digest(features)))
            timing.append(time.perf_counter()-t)
            start = stop
            if batch_index == 0 or len(pending) >= args.flush_batches or stop == len(ids):
                array.flush()
                with (args.out / f"features_n{n}.npy").open("rb") as stream:
                    os.fsync(stream.fileno())
                with (args.out / "commits.jsonl").open("a", encoding="utf-8") as stream:
                    for row in pending:
                        stream.write(json.dumps(row)+"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                records.extend(pending)
                pending.clear()
                counts[n] = stop
                done = sum(counts.values())
                elapsed = time.perf_counter()-start_time
                speed = (done-initial_count) / max(elapsed, 1e-9)
                progress = dict(finished=False, updated_at=now(), setting=args.setting,
                    completed_geometries=done, total_geometries=total, completed_by_n=counts,
                    elapsed_seconds=elapsed, geometries_per_second=speed,
                    eta_seconds=(total-done)/max(speed, 1e-9), current_n_objects=n,
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
                write_json(args.out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        throughputs[str(n)] = dict(batches=len(timing), batch_seconds_mean=float(np.mean(timing)),
                                   batch_seconds_median=float(np.median(timing)))
        del loader
    if source_hashes() != identity["source_sha256"] or digest(args.checkpoint) != checkpoint_sha:
        raise RuntimeError("추출 중 checkpoint 또는 소스 변경 감지")
    for name, expected in identity["data_sha256"].items():
        if digest(dataset.source_root / name) != expected:
            raise RuntimeError("추출 중 원본 데이터 변경 감지")
    if digest(args.manifest) != identity["manifest_sha256"]:
        raise RuntimeError("추출 중 manifest 변경 감지")
    assert all(counts[n] == len(array) for n, array in arrays.items())
    complete = dict(finished=True, identity=identity, completed_at=now(),
        checkpoint_selection=selection, total_geometries=total,
        elapsed_seconds_this_execution=time.perf_counter()-start_time,
        resumed_geometries=initial_count, array_file_bytes={str(n): (args.out/f"features_n{n}.npy").stat().st_size for n in arrays},
        probes={str(n): {"first": array_digest(a[0]), "last": array_digest(a[-1])} for n, a in arrays.items()},
        commits_sha256=digest(args.out/"commits.jsonl"), parity=parity,
        throughputs=throughputs, all_features_finite=True,
        gpu=torch.cuda.get_device_name(0), cuda_visible_devices=visible,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        note="모든 특징 finite/nonzero 검사 후 fsync된 구간 commit과 원본 fingerprint를 검증함")
    write_json(args.out/"complete.json", complete)
    write_json(args.out/"progress.json", dict(finished=True, completed_geometries=total,
        total_geometries=total, updated_at=now(), eta_seconds=0))
    print(json.dumps(dict(finished=True, **plan, elapsed=complete["elapsed_seconds_this_execution"])), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--flush-batches", type=int, default=25)
    parser.add_argument("--max-geometries", type=int, default=0)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.flush_batches) < 1 or min(args.workers, args.max_geometries) < 0:
        parser.error("잘못된 batch/worker/thread/flush/geometry 값")
    run(args)


if __name__ == "__main__":
    main()

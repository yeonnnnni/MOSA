"""장면의 크기·위치를 유지한 대상 단독 입력의 고정 PartField 특징을 추출한다.

원본 v4 manifest와 점 순서를 유지한다. 전체 장면에서 계산한 bbox 정규화 좌표의
대상 2,048점만 encoder에 넣고 추가 정규화는 우회한다. 장면 feature를 잘라 쓰지
않는다. 같은 좌표에서 기존 E의 k24 이웃을 다시 계산하며 모든 배열을 함께 검증한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.cache_espresso_snapshot import load_snapshot
from experiments.cache_local_neighbors_v3 import compute_neighbors

SCHEMA = "matched_single_count_v6"
N_POINTS, FEATURE_DIM, K = 2048, 448, 24
ARRAYS = {"features": (np.float16, (N_POINTS, FEATURE_DIM)),
          "coordinates": (np.float32, (N_POINTS, 3)),
          "indices": (np.uint16, (N_POINTS, K)),
          "distances": (np.float32, (N_POINTS, K))}


def now():
    return datetime.now(timezone.utc).isoformat()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_hashes():
    names = ["experiments/scene_dataset_v3.py", "experiments/cache_espresso_snapshot.py",
             "experiments/cache_local_neighbors_v3.py", "experiments/local_field_ablation.py",
             "espresso/espresso/model.py", "espresso/espresso/data.py"]
    paths = [Path(__file__), *(ROOT / name for name in names)]
    paths += sorted((ROOT / "espresso/partfield").rglob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def matched_coordinates(source, geometry_id):
    geometry = source.geometry(geometry_id)
    slot = int(geometry["target_object_index"])
    sl = slice(slot * N_POINTS, (slot + 1) * N_POINTS)
    values = np.ascontiguousarray(geometry["normalized_xyz"][sl], dtype=np.float32)
    if values.shape != (N_POINTS, 3) or not np.isfinite(values).all():
        raise ValueError("대상 좌표 shape/finite 불일치")
    if np.abs(values).max() > .900002:
        raise ValueError("장면 정규화 좌표가 PartField 범위를 벗어남")
    if not np.all(geometry["object_index"][sl] == slot):
        raise ValueError("대상 물체 점 경계가 원본 순서와 다름")
    return values


def select_ids(source, maximum=0):
    ids = sorted(source.samples_by_geometry)
    if maximum:
        groups = {}
        for gid in ids:
            item = source.geometries[gid]
            groups.setdefault((item["n_objects"], item["gap_key"]), []).append(gid)
        chosen = []
        for position in range(max(len(v) for v in groups.values())):
            for key in sorted(groups):
                if position < len(groups[key]):
                    chosen.append(groups[key][position])
                    if len(chosen) == min(maximum, len(ids)):
                        return sorted(chosen)
        return sorted(chosen)
    return ids


def build_index(source, ids):
    index = {}
    for i, gid in enumerate(ids):
        geometry = source.geometries[gid]
        xyz = matched_coordinates(source, gid)
        index[gid] = dict(index=i, context_n_objects=int(geometry["n_objects"]),
            n_objects=int(geometry["n_objects"]), actual_input_points=N_POINTS,
            geometry_sha256=json_sha(geometry), coordinates_sha256=array_sha(xyz))
    return {"schema": SCHEMA, "geometry_index": index,
            "array_shapes": {name: [len(ids), *shape] for name, (_, shape) in ARRAYS.items()}}


def cpu_audit(source, ids, index):
    probes = {}
    all_annotations = set()
    for gid in ids:
        record, xyz = source.geometries[gid], matched_coordinates(source, gid)
        if array_sha(xyz) != index["geometry_index"][gid]["coordinates_sha256"]:
            raise ValueError("CPU 좌표 재구성의 비결정성")
        for row in source.samples_by_geometry[gid]:
            annotation = source.annotations[row["source_annotation_index"]]
            if np.asarray(annotation["mask"]).shape != (N_POINTS,):
                raise ValueError("대상 soft GT 점 수 불일치")
            all_annotations.add(row["source_annotation_index"])
        key = f"n{record['n_objects']}_{record['gap_key']}"
        if key in probes:
            continue
        geometry = source.geometry(gid)
        raw = geometry["xyz"]
        expected_scene = (raw - (raw.min(0) + raw.max(0)) * np.float32(.5)) * (
            np.float32(1.8) / np.maximum(np.ptp(raw, axis=0).max(), np.float32(1e-6)))
        np.testing.assert_array_equal(expected_scene, geometry["normalized_xyz"])
        slot = int(geometry["target_object_index"])
        sl = slice(slot * N_POINTS, (slot + 1) * N_POINTS)
        row = source.samples_by_geometry[gid][0]
        sample = source.sample(row, epoch=0)
        np.testing.assert_array_equal(xyz, sample["normalized_xyz"][sl])
        np.testing.assert_array_equal(sample["gt"][sl], sample["target_gt"])
        indices, distances = compute_neighbors(xyz)
        checked_block({"coordinates": xyz[None], "indices": indices[None],
                       "distances": distances[None]}, 1, require_features=False)
        probes[key] = dict(geometry_id=gid, coordinates_sha256=array_sha(xyz),
            longest_side=float(np.ptp(xyz, axis=0).max()),
            bbox_center=((xyz.min(0) + xyz.max(0)) * .5).tolist(),
            exact_scene_target_slice=True, soft_gt_point_order_preserved=True,
            neighbor_indices_sha256=array_sha(indices), neighbor_distances_sha256=array_sha(distances))
    return dict(passed=True, n_geometries=len(ids), n_annotations=len(all_annotations),
        context_counts=dict(Counter(str(source.geometries[g]["n_objects"]) for g in ids)),
        all_coordinates_match_scene_target=True, no_resampling=True,
        ground_truth_or_query_encoder_input=False, probes=probes,
        partfield_normalization="장면 bbox 최장변 1.8 좌표에서 대상 slice; 추가 정규화 우회",
        neighbor_normalization="기존 E compute_neighbors의 mean 중심/RMS 정규화 그대로 사용",
        decoder_requirement="학습 시 decoder PE도 normalize를 우회하고 같은 좌표를 사용해야 함")


def checked_block(block, count, require_features=True):
    for name, (dtype, tail) in ARRAYS.items():
        if name == "features" and not require_features:
            continue
        value = np.asarray(block[name])
        if value.shape != (count, *tail) or value.dtype != dtype:
            raise ValueError(f"{name} 배열 shape/dtype 불일치: {value.shape}/{value.dtype}")
        if not np.isfinite(value).all():
            raise FloatingPointError(f"{name}에 유한하지 않은 값")
    if require_features and not np.all(np.any(block["features"] != 0, axis=(1, 2))):
        raise FloatingPointError("모든 feature 값이 0인 geometry")
    indices, distances = block["indices"], block["distances"]
    if (indices >= N_POINTS).any() or (indices == np.arange(N_POINTS)[None, :, None]).any():
        raise ValueError("이웃 index가 대상 물체를 벗어나거나 자기 자신을 포함")
    if (distances < 0).any() or (np.diff(distances, axis=-1) < 0).any():
        raise ValueError("이웃 거리가 음수이거나 정렬되지 않음")


class MatchedInputs(Dataset):
    def __init__(self, source, ids):
        self.source, self.ids = source, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        xyz = matched_coordinates(self.source, self.ids[i])
        indices, distances = compute_neighbors(xyz)
        return xyz, indices, distances


class MatchedSingleFeatureCache:
    """원본 장면 geometry와 연결하되 실제 encoder 입력은 대상 2,048점인 reader."""
    def __init__(self, directory, source, checkpoint_sha256=None, allow_subset=False):
        self.directory, self.source = Path(directory), source
        self.metadata = json.loads((self.directory / "complete.json").read_text())
        self.identity = self.metadata["identity"]
        identity = self.identity
        if not self.metadata.get("finished") or identity.get("schema") != SCHEMA:
            raise ValueError("완료한 matched-single v6 cache가 아님")
        if not identity.get("partfield_normalization_bypassed") or identity.get("actual_input_points") != N_POINTS:
            raise ValueError("단독 입력/정규화 우회 계약 불일치")
        required = ("actual_pvcnn_input_exactly_matches_fixed_coordinates", "all_features_finite",
                    "all_coordinates_match_scene_target", "neighbors_computed_from_exact_matched_coordinates")
        if not all(self.metadata.get(key) for key in required):
            raise ValueError("완료 cache의 입력/좌표/feature/이웃 검증 누락")
        if checkpoint_sha256 is not None and checkpoint_sha256 != identity["checkpoint_sha256"]:
            raise ValueError("PartField checkpoint가 다름")
        if identity["source_sha256"] != source_hashes():
            raise ValueError("cache 또는 PartField/좌표/이웃 코드 변경 감지")
        if source.manifest["source_sha256"] != identity["data_sha256"]:
            raise ValueError("원본 데이터 fingerprint 불일치")
        if source.manifest["source_split"] != identity["source_split"]:
            raise ValueError("source split 불일치")
        if not allow_subset and digest(source.manifest_path) != identity["manifest_sha256"]:
            raise ValueError("manifest SHA256 불일치")
        index = json.loads((self.directory / "index.json").read_text())
        if json_sha(index) != identity["geometry_index_sha256"]:
            raise ValueError("geometry index SHA256 불일치")
        self.geometry_index = index["geometry_index"]
        for gid in source.samples_by_geometry:
            if gid not in self.geometry_index or self.geometry_index[gid]["geometry_sha256"] != json_sha(source.geometries[gid]):
                raise ValueError(f"geometry 누락 또는 변경: {gid}")
        if digest(self.directory / "commits.jsonl") != self.metadata["commits_sha256"]:
            raise ValueError("배열 commit 기록 변경 감지")
        self.arrays = {}
        for name, (dtype, _) in ARRAYS.items():
            path = self.directory / f"{name}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(array.shape) != identity["array_shapes"][name] or array.dtype != dtype:
                raise ValueError(f"{name} shape/dtype 불일치")
            if path.stat().st_size != self.metadata["array_file_bytes"][name]:
                raise ValueError(f"{name} 파일 크기 변경 감지")
            for label, position in (("first", 0), ("last", -1)):
                if array_sha(array[position]) != self.metadata["probes"][name][label]:
                    raise ValueError(f"{name} probe SHA256 불일치")
            self.arrays[name] = array
        self.checked_coordinates = set()

    def _position(self, geometry_id):
        return self.geometry_index[geometry_id]["index"]

    def feature_for_geometry(self, geometry_id):
        return self.arrays["features"][self._position(geometry_id)]

    def coordinates_for_geometry(self, geometry_id):
        values = self.arrays["coordinates"][self._position(geometry_id)]
        if geometry_id not in self.checked_coordinates:
            if array_sha(values) != self.geometry_index[geometry_id]["coordinates_sha256"]:
                raise ValueError("저장 좌표 SHA256 불일치")
            np.testing.assert_array_equal(values, matched_coordinates(self.source, geometry_id))
            self.checked_coordinates.add(geometry_id)
        return values

    def neighbors_for_geometry(self, geometry_id):
        i = self._position(geometry_id)
        return self.arrays["indices"][i], self.arrays["distances"][i]

    def __getitem__(self, geometry_id):
        return self.feature_for_geometry(geometry_id)


def recover_journal(directory, arrays):
    path = directory / "commits.jsonl"
    if not path.exists():
        return 0
    raw = path.read_bytes()
    valid = len(raw) if raw.endswith(b"\n") else raw.rfind(b"\n") + 1
    count = 0
    for line in raw[:valid].splitlines():
        record = json.loads(line)
        start, stop = record["start"], record["stop"]
        if start != count or not start < stop <= len(arrays["features"]):
            raise ValueError("cache commit 구간 불일치")
        block = {name: array[start:stop] for name, array in arrays.items()}
        checked_block(block, stop-start)
        for name, value in block.items():
            if array_sha(value) != record["sha256"][name]:
                raise ValueError(f"완료 구간 {name} SHA256 불일치")
        count = stop
    if valid != len(raw):
        with path.open("r+b") as stream:
            stream.truncate(valid)
            stream.flush()
            os.fsync(stream.fileno())
    return count


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    source = SceneDatasetV3(args.manifest)
    ids = select_ids(source, args.max_geometries or (12 if args.smoke else 0))
    if not ids:
        raise ValueError("geometry가 없음")
    index = build_index(source, ids)
    audit = cpu_audit(source, ids, index)
    sizes = {name: int(np.prod(shape)) * np.dtype(ARRAYS[name][0]).itemsize
             for name, shape in index["array_shapes"].items()}
    plan = dict(schema=SCHEMA, geometries=len(ids), array_shapes=index["array_shapes"],
        array_gib={name: size/2**30 for name, size in sizes.items()}, total_gib=sum(sizes.values())/2**30,
        cpu_audit=audit, out=str(args.out), setting=args.setting)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.cpu_check or args.dry_run:
        return plan
    checkpoint_sha = digest(args.checkpoint)
    identity = dict(schema=SCHEMA, schema_version=6, setting=args.setting,
        view="matched_size_position_single", actual_input_points=N_POINTS,
        partfield_normalization_bypassed=True, checkpoint_sha256=checkpoint_sha,
        manifest_sha256=digest(args.manifest), source_sha256=source_hashes(),
        data_sha256=source.manifest["source_sha256"], source_split=source.manifest["source_split"],
        geometry_index_sha256=json_sha(index), array_shapes=index["array_shapes"],
        array_dtypes={name: str(np.dtype(value[0])) for name, value in ARRAYS.items()},
        batch_size=args.batch_size, feature_dim=FEATURE_DIM, point_order_preserved=True,
        normalization="원본 장면 bbox 최장변 1.8 정규화 후 대상 2048점 slice; PF 재정규화 우회",
        neighbor_normalization="기존 E의 torch float32 mean center/RMS radius",
        precision={"encoder": "bfloat16 autocast, float32 return", "stored": "float16", "tf32": True},
        ground_truth_or_query_encoder_input=False, neighbors="exact matched xyz에서 기존 compute_neighbors 재계산")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = args.out / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text())["identity"] != identity:
            raise ValueError("기존 cache identity가 달라 덮어쓰지 않음")
        if (args.out / "complete.json").exists():
            source.samples_by_geometry = {g: source.samples_by_geometry[g] for g in ids}
            MatchedSingleFeatureCache(args.out, source, checkpoint_sha)
            print("[reuse] 완료 cache 검증 통과", flush=True)
            return plan
    else:
        if any(p.name != ".writer.lock" for p in args.out.iterdir()):
            raise ValueError("protocol이 없는 기존 디렉터리를 덮어쓰지 않음")
        atomic_json(args.out / "index.json", index)
        atomic_json(protocol, dict(identity=identity, created_at=now(), checkpoint=str(args.checkpoint.resolve()),
            manifest=str(args.manifest.resolve()), command=[sys.executable, *sys.argv]))
        atomic_json(args.out / "cpu_audit.json", audit)
    if json_sha(json.loads((args.out / "index.json").read_text())) != identity["geometry_index_sha256"]:
        raise ValueError("부분 cache index 변경 감지")
    arrays = {}
    for name, (dtype, _) in ARRAYS.items():
        path, shape = args.out / f"{name}.npy", tuple(index["array_shapes"][name])
        array = np.load(path, mmap_mode="r+", allow_pickle=False) if path.exists() else np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError("부분 cache 배열 shape/dtype 불일치")
        arrays[name] = array
    start = recover_journal(args.out, arrays)
    initial = start
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible not in ("0", "1", "2") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES는 0/1/2 중 한 개여야 함; GPU 3 금지")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    from espresso.model import PartFieldEncoder
    weights, selection = load_snapshot(args.checkpoint, args.setting)
    model = PartFieldEncoder(None)
    model.load_state_dict(weights, strict=True)
    del weights
    model.cuda().requires_grad_(False).eval()
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise ValueError("PartField frozen/eval 계약 위반")
    loader = DataLoader(MatchedInputs(source, ids[start:]), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0, **({"prefetch_factor": 2} if args.workers else {}))
    parity_path = args.out / "parity.json"
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else {}
    pending, started, checked_batches = [], time.perf_counter(), 0
    with torch.inference_mode(), patch.object(PartFieldEncoder, "normalize", staticmethod(lambda x: x)):
        for batch_index, (xyz, indices, distances) in enumerate(loader):
            tensor = xyz.cuda(non_blocking=True)
            observed = []
            handle = model.pvcnn.register_forward_pre_hook(lambda _m, inputs: observed.append(inputs[0].detach()))
            live = model(tensor)
            handle.remove()
            if len(observed) != 1 or not torch.equal(observed[0], tensor):
                raise ValueError("실제 PartField 입력이 고정 좌표와 다름")
            checked_batches += 1
            block = dict(features=live.half().cpu().numpy(), coordinates=xyz.numpy(),
                         indices=indices.numpy(), distances=distances.numpy())
            checked_block(block, len(xyz))
            for offset, coords in enumerate(block["coordinates"]):
                if array_sha(coords) != index["geometry_index"][ids[start+offset]]["coordinates_sha256"]:
                    raise ValueError("GPU batch 좌표가 CPU 검증 좌표와 다름")
            if args.parity and not parity:
                original = live.float().cpu().numpy()
                repeat = model(tensor).float().cpu().numpy()
                single = model(tensor[:1]).float().cpu().numpy()
                def errors(value, reference):
                    delta = value.astype(np.float64)-reference.astype(np.float64)
                    return dict(max_abs=float(np.abs(delta).max()), relative_rms=float(np.sqrt(np.mean(delta**2))/max(np.sqrt(np.mean(reference.astype(np.float64)**2)), 1e-30)))
                parity = dict(geometry_id=ids[start], actual_input_points=N_POINTS,
                    float16=errors(block["features"], original), repeat=errors(repeat, original),
                    batch1=errors(single, original[:1]), actual_pvcnn_input_exactly_matches_fixed_coordinates=True,
                    note="저장 양자화·동일 batch 재추론·batch1 차이를 분리해 기록; 비트 동일성 주장 없음")
                atomic_json(parity_path, parity)
            stop = start + len(xyz)
            for name, values in block.items():
                arrays[name][start:stop] = values
            pending.append(dict(start=start, stop=stop, sha256={name: array_sha(v) for name, v in block.items()}))
            start = stop
            if batch_index == 0 or len(pending) >= args.flush_batches or start == len(ids):
                for name, array in arrays.items():
                    array.flush()
                    with (args.out / f"{name}.npy").open("rb") as stream:
                        os.fsync(stream.fileno())
                with (args.out / "commits.jsonl").open("a", encoding="utf-8") as stream:
                    for record in pending:
                        stream.write(json.dumps(record)+"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.clear()
                elapsed = time.perf_counter()-started
                speed = (start-initial)/max(elapsed, 1e-9)
                progress = dict(finished=False, completed_geometries=start, total_geometries=len(ids),
                    updated_at=now(), elapsed_seconds=elapsed, geometries_per_second=speed,
                    eta_seconds=(len(ids)-start)/max(speed, 1e-9), setting=args.setting,
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
                atomic_json(args.out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    if start != len(ids):
        raise ValueError("전체 geometry 추출이 끝나지 않음")
    if source_hashes() != identity["source_sha256"] or digest(args.checkpoint) != checkpoint_sha or digest(args.manifest) != identity["manifest_sha256"]:
        raise ValueError("추출 도중 코드/checkpoint/manifest 변경 감지")
    if any(digest(source.source_root / name) != sha for name, sha in identity["data_sha256"].items()):
        raise ValueError("추출 도중 원본 데이터 변경 감지")
    complete = dict(finished=True, identity=identity, completed_at=now(), checkpoint_selection=selection,
        total_geometries=len(ids), resumed_geometries=initial, elapsed_seconds_this_execution=time.perf_counter()-started,
        actual_pvcnn_input_exactly_matches_fixed_coordinates=True, checked_batches_this_execution=checked_batches,
        all_features_finite=True, all_coordinates_match_scene_target=True,
        neighbors_computed_from_exact_matched_coordinates=True,
        array_file_bytes={name: (args.out / f"{name}.npy").stat().st_size for name in arrays},
        probes={name: {"first": array_sha(a[0]), "last": array_sha(a[-1])} for name, a in arrays.items()},
        commits_sha256=digest(args.out / "commits.jsonl"), parity=parity,
        cuda_visible_devices=visible, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(args.out / "complete.json", complete)
    atomic_json(args.out / "progress.json", dict(finished=True, completed_geometries=len(ids),
        total_geometries=len(ids), updated_at=now(), eta_seconds=0))
    source.samples_by_geometry = {g: source.samples_by_geometry[g] for g in ids}
    reader = MatchedSingleFeatureCache(args.out, source, checkpoint_sha)
    for gid in (ids[0], ids[-1]):
        coords = reader.coordinates_for_geometry(gid)
        neighbors = compute_neighbors(coords)
        for actual, expected in zip(reader.neighbors_for_geometry(gid), neighbors):
            np.testing.assert_array_equal(actual, expected)
    print(json.dumps(dict(finished=True, geometries=len(ids), out=str(args.out),
                         elapsed_seconds=complete["elapsed_seconds_this_execution"])), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--setting", choices=("seen", "unseen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--flush-batches", type=int, default=25)
    parser.add_argument("--max-geometries", type=int, default=0)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.flush_batches) < 1 or min(args.workers, args.max_geometries) < 0:
        parser.error("batch/threads/flush는 양수, workers/max-geometries는 음이 아니어야 함")
    run(args)


if __name__ == "__main__":
    main()

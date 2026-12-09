#!/usr/bin/env python3
"""공식 LASO 배포본을 내려받고 안전하게 풀어 데이터 구조를 요약한다."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np

FILE_ID = "1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu"
REQUIRED = [f"{kind}_{split}.pkl" for split in ("train", "val", "test")
            for kind in ("anno", "objects")] + ["Affordance-Question.csv"]


class NumpyOnlyUnpickler(pickle.Unpickler):
    """배열 역직렬화에 필요한 NumPy 전역만 허용한다."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"), ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer"),
            ("numpy._core.numeric", "_frombuffer"),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"허용하지 않은 pickle 전역: {module}.{name}")
        return super().find_class(module, name)


def load_pickle(path):
    with path.open("rb") as stream:
        return NumpyOnlyUnpickler(stream).load()


def download_and_extract(data_dir):
    root = data_dir / "LASO_dataset"
    if all((root / name).is_file() for name in REQUIRED):
        return root
    archive = data_dir / "LASO_dataset.tar.gz"
    if not archive.is_file():
        import gdown
        partial = archive.with_suffix(archive.suffix + ".partial")
        print(f"LASO 공식 배포본 다운로드: {archive}", flush=True)
        result = gdown.download(id=FILE_ID, output=str(partial), quiet=False, resume=True, use_cookies=False)
        if result is None:
            raise RuntimeError("LASO 다운로드 실패")
        with partial.open("rb") as stream:
            if stream.read(2) != b"\x1f\x8b":
                raise RuntimeError("다운로드 파일이 gzip 형식이 아님")
        partial.replace(archive)
    print("압축 멤버 경로와 형식을 검사한 뒤 해제합니다.", flush=True)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            target = (data_dir / member.name).resolve()
            if not target.is_relative_to(data_dir.resolve()):
                raise RuntimeError(f"압축 경로 이탈: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f"압축 링크·특수파일 거부: {member.name}")
        bundle.extractall(data_dir, members=members, filter="data")
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"필수 파일 누락: {missing}")
    return root


def inspect(root):
    report = {"source": f"https://drive.google.com/file/d/{FILE_ID}/view",
              "root": str(root), "splits": {}, "split_shape_overlap": {}}
    shape_sets = {}
    annotation_keys = {}
    point_hash_sets = {}
    for split in ("train", "val", "test"):
        anno = load_pickle(root / f"anno_{split}.pkl")
        objects = load_pickle(root / f"objects_{split}.pkl")
        by_shape = collections.defaultdict(list)
        by_class = collections.Counter()
        by_aff = collections.Counter()
        by_class_aff = collections.defaultdict(list)
        empty, all_positive, missing_objects, bad_length, exact_zero = [], [], [], [], []
        value_min, value_max, soft_masks, nonfinite_masks = float("inf"), float("-inf"), 0, 0
        for idx, row in enumerate(anno):
            sid = str(row["shape_id"])
            mask = np.asarray(row["mask"])
            by_shape[sid].append(str(row["affordance"]))
            by_class[str(row["class"])] += 1
            by_aff[str(row["affordance"])] += 1
            value_min = min(value_min, float(mask.min()))
            value_max = max(value_max, float(mask.max()))
            soft_masks += int(((mask > 0) & (mask < 1)).any())
            nonfinite_masks += int(not np.isfinite(mask).all())
            if (mask == 0).all():
                exact_zero.append(idx)
            binary = mask >= .5
            by_class_aff[f"{row['class']}/{row['affordance']}"].append(int(binary.sum()))
            if not binary.any():
                empty.append(idx)
            if binary.all():
                all_positive.append(idx)
            if sid not in objects:
                missing_objects.append(sid)
            elif len(objects[sid]) != len(mask):
                bad_length.append(idx)
        shape_sets[split] = set(by_shape)
        annotation_keys[split] = {(str(a["shape_id"]), str(a["affordance"])) for a in anno}
        object_shapes = collections.Counter()
        nonfinite_objects = []
        point_hash_sets[split] = set()
        for sid, xyz in objects.items():
            xyz = np.asarray(xyz, dtype=np.float32)
            object_shapes[str(tuple(xyz.shape))] += 1
            if not np.isfinite(xyz).all():
                nonfinite_objects.append(str(sid))
            point_hash_sets[split].add(hashlib.sha256(np.ascontiguousarray(xyz).tobytes()).hexdigest())
        first_sid = str(anno[0]["shape_id"])
        report["splits"][split] = {
            "annotations": len(anno), "objects_container": type(objects).__name__,
            "objects": len(objects), "annotated_shapes": len(by_shape),
            "annotation_keys": sorted(anno[0]), "object_shape_example": list(np.asarray(objects[first_sid]).shape),
            "mask_shape_example": list(np.asarray(anno[0]["mask"]).shape),
            "mask_value_summary": {"min": value_min, "max": value_max,
                                   "masks_with_soft_values": soft_masks,
                                   "masks_with_nonfinite_values": nonfinite_masks},
            "empty_at_0_5": len(empty), "all_positive_at_0_5": len(all_positive),
            "exact_zero_masks": len(exact_zero),
            "empty_examples": [dict(index=i, shape_id=str(anno[i]["shape_id"]),
                                    cls=anno[i]["class"], affordance=anno[i]["affordance"],
                                    max_score=float(np.asarray(anno[i]["mask"]).max()))
                               for i in empty[:20]],
            "affordances_per_shape_counts": dict(sorted(collections.Counter(len(set(v)) for v in by_shape.values()).items())),
            "missing_objects": len(missing_objects), "bad_mask_length": len(bad_length),
            "duplicate_shape_affordance_rows": len(anno) - len(annotation_keys[split]),
            "pointcloud_validation": {"shapes": dict(object_shapes),
                                      "nonfinite_objects": nonfinite_objects,
                                      "unique_ordered_coordinate_hashes": len(point_hash_sets[split])},
            "class_counts": dict(sorted(by_class.items())), "affordance_counts": dict(sorted(by_aff.items())),
            "class_affordance_positive_points": {
                key: {"annotations": len(counts), "min": int(min(counts)),
                      "median": float(np.median(counts)), "max": int(max(counts))}
                for key, counts in sorted(by_class_aff.items())},
            "shape_examples": [{"shape_id": sid, "affordances": affs} for sid, affs in list(by_shape.items())[:10]],
        }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        report["split_shape_overlap"][f"{first}_{second}"] = {
            "shape_ids": len(shape_sets[first] & shape_sets[second]),
            "shape_affordance_pairs": len(annotation_keys[first] & annotation_keys[second]),
            "exact_ordered_coordinates": len(point_hash_sets[first] & point_hash_sets[second]),
            "examples": sorted(shape_sets[first] & shape_sets[second])[:20],
        }
    with (root / "Affordance-Question.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    report["questions"] = {"rows": len(rows), "columns": list(rows[0]), "examples": rows[:5]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_dir / "LASO_dataset" if args.inspect_only else download_and_extract(args.data_dir)
    report = inspect(root)
    archive = args.data_dir / "LASO_dataset.tar.gz"
    if archive.is_file():
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        report["archive"] = {"bytes": archive.stat().st_size, "sha256": digest.hexdigest()}
    output = args.data_dir / "laso_inventory.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"검사 결과 저장: {output}")
    for split, info in report["splits"].items():
        print(f"{split}: {info['annotations']} annotations, {info['annotated_shapes']} shapes, "
              f"empty={info['empty_at_0_5']}, all-positive={info['all_positive_at_0_5']}")
    print(json.dumps(report["split_shape_overlap"], ensure_ascii=False))


if __name__ == "__main__":
    main()

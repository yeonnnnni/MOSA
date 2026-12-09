"""두 LASO PartField cache를 변경하지 않고 전체 배열을 chunk 단위로 비교한다.

GPU나 모델을 생성하지 않는다. JSON 결과는 표준 출력, 진행 상황은 표준 오류에
기록한다. 필요하면 호출 셸에서 JSON 출력을 별도 파일로 저장할 수 있다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["val"])
    parser.add_argument("--chunk-shapes", type=int, default=8)
    args = parser.parse_args(argv)
    if args.chunk_shapes < 1 or len(set(args.splits)) != len(args.splits):
        parser.error("chunk 크기는 양수이고 split 지정에 중복이 없어야 함")
    return args


def dataset_identity(data_root, split):
    data_root = Path(data_root)
    # shape 순서 확인에 annotation의 ID만 사용한다. 모델/GT 평가를 수행하지 않는다.
    with (data_root / f"anno_{split}.pkl").open("rb") as stream:
        annotations = pickle.load(stream)
    ids = sorted({str(annotation["shape_id"]) for annotation in annotations})
    objects = data_root / f"objects_{split}.pkl"
    identity = dict(split=split, condition="clean",
                    shapes_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                    objects_bytes=objects.stat().st_size, objects_mtime_ns=objects.stat().st_mtime_ns,
                    assets_sha256=hashlib.sha256((ROOT / "runs/asset_manifest.json").read_bytes()).hexdigest())
    return identity, len(ids)


def load_complete_cache(root, split):
    directory = Path(root) / f"{split}_clean"
    meta, array = directory / "complete.json", directory / "features.npy"
    if not meta.is_file() or not array.is_file():
        raise RuntimeError(f"완료된 cache가 아님: {directory}; complete.json과 features.npy가 모두 필요함")
    metadata = json.loads(meta.read_text())
    values = np.load(array, mmap_mode="r", allow_pickle=False)
    return metadata, values


def compare_arrays(reference, candidate, chunk_shapes=8):
    if reference.shape != candidate.shape:
        raise ValueError("shape가 다른 배열은 점별로 비교할 수 없음")
    count = finite_count = exact_count = bad_reference = bad_candidate = 0
    square_error = reference_squares = candidate_squares = max_error = 0.0
    chunks = 0
    for start in range(0, len(reference), chunk_shapes):
        ref = np.asarray(reference[start:start + chunk_shapes], dtype=np.float64)
        cand = np.asarray(candidate[start:start + chunk_shapes], dtype=np.float64)
        finite_ref, finite_cand = np.isfinite(ref), np.isfinite(cand)
        valid = finite_ref & finite_cand
        count += ref.size
        bad_reference += int(ref.size - finite_ref.sum())
        bad_candidate += int(cand.size - finite_cand.sum())
        if not valid.all():
            ref, cand = ref[valid], cand[valid]
        finite_count += ref.size
        if ref.size:
            difference = ref - cand
            exact_count += int(np.count_nonzero(ref == cand))
            max_error = max(max_error, float(np.abs(difference).max()))
            square_error += float(np.square(difference).sum(dtype=np.float64))
            reference_squares += float(np.square(ref).sum(dtype=np.float64))
            candidate_squares += float(np.square(cand).sum(dtype=np.float64))
        chunks += 1
    reference_rms = float(np.sqrt(reference_squares / finite_count)) if finite_count else None
    candidate_rms = float(np.sqrt(candidate_squares / finite_count)) if finite_count else None
    rms = float(np.sqrt(square_error / finite_count)) if finite_count else None
    if reference_squares:
        relative_rms = float(np.sqrt(square_error / reference_squares))
    else:
        relative_rms = 0.0 if finite_count and square_error == 0 else None
    return dict(elements=count, finite_pairs=finite_count, chunks=chunks,
                reference_all_finite=bad_reference == 0, candidate_all_finite=bad_candidate == 0,
                reference_nonfinite_elements=bad_reference, candidate_nonfinite_elements=bad_candidate,
                metrics_basis="finite pairs", exact_equal_elements=exact_count,
                exact_equal_fraction=exact_count / finite_count if finite_count else None,
                max_absolute_error=max_error if finite_count else None,
                rms_difference=rms, relative_rms_difference=relative_rms,
                relative_rms_denominator="reference RMS", reference_rms=reference_rms, candidate_rms=candidate_rms)


def compare_split(reference_root, candidate_root, data_root, split, chunk_shapes):
    started = time.perf_counter()
    ref_meta, reference = load_complete_cache(reference_root, split)
    cand_meta, candidate = load_complete_cache(candidate_root, split)
    expected, shape_count = dataset_identity(data_root, split)
    metadata_keys = sorted(set(ref_meta) | set(cand_meta))
    differences = [key for key in metadata_keys if key not in ref_meta or key not in cand_meta or
                   ref_meta[key] != cand_meta[key]]
    ref_expected = ref_meta == expected
    cand_expected = cand_meta == expected
    expected_shape = (shape_count, 2048, 448)
    shape_equal = reference.shape == candidate.shape
    expected_arrays = reference.shape == candidate.shape == expected_shape
    dtype_equal = reference.dtype == candidate.dtype
    expected_dtype = reference.dtype == candidate.dtype == np.dtype("float16")
    comparable = not differences and ref_expected and cand_expected and expected_arrays and expected_dtype
    result = dict(split=split, metadata_equal=not differences, metadata_differences=differences,
                  reference_metadata=ref_meta, candidate_metadata=cand_meta,
                  reference_identity_matches_dataset=ref_expected, candidate_identity_matches_dataset=cand_expected,
                  reference_shape=list(reference.shape), candidate_shape=list(candidate.shape),
                  expected_shape=list(expected_shape), shape_equal=shape_equal,
                  reference_dtype=str(reference.dtype), candidate_dtype=str(candidate.dtype), dtype_equal=dtype_equal,
                  ordering=dict(reference_shapes_sha256=ref_meta.get("shapes_sha256"),
                                candidate_shapes_sha256=cand_meta.get("shapes_sha256"),
                                dataset_shapes_sha256=expected["shapes_sha256"],
                                matching_sorted_shape_id_hashes=(ref_meta.get("shapes_sha256") ==
                                    cand_meta.get("shapes_sha256") == expected["shapes_sha256"]),
                                basis="LASO 정렬 shape ID의 SHA256; npy 각 행 내부에 ID는 저장되지 않음"),
                  comparable=comparable, numeric_threshold_applied=False)
    if shape_equal:
        result["values"] = compare_arrays(reference, candidate, chunk_shapes)
    else:
        result["values"] = None
    result["seconds"] = time.perf_counter() - started
    return result


def main(argv=None):
    args = arguments(argv)
    result = dict(reference_root=str(args.reference_root.resolve()),
                  candidate_root=str(args.candidate_root.resolve()), data_root=str(args.data_root.resolve()),
                  chunk_shapes=args.chunk_shapes, mode="read-only; no GPU/model/test evaluation", splits={})
    for split in args.splits:
        print(f"[compare] {split}: 전체 cache 비교 시작", file=sys.stderr, flush=True)
        result["splits"][split] = compare_split(args.reference_root, args.candidate_root,
                                                args.data_root, split, args.chunk_shapes)
        print(f"[compare] {split}: 완료", file=sys.stderr, flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    invalid = any(not value["comparable"] or value["values"] is None or
                  not value["values"]["reference_all_finite"] or not value["values"]["candidate_all_finite"]
                  for value in result["splits"].values())
    return 2 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""이전 pilot의 test source shape를 제외한 후속 합성 장면 평가 집합.

기존 LASO 전체 test의 단일 물체 지표는 이미 평가되었다. 따라서 이 집합은
이전 합성 pilot에서 사용하지 않은 source shape와 새 배치의 후속 평가이며,
모든 연구 과정에서 완전히 미노출인 test라고 주장하지 않는다. GPU를 사용하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .scene_data import DEFAULT_CONDITIONS, LASOSceneDataset
except ImportError:
    from scene_data import DEFAULT_CONDITIONS, LASOSceneDataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20261203


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_manifest(path):
    path = Path(path)
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"장면 manifest는 비어 있지 않은 목록이어야 합니다: {path}")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("object_ids"), list) or not row["object_ids"]:
            raise ValueError(f"object_ids가 없는 장면 record: {path}")
    return rows


def _source_ids(rows):
    return {str(sid) for row in rows for sid in row["object_ids"]}


def _manifest_row(item):
    fields = ("scene_id", "family_id", "text", "affordance", "target_class", "layout",
              "n_objects", "target_mode", "negative_policy", "query_source", "object_ids",
              "object_classes", "sampled_positive_points")
    row = {key: item[key] for key in fields}
    for key in ("target_objects", "original_point_index", "isolated_to_scene", "source_centers", "source_scales"):
        row[key] = item[key].tolist()
    row["sampled_positive_points_per_object"] = [int((hm >= 0.5).sum()) for hm in item["isolated_heatmap"]]
    row["sampled_gt_sha256"] = hashlib.sha256(np.ascontiguousarray(item["heatmap"]).tobytes()).hexdigest()
    row["scene_xyz_sha256"] = hashlib.sha256(np.ascontiguousarray(item["xyz"]).tobytes()).hexdigest()
    return row


def build_alternative_test(data_root, prior_run, n_scenes=256, seed=DEFAULT_SEED):
    """고정된 후속 test dataset과 CPU 감사 결과를 반환한다.

    Args:
        data_root: LASO_dataset 디렉토리.
        prior_run: 이전 pilot의 manifests/test_scenes.json이 들어 있는 run 디렉토리.
        n_scenes: 네 조건을 모두 포함하는 장면 수. 기본 256=64 families.
        seed: 성능 확인 전에 정하는 sampling seed. 기본 20261203.

    Returns:
        (dataset, audit). 학습 데이터나 기존 validation을 생성·수정하지 않는다.
        dataset은 기존 LASOSceneDataset과 같은 반환 형식을 사용한다.
    """
    if n_scenes <= 0 or n_scenes % len(DEFAULT_CONDITIONS):
        raise ValueError("장면 수는 양수이며 네 조건으로 나누어져야 합니다.")
    prior_run = Path(prior_run).resolve()
    old_path = prior_run / "manifests/test_scenes.json"
    old_rows = _read_manifest(old_path)
    excluded = _source_ids(old_rows)
    dataset = LASOSceneDataset(data_root, split="test", n_scenes=n_scenes, seed=seed,
                              target_mode="mixed", negative_policy="class_constraint",
                              exclude_object_ids=excluded)
    if set(dataset.objects) & excluded or set(dataset.object_classes) & excluded:
        raise AssertionError("제외 source shape가 dataset에 남아 있습니다.")
    if any(sid in excluded for sid, _ in dataset.records):
        raise AssertionError("제외 source shape의 annotation이 남아 있습니다.")
    original_test_count = dataset.audit["object_counts"]["test"]
    if len(dataset.objects) + len(excluded) != original_test_count:
        raise ValueError("이전 manifest의 source ID가 현재 LASO test와 일치하지 않습니다.")
    samples = [dataset[i] for i in range(len(dataset))]
    rows = [_manifest_row(item) for item in samples]
    selected = _source_ids(rows)
    old_scene_ids = {str(row["scene_id"]) for row in old_rows}
    intersections = {"prior_test_source_ids": sorted(selected & excluded),
                     "prior_test_scene_ids": sorted({row["scene_id"] for row in rows} & old_scene_ids)}
    prior_artifacts = {"test_manifest": {"path": str(old_path), "sha256": _sha256(old_path)}}
    for split in ("train", "val"):
        path = prior_run / f"manifests/{split}_scenes.json"
        if path.is_file():
            intersections[f"prior_{split}_source_ids"] = sorted(selected & _source_ids(_read_manifest(path)))
            prior_artifacts[f"{split}_manifest"] = {"path": str(path), "sha256": _sha256(path)}
    if any(intersections.values()):
        raise AssertionError(f"이전 run과 source/scene 중복: {intersections}")
    counts = Counter()
    condition_counts = Counter()
    class_aff_counts = Counter()
    empty_object_cases = []
    for sample in samples:
        k = sample["n_objects"]
        condition_counts[f"k{k}/{sample['layout']}/{sample['target_mode']}"] += 1
        class_aff_counts[f"{sample['target_class']}/{sample['affordance']}"] += 1
        counts["scene_gt_empty"] += int(not (sample["heatmap"] >= .5).any())
        counts["pooled_target_gt_empty"] += int(not (sample["heatmap"][sample["target_mask"]] >= .5).any())
        counts["scenes_without_distractors"] += int(sample["target_mask"].all())
        assert len(set(sample["object_ids"])) == k
        for j, sid in enumerate(sample["object_ids"]):
            member = sample["object_index"] == j
            idx = sample["original_point_index"][member]
            assert len(idx) == len(np.unique(idx))
            is_target = sample["object_classes"][j] == sample["target_class"]
            assert bool(sample["target_objects"][j]) == is_target
            assert np.all(sample["target_mask"][member] == is_target)
            if is_target:
                np.testing.assert_array_equal(sample["heatmap"][member], dataset.records[(sid, sample["affordance"])]["mask"][idx])
                if not (sample["heatmap"][member] >= .5).any():
                    empty_object_cases.append({"scene_id": sample["scene_id"], "shape_id": sid,
                                               "affordance": sample["affordance"]})
            else:
                assert np.all(sample["heatmap"][member] == 0)
    for first in range(0, n_scenes, 4):
        two_apart, two_touch, four_apart, four_touch = samples[first:first+4]
        for left, right in ((two_apart, two_touch), (four_apart, four_touch)):
            assert left["object_ids"] == right["object_ids"] and left["text"] == right["text"]
            np.testing.assert_array_equal(left["original_point_index"], right["original_point_index"])
            np.testing.assert_array_equal(left["heatmap"], right["heatmap"])
        assert set(two_apart["object_ids"]) <= set(four_apart["object_ids"])
    audit = {
        "purpose": "이전 합성 pilot source를 제외한 후속 평가. 신규 test를 학습·모델 선택에 사용하지 않음",
        "exposure_caveat": "원본 LASO 전체 test의 단일 물체 평가는 이미 수행됨. 모든 연구 과정에서 완전 미노출인 test는 아님",
        "validation_policy": "이전 pilot validation을 그대로 사용. 모델·checkpoint 선택 후 후속 test 평가",
        "seed": int(seed), "n_scenes": int(n_scenes), "n_families": n_scenes // 4,
        "family_namespace": f"alternative_test_seed_{seed}",
        "n_prior_test_scenes": len(old_rows), "n_excluded_prior_test_source_ids": len(excluded),
        "n_original_test_source_ids": original_test_count, "n_available_source_ids_after_exclusion": len(dataset.objects),
        "n_selected_source_ids": len(selected), "n_sampled_class_affordance_groups": len(class_aff_counts),
        "n_eligible_class_affordance_groups": len(dataset.query_groups),
        "excluded_prior_test_source_ids": sorted(excluded), "selected_source_ids": sorted(selected),
        "intersections": intersections, "prior_artifacts": prior_artifacts,
        "condition_counts": dict(sorted(condition_counts.items())),
        "class_affordance_scene_counts": dict(sorted(class_aff_counts.items())),
        "gt_counts": dict(counts), "sampled_target_object_empty_occurrences": len(empty_object_cases),
        "sampled_target_object_empty_cases": empty_object_cases,
        "sampling_policy": "고정 seed, 균등 permutation, GT 기반 재표집 없음. empty AUC는 유효 표본 수와 함께 처리",
        "statistics_policy": "네 조건을 묶은 family를 비교 단위로 취급. 학습 seed 변동과 family 변동을 구분",
        "scene_data_sha256": _sha256(Path(__file__).with_name("scene_data.py")),
    }
    dataset.alternative_manifest = rows
    return dataset, audit


def write_alternative_artifacts(dataset, audit, output_dir):
    """평가 집합을 고정할 protocol, manifest, 감사 결과를 저장한다."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    contents = {"protocol.json": dataset.protocol(), "audit.json": audit,
                "test_scenes.json": dataset.alternative_manifest}
    for filename, value in contents.items():
        path = output_dir / filename
        payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if path.exists() and path.read_text() != payload:
            raise RuntimeError(f"기존 고정 집합을 덮어쓰지 않습니다: {path}")
        path.write_text(payload)
    return {name: str(output_dir / name) for name in contents}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/LASO_dataset")
    parser.add_argument("--prior-run", type=Path, default=ROOT / "runs/pilot_20261202")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/alternative_split_20261202")
    parser.add_argument("--n-scenes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    dataset, audit = build_alternative_test(args.data_root, args.prior_run, args.n_scenes, args.seed)
    paths = write_alternative_artifacts(dataset, audit, args.output)
    print(json.dumps({"artifacts": paths, "scenes": len(dataset), "families": audit["n_families"],
                      "excluded_sources": audit["n_excluded_prior_test_source_ids"],
                      "selected_sources": audit["n_selected_source_ids"],
                      "intersections": audit["intersections"], "gt_counts": audit["gt_counts"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

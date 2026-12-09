"""고정 A/C/E의 n4·5·6 Test에서 크기·위치를 맞춘 단독 대조군을 평가한다.

기존 검증된 단독 평가 경로를 재사용하고, 전체 장면 지표는 완료된 paired
count 평가에서 읽는다. GT 경계는 원인 진단 입력 구성에만 쓰며 Ours가 아니다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "espresso"))

from experiments.evaluate_scene_v3_test import atomic_json, atomic_npz, digest, grouped_metrics, now
from experiments.evaluate_count_layout_v4 import checkpoint_info, load_model, validate_samples
from experiments.evaluate_test_controls_v3 import VIEWS, cache_controls, cpu_audit, score_controls


def choose(source, counts, smoke):
    samples = [s for s in source.samples if s["n_objects"] in counts]
    if smoke:
        shape = sorted({s["target_shape_id"] for s in samples})[0]
        samples = [s for s in samples if s["target_shape_id"] == shape and s["gap_key"] == "close"]
    ids = sorted({s["geometry_id"] for s in samples})
    groups = Counter((s["source_annotation_index"], s["n_objects"], s["gap_key"]) for s in samples)
    if any(n != 1 for n in groups.values()):
        raise ValueError("annotation/count/gap가 중복됨")
    expected = len(counts) * (1 if smoke else 3)
    by_annotation = Counter(s["source_annotation_index"] for s in samples)
    if not samples or set(by_annotation.values()) != {expected}:
        raise ValueError("같은 annotation에 대한 물체 수·간격 대응 조건 누락")
    return samples, ids


def references(args, source, selected):
    infos, scenes, fingerprints = {}, {}, {}
    for name in ("A", "C", "E"):
        directory = args.test_root / "eval" / f"{name}_{args.setting}_count"
        result_path = directory / "results.json"
        result = json.loads(result_path.read_text())
        if not all(result.get(k) for k in ("done", "finished", "full_evaluation")):
            raise ValueError("완료한 전체 paired count 평가만 참조 가능")
        if result["manifest_sha256"] != digest(args.manifest):
            raise ValueError("count 평가와 대조군의 원본 manifest가 다름")
        metric_path = Path(result["metrics_file"])
        if digest(metric_path) != result["metrics_sha256"]:
            raise ValueError("기존 count metric SHA256 불일치")
        info = checkpoint_info(result["checkpoint"], args.setting, result["checkpoint_sha256"])
        infos[name] = info
        fingerprints[str(result_path)] = digest(result_path)
        fingerprints[str(metric_path)] = result["metrics_sha256"]
        with np.load(metric_path, allow_pickle=False) as z:
            if z["sample_ids"].tolist() != [s["sample_id"] for s in source.samples]:
                raise ValueError("기존 metric의 전체 sample 순서가 원본과 다름")
            lookup = {s: i for i, s in enumerate(z["sample_ids"].tolist())}
            rows = np.asarray([lookup[s["sample_id"]] for s in selected])
            if not np.array_equal(z["source_annotation_indices"][rows],
                                  [s["source_annotation_index"] for s in selected]):
                raise ValueError("기존 metric의 annotation 대응 불일치")
            scenes[name] = {"scene": z["metrics"][rows], "target": z["target_crop_metrics"][rows]}
    if len({i["source_checkpoint_sha256"] for i in infos.values()}) != 1:
        raise ValueError("같은 설정 A/C/E의 PartField 가중치가 다름")
    return infos, scenes, fingerprints


def run(args):
    from experiments.scene_dataset_v3 import SceneDatasetV3
    source = SceneDatasetV3(args.manifest)
    validate_samples(source)
    selected, ids = choose(source, args.counts, args.smoke)
    audit = cpu_audit(source, ids)
    audit.update(n_samples=len(selected), n_shapes=len({s["target_shape_id"] for s in selected}),
                 n_annotations=len({s["source_annotation_index"] for s in selected}),
                 counts=args.counts, paired_annotation_count_gap_complete=True)
    if args.cpu_check:
        print(json.dumps(audit, ensure_ascii=False))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("이 추가 진단은 물리 GPU 2만 사용함")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 2 한 개가 필요함")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    started = time.perf_counter()
    infos, scenes, references_sha = references(args, source, selected)
    shape_ids = sorted({s["target_shape_id"] for s in selected})
    files = [Path(__file__), ROOT / "experiments/evaluate_test_controls_v3.py",
             ROOT / "experiments/evaluate_count_layout_v4.py",
             ROOT / "experiments/evaluate_scene_v3_test.py",
             ROOT / "experiments/scene_dataset_v3.py", ROOT / "espresso/espresso/model.py",
             ROOT / "espresso/espresso/metrics.py", ROOT / "experiments/local_field_ablation.py",
             ROOT / "experiments/cache_local_neighbors_v3.py"]
    identity = dict(setting=args.setting, manifest=str(args.manifest.resolve()),
                    manifest_sha256=digest(args.manifest), checkpoint_info=infos,
                    source_sha256={str(f): digest(f) for f in files}, references_sha256=references_sha,
                    geometry_ids=ids, counts=args.counts, smoke=args.smoke, n_samples=len(selected),
                    n_annotations=audit["n_annotations"], n_shapes=len(shape_ids),
                    cache_batch=args.cache_batch, eval_batch=args.eval_batch,
                    training=False, selection_uses_test=False,
                    policy="GT 대상 경계는 단독 원인 진단에만 사용; 실제 Ours에는 미입력",
                    normalization="PartField와 decoder PE 모두 재정규화 우회; 원래 점과 soft GT 보존",
                    precision="BF16 encoder/decoder, FP16 특징 공유; 단독 text cache와 기존 scene batch의 비트 동일성은 주장하지 않음",
                    scene_metrics="동일 checkpoint와 원본 paired Test의 완료 metric을 sample ID로 대응하여 재사용")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = args.out / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != identity:
            raise ValueError("기존 실행 identity 불일치")
        if (args.out / "results.json").exists():
            previous = json.loads((args.out / "results.json").read_text())
            if previous.get("done") and previous["metrics_sha256"] == digest(args.out / "sample_metrics.npz"):
                print("동일 평가가 이미 완료됨", flush=True)
                return previous
    elif any(args.out.iterdir()):
        raise FileExistsError("기존 출력은 덮어쓰지 않음")
    atomic_json(protocol, identity)
    args.started = True
    atomic_json(args.out / "cpu_audit.json", audit)
    records = cache_controls(args, source, shape_ids, ids, infos["A"], identity)
    models = {name: load_model(info) for name, info in infos.items()}
    from experiments.evaluate_scene_dataset_v3 import install_text_cache
    for model in models.values():
        install_text_cache(model, [s["query_en"] for s in selected])
    controls = score_controls(args, source, selected, records, models)
    atomic_json(args.out / "decoder_frame_audit.json",
                {name: model.control_frame_audit for name, model in models.items()})
    checks = {str(args.manifest): identity["manifest_sha256"],
              **identity["source_sha256"], **references_sha}
    for info in infos.values():
        checks[info["checkpoint"]] = info["checkpoint_sha256"]
        checks[info["source_checkpoint"]] = info["source_checkpoint_sha256"]
    if any(digest(path) != sha for path, sha in checks.items()):
        raise ValueError("진단 도중 고정 입력·코드·checkpoint·참조 결과가 바뀜")
    heldout = np.asarray([s["heldout"] for s in selected])
    counts = np.asarray([s["n_objects"] for s in selected])
    sample_ids = [s["sample_id"] for s in selected]
    arrays = dict(sample_ids=np.asarray(sample_ids), n_objects=counts, heldout=heldout,
                  geometry_ids=np.asarray([s["geometry_id"] for s in selected]),
                  gap_key=np.asarray([s["gap_key"] for s in selected]),
                  source_annotation_indices=np.asarray([s["source_annotation_index"] for s in selected]))
    output = {}
    for name in models:
        output[name] = {}
        for view, values in {**controls[name], **scenes[name]}.items():
            output[name][view] = grouped_metrics(values, selected, heldout, counts, sample_ids)
            arrays[name + "_" + view] = values
    atomic_npz(args.out / "sample_metrics.npz", **arrays)
    result = dict(done=True, finished=True, split="test", setting=args.setting, smoke=args.smoke,
                  full_selected_subset=not args.smoke, n_samples=len(selected),
                  n_annotations=audit["n_annotations"], n_shapes=len(shape_ids), n_geometries=len(ids),
                  counts=args.counts, models=output, training=False, selection_uses_test=False,
                  elapsed_seconds=time.perf_counter()-started, finished_at=now(),
                  protocol_sha256=digest(protocol), metrics_sha256=digest(args.out / "sample_metrics.npz"),
                  cuda_visible_devices="2", peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(args.out / "results.json", result)
    lines = ["# 물체 수 4·5·6개 장면의 크기·위치 대조군", "",
             f"설정 {args.setting}. 같은 annotation {audit['n_annotations']}개, 대응 Test {len(selected):,}개.", "",
             "GT 경계 기반 단독 진단이며 실제 방법의 입력 조건이 아님. E 정의와 checkpoint는 고정함.", "",
             "| 물체 수 | 모델 | 일반 단독 | 축소 단독 | 축소+위치 단독 | 장면 대상 crop | 장면 전체 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for count in args.counts:
        for name in models:
            values = [output[name][v]["groups"][f"n{count}"]["aIoU"] for v in (*VIEWS, "target", "scene")]
            lines.append(f"| {count} | {name} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines += ["", "수치는 aIoU(%). 앞 네 열은 같은 대상 2,048점, 마지막 열은 장면 전체를 채점함.",
              "일반 단독은 같은 원본 예측을 count/gap에 대응시켰음. 같은 annotation의 반복 조건은 독립 표본이 아님.",
              "장면 대상 crop/전체는 동일 paired count Test의 완료 결과를 재사용함.",
              "단독 입력에서는 PartField와 decoder PE의 재정규화를 모두 우회했고 실제 입력 좌표를 검사함.",
              "단독은 text cache, 장면은 기존 batch text 추론이므로 극소한 차이에 비트 동일성을 주장하지 않음.",
              "이 결과는 A/C/E 혼합 2·3개 학습 모델의 진단이며 count별 새 학습 모델의 순수 개수 효과를 분리한 결과는 아님."]
    (args.out / "report.md").write_text("\n".join(lines)+"\n")
    atomic_json(args.out / "status.json", dict(done=True, phase="complete", updated_at=now(),
                                              elapsed_seconds=result["elapsed_seconds"]))
    print(json.dumps(dict(done=True, setting=args.setting, n_samples=len(selected),
                         elapsed_seconds=result["elapsed_seconds"])), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setting", choices=("seen", "unseen"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("/4T/data/affordance/datasets/scene_count_layout_v4_20261208/test.json"))
    p.add_argument("--test-root", type=Path, default=Path("/4T/data/affordance/runs/count_layout_v4_20261208_1920"))
    p.add_argument("--counts", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--cache-batch", type=int, default=8)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if sorted(set(args.counts)) != args.counts or not set(args.counts) <= {4, 5, 6}:
        p.error("counts는 4·5·6 중 중복 없이 오름차순으로 지정")
    try:
        run(args)
    except BaseException:
        if getattr(args, "started", False):
            atomic_json(args.out / "error.json", dict(at=now(), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()

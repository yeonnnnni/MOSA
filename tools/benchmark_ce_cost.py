"""C/E의 같은 GPU·입력·정밀도 추론 비용을 실측한다. 학습/모델 선택은 하지 않는다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import csv
import gc
import importlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "espresso/espresso/model.py").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "espresso")]
import torch
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.evaluate_scene_v3_test import checkpoint_info, COMPACT_LOADERS
from experiments.cache_scene_v3_training import SceneFeatureCache
from experiments.cache_local_neighbors_v3 import compute_neighbors, LocalNeighborCache
from experiments.train_scene_v3_frozen import UnavailableVision
from experiments.repro_paths import resolve_source_checkpoint

JOBS = [("seen", "C", "C_scene_none_seen"), ("seen", "E", "E_scene_full_seen_s42"),
        ("unseen", "C", "C_scene_none_unseen"), ("unseen", "E", "E_scene_full_unseen_s42")]


def test_result_path(test_root, setting, name, legacy_folder):
    """원래 결과 폴더와 제출본 run_main의 MODEL_setting 폴더를 허용한다."""
    candidates = [Path(test_root) / legacy_folder / "results.json",
                  Path(test_root) / f"{name}_{setting}" / "results.json"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("비용 측정용 Test 결과가 없음: " + ", ".join(map(str, candidates)))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def measure(fn, warmup, repeats):
    with torch.inference_mode():
        for _ in range(warmup):
            result = fn()
            torch.cuda.synchronize()
            del result
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        wall, events = [], []
        for _ in range(repeats):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            begun = time.perf_counter()
            start.record()
            result = fn()
            stop.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - begun) * 1000)
            events.append(start.elapsed_time(stop))
            assert torch.isfinite(result).all()
            del result
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    return dict(wall_ms=wall, cuda_event_ms=events,
                wall_median_ms=float(np.median(wall)), wall_mean_ms=float(np.mean(wall)),
                wall_p90_ms=float(np.percentile(wall, 90)),
                cuda_event_median_ms=float(np.median(events)),
                baseline_allocated_gib=baseline_allocated / 2**30,
                baseline_reserved_gib=baseline_reserved / 2**30,
                peak_allocated_gib=peak_allocated / 2**30,
                peak_reserved_gib=peak_reserved / 2**30,
                incremental_peak_allocated_gib=(peak_allocated - baseline_allocated) / 2**30)


def selected_inputs(dataset):
    result = []
    for n in (2, 3):
        used = set()
        for gap in ("touch", "close", "moderate"):
            i = next(i for i, row in enumerate(dataset.samples)
                     if row["n_objects"] == n and row["gap_key"] == gap
                     and row["target_shape_id"] not in used)
            item = dataset.sample(i)
            used.add(item["target_shape_id"])
            result.append(dict(index=i, sample_id=item["sample_id"], n_objects=n,
                               n_points=len(item["xyz"]), geometry_id=item["geometry_id"],
                               gap_key=gap, xyz=item["xyz"].copy(), query_en=item["query_en"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/cost")
    parser.add_argument("--test-root", type=Path, default=ROOT / "outputs/test")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/test.json")
    parser.add_argument("--cache-root", type=Path, default=ROOT / "outputs/features")
    parser.add_argument("--neighbor-root", type=Path, default=ROOT / "outputs/neighbors/test")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible in {"0", "1", "2"}, "사용자가 허용한 물리 GPU 0/1/2 하나만 지정해야 함"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dataset = SceneDatasetV3(args.manifest)
    inputs = selected_inputs(dataset)
    neighbor_cache = LocalNeighborCache(
        args.neighbor_root, dataset,
        mode="nearest", view="scene")
    protocol = dict(created_at=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(0), physical_gpu=visible, batch_size=1,
        torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
        cpu_threads=4, interop_threads=1, warmup=args.warmup, repeats=args.repeats,
        precision="FP32 model/input, CUDA BF16 autocast, TF32 enabled; 원래 평가 코드와 동일",
        source_manifest=str(args.manifest), source_manifest_sha256=digest(args.manifest),
        inputs=[{k: v for k, v in row.items() if k != "xyz"} for row in inputs],
        timing="반복 전후 CUDA synchronize + perf_counter, CUDA events 보조 기록; warmup 제외",
        selection="각 물체 수에서 touch/close/moderate 한 장면씩, 서로 다른 대상 형상; Test 점수 미사용",
        io="모델/데이터 로딩, 입력 xyz의 최초 H2D, 디스크 I/O, metric 계산 제외",
        text="매 호출 원문 질문 tokenizer + text encoder 실행; text feature cache 없음",
        memory="PyTorch max_memory_allocated/reserved, 모델과 GPU상주 입력 포함; 드라이버 전체메모리와 다름",
        stages={
            "partfield": "PartField forward만; 모델 전체는 GPU에 상주하므로 peak는 전체모델 baseline을 포함",
            "end_to_end": "PartField + text + decoder + sigmoid, E는 원래 forward의 CPU cKDTree 및 이웃 H2D 포함",
            "cached_head": "GPU상주 FP16 cache를 FP32로 바꾼 feature + text + decoder + sigmoid; E 이웃 GPU상주, PF/kNN/I/O 제외",
            "cached_head_online_knn": "GPU상주 feature + text + decoder + sigmoid; E 원래 CPU cKDTree/이웃 H2D 포함, PF/I/O 제외"},
        limitations=["독립 학습 반복이 아닌 추론 반복; 대표 형상 6개의 시간 측정으로 전체 Test 평균시간을 의미하지 않음",
                     "다른 GPU의 실행으로 CPU/전력 공유 영향이 남을 수 있음",
                     "PartField 특징 캐시 추출시간은 별도 stage이며 cached_head를 end-to-end로 부르면 안 됨",
                     "학습시간은 신규 학습 없이 기존 관측값만 별도 보고"])
    save(args.out / "protocol.json", protocol)
    records, validation, parameters = [], [], []
    for setting, name, folder in JOBS:
        result = json.loads(test_result_path(args.test_root, setting, name, folder).read_text())
        checkpoint = resolve_source_checkpoint(result["checkpoint"], result["checkpoint_sha256"])
        info = checkpoint_info(checkpoint, setting, result["checkpoint_sha256"])
        loader_module = importlib.import_module(COMPACT_LOADERS[info["source_format"]])
        model, metadata = loader_module.load_scene_v3_checkpoint(info["checkpoint"], setting=setting, with_vision=True)
        model.eval().requires_grad_(False)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        cache = SceneFeatureCache(args.cache_root / setting / "test",
                                  dataset, checkpoint_sha256=info["source_checkpoint_sha256"])
        params = dict(setting=setting, model=name, selected_epoch=info["selected_epoch"],
                      checkpoint=info["checkpoint"], checkpoint_sha256=info["checkpoint_sha256"],
                      source_checkpoint_sha256=info["source_checkpoint_sha256"],
                      total_parameters=sum(p.numel() for p in model.parameters()),
                      partfield_parameters=sum(p.numel() for p in model.vision.parameters()),
                      local_parameters=sum(p.numel() for p in model.local_adapter.parameters()) if hasattr(model, "local_adapter") else 0)
        parameters.append(params)
        tensors = []
        for sample in inputs:
            xyz = torch.from_numpy(sample["xyz"]).unsqueeze(0).cuda()
            feature = torch.from_numpy(np.array(cache.feature_for_geometry(sample["geometry_id"]))).unsqueeze(0).cuda().float()
            pair = neighbor_cache.for_geometry(sample["geometry_id"])
            neighbors = (torch.from_numpy(np.array(pair[0], dtype=np.int64)).unsqueeze(0).cuda(),
                         torch.from_numpy(np.array(pair[1], dtype=np.float32)).unsqueeze(0).cuda())
            # 캐시와 원래 온라인 계산은 점 순서/거리 동률 규칙까지 같아야 한다.
            online = compute_neighbors(sample["xyz"], mode="nearest", seed=42)
            assert np.array_equal(pair[0], online[0]) and np.array_equal(pair[1], online[1])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                live_features = model.vision(xyz)
                live_pred = model(xyz, [sample["query_en"]], point_feat=live_features,
                                  **({"neighbors": neighbors} if name == "E" else {})).sigmoid()
                cached_pred = model(xyz, [sample["query_en"]], point_feat=feature,
                                    **({"neighbors": neighbors} if name == "E" else {})).sigmoid()
            assert live_features.shape == feature.shape == (1, sample["n_points"], 448)
            assert live_pred.shape == cached_pred.shape == (1, sample["n_points"])
            assert torch.isfinite(live_pred).all() and torch.isfinite(cached_pred).all()
            validation.append(dict(setting=setting, model=name, sample_id=sample["sample_id"],
                n_points=sample["n_points"], neighbor_cache_exact_match=True,
                feature_live_vs_fp16_cache_mean_abs=float((live_features-feature).abs().mean()),
                feature_live_vs_fp16_cache_max_abs=float((live_features-feature).abs().max()),
                prediction_live_vs_cache_max_abs=float((live_pred-cached_pred).abs().max()),
                normalized_xyz_max_abs_difference=float((model.vision.normalize(xyz)-torch.from_numpy(dataset.sample(sample["index"])["normalized_xyz"]).cuda()).abs().max())))
            del live_features, live_pred, cached_pred
            tensors.append((sample, xyz, feature, neighbors))
        for stage in ("partfield", "end_to_end"):
            for sample, xyz, feature, neighbors in tensors:
                def fn():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return model.vision(xyz) if stage == "partfield" else model(xyz, [sample["query_en"]]).sigmoid()
                record = dict(setting=setting, model=name, stage=stage, n_objects=sample["n_objects"],
                              n_points=sample["n_points"], sample_id=sample["sample_id"],
                              **measure(fn, args.warmup, args.repeats))
                records.append(record)
                print(json.dumps({k: record[k] for k in ("setting", "model", "stage", "n_objects", "wall_median_ms", "peak_allocated_gib")}), flush=True)
                save(args.out / "partial.json", dict(parameters=parameters, records=records, validation=validation))
        model.vision = UnavailableVision()
        gc.collect()
        torch.cuda.empty_cache()
        for stage in (["cached_head", "cached_head_online_knn"] if name == "E" else ["cached_head"]):
            for sample, xyz, feature, neighbors in tensors:
                def fn():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return model(xyz, [sample["query_en"]], point_feat=feature,
                                     **({"neighbors": neighbors} if name == "E" and stage == "cached_head" else {})).sigmoid()
                record = dict(setting=setting, model=name, stage=stage, n_objects=sample["n_objects"],
                              n_points=sample["n_points"], sample_id=sample["sample_id"],
                              **measure(fn, args.warmup, args.repeats))
                records.append(record)
                print(json.dumps({k: record[k] for k in ("setting", "model", "stage", "n_objects", "wall_median_ms", "peak_allocated_gib")}), flush=True)
                save(args.out / "partial.json", dict(parameters=parameters, records=records, validation=validation))
        del model, tensors, cache, xyz, feature, neighbors
        gc.collect()
        torch.cuda.empty_cache()
    aggregate = []
    for key in sorted({(r["setting"], r["model"], r["stage"], r["n_objects"]) for r in records}):
        group = [r for r in records if (r["setting"], r["model"], r["stage"], r["n_objects"]) == key]
        assert len(group) == 3
        flat = sum([r["wall_ms"] for r in group], [])
        aggregate.append(dict(setting=key[0], model=key[1], stage=key[2], n_objects=key[3], n_points=key[3]*2048,
            n_geometries=len(group), repeats_per_geometry=args.repeats,
            wall_median_ms=float(np.median(flat)), wall_mean_ms=float(np.mean(flat)),
            wall_p90_ms=float(np.percentile(flat,90)),
            peak_allocated_gib=max(r["peak_allocated_gib"] for r in group),
            peak_reserved_gib=max(r["peak_reserved_gib"] for r in group),
            incremental_peak_allocated_gib=max(r["incremental_peak_allocated_gib"] for r in group)))
    final = dict(protocol=protocol, finished=True, finished_at=datetime.now(timezone.utc).isoformat(),
                 parameters=parameters, validation=validation, records=records, aggregate=aggregate)
    save(args.out / "cost_results.json", final)
    with (args.out / "cost_summary.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    with (args.out / "cost_parameters.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(parameters[0]));writer.writeheader();writer.writerows(parameters)
    print("비용 측정 완료", flush=True)


if __name__ == "__main__":
    main()

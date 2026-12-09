"""1~3개 물체의 점 수에 따른 실제 baseline 추론 시간·메모리만 측정한다.

기존 checkpoint와 좌표 정규화를 그대로 사용한다. 성능 평가는 하지 않으며,
총 2048점 조건은 물체별 균등 할당 후 고정 난수로 뽑는 비용 비교 전용 조건이다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_rule_baseline import build_model, digest


def summarize(values):
    return {key: float(value) for key, value in zip(
        ('median_ms', 'mean_ms', 'p10_ms', 'p90_ms', 'min_ms', 'max_ms'),
        (np.median(values), np.mean(values), np.quantile(values, .1),
         np.quantile(values, .9), np.min(values), np.max(values)))}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=40)
    args = parser.parse_args()
    assert not args.out.exists()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = ROOT / 'runs/raw_scale_scene_20261208'
    manifest_path = run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    scenes = {s['scene_id']: s for s in manifest['scenes']}
    case_data = {}
    for k in (2, 3):
        with np.load(scenes[f'K{k}_near_mug_grasp']['npz_file']) as z:
            case_data[k] = {name: z[name] for name in z.files}
    query = scenes['K2_near_mug_grasp']['query_en']
    coordinates = {'one_full': case_data[2]['isolated_xyz'][0]}
    info = {'one_full': {'n_objects': 1, 'point_counts': [2048], 'sampling': 'original'}}
    rng = np.random.default_rng(42)
    for k in (2, 3):
        full = f'{k}_full'
        coordinates[full] = case_data[k]['xyz']
        info[full] = {'n_objects': k, 'point_counts': [2048] * k, 'sampling': 'original'}
        counts = [2048 // k + (i < 2048 % k) for i in range(k)]
        ids = np.concatenate([rng.choice(2048, size=n, replace=False) + i * 2048
                              for i, n in enumerate(counts)])
        fixed = f'{k}_total2048'
        coordinates[fixed] = case_data[k]['xyz'][ids]
        info[fixed] = {'n_objects': k, 'point_counts': counts,
                      'sampling': 'equal quota per known source object, seeded random without replacement; timing only'}
    tensors = {k: torch.from_numpy(v.astype(np.float32)).unsqueeze(0).cuda()
               for k, v in coordinates.items()}
    checkpoint = ROOT / 'runs/local_aug_final50_20261207_2154/snapshots/seen/best.pt'
    checksum = digest(checkpoint)
    print('checkpoint 복원 시작', flush=True)
    model, epoch = build_model(checkpoint, 'seen')

    def forward(key):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(tensors[key], [query]).sigmoid()
        assert pred.shape[-1] == tensors[key].shape[1]
        return pred

    for _ in range(10):
        for key in tensors:
            output = forward(key)
            del output
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    timings = {key: [] for key in tensors}
    peaks = {key: [] for key in tensors}
    # 측정 순서를 섞어 GPU 클럭·다른 작업의 시간 변화 영향을 줄인다.
    for _ in range(args.repeats):
        for key in rng.permutation(list(tensors)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output = forward(key)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            timings[key].append(elapsed_ms)
            peaks[key].append(torch.cuda.max_memory_allocated())
            assert bool(torch.isfinite(output).all())
            del output
    rows = []
    for key in tensors:
        row = dict(condition=key, **info[key], n_points=int(tensors[key].shape[1]),
                   **summarize(timings[key]),
                   peak_allocated_gib=max(peaks[key]) / 2**30,
                   extra_peak_over_resident_gib=(max(peaks[key]) - baseline_bytes) / 2**30,
                   raw_wall_ms=timings[key])
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'raw_wall_ms'}, ensure_ascii=False), flush=True)
    report = dict(
        checkpoint=str(checkpoint), checkpoint_sha256=checksum, selected_epoch=epoch,
        benchmark_source_sha256=digest(Path(__file__)), manifest_sha256=digest(manifest_path),
        gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        precision='BF16 autocast; TF32 allowed', batch_size=1, cpu_threads=4,
        torch_version=torch.__version__, warmup_per_condition=10, repeats_per_condition=args.repeats,
        normalization='original whole-input bbox center + longest side 1.8',
        timing_scope='wall clock with CUDA synchronization; complete model forward plus sigmoid; GPU-resident xyz; text tokenization included',
        excludes=['checkpoint loading', 'dataset loading', 'CPU metric calculation', 'plotting', 'backward and optimizer'],
        feature_cache=False, training_run=False, model_resident_and_inputs_gib=baseline_bytes / 2**30,
        source_scope='one selected geometry per point-count condition; hardware-specific microbenchmark',
        query_en=query, rows=rows, finished_at=datetime.now(timezone.utc).isoformat())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

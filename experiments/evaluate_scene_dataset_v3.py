"""합의된 LASO 합성 장면에서 고정된 단일 물체 baseline을 평가한다.

전체 장면과 Question0만 추론에 사용한다. 물체 경계는 GT 구성과 진단에만 쓴다.
동일 장면의 여러 질문에는 PartField 특징을 재사용하고, 같은 질문의 text 특징도
재사용한다. 원본 단일 물체 예측은 형상별로 한 번 저장한다. 출력은 4T에 둔다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_rule_baseline import build_model, digest, metrics
from espresso.model import PartFieldEncoder


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def tensor(points):
    return torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).unsqueeze(0).cuda()


def safe_difference(a, b):
    if a is None or b is None:
        return None
    return float(a - b)


def score_maps(pred, gt):
    """기존 LASO 지표를 그대로 계산하며 GT 양성점이 없으면 NaN을 null로 기록한다."""
    return jsonable(metrics(pred, gt))


def mean_valid(rows, name):
    values = [r[name] for r in rows if r.get(name) is not None]
    return float(np.mean(values)) if values else None


SUMMARY_KEYS = (
    'scene_aIoU', 'scene_AUC', 'scene_SIM', 'scene_MAE',
    'target_aIoU', 'target_AUC', 'target_SIM', 'target_MAE',
    'isolated_aIoU', 'isolated_AUC', 'isolated_SIM', 'isolated_MAE',
    'target_minus_isolated_aIoU_pp', 'scene_minus_isolated_aIoU_pp',
    'non_target_positive_rate', 'non_target_mean_score', 'non_target_score_mass_fraction',
    'target_positive_recall', 'target_positive_precision', 'target_scale_ratio',
    'centered_aIoU', 'matched_aIoU', 'centered_minus_isolated_aIoU_pp',
    'target_minus_matched_aIoU_pp',
)


def summarize_rows(rows):
    answer = {
        'n_cases': len(rows),
        'n_valid_scene_aIoU': sum(r.get('scene_aIoU') is not None for r in rows),
        'n_zero_positive_gt': sum(r['target_gt_positive_points'] == 0 for r in rows),
        'n_geometries': len({r['geometry_id'] for r in rows}),
        'n_target_shapes': len({r['target_shape_id'] for r in rows}),
    }
    answer.update({key: mean_valid(rows, key) for key in SUMMARY_KEYS})
    # 원본 단일 성능은 6조건으로 중복 집계하지 않은 값도 별도로 기록한다.
    unique = {r['source_annotation_index']: r for r in rows}
    answer['unique_isolated_aIoU'] = mean_valid(list(unique.values()), 'isolated_aIoU')
    answer['n_unique_annotations'] = len(unique)
    return answer


def all_summaries(rows):
    result = {'all': summarize_rows(rows)}
    for keys in (
        ('n_objects',), ('gap_key',), ('n_objects', 'gap_key'), ('target_class',),
        ('affordance',), ('target_class', 'affordance'), ('heldout_pair',),
        ('n_objects', 'target_slot'), ('heldout_pair', 'n_objects', 'gap_key'),
    ):
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(row[k] for k in keys)].append(row)
        result['by_' + '_'.join(keys)] = [
            dict(zip(keys, group), **summarize_rows(group_rows))
            for group, group_rows in sorted(grouped.items(), key=lambda v: str(v[0]))
        ]
    return result


def failure_rankings(rows, limit=30):
    valid = [r for r in rows if r.get('target_aIoU') is not None]
    good_alone = [r for r in valid if r.get('isolated_aIoU', 0) >= 30]
    fields = (
        'sample_id', 'geometry_id', 'target_class', 'affordance', 'query_en',
        'n_objects', 'gap_key', 'target_slot', 'heldout_pair', 'isolated_aIoU',
        'scene_aIoU', 'target_aIoU', 'target_minus_isolated_aIoU_pp',
        'non_target_positive_rate', 'non_target_score_mass_fraction',
        'target_scale_ratio', 'prediction_file', 'prediction_row',
    )
    select = lambda group: [{k: r.get(k) for k in fields} for r in group[:limit]]
    return {
        'largest_target_drop': select(sorted(valid, key=lambda r: r['target_minus_isolated_aIoU_pp'])),
        'largest_drop_from_good_isolated': select(sorted(good_alone, key=lambda r: r['target_minus_isolated_aIoU_pp'])),
        'highest_distractor_false_positive': select(sorted(valid, key=lambda r: -r['non_target_positive_rate'])),
        'lowest_scene_aIoU': select(sorted(valid, key=lambda r: r['scene_aIoU'])),
        'best_scene_aIoU': select(sorted(valid, key=lambda r: -r['scene_aIoU'])),
        'largest_target_improvement': select(sorted(valid, key=lambda r: -r['target_minus_isolated_aIoU_pp'])),
    }


def install_text_cache(model, queries):
    """eval 상태의 동일 질문을 한 번씩 추출한다. 가중치와 decoder는 변경하지 않는다."""
    original = model.text.forward
    cached = {}
    for query in sorted(set(queries)):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            cached[query] = tuple(t.detach() for t in original([query], torch.device('cuda')))

    def cached_forward(texts, device):
        return tuple(torch.cat([cached[text][i] for text in texts], dim=0) for i in range(3))

    model.text.forward = cached_forward
    return original, len(cached)


def predict(model, xyz, queries, *, fixed_frame=False, point_feat=None):
    """fixed_frame은 이미 정규화한 단독 대조군의 크기·위치를 보존한다."""
    context = patch.object(PartFieldEncoder, 'normalize', staticmethod(lambda x: x)) if fixed_frame else nullcontext()
    with context, torch.autocast('cuda', dtype=torch.bfloat16):
        pred = model(xyz, queries, point_feat=point_feat).sigmoid().float().cpu().numpy()
    assert pred.shape == (len(queries), xyz.shape[1]) and np.isfinite(pred).all()
    return pred


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--setting', choices=['seen', 'unseen'], required=True)
    parser.add_argument('--out', type=Path, required=True, help='4T 저장 경로. setting 하위 폴더는 자동 추가하지 않음.')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--max-geometries', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--controls-geometries', type=int, default=0, help='크기/위치 단독 대조군을 추가할 geometry 수')
    parser.add_argument('--save-features', action='store_true', help='선택적으로 geometry별 float32 PartField 특징도 4T에 저장')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.num_shards
    assert args.max_geometries >= 0 and args.controls_geometries >= 0
    output = args.out.resolve()
    assert output.is_relative_to(Path('/4T/data/affordance')), '큰 출력은 /4T/data/affordance 아래에만 저장함.'
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'출력 폴더가 이미 있음. 이어서 실행하려면 --resume: {output}')
    for name in ('predictions', 'isolated', 'geometry_records'):
        (output / name).mkdir(parents=True, exist_ok=True)
    if args.save_features:
        (output / 'features').mkdir(exist_ok=True)
    from experiments.scene_dataset_v3 import SceneDatasetV3
    dataset = SceneDatasetV3(args.manifest)
    grouped = defaultdict(list)
    shape_samples = defaultdict(dict)
    for sample in dataset.samples:
        grouped[sample['geometry_id']].append(sample)
        shape_samples[sample['target_shape_id']][sample['source_annotation_index']] = sample
    geometry_ids = sorted(grouped)[args.shard_index::args.num_shards]
    if args.max_geometries:
        geometry_ids = geometry_ids[:args.max_geometries]
    assert geometry_ids, '선택된 geometry가 없음.'
    control_ids = set(geometry_ids[:args.controls_geometries])
    start = time.perf_counter()
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    checkpoint = args.checkpoint or Path('/4T/data/affordance/checkpoints/laso_finetuned_baseline') / args.setting / 'best.pt'
    sources = [Path(__file__), ROOT / 'experiments/evaluate_scene_rule_baseline.py',
               ROOT / 'experiments/scene_dataset_v3.py', ROOT / 'espresso/espresso/model.py',
               ROOT / 'espresso/espresso/metrics.py']
    sources += sorted((ROOT / 'espresso/partfield').rglob('*.py'))
    fingerprint = dict(
        setting=args.setting, checkpoint_sha256=digest(checkpoint),
        manifest_sha256=digest(args.manifest),
        source_sha256={str(p): digest(p) for p in sources},
        geometry_ids_sha256=hashlib.sha256('\n'.join(geometry_ids).encode()).hexdigest(),
        controls_geometry_ids=sorted(control_ids), save_features=args.save_features,
    )
    protocol = dict(
        fingerprint=fingerprint, checkpoint=str(checkpoint.resolve()),
        manifest=str(args.manifest.resolve()), setting=args.setting,
        n_selected_geometries=len(geometry_ids), n_selected_samples=sum(len(grouped[g]) for g in geometry_ids),
        num_shards=args.num_shards, shard_index=args.shard_index, training_run=False,
        model_input='장면 전체 xyz + 원문 LASO Question0. object ID, GT, 경계는 모델에 입력하지 않음.',
        normalization='장면 bbox 중심과 공통 배율. 가장 긴 변을 1.8로 정규화.',
        point_policy='물체당 원본 2048점. 재표본 추출 없이 원본 점 순서를 보존.',
        features='현재 checkpoint PartField를 geometry별 1회 추론. 질문 간 동일 float32 특징 공유.',
        text='현재 checkpoint text encoder를 고정하고 Question0별 특징을 재사용.',
        isolated_policy='동일 대상 원본 형상·질문을 단독 입력해 원래 bbox 정규화 적용.',
        control_policy='선택된 geometry만 B: 장면 내 크기+중심 원점, C: 장면 내 크기와 위치를 보존. 두 조건은 정규화 우회.',
        prediction_storage='geometry별 질문 순서대로 float32 예측만 저장. 좌표와 GT는 manifest에서 재생성.',
        precision='CUDA BF16 autocast, float32 sigmoid/지표, TF32 허용, geometry batch 1',
        metric_units={'aIoU': 'percent', 'AUC': 'percent', 'SIM': 'percent', 'MAE': '0..1'},
        non_target_positive_threshold=0.5,
        invalid_gt_policy='GT>=0.5인 점이 없으면 원본 구현대로 aIoU/AUC는 null, SIM/MAE는 유지. 유효 개수 별도 보고.',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=torch.cuda.get_device_name(0),
        started_at=utc_now(),
    )
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        assert old['fingerprint'] == jsonable(fingerprint), '이전 실행의 checkpoint/dataset/code/조건과 다름.'
        protocol['started_at'] = old['started_at']
    write_json(protocol_path, protocol)
    print(json.dumps({'status': 'loading_checkpoint', 'setting': args.setting,
                      'n_geometries': len(geometry_ids), 'n_samples': protocol['n_selected_samples']}, ensure_ascii=False), flush=True)
    model, epoch = build_model(checkpoint, args.setting)
    queries = [s['query_en'] for gid in geometry_ids for s in grouped[gid]]
    original_text_forward, n_texts = install_text_cache(model, queries)
    original_cache = {}
    cases = []
    parity = None
    model_start = time.perf_counter()
    completed_now = 0
    for geometry_number, geometry_id in enumerate(geometry_ids):
        record_path = output / 'geometry_records' / f'{geometry_id}.json'
        prediction_path = output / 'predictions' / f'{geometry_id}.npz'
        if args.resume and record_path.exists():
            saved_record = json.loads(record_path.read_text())
            assert prediction_path.exists()
            assert saved_record['geometry_id'] == geometry_id
            cases.extend(saved_record['cases'])
            continue
        metadata = sorted(grouped[geometry_id], key=lambda s: s['source_annotation_index'])
        samples = [dataset.sample(s) for s in metadata]
        item = samples[0]
        xyz = np.asarray(item['xyz'], dtype=np.float32)
        n_objects = int(item['n_objects'])
        assert xyz.shape == (2048 * n_objects, 3) and n_objects in (2, 3)
        target = np.asarray(item['target_mask'], dtype=bool)
        assert target.sum() == 2048
        queries_here = [s['query_en'] for s in samples]
        whole = tensor(xyz)
        normalized = PartFieldEncoder.normalize(whole)[0].cpu().numpy()
        np.testing.assert_allclose(normalized, item['normalized_xyz'], atol=4e-7, rtol=2e-6)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            features = model.vision(whole)
        predictions = predict(model, whole, queries_here, point_feat=features)
        if parity is None:
            # 동일 text 캐시 사용 여부의 영향만 확인하며 vision은 같은 tensor를 사용한다.
            cached_text_forward = model.text.forward
            try:
                model.text.forward = original_text_forward
                direct = predict(model, whole, [queries_here[0]], point_feat=features)[0]
            finally:
                model.text.forward = cached_text_forward
            difference = np.abs(direct - predictions[0])
            parity = dict(geometry_id=geometry_id, text_cache_and_query_batch_max_difference=float(difference.max()),
                          text_cache_and_query_batch_mean_difference=float(difference.mean()))
            assert difference.max() < .025, f'text 캐시/질문 묶음 추론 차이가 큼: {parity}'
            print(json.dumps({'parity': parity}, ensure_ascii=False), flush=True)
        if args.save_features:
            # 이후 학습 재사용 때도 수치 정밀도가 바뀌지 않도록 float32를 보존한다.
            feature_path = output / 'features' / f'{geometry_id}.npy'
            with feature_path.with_suffix('.tmp').open('wb') as stream:
                np.save(stream, features[0].float().cpu().numpy(), allow_pickle=False)
            feature_path.with_suffix('.tmp').replace(feature_path)
        del features
        sid = item['target_shape_id']
        if sid not in original_cache:
            isolated_path = output / 'isolated' / f'{sid}.npz'
            all_source_samples = sorted(shape_samples[sid].values(), key=lambda s: s['source_annotation_index'])
            isolated_indices = [s['source_annotation_index'] for s in all_source_samples]
            isolated_queries = [s['query_en'] for s in all_source_samples]
            if isolated_path.exists():
                with np.load(isolated_path, allow_pickle=False) as z:
                    assert z['source_annotation_indices'].tolist() == isolated_indices
                    assert z['queries'].tolist() == isolated_queries
                    isolated_prediction = z['predictions']
            else:
                isolated_prediction = predict(model, tensor(item['target_xyz']), isolated_queries)
                write_npz(isolated_path, source_annotation_indices=np.asarray(isolated_indices),
                          queries=np.asarray(isolated_queries), predictions=isolated_prediction)
            original_cache[sid] = dict(zip(isolated_indices, isolated_prediction))
        controls = {}
        if geometry_id in control_ids:
            matched = normalized[target].copy()
            centered = matched - (matched.min(0) + matched.max(0)) / 2
            controls['matched'] = predict(model, tensor(matched), queries_here, fixed_frame=True)
            controls['centered'] = predict(model, tensor(centered), queries_here, fixed_frame=True)
        rows = []
        for query_index, (sample, pred) in enumerate(zip(samples, predictions)):
            np.testing.assert_array_equal(sample['target_mask'], target)
            np.testing.assert_array_equal(sample['xyz'], xyz)
            gt = np.asarray(sample['gt'], dtype=np.float32)
            gt_target = np.asarray(sample['target_gt'], dtype=np.float32)
            np.testing.assert_array_equal(gt[target], gt_target)
            assert np.count_nonzero(gt[~target]) == 0
            isolated_pred = original_cache[sid][sample['source_annotation_index']]
            values = dict(scene=score_maps(pred, gt), target=score_maps(pred[target], gt_target),
                          isolated=score_maps(isolated_pred, gt_target))
            for name, controls_pred in controls.items():
                values[name] = score_maps(controls_pred[query_index], gt_target)
            target_positive = gt_target >= .5
            pred_positive = pred[target] >= .5
            tp = int(np.count_nonzero(target_positive & pred_positive))
            row = {key: sample[key] for key in (
                'sample_id', 'geometry_id', 'target_shape_id', 'source_annotation_index',
                'query_en', 'target_class', 'affordance', 'n_objects', 'gap_key', 'gap_ratio', 'target_slot')}
            row.update(
                heldout_pair=bool(sample.get('heldout', sample.get('heldout_pair', False))),
                n_points=len(xyz), setting=args.setting,
                target_gt_positive_points=int(target_positive.sum()),
                non_target_positive_rate=float((pred[~target] >= .5).mean()),
                non_target_mean_score=float(pred[~target].mean()),
                non_target_score_mass_fraction=float(pred[~target].sum() / (pred.sum() + 1e-12)),
                target_positive_recall=tp / int(target_positive.sum()) if target_positive.any() else None,
                target_positive_precision=tp / int(pred_positive.sum()) if pred_positive.any() else None,
                target_scale_ratio=float(np.ptp(normalized[target], axis=0).max() / 1.8),
                prediction_file=str(prediction_path), prediction_row=query_index,
                isolated_prediction_file=str(output / 'isolated' / f'{sid}.npz'),
            )
            for condition, value in values.items():
                row.update({condition + '_' + key: val for key, val in value.items()})
            for key, a, b in (
                ('target_minus_isolated_aIoU_pp', 'target', 'isolated'),
                ('scene_minus_isolated_aIoU_pp', 'scene', 'isolated'),
                ('centered_minus_isolated_aIoU_pp', 'centered', 'isolated'),
                ('target_minus_matched_aIoU_pp', 'target', 'matched'),
            ):
                if a in values and b in values:
                    row[key] = safe_difference(values[a]['aIoU'], values[b]['aIoU'])
            rows.append(jsonable(row))
        save_arrays = dict(predictions=predictions.astype(np.float32),
                           sample_ids=np.asarray([s['sample_id'] for s in samples]),
                           source_annotation_indices=np.asarray([s['source_annotation_index'] for s in samples]))
        save_arrays.update({name + '_predictions': values.astype(np.float32) for name, values in controls.items()})
        write_npz(prediction_path, **save_arrays)
        write_json(record_path, dict(geometry_id=geometry_id, xyz_sha256=array_digest(xyz),
                                    normalized_xyz_sha256=array_digest(normalized), cases=rows))
        cases.extend(rows)
        completed_now += 1
        elapsed = time.perf_counter() - model_start
        seconds_per_geometry = elapsed / completed_now
        progress = dict(setting=args.setting, completed_geometries=geometry_number + 1,
                        total_geometries=len(geometry_ids), completed_cases=len(cases),
                        total_cases=protocol['n_selected_samples'], elapsed_seconds=time.perf_counter() - start,
                        seconds_per_new_geometry=seconds_per_geometry,
                        eta_seconds=(len(geometry_ids) - geometry_number - 1) * seconds_per_geometry,
                        latest_geometry_id=geometry_id, updated_at=utc_now())
        write_json(output / 'progress.json', progress)
        if geometry_number == 0 or (geometry_number + 1) % 50 == 0 or geometry_number + 1 == len(geometry_ids):
            print(json.dumps(progress, ensure_ascii=False), flush=True)
    assert len(cases) == protocol['n_selected_samples']
    assert len({c['sample_id'] for c in cases}) == len(cases)
    assert all(digest(p) == fingerprint['source_sha256'][str(p)] for p in sources), '실행 중 관련 코드가 변경됨.'
    assert digest(args.manifest) == fingerprint['manifest_sha256'], '실행 중 manifest가 변경됨.'
    summary = all_summaries(cases)
    pd.DataFrame(cases).to_csv(output / 'cases.csv', index=False)
    with (output / 'cases.jsonl').open('w') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + '\n')
    write_json(output / 'summary.json', summary)
    write_json(output / 'failure_rankings.json', failure_rankings(cases))
    final = dict(**protocol, selected_epoch=epoch, n_unique_texts=n_texts, parity=parity, summary=summary,
                 elapsed_seconds=time.perf_counter() - start,
                 peak_gpu_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                 finished_at=utc_now(), cases_file=str(output / 'cases.jsonl'), finished=True)
    write_json(output / 'results.json', final)
    print(json.dumps({'finished': True, 'setting': args.setting, 'summary': summary['all'],
                      'seconds': final['elapsed_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

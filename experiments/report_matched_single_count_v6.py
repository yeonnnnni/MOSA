"""크기·위치를 맞춘 단독 학습 S_n과 기존 다중 학습 M_n을 paired Test로 비교한다.

읽기 전용 결과 감사 후 한국어 MD/PNG/JSON을 만든다. 미완료 값을 0으로
채우지 않으며 Test로 checkpoint를 선택하지 않는다. 이 파일은 GPU를 쓰지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

DEFAULT_ROOT = Path('/4T/data/affordance/runs/matched_single_count_v6_20261208_2150')
DEFAULT_MULTI = Path('/4T/data/affordance/runs/count_layout_v4_20261208_1920')
METRICS = ('aIoU', 'AUC', 'SIM', 'MAE')
COMPARE_TRAINING = ('seed', 'epochs', 'min_epochs', 'patience', 'min_delta', 'lr',
                   'text_lr', 'weight_decay', 'warmup', 'batch_size', 'microbatch',
                   'variant', 'local_chunk_size', 'train_counts', 'max_microbatch_points')
_HASHES = {}
_MANIFESTS = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    """watch 중 크기·mtime·inode가 같은 파일은 이미 검증한 SHA를 재사용한다."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino)
    if key not in _HASHES:
        with path.open('rb') as stream:
            _HASHES[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return _HASHES[key]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def restore_hash_cache(path):
    """이 보고서가 직접 계산한 파일 SHA만 stat 일치 시 재사용한다."""
    if not Path(path).exists():
        return
    saved = read_json(path)
    require(saved.get('schema') == 1, '보고서 SHA cache 형식 오류')
    for row in saved['files']:
        _HASHES[(row['path'], row['size'], row['mtime_ns'], row['inode'])] = row['sha256']


def save_hash_cache(path):
    rows = [dict(path=key[0], size=key[1], mtime_ns=key[2], inode=key[3], sha256=value)
            for key, value in sorted(_HASHES.items())]
    atomic_text(path, json.dumps(dict(schema=1, updated_at=now(), files=rows), ensure_ascii=False, indent=2) + '\n')


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == 4 and len(values) > 0,
            'metric 배열의 모양/표본 수가 올바르지 않음')
    mean = values.mean(0)
    return dict(zip(METRICS, (float(mean[0] * 100), float(mean[1] * 100),
                              float(mean[2] * 100), float(mean[3]))), n=len(values))


def expected_arrays(manifest):
    rows, geometries = manifest['samples'], manifest['geometries']
    result = {key: [] for key in ('sample_ids', 'geometry_ids', 'source_annotation_indices',
                                  'n_objects', 'heldout', 'gap_key', 'target_slot',
                                  'object_order', 'layout')}
    for row in rows:
        geo = geometries[row['geometry_id']]
        for target, source in (('sample_ids', 'sample_id'), ('geometry_ids', 'geometry_id'),
                               ('source_annotation_indices', 'source_annotation_index'),
                               ('n_objects', 'n_objects'), ('heldout', 'heldout'),
                               ('gap_key', 'gap_key'), ('target_slot', 'target_slot')):
            result[target].append(row[source])
        result['object_order'].append(json.dumps([o['source_id'] for o in geo['objects']], separators=(',', ':')))
        result['layout'].append(str(row.get('layout', geo.get('layout', 'line'))))
    return {key: np.asarray(value) for key, value in result.items()}


def load_manifest(path, expected_sha):
    key = (str(Path(path).resolve()), expected_sha)
    require(digest(path) == expected_sha, f'manifest SHA 불일치: {path}')
    if key not in _MANIFESTS:
        manifest = read_json(path)
        require(manifest['source_split'] == 'test', 'Test 이외 manifest가 평가에 섞임')
        require(len(manifest['samples']) == 8490, '공통 count Test 8,490개가 아님')
        arrays = expected_arrays(manifest)
        require(len(set(arrays['sample_ids'])) == 8490, 'manifest sample ID 중복')
        require(Counter(arrays['n_objects']) == {n: 1698 for n in range(2, 7)},
                'Test n2~n6 각 1,698개 구성과 다름')
        _MANIFESTS[key] = (manifest, arrays)
    return _MANIFESTS[key]


def load_evaluation(path, setting, count):
    """완료 평가만 호출한다. point 배열은 읽지 않고 manifest/metadata를 맞춘다."""
    path = Path(path)
    value = read_json(path)
    require(value.get('done') and value.get('finished') and value.get('full_evaluation')
            and value.get('partial') is False, f'완료한 전체 Test가 아님: {path}')
    require(value.get('split') == 'test' and value.get('selection_uses_test') is False
            and value.get('training_run') is False, f'Test/선택 계약 위반: {path}')
    require(value.get('setting') == setting and value.get('train_counts') == [count]
            and value.get('variant') == 'full', f'모델/학습 count 불일치: {path}')
    require(value.get('source_format') == 'frozen_partfield_local_ablation_v1',
            f'예상한 기존 scene loader 형식이 아님: {path}')
    require(value.get('metric_order') == list(METRICS), f'metric 열 순서 불일치: {path}')
    require(value.get('n_samples') == value.get('manifest_total_samples') == 8490,
            f'Test 표본 수 불일치: {path}')
    manifest, expected = load_manifest(value['manifest'], value['manifest_sha256'])
    metrics_path = Path(value['metrics_file'])
    require(digest(metrics_path) == value['metrics_sha256'], f'metric SHA 불일치: {metrics_path}')
    with np.load(metrics_path, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    for key, expected_value in expected.items():
        require(key in arrays and np.array_equal(arrays[key], expected_value),
                f'{key} 표본 순서/annotation/geometry 불일치: {path}')
    ids_sha = hashlib.sha256('\n'.join(arrays['sample_ids']).encode()).hexdigest()
    require(ids_sha == value['sample_ids_sha256'], f'sample ID SHA 불일치: {path}')
    for field in ('metrics', 'target_crop_metrics'):
        require(arrays[field].shape == (8490, 4) and np.isfinite(arrays[field]).all(),
                f'{field} 배열 모양/유한성 오류: {path}')
        require(np.all((arrays[field] >= -1e-12) & (arrays[field] <= 1 + 1e-12)),
                f'{field} raw metric 범위 오류: {path}')
    measured = summary(arrays['metrics'])
    for field in METRICS:
        require(abs(measured[field] - value['overall'][field]) <= 1e-8,
                f'저장된 평균과 표본 평균 불일치: {field}: {path}')
    require(value['overall']['n'] == 8490, 'overall 표본 수 불일치')
    protocol_path = Path(value.get('protocol_file', path.parent / 'protocol.json'))
    protocol = read_json(protocol_path)
    identity = protocol['identity']
    for key in ('setting', 'checkpoint_sha256', 'source_checkpoint_sha256', 'selected_epoch',
                'manifest_sha256', 'sample_ids_sha256'):
        require(identity.get(key) == value.get(key), f'평가 protocol의 {key} 불일치: {path}')
    require(protocol.get('selection_uses_test') is False, '평가 protocol Test 선택 여부 불일치')
    require(digest(value['checkpoint']) == value['checkpoint_sha256'],
            f'선택된 checkpoint SHA 불일치: {value["checkpoint"]}')
    require(digest(value['source_checkpoint']) == value['source_checkpoint_sha256'],
            f'source baseline SHA 불일치: {value["source_checkpoint"]}')
    value = {**value, 'result_path': str(path.resolve()), 'result_sha256': digest(path),
             'evaluation_protocol_sha256': digest(protocol_path)}
    return value, arrays, manifest


def checkpoint_frame_audit(path, selected_epoch, count):
    """CPU mmap으로 S best의 frame 기록을 읽는다. 모델 생성/forward는 하지 않는다."""
    import torch
    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    require(saved.get('format') == 'frozen_partfield_local_ablation_v1'
            and saved.get('protocol_version') == 'matched_single_count_v6',
            'S best의 표준 v1 loader/프로토콜 metadata가 다름')
    require(saved.get('actual_train_input_objects') == 1 and saved.get('selection_uses_full_scene') is True,
            'S best의 단독 train/전체 장면 선택 metadata가 없음')
    require(saved.get('epoch') == selected_epoch and saved.get('source_scene_counts') == [count],
            'S best의 선택 epoch/source count metadata가 다름')
    require(saved.get('train_domain') == 'matched_single' and saved.get('variant') == 'full',
            'S best의 학습 domain/local variant가 다름')
    require(not any(key.startswith('vision.') for key in saved['model']),
            'S compact best에 예상하지 않은 vision 가중치가 있음')
    frame = saved.get('normalization_frame_audit', {})
    scene = frame.get('scene_validation', {})
    require(scene.get('pe_input_exact') is True and scene.get('fixed_frame') is False
            and scene.get('n_points') == count * 2048, 'S best의 표준 whole-scene Val frame 증거 없음')
    training = frame.get('matched_single_train')
    if selected_epoch > 0:
        require(training is not None and training.get('pe_input_exact') is True
                and training.get('fixed_frame') is True and training.get('n_points') == 2048,
                'S best의 2048점 단독 train frame 증거 없음')
    result = dict(passed=True, loader='experiments.train_scene_v3_ablation.load_scene_v3_checkpoint',
                  saved_format=saved['format'], scene_validation=scene,
                  matched_single_train=training,
                  note='best epoch0이면 초기 Val 선택이라 best의 단독 train hook 기록은 아직 없을 수 있음; 메서드 patch 자체는 state_dict에 저장하지 않음')
    del saved
    return result


def training_audit(single, multi):
    paths = {label: Path(value['checkpoint']).parent.parent for label, value in (('S', single), ('M', multi))}
    protocols = {label: read_json(path / 'protocol.json') for label, path in paths.items()}
    results = {label: read_json(path / 'results.json') for label, path in paths.items()}
    s, m = protocols['S'], protocols['M']
    for key in COMPARE_TRAINING:
        require(s['identity']['training'].get(key) == m['identity']['training'].get(key),
                f'S/M 학습 설정 불일치: {key}')
    training = s['identity']['training']
    for key, expected in dict(seed=42, epochs=12, patience=0, batch_size=64,
                              microbatch=32, max_microbatch_points=131072, variant='full').items():
        require(training.get(key) == expected, f'사전 합의한 학습 설정과 다름: {key}')
    require(s['identity']['manifests'] == m['identity']['manifests'], 'S/M train/Val manifest가 다름')
    require(s['identity']['source_checkpoint_sha256'] == m['identity']['source_checkpoint_sha256']
            == single['source_checkpoint_sha256'] == multi['source_checkpoint_sha256'],
            'S/M 출발 source checkpoint가 다름')
    for key in ('train_counts', 'epoch_train_samples', 'epoch_optimizer_steps', 'epoch_condition_counts',
                'allowed_train_conditions', 'selection_sample_counts', 'total_steps'):
        require(s.get(key) == m.get(key), f'S/M annotation 노출·조건·선택·update 차이: {key}')
    require(s['selection_sample_counts'] == {'quick_val': 873, 'val': 873},
            '전체 장면 n-Val 873개로 선택하지 않음')
    require(s.get('selection_uses_full_scene') is True and s.get('actual_train_input_objects') == 1,
            'S의 단독 학습/전체 장면 Val 선택 기록이 없음')
    require(s.get('extrapolation_counts_used_for_selection') is False
            and m.get('extrapolation_counts_used_for_selection') is False,
            '학습하지 않은 count가 Val 선택에 사용됨')
    require(s['identity'].get('paired_scene_protocol_sha256') == digest(paths['M'] / 'protocol.json'),
            'S가 참조한 M 학습 protocol SHA가 다름')
    require(Path(s['paired_scene_control']['paired_scene_run']).resolve() == paths['M'].resolve(),
            'S가 참조한 M 실행 경로가 다름')
    for label, value in (('S', single), ('M', multi)):
        result, protocol = results[label], protocols[label]
        require(result.get('done') and result.get('epochs_completed') == 12,
                f'{label} 학습 12epoch 완료 기록 없음')
        require(result.get('selection_uses_test') is False and result.get('test_used') is False,
                f'{label} checkpoint 선택에 Test 미사용 기록 없음')
        require(result['best_epoch'] == value['selected_epoch']
                and Path(result['best_checkpoint']).resolve() == Path(value['checkpoint']).resolve(),
                f'{label} Val 선택 best와 Test checkpoint가 다름')
        require(result['source_checkpoint_sha256'] == value['source_checkpoint_sha256'],
                f'{label} 학습 결과 source SHA 불일치')
        require(result['final_full_validation']['overall']['n'] == 873,
                f'{label} 선택 모델의 전체 n-Val 크기가 다름')
        require(len(protocol['epoch_train_samples']) == 12
                and len(protocol['epoch_optimizer_steps']) == 12,
                f'{label} epoch별 기록 길이 불일치')
        # 실제 파일의 SHA를 검사하되 이전 학습에서 보관한 코드 버전 자체는 바꾸지 않는다.
        for name, field in (('train', 'train_manifest'), ('quick_val', 'quick_val_manifest'), ('val', 'val_manifest')):
            require(digest(protocol['config'][field]) == protocol['identity']['manifests'][name],
                    f'{label} {name} manifest 파일이 변경됨')
    count = s['train_counts'][0]
    frame_audit = checkpoint_frame_audit(single['checkpoint'], single['selected_epoch'], count)
    run_frame_path = paths['S'] / 'normalization_frame_audit.json'
    run_frame = read_json(run_frame_path)
    for key, fixed, points in (('matched_single_train', True, 2048),
                                ('scene_validation', False, count * 2048)):
        entry = run_frame.get(key, {})
        require(entry.get('pe_input_exact') is True and entry.get('fixed_frame') is fixed
                and entry.get('n_points') == points, f'S 완료 실행의 {key} frame 증거 없음')
    frame_audit.update(completed_run_frame=run_frame, completed_run_frame_file=str(run_frame_path),
                       completed_run_frame_sha256=digest(run_frame_path))
    return dict(passed=True, compared_training_keys=list(COMPARE_TRAINING),
                train_counts=s['train_counts'], selection_samples=873,
                actual_S_input_points=2048, scene_microbatch_count=s['train_counts'][0],
                epochs=12, annotation_samples_per_epoch=s['epoch_train_samples'],
                optimizer_steps_per_epoch=s['epoch_optimizer_steps'],
                S_protocol=str(paths['S'] / 'protocol.json'), S_protocol_sha256=digest(paths['S'] / 'protocol.json'),
                M_protocol=str(paths['M'] / 'protocol.json'), M_protocol_sha256=digest(paths['M'] / 'protocol.json'),
                S_training_result_sha256=digest(paths['S'] / 'results.json'),
                M_training_result_sha256=digest(paths['M'] / 'results.json'),
                normalization_checkpoint_audit=frame_audit,
                normalization_loader_audit='표준 v1 loader의 CPU strict reload mock으로 학습용 frame 우회가 기본 scene forward에 남지 않음을 별도 확인함',
                limitation='입력 문맥과 distractor 음성점 loss 구성이 함께 달라짐; 순수 문맥 인과 효과가 아님')


def paired_summary(single_arrays, multi_arrays, mask):
    indices = np.flatnonzero(mask)
    require(len(indices) > 0, '빈 그룹의 평균을 만들지 않음')
    s, m = single_arrays['metrics'][indices], multi_arrays['metrics'][indices]
    change = 100 * (m[:, 0] - s[:, 0])
    positive, negative, equal = change > 0, change < 0, change == 0
    q = np.quantile(change, [0, .05, .25, .5, .75, .95, 1])
    diagnostic = {}
    names = single_arrays.get('diagnostic_names')
    if names is not None:
        require(np.array_equal(names, multi_arrays.get('diagnostic_names')), '진단 열 순서 차이')
        for column, name in enumerate(names):
            a = single_arrays['diagnostic_metrics'][indices, column]
            b = multi_arrays['diagnostic_metrics'][indices, column]
            require(np.isfinite(a).all() and np.isfinite(b).all(), '비유한 진단 값')
            diagnostic[str(name)] = dict(S=float(a.mean()), M=float(b.mean()), M_minus_S=float((b-a).mean()))
    return dict(n=len(indices), unique_annotations=len(set(single_arrays['source_annotation_indices'][indices])),
                S=summary(s), M=summary(m), delta=dict(
                    aIoU_pp=float(change.mean()), AUC_pp=float(100*(m[:, 1]-s[:, 1]).mean()),
                    SIM_pp=float(100*(m[:, 2]-s[:, 2]).mean()), MAE=float((m[:, 3]-s[:, 3]).mean())),
                aIoU_case_change=dict(improved=int(positive.sum()), worsened=int(negative.sum()), same=int(equal.sum()),
                    improved_percent=float(100*positive.mean()), worsened_percent=float(100*negative.mean()),
                    same_percent=float(100*equal.mean()), above_0_1pp=int((change > .1).sum()),
                    within_0_1pp=int((np.abs(change) <= .1).sum()), below_minus_0_1pp=int((change < -.1).sum()),
                    mean_improvement_pp=float(change[positive].mean()) if positive.any() else None,
                    mean_worsening_pp=float(change[negative].mean()) if negative.any() else None,
                    quantiles_pp=dict(zip(('min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'), map(float, q)))),
                target_crop=dict(S=summary(single_arrays['target_crop_metrics'][indices]),
                                 M=summary(multi_arrays['target_crop_metrics'][indices])),
                diagnostics=diagnostic)


def compare(single, s, multi, m):
    for key in ('manifest_sha256', 'sample_ids_sha256', 'source_checkpoint_sha256'):
        require(single[key] == multi[key], f'S/M {key} 차이')
    for key in ('sample_ids', 'geometry_ids', 'source_annotation_indices', 'n_objects', 'heldout',
                'gap_key', 'target_slot', 'object_order', 'layout', 'pair_id'):
        require(np.array_equal(s[key], m[key]), f'S/M {key} 순서/구성 차이')
    result = dict(overall=paired_summary(s, m, np.ones(len(s['metrics']), dtype=bool)))
    for field in ('n_objects', 'gap_key', 'heldout', 'target_slot'):
        result['by_' + field] = {str(value): paired_summary(s, m, s[field] == value)
                                for value in np.unique(s[field])}
    result['by_count_gap'] = {f'n{n}_{gap}': paired_summary(s, m, (s['n_objects'] == n) & (s['gap_key'] == gap))
                              for n in range(2, 7) for gap in np.unique(s['gap_key'])}
    changes = 100 * (m['metrics'][:, 0] - s['metrics'][:, 0])
    result['exploratory_extremes'] = {}
    for key, order in (('largest_gain', np.argsort(-changes, kind='stable')),
                       ('largest_drop', np.argsort(changes, kind='stable'))):
        result['exploratory_extremes'][key] = [dict(sample_id=str(s['sample_ids'][i]),
            annotation=int(s['source_annotation_indices'][i]), n_objects=int(s['n_objects'][i]),
            gap=str(s['gap_key'][i]), S_aIoU=float(100*s['metrics'][i, 0]),
            M_aIoU=float(100*m['metrics'][i, 0]), delta_pp=float(changes[i])) for i in order[:5]]
    return result


def progress(root, count, setting):
    folder = root / 'training' / f'S_count{count}_{setting}'
    if (folder / 'error.json').exists():
        return dict(status='training_error', label='학습 오류', path=str(folder / 'error.json'))
    if (folder / 'results.json').exists():
        result = read_json(folder / 'results.json')
        if result.get('done'):
            return dict(status='awaiting_test', label='학습 완료 · Test 대기', epoch=result.get('epochs_completed'))
    if (folder / 'status.json').exists():
        status = read_json(folder / 'status.json')
        return dict(status='training', label='학습 중', epoch=status.get('epoch'), phase=status.get('phase'))
    return dict(status='waiting', label='학습/캐시 대기')


def collect(root, multi_root):
    rows = []
    for setting in ('seen', 'unseen'):
        for count in range(2, 6):
            single_path = root / 'eval' / f'S_count{count}_{setting}_count' / 'results.json'
            multi_path = multi_root / 'eval' / f'E_count{count}_{setting}_count' / 'results.json'
            row = dict(setting=setting, train_count=count, S_result=str(single_path), M_result=str(multi_path))
            try:
                multi, m, _ = load_evaluation(multi_path, setting, count)
                row.update(M={key: multi[key] for key in ('checkpoint', 'checkpoint_sha256', 'selected_epoch',
                    'source_checkpoint_sha256', 'manifest_sha256', 'metrics_sha256', 'result_sha256')},
                    M_by_n_objects={str(n): summary(m['metrics'][m['n_objects'] == n]) for n in range(2, 7)})
                if not single_path.exists():
                    row.update(progress(root, count, setting))
                    status_path = single_path.parent / 'status.json'
                    if (single_path.parent / 'error.json').exists():
                        row.update(status='evaluation_error', label='Test 오류')
                    elif status_path.exists():
                        status = read_json(status_path)
                        row.update(status='evaluating', label='Test 진행 중',
                                   completed_samples=status.get('completed_samples'), total_samples=status.get('manifest_total_samples', 8490))
                else:
                    raw = read_json(single_path)
                    if not raw.get('done') or not raw.get('finished') or not raw.get('full_evaluation') or raw.get('partial'):
                        row.update(status='partial_evaluation', label='부분 Test · 정량 비교 제외',
                                   completed_samples=raw.get('n_samples'), total_samples=8490)
                    else:
                        single, s, _ = load_evaluation(single_path, setting, count)
                        require(single.get('protocol_version') == 'matched_single_count_v6', 'S가 v6 matched 학습 모델이 아님')
                        fairness = training_audit(single, multi)
                        row.update(status='done', label='완료', fairness=fairness, comparison=compare(single, s, multi, m),
                            S={key: single[key] for key in ('checkpoint', 'checkpoint_sha256', 'selected_epoch',
                                'source_checkpoint_sha256', 'manifest_sha256', 'metrics_sha256', 'result_sha256')})
            except (OSError, ValueError, KeyError, AssertionError) as error:
                row.update(status='audit_error', label='감사 실패 · 정량 비교 제외', error=str(error))
            rows.append(row)
    completed = sum(row['status'] == 'done' for row in rows)
    return dict(generated_at=now(), root=str(root), multi_root=str(multi_root),
                done=completed == 8, completed_pairs=completed, planned_pairs=8,
                status_counts=dict(Counter(row['status'] for row in rows)), rows=rows,
                primary_estimand='Δ_n = M_n(Test n) − S_n(Test n), whole-scene aIoU percentage points',
                evaluation='같은 count Test 8490개; n2~n6 각각1698개; point set·정답·query·표본 순서 동일',
                selection='S_n과 M_n 모두 같은 전체 장면 n-Val873으로 checkpoint 선택; Test 선택 없음',
                caution='문맥과 distractor 음성점 loss 구성이 함께 바뀌므로 순수 문맥 인과 효과가 아님',
                seed_repetitions=1, significance_test_performed=False,
                threshold_note='±0.1%p는 읽기 편의를 위한 구간이며 통계적 유의성 기준이 아님')


def markdown(report, figure):
    rows = report['rows']
    lines = ['# 크기·위치를 맞춘 단독 학습과 다중 학습 비교', '',
        f"갱신: `{report['generated_at']}` · 완료 **{report['completed_pairs']}/8쌍**. 미완료·부분 평가·감사 실패는 수치 비교에 넣지 않았다.", '',
        '**S_n**: n개 장면에서 대상 물체가 갖는 크기와 위치를 그대로 유지한 2,048점 단독 입력으로 추가 학습한다. PartField 특징도 이 단독 입력에서 다시 추출하며, 학습 중 PartField/decoder 위치 인코딩의 재정규화를 우회한다.', '',
        '**M_n**: 기존 n개 물체 장면으로 추가 학습한 E 구조 모델이다. 이미 선택한 checkpoint를 바꾸지 않는다. 두 모델 모두 E full, 동일 LASO-only source baseline, 같은 annotation·질문·12epoch·macro64·원래 장면 n 기준 microbatch 분할을 사용한다.', '',
        '**선택·평가:** 둘 다 같은 전체 장면 n-Val 873개로 checkpoint를 선택한다. Test에서는 둘 다 표준 whole-scene 입력을 사용하며, 같은 8,490표본의 같은 point set·질문·GT에서 채점한다. 다른 물체 점들의 GT는 모두 0이다.', '',
        '**해석 범위:** 크기·위치를 맞춘 단독 학습 대조군이지만, 다중 입력 문맥과 distractor 음성점에 대한 loss 구성이 함께 달라진다. 순수한 문맥의 인과 효과로 단정할 수 없다. 이전의 `count_scale_controls_v4`는 고정 모델의 추론 입력을 바꾼 실험이고, 이번 S_n은 새로 학습한 모델이다.', '',
        '## 주 비교: 학습한 물체 수와 같은 Test 조건', '',
        'Δ가 양수이면 해당 Test 조건에서 M_n의 aIoU가 높다. aIoU는 %, Δ는 %p다.', '',
        '| 설정 | 학습 n | S_n | M_n | Δ=M−S | S/M 선택 epoch | 상태 |', '|---|---:|---:|---:|---:|---|---|']
    for row in rows:
        n = str(row['train_count'])
        m = row.get('M_by_n_objects', {}).get(n)
        m_text = f"{m['aIoU']:.4f}" if m else '—'
        if row['status'] == 'done':
            c = row['comparison']['by_n_objects'][n]
            values = [f"{c['S']['aIoU']:.4f}", m_text, f"{c['delta']['aIoU_pp']:+.4f}",
                      f"{row['S']['selected_epoch']}/{row['M']['selected_epoch']}"]
        else:
            values = ['—', m_text, '—', '—']
        lines.append(f"| {row['setting']} | {n} | " + ' | '.join(values) + f" | {row['label']} |")
    if figure is not None:
        lines += ['', f'![S/M 동일 count 비교 및 전이 차이]({Path(figure).resolve()})', '']
    lines += ['## Test 물체 수 2~6으로 전이', '',
              '각 칸은 **S aIoU / M aIoU (Δ)**다. 같은 학습 모델을 Test count별로 나누어 평가한 값이며, Test 점수로 모델을 다시 고르지 않는다.', '']
    for setting in ('seen', 'unseen'):
        lines += [f'### {setting}', '', '| 학습 n | Test2 | Test3 | Test4 | Test5 | Test6 |', '|---:|---:|---:|---:|---:|---:|']
        for row in (r for r in rows if r['setting'] == setting):
            cells = []
            for n in range(2, 7):
                if row['status'] == 'done':
                    c = row['comparison']['by_n_objects'][str(n)]
                    cells.append(f"{c['S']['aIoU']:.3f} / {c['M']['aIoU']:.3f} ({c['delta']['aIoU_pp']:+.3f})")
                else:
                    cells.append('대기' if row['status'] != 'audit_error' else '검증 실패')
            lines.append(f"| {row['train_count']} | " + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['## 같은 count에서 표본별 변화', '',
              '평균 상승이 모든 표본의 상승을 뜻하지 않는다. 아래 비율은 정확한 raw aIoU 차이로 계산하며, 반복 seed나 통계적 유의성 검정은 수행하지 않았다.', '',
              '| 설정/n | 표본 수 | M 향상 | M 하락 | 동일 | 평균 변화 | 중앙값 | 하락 표본 평균 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['status'] != 'done':
            continue
        c = row['comparison']['by_n_objects'][str(row['train_count'])]
        d = c['aIoU_case_change']
        loss = f"{d['mean_worsening_pp']:.3f}" if d['mean_worsening_pp'] is not None else '—'
        lines.append(f"| {row['setting']}/n{row['train_count']} | {c['n']} | {d['improved_percent']:.2f}% | {d['worsened_percent']:.2f}% | {d['same_percent']:.2f}% | {c['delta']['aIoU_pp']:+.3f} | {d['quantiles_pp']['median']:+.3f} | {loss} |")
    lines += ['', '## 같은 count의 간격별 결과', '', '| 설정/n | 간격 | 표본 수 | S | M | Δ |', '|---|---|---:|---:|---:|---:|']
    gap_names = {'touch': '접촉', 'close': '매우 가까움', 'moderate': '적당히 떨어짐'}
    for row in rows:
        if row['status'] != 'done':
            continue
        for gap, title in gap_names.items():
            c = row['comparison']['by_count_gap'][f"n{row['train_count']}_{gap}"]
            lines.append(f"| {row['setting']}/n{row['train_count']} | {title} | {c['n']} | {c['S']['aIoU']:.3f} | {c['M']['aIoU']:.3f} | {c['delta']['aIoU_pp']:+.3f} |")
    lines += ['', '## 감사·한계', '',
        '- 완료한 비교쌍은 결과·metric·checkpoint·source·manifest SHA와 sample ID/annotation/geometry/count/gap/대상 슬롯/물체 순서의 정렬을 확인한다. 같은 SHA의 manifest를 사용하므로 두 모델의 Test point set과 정답 정의가 같다.',
        '- 완료한 비교쌍의 학습 예산·annotation 노출·optimizer update·train/Val manifest 및 같은 n-Val 873개 선택 여부를 S/M protocol에서 대조한다. S best를 CPU mmap으로 읽어 표준 scene Val frame과 단독 train frame 기록도 검사한다. 표준 v1 loader CPU strict reload mock에서는 학습용 정규화 우회가 scene 추론에 남지 않았다.',
        '- 원본 annotation을 여러 count/gap에 반복하므로 모든 장면이 통계적으로 독립인 것은 아니다. JSON에 각 그룹의 고유 annotation 수와 ±0.1%p 구간·분위수·진단 지표를 함께 남겼다. ±0.1%p는 편의 기준이다.',
        '- 좌표를 맞추어도 입력점 수, PartField 문맥, local RMS 정규화의 기준, attention 구성, distractor 음성점 loss와 dropout RNG 소비가 달라질 수 있다. 이를 완전히 동일하게 통제한 순수 문맥 실험이라고 주장하지 않는다.',
        '- 대상 crop 지표는 전체 장면 예측 후 대상 점만 채점한 진단이며, GT를 입력에 넣어 분리 추론한 결과가 아니다.',
        '- 기존 E main, M_n 및 Val로 고정한 checkpoint는 변경하지 않았다. Test 비교를 통한 새 모델 선택이나 seed 반복은 하지 않는다.', '']
    for row in rows:
        if row.get('error'):
            lines.append(f"- **{row['setting']} n{row['train_count']} 감사 실패:** {row['error']}")
    lines += ['', '결과 출처:', '']
    for row in rows:
        lines += [f"- {row['setting']} n{row['train_count']}: S `{row['S_result']}` / M `{row['M_result']}`"]
    return '\n'.join(lines) + '\n'


def plot(report, path):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/affordance_v6_report_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import TwoSlopeNorm
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3), constrained_layout=True)
    deltas = [c['delta']['aIoU_pp'] for row in report['rows'] if row['status'] == 'done'
              for c in row['comparison']['by_n_objects'].values()]
    bound = max(1., max(map(abs, deltas), default=0.))
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    images = []
    for column, setting in enumerate(('seen', 'unseen')):
        rows = [row for row in report['rows'] if row['setting'] == setting]
        multi, single = [], []
        grid = np.full((4, 5), np.nan)
        for i, row in enumerate(rows):
            n = str(row['train_count'])
            multi.append(row.get('M_by_n_objects', {}).get(n, {}).get('aIoU', np.nan))
            single.append(row['comparison']['by_n_objects'][n]['S']['aIoU'] if row['status'] == 'done' else np.nan)
            if row['status'] == 'done':
                grid[i] = [row['comparison']['by_n_objects'][str(k)]['delta']['aIoU_pp'] for k in range(2, 7)]
        ax = axes[0, column]
        ax.plot(range(2, 6), multi, 'o-', color='#d34f45', label='M: 다중 학습')
        ax.plot(range(2, 6), single, 's-', color='#3574a9', label='S: 크기·위치 맞춘 단독 학습')
        ax.set(title=f'{setting.capitalize()} · 학습 n과 같은 Test n', xlabel='학습 물체 수 기준 n',
               ylabel='전체 장면 aIoU (%)', xticks=range(2, 6))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        ax = axes[1, column]
        images.append(ax.imshow(np.ma.masked_invalid(grid), cmap=cmap,
                                 norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), aspect='auto'))
        ax.set(title=f'{setting.capitalize()} · 전이 차이 Δ=M−S (%p)', xlabel='Test 물체 수', ylabel='학습 기준 n',
               xticks=range(5), xticklabels=range(2, 7), yticks=range(4), yticklabels=range(2, 6))
        for i in range(4):
            for j in range(5):
                value = grid[i, j]
                ax.text(j, i, f'{value:+.2f}' if np.isfinite(value) else '대기', ha='center', va='center',
                        color='white' if np.isfinite(value) and abs(value) > .65*bound else '#253140', fontsize=10)
    fig.colorbar(images[-1], ax=list(axes[1]), shrink=.85, label='aIoU 차이 (%p)')
    fig.suptitle(f"S/M paired 학습 대조군 · 완료 {report['completed_pairs']}/8쌍\n같은 전체 장면 Test · 미완료는 빈칸 · 순수 문맥 인과 효과로 해석하지 않음", fontsize=13)
    path = Path(path)
    temporary = path.with_name(path.stem + f'.{os.getpid()}.tmp.png')
    fig.savefig(temporary, dpi=180, facecolor='white')
    plt.close(fig)
    temporary.replace(path)


def write_report(root, multi_root, output, *, make_plot=True, strict_hashes=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    hash_cache = output.with_name(output.stem + '.hash_cache.json')
    if strict_hashes:
        _HASHES.clear()
    else:
        restore_hash_cache(hash_cache)
    report = collect(Path(root), Path(multi_root))
    report['hash_verification'] = ('모든 입력 파일의 실제 SHA를 이번 실행에서 재계산함' if strict_hashes else
        '처음 접한 파일의 실제 SHA를 계산하고, 이후 path/size/mtime_ns/inode가 같은 파일은 감사 cache를 재사용함')
    figure = output.with_suffix('.png') if make_plot else None
    if figure:
        plot(report, figure)
    atomic_text(output, markdown(report, figure))
    atomic_text(output.with_suffix('.json'), json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    save_hash_cache(hash_cache)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--multi-root', type=Path, default=DEFAULT_MULTI)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--strict-hashes', action='store_true', help='최종 감사에서 이전 SHA cache를 무시하고 모두 재계산')
    parser.add_argument('--watch', type=float, default=0, help='0은 한 번, 양수는 갱신 간격(최소 10초)')
    args = parser.parse_args(argv)
    require(args.watch == 0 or args.watch >= 10, '--watch는 0 또는 10초 이상이어야 함')
    output = args.out or args.root / 'report.md'
    while True:
        report = write_report(args.root, args.multi_root, output, make_plot=not args.no_plot,
                              strict_hashes=args.strict_hashes)
        print(json.dumps(dict(output=str(output), done=report['done'], completed_pairs=report['completed_pairs'],
                              status_counts=report['status_counts']), ensure_ascii=False), flush=True)
        if not args.watch or report['done']:
            return report
        time.sleep(args.watch)


if __name__ == '__main__':
    main()

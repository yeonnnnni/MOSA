"""진행 중인 v3 실험을 읽어 한국어 현황과 완료 Val 결과를 갱신한다.

학습·평가 설정, checkpoint, 원본 로그는 변경하지 않는다. 중단된 seed 반복과
smoke 결과는 성능표에서 제외한다. 실행 큐에 남은 작업을 임의 완료 처리하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np

KST = timezone(timedelta(hours=9))
DEFAULT_ROOT = Path('/4T/data/affordance/runs/scene_v3_ablation_20261208_1021')
CONTROL_ROOT = Path('/4T/data/affordance/runs/scene_v3_frozen_control_20261208_0937')
MANIFEST = Path('/4T/data/affordance/datasets/laso_scene_v3_20261208/val.json')
METRICS = ('aIoU', 'AUC', 'SIM', 'MAE')
LABELS = dict(none='기존 구조', full='local 8+24', k8='local 8', k24='local 24',
              distance_only='거리만 추가', feature_only='특징 차이만 추가',
              mean_only='특징 차이 mean', max_only='특징 차이 max',
              center_only='중심 특징만', random='무작위 이웃', no_center='중심 특징 제거',
              distance_mean='거리 mean만', distance_rms='거리 RMS만',
              distance_max='거리 max만', absolute_neighbor='이웃 절대 특징')
STATUS_LABELS = dict(complete='완료', running='실행 중', pending='예약', waiting='준비 대기',
                     failed='실패', blocked='선행 작업 실패', incomplete_result='결과 파일 누락')
SUBSET_LABELS = dict(two_only='2개 물체만 학습', three_only='3개 물체만 학습',
                     touch_only='접촉만 학습', moderate_only='떨어진 배치만 학습')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {} if default is None else default


def read_jsonl(path):
    try:
        lines = Path(path).read_text().splitlines()
    except (FileNotFoundError, OSError):
        return []
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # 마지막 행 기록 중이면 다음 갱신에서 읽는다.
    return result


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(content)
    temp.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def timestamp(value):
    try:
        return datetime.fromisoformat(value).astimezone(KST)
    except (TypeError, ValueError):
        return None


def command_value(job, flag, default=None):
    args = job.get('command', [])
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def duration(value):
    return '—' if value is None else f'{value / 60:.1f}분'


def mean_metrics(values):
    result = {'n': len(values)}
    for i, name in enumerate(METRICS):
        column = values[:, i]
        valid = np.isfinite(column)
        scale = 1.0 if name == 'MAE' else 100.0
        result[name] = scale * float(column[valid].mean()) if valid.any() else None
        result[f'n_valid_{name}'] = int(valid.sum())
    return result


def grouped_validation(out, report_root, job_id, sample_map, manifest_sha):
    """NPZ 배열 순서를 가정하지 않고 sample_id로 원본 manifest에 연결한다."""
    path = out / 'best_full_val_metrics.npz'
    if not path.exists():
        return None
    destination = report_root / 'groups' / f'{job_id}.json'
    signature = {'schema': 2, 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns,
                 'manifest_sha256': manifest_sha, 'source': str(path)}
    old = read_json(destination)
    if old.get('signature') == signature:
        return old
    with np.load(path, allow_pickle=False) as z:
        values, ids = z['metrics'], z['sample_ids'].astype(str)
        if values.shape != (len(ids), 4) or len(set(ids)) != len(ids):
            raise ValueError(f'지표 shape 또는 sample_id 중복: {job_id}')
        if set(ids) != set(sample_map):
            raise ValueError(f'full Val 표본 목록이 manifest와 다름: {job_id}')
        samples = [sample_map[key] for key in ids]
        counts = np.asarray([s['n_objects'] for s in samples])
        heldout = np.asarray([s['heldout'] for s in samples], dtype=bool)
        if not np.array_equal(z['n_objects'], counts) or not np.array_equal(z['heldout'], heldout):
            raise ValueError(f'NPZ와 manifest의 n_objects/heldout이 다름: {job_id}')
    rows = []
    for grouping in ((), ('n_objects',), ('gap_key',), ('n_objects', 'gap_key'),
                     ('heldout',), ('heldout', 'n_objects', 'gap_key')):
        keys = sorted({tuple(s[name] for name in grouping) for s in samples}, key=str)
        for key in keys:
            mask = np.asarray([all(s[name] == v for name, v in zip(grouping, key)) for s in samples])
            record = dict(job_id=job_id, grouping='+'.join(grouping) or 'all',
                          **dict(zip(grouping, key)), **mean_metrics(values[mask]))
            if 'gap_key' in record:
                record['gap_ratio'] = {'touch': 0.0, 'close': .03, 'moderate': .20}[record['gap_key']]
            rows.append(record)
    result = dict(signature=signature, sample_join_verified=True, n_samples=len(ids), groups=rows)
    atomic_json(destination, result)
    fields = ['job_id', 'grouping', 'n_objects', 'gap_key', 'gap_ratio', 'heldout', 'n',
              *METRICS, *[f'n_valid_{name}' for name in METRICS]]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(destination.with_suffix('.csv'), stream.getvalue())
    return result


def inspect_job(job, states, now):
    jid, out = job['id'], Path(job['out'])
    state = states.get(jid, {})
    status = read_json(out / 'status.json')
    result = read_json(out / 'results.json')
    logs = read_jsonl(out / 'val_log.jsonl')
    train_logs = read_jsonl(out / 'train_log.jsonl')
    protocol = read_json(out / 'protocol.json')
    missing = [p for p in job.get('requires', []) if not Path(p).exists()]
    waiting_jobs = [dep for dep in job.get('dependencies', [])
                    if states.get(dep, {}).get('status') != 'complete']
    produced = all(Path(p).is_file() for p in job.get('produces', [])) and bool(job.get('produces'))
    complete = produced and bool(result.get('done', result.get('finished', False)))
    if job['kind'] == 'diagnostic':
        complete = complete and (out / 'ablation_evaluation_complete.json').exists()
    phase = 'complete' if complete else state.get('status', 'pending')
    if not complete and phase == 'complete':
        phase = 'incomplete_result'
    if phase == 'pending' and (missing or waiting_jobs):
        phase = 'waiting'
    validation = result.get('final_full_validation', {}) if complete else {}
    total_epochs = int(command_value(job, '--epochs', protocol.get('config', {}).get('epochs', 12)))
    epoch = result.get('epochs_completed') if complete else status.get('epoch', 0)
    peak = result.get('peak_cuda_gib', status.get('peak_cuda_gib'))
    if peak is None and train_logs:
        peak = max((r.get('peak_cuda_gib', 0) for r in train_logs), default=0)
    elapsed = result.get('elapsed_seconds') if complete else status.get('elapsed_seconds')
    start = timestamp(state.get('started_at'))
    if not complete and start:
        elapsed = (now - start).total_seconds()
    epoch_times = [r['epoch_seconds'] for r in logs if r.get('epoch', 0) > 0 and r.get('epoch_seconds')]
    eta = None
    estimated_total = None
    if job['kind'] == 'training' and len(epoch_times) >= 2:
        remaining_epochs = max(0, total_epochs - float(epoch or 0))
        full_val_estimate = float(np.median([r.get('seconds', 0) for r in logs[-3:]])) * 7290 / 1200
        observed_per_epoch = (elapsed / max(float(epoch), 1)) if elapsed is not None and epoch else 0
        low_per_epoch = max(float(np.quantile(epoch_times[-5:], .2)), observed_per_epoch * .8)
        high_per_epoch = max(float(np.quantile(epoch_times[-5:], .8)) * 1.25, observed_per_epoch * 1.2)
        if not complete:
            eta = [remaining_epochs * low_per_epoch + full_val_estimate,
                   remaining_epochs * high_per_epoch + full_val_estimate * 1.3 + 30]
        estimated_total = [total_epochs * low_per_epoch + full_val_estimate,
                           total_epochs * high_per_epoch + full_val_estimate * 1.3 + 30]
    if complete:
        estimated_total = [float(elapsed), float(elapsed)] if elapsed is not None else None
    return dict(id=jid, kind=job['kind'], setting=job.get('setting'), variant=job.get('variant'),
                train_domain=job.get('train_domain'), seed=job.get('seed'), out=str(out),
                scene_subset=job.get('scene_subset'),
                status=phase, gpu=state.get('gpu'), epoch=epoch, total_epochs=total_epochs,
                step=result.get('step', status.get('step')), selected_epoch=result.get('best_epoch', status.get('best_epoch')),
                best_quick_val_aIoU=result.get('best_quick_val_aIoU', status.get('best_val_aIoU')),
                full_validation=validation, elapsed_seconds=elapsed, peak_cuda_gib=peak,
                epoch_seconds_recent=epoch_times[-5:], remaining_seconds_range=eta,
                estimated_total_seconds_range=estimated_total,
                eta_kst_range=[(now + timedelta(seconds=t)).isoformat() for t in eta] if eta else None,
                missing_requirements=missing, waiting_jobs=waiting_jobs,
                error=state.get('error') or read_json(out / 'error.json').get('traceback'),
                result_path=str(out / 'results.json') if result else None,
                diagnostic_summary=result.get('summary') if job['kind'] == 'diagnostic' else None,
                single_validation=read_json(out / 'single_val_results.json').get('summary'))


def queue_estimate(rows, now):
    """측정된 동일 입력영역/setting 실행이 있을 때만 4 GPU 하한·상한을 추정한다."""
    estimates = {}
    for row in rows:
        estimate = row.get('estimated_total_seconds_range')
        if row['kind'] == 'training' and estimate:
            estimates[(row['setting'], row['train_domain'], row['variant'] != 'none')] = estimate
    durations = []
    unknown = []
    for row in rows:
        if row['status'] == 'complete':
            continue
        if row['status'] in ('failed', 'blocked'):
            unknown.append(row['id'])
            continue
        if row['status'] == 'running':
            estimate = row['remaining_seconds_range']
        elif row['kind'] == 'training':
            estimate = estimates.get((row['setting'], row['train_domain'], row['variant'] != 'none'))
        else:
            estimate = None
        if estimate is None:
            unknown.append(row['id'])
        else:
            durations.append(estimate)
    # 진단 작업도 실제 완료 시간을 확보하기 전에는 전체 종료시각을 단정하지 않는다.
    if unknown:
        return dict(reliable=False, reason='동일 조건 실행 시간 또는 진행률이 부족한 작업이 남음',
                    unestimated_jobs=unknown, estimated_jobs=len(durations))
    seconds = [max(max((d[i] for d in durations), default=0), sum(d[i] for d in durations) / 4)
               for i in (0, 1)]
    return dict(reliable=True, remaining_seconds_range=seconds,
                finish_kst_range=[(now + timedelta(seconds=x)).isoformat() for x in seconds],
                interpretation='현재 4 GPU가 계속 사용 가능하다는 조건의 계산량 추정. 선행 작업·I/O 대기는 별도임.')


def generate(root):
    now = datetime.now(KST)
    plan = read_json(root / 'queue_plan.json')
    if not plan.get('jobs'):
        raise FileNotFoundError('queue_plan.json의 jobs를 읽지 못함')
    states = read_json(root / 'queue_state.json')
    cancellation = read_json(root / 'seed_repeats_cancelled.json')
    cancelled = {r['id'] for r in cancellation.get('stopped', [])}
    cancelled.update(cancellation.get('removed_jobs', []))
    excluded, jobs = [], []
    for job in plan['jobs']:
        if job['id'] in cancelled or (job.get('seed') is not None and job['seed'] != 42):
            excluded.append(job['id'])
        else:
            jobs.append(job)
    rows = [inspect_job(job, states, now) for job in jobs]
    controls = []
    for setting in ('seen', 'unseen'):
        out = CONTROL_ROOT / setting
        job = dict(id=f'C_scene_none_{setting}_s42', kind='training', setting=setting,
                   variant='none', train_domain='scene', seed=42, out=str(out),
                   produces=[str(out / 'results.json')])
        controls.append(inspect_job(job, {}, now))
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    samples = {s['sample_id']: s for s in manifest['samples']}
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    grouping_errors = []
    for row in controls + rows:
        if row['kind'] == 'training' and row['status'] == 'complete':
            try:
                group = grouped_validation(Path(row['out']), root, row['id'], samples, manifest_sha)
                if group:
                    overall = next(r for r in group['groups'] if r['grouping'] == 'all')
                    expected = row['full_validation']['overall']
                    if any(abs(overall[name] - expected[name]) > 1e-9 for name in METRICS):
                        raise ValueError('재집계 전체 평균이 results.json과 다름')
                    row['grouped_validation_json'] = str(root / 'groups' / (row['id'] + '.json'))
                    row['grouped_validation_csv'] = str(root / 'groups' / (row['id'] + '.csv'))
            except (ValueError, OSError, KeyError) as exc:
                grouping_errors.append(dict(job=row['id'], error=str(exc)))
    completed = [r for r in controls + rows if r['kind'] == 'training' and r['status'] == 'complete']
    counts = dict(Counter(r['status'] for r in rows))
    all_complete = bool(rows) and all(r['status'] == 'complete' for r in rows)
    queue_eta = queue_estimate(rows, now)
    summary = dict(updated_at=now.isoformat(), root=str(root), queue_counts=counts,
                   queued_jobs=len(rows), all_queued_complete=all_complete,
                   excluded_seed_repeats=sorted(cancelled | set(excluded)),
                   existing_controls=controls, jobs=rows, completed_training_results=completed,
                   grouping_errors=grouping_errors, queue_estimate=queue_eta,
                   evaluation_policy='best Quick Val 1200 선택 후 동일 full Val 7290 평가. Test는 이 표에 없음.',
                   result_policy='완료 full Val만 성능표에 포함. 중간 Quick Val와 중단 seed 반복은 제외.')
    atomic_json(root / 'summary.json', summary)
    lines = ['# 합성 다중 물체 ablation 진행 현황', '', f'갱신: {now:%Y-%m-%d %H:%M:%S} KST', '',
             f'등록 작업 {len(rows)}개: ' + ', '.join(f'{STATUS_LABELS.get(k, k)} {v}개' for k, v in counts.items()) + '.', '',
             'PartField는 고정하고 동일 단일 물체 checkpoint에서 출발함. 회전·추가 크기 증강은 사용하지 않음.',
             '중단한 seed 반복의 중간 성능은 아래 비교표에서 제외함. 이 문서는 로그를 읽어 갱신하며 학습 설정을 바꾸지 않음.', '',
             '## 현재 작업과 예상 종료', '',
             '| GPU | 작업 | 상태 | epoch | 경과 | 종료 예상(KST) |',
             '| --- | --- | --- | --- | --- | --- |']
    for row in sorted(rows, key=lambda r: (r['status'] != 'running', r['gpu'] if r['gpu'] is not None else 9, r['id'])):
        eta = row.get('eta_kst_range')
        eta_text = ' ~ '.join(timestamp(x).strftime('%H:%M') for x in eta) if eta else ('완료' if row['status'] == 'complete' else '측정 후 갱신')
        epoch = f"{fmt(row.get('epoch'), 1)}/{row['total_epochs']}" if row['kind'] == 'training' else '평가'
        lines.append(f"| {row['gpu'] if row['gpu'] is not None else '대기'} | {row['id']} | {STATUS_LABELS.get(row['status'], row['status'])} | {epoch} | {duration(row['elapsed_seconds'])} | {eta_text} |")
    lines += ['', '종료 예상은 2개 이상 완료 epoch에서 계산한 범위이며 GPU 공유·checkpoint 저장·캐시 준비에 따라 변함. 준비 파일이나 선행 작업이 없으면 대기하며 자동으로 완료 처리하지 않음.', '']
    if queue_eta['reliable']:
        lines += ['전체 계산량 기준 종료 범위: ' + ' ~ '.join(timestamp(v).strftime('%H:%M') for v in queue_eta['finish_kst_range']) + ' KST. 선행 작업 대기까지 보장하는 일정은 아님.', '']
    else:
        lines += ['전체 종료시각과 15시까지의 완료 범위는 아직 확정하지 않음. 일부 조건의 실행 시간 측정이 부족함.', '']
    lines += ['## 완료한 학습 결과', '',
              '모두 같은 full Val 7,290개에 대한 결과임. Quick Val 1,200개는 checkpoint 선택에만 쓰며 아래 수치와 직접 비교하지 않음. aIoU·AUC·SIM은 %, MAE는 0~1임.', '',
              '| 조건 | 구분 | 추가 학습 | 완료/선택 epoch | aIoU | AUC | SIM | MAE | 2개 aIoU | 3개 aIoU | heldout aIoU | 학습·평가 시간 | 최대 GPU GiB |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in completed:
        val = row['full_validation']; overall = val.get('overall', {}); groups = val.get('groups', {})
        name = f"{row['id'].split('_')[0]}: {LABELS.get(row['variant'], row['variant'])}"
        if row.get('scene_subset'):
            name += ' / ' + SUBSET_LABELS.get(row['scene_subset'], row['scene_subset'])
        name = f"[{name}]({row['out']}/results.json)"
        cells = [name, row['setting'], '단일 물체' if row['train_domain'] == 'single' else '다중 물체',
                 f"{row['epoch']}/{row['selected_epoch']}", *[fmt(overall.get(k), 4 if k == 'MAE' else 2) for k in METRICS],
                 fmt(groups.get('n2', {}).get('aIoU')), fmt(groups.get('n3', {}).get('aIoU')),
                 fmt((val.get('heldout') or {}).get('aIoU')), duration(row['elapsed_seconds']), fmt(row['peak_cuda_gib'])]
        lines.append('| ' + ' | '.join(map(str, cells)) + ' |')
    lines += ['', 'C seed42는 기존에 완료한 다중 물체 학습 대조군임. C Unseen은 12epoch까지 수행했으며 기록의 종료 사유는 patience 도달임. 동일 seed 한 번의 비교이므로 seed 간 분산은 추정하지 않음.', '',
              '물체 수·간격별 지표는 [groups](./groups)에 JSON/CSV로 저장함. 모든 집계는 NPZ sample_id와 Val manifest를 연결하고 물체 수·heldout 표식을 검증함.', '',
              '## 크기·위치 대조군', '',
              '동일 대상과 질문에서 원래 단독 → 축소한 중심 단독 → 장면 속 위치의 축소 단독 → 전체 장면의 대상 점만 비교함. 마지막 변화에는 주변 물체와 전체 점 수 증가가 함께 포함됨.', '',
              '| 조건 | 구분 | 원래 단독 | 축소·중심 | 축소·장면 위치 | 전체 장면 대상 | 원본 단일 Val |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for row in rows:
        if row['kind'] != 'diagnostic' or row['status'] != 'complete':
            continue
        diag = (row.get('diagnostic_summary') or {}).get('all', {})
        single = (row.get('single_validation') or {}).get('all', {})
        lines.append('| ' + ' | '.join([row['id'], row['setting'],
            *[fmt(diag.get(key)) for key in ('isolated_aIoU', 'centered_aIoU', 'matched_aIoU', 'target_aIoU')],
            fmt(single.get('aIoU'))]) + ' |')
    lines += ['', '크기 대조군은 348개 장면-질문/58개 고유 원본 annotation의 진단 결과이며, full Val 7,290개나 원본 단일 Val 1,215개와 분리해서 읽어야 함.', '',
              '## 대기·오류와 제외 기록', '']
    for row in rows:
        if row['missing_requirements'] or row['waiting_jobs'] or row['error']:
            lines.append(f"- `{row['id']}`: 준비 파일 {len(row['missing_requirements'])}개, 선행 작업 {len(row['waiting_jobs'])}개 대기" + ('; 오류 있음(summary.json 확인)' if row['error'] else ''))
    if cancellation:
        lines.append('- seed 반복 중단: ' + ', '.join(sorted(cancelled)) + '. 부분 checkpoint는 보존하며 성능표에서 제외함.')
    for item in grouping_errors:
        lines.append(f"- 집계 검증 실패: `{item['job']}` — {item['error']}")
    lines += ['', '[기계 판독용 전체 상태](./summary.json)', '']
    atomic_text(root / 'overview.md', '\n'.join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--watch', type=float, nargs='?', const=60, default=0,
                        help='초 단위 갱신 간격. 등록 작업이 모두 완료되면 종료함.')
    args = parser.parse_args()
    if args.watch < 0:
        parser.error('watch는 0 이상의 초여야 함')
    root = args.root.resolve()
    if not root.is_relative_to(Path('/4T/data/affordance')):
        parser.error('보고서는 /4T/data/affordance 아래에 저장해야 함')
    while True:
        try:
            report = generate(root)
            atomic_json(root / 'report_status.json', dict(updated_at=report['updated_at'],
                complete=report['all_queued_complete'], queued_jobs=report['queued_jobs'],
                queue_counts=report['queue_counts'], report=str(root / 'overview.md')))
            print(json.dumps(dict(at=report['updated_at'], counts=report['queue_counts'],
                                  complete=report['all_queued_complete']), ensure_ascii=False), flush=True)
            if not args.watch or report['all_queued_complete']:
                return
        except Exception as exc:
            atomic_json(root / 'report_error.json', dict(at=datetime.now(KST).isoformat(), error=repr(exc)))
            if not args.watch:
                raise
        time.sleep(min(60, max(5, args.watch)))


if __name__ == '__main__':
    main()

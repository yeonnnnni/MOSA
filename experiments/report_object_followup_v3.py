"""후속 queue와 선행 queue 상태를 CPU에서 읽어 한국어 보고서를 갱신한다.

학습/GPU 호출/모델 선택은 하지 않는다. report.md와 summary.json만 atomic하게
저장한다. 초기 plan 부재는 대기이며, 전체 완료 또는 실패가 확인되면 종료한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo


DEFAULT_PARENT = Path('/4T/data/affordance/runs/object_conditioning_20261208_1620')
KINDS = ('train', 'test', 'controls', 'baseline', 'smoke')
KIND_KO = dict(train='학습', test='전체 Test', controls='크기·위치 진단',
               baseline='기존 baseline 재평가', smoke='실행 검사')
STATE_KO = dict(pending='대기', running='진행', done='완료', failed='실패',
                cancelled='취소', blocked='보류', unknown='미확인')
CANDIDATES = (('F', 'decoder_w1_local_seen', 1.0),
              ('J', 'decoder_w033_local_seen', 1 / 3),
              ('K', 'decoder_w3_local_seen', 3.0))
VIEW_KO = dict(isolated='일반 단독', centered='축소 단독', scale='축소 단독', matched='축소+위치 단독',
               scaled='축소 단독', scale_centered='축소 단독',
               target='장면 대상 점 채점', scene='장면 전체')


def read(path):
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def atomic_write(path, content):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def validation_log(path):
    """13줄 정도의 Val 로그를 읽되 쓰기 중인 마지막 JSON은 건너뛴다."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get('overall'), dict):
            rows.append(row)
    return rows


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def metric(result):
    overall = result.get('overall', {}) if isinstance(result, dict) else {}
    return overall.get('aIoU') if finite(overall.get('aIoU')) else None


def first(*values):
    return next((value for value in values if value is not None), None)


def text(value):
    return str(value).replace('|', '\\|').replace('\n', ' ') if value is not None else '—'


def number(value, digits=3):
    return f'{value:.{digits}f}' if finite(value) else '—'


def job_directory(root, job):
    if job.get('out'):
        return Path(job['out'])
    if job.get('results'):
        return Path(job['results']).parent
    kind = job.get('kind', job.get('phase'))
    if kind == 'test':
        return root / 'test' / job.get('train_id', job['id'].removeprefix('test_'))
    return root / job['id']


def job_row(root, job):
    directory = job_directory(root, job)
    kind = job.get('kind', job.get('phase', 'unknown'))
    result = read(directory / ('benchmark.json' if kind == 'smoke' else 'results.json'))
    status = read(directory / 'status.json')
    logs = validation_log(directory / 'val_log.jsonl') if kind == 'train' else []
    latest = logs[-1] if logs else status.get('latest_validation', {})
    completed = bool(result.get('done') or result.get('finished'))
    state = job.get('status', 'unknown')
    if state != 'failed' and (status.get('failed') or read(directory / 'error.json')):
        state = 'failed'
    full_val = result.get('final_full_validation', {}) if completed else {}
    if kind == 'baseline':
        val_record = read(directory / 'full_validation.json')
        full_val = result.get('full_validation', {}) if completed else (
            val_record.get('full_validation', {}) if val_record.get('done') else {})
    test_result = result if kind in ('test', 'baseline') and completed and result.get('split') == 'test' else {}
    quick = first(result.get('best_quick_val_aIoU'), status.get('best_val_aIoU'),
                  status.get('best_quick_val_aIoU'))
    epoch = first(status.get('epoch'), result.get('epochs_completed'), status.get('epochs_completed'))
    if completed and result.get('epochs_completed') is not None:
        epoch = result['epochs_completed']
    views = result.get('views', {}) if kind == 'controls' and completed else {}
    error_record = read(directory / 'error.json')
    return dict(id=job['id'], kind=kind, setting=job.get('setting'), status=state,
        gpu=job.get('gpu'), directory=str(directory), result_complete=completed,
        phase=status.get('phase'), epoch=epoch,
        best_epoch=first(result.get('best_epoch'), status.get('best_epoch')),
        selected_epoch=result.get('selected_epoch'), best_quick_val_aIoU=quick,
        latest_val_epoch=latest.get('epoch'), latest_quick_val_aIoU=metric(latest),
        full_val_aIoU=metric(full_val), full_val_n=full_val.get('overall', {}).get('n'),
        test_aIoU=metric(test_result), test_n=test_result.get('n_samples'),
        object_test_iou=test_result.get('object_metrics', {}).get('IoU'),
        selection_n_samples=first(result.get('selection_n_samples'),
                                 latest.get('overall', {}).get('n')),
        scene_subset=job.get('scene_subset'), variant=job.get('variant'),
        train_domain=job.get('train_domain'), object_weight=job.get('object_weight'),
        step=status.get('step'), elapsed_seconds=first(result.get('elapsed_seconds'),
            status.get('elapsed_seconds'), job.get('elapsed_seconds')),
        completed_samples=first(status.get('completed_samples'), status.get('completed')),
        total_samples=first(status.get('total_samples'), status.get('total')),
        train_only_remaining_seconds=status.get('train_only_remaining_seconds'),
        updated_at=first(status.get('updated_at'), status.get('at'), job.get('finished_at')),
        control_views={key: dict(aIoU=metric(value), n=value.get('overall', {}).get('n'))
                       for key, value in views.items()},
        error=first(job.get('error'), status.get('error'), error_record.get('traceback')))


def counts(rows):
    output = {}
    for kind in KINDS:
        group = [row for row in rows if row['kind'] == kind]
        counter = Counter(row['status'] for row in group)
        if group:
            output[kind] = dict(total=len(group), **{state: counter[state]
                for state in ('done', 'running', 'pending', 'failed', 'cancelled', 'blocked', 'unknown')})
    return output


def queue_snapshot(root, plan):
    jobs = plan.get('jobs', [])
    rows = [job_row(root, job) for job in jobs]
    workers = {str(gpu): read(root / f'gpu{gpu}_worker.json') for gpu in (0, 1, 2)}
    failure = (plan.get('phase') in ('failed', 'halted_for_failure')
               or any(row['status'] == 'failed' for row in rows)
               or any(worker.get('phase') in ('failed', 'halted_for_failure') for worker in workers.values()))
    complete = not failure and (plan.get('phase') == 'complete' or
        bool(jobs) and all(row['status'] in ('done', 'cancelled') for row in rows)
        and (read(root / 'complete.json').get('done') is True or plan.get('phase') == 'active'))
    return dict(root=str(root), phase=plan.get('phase', 'plan_missing' if not plan else 'active'),
                rows=rows, counts=counts(rows), workers=workers, failed=failure, complete=complete)


def count_table(lines, snapshot):
    lines += ['| 작업 | 전체 | 완료 | 진행 | 대기 | 실패 |', '|---|---:|---:|---:|---:|---:|']
    for kind, count in snapshot['counts'].items():
        lines.append('| ' + ' | '.join([KIND_KO.get(kind, kind)] +
                     [str(count[key]) for key in ('total', 'done', 'running', 'pending', 'failed')]) + ' |')
    if not snapshot['counts']:
        lines.append('| 작업표 생성 대기 | 0 | 0 | 0 | 0 | 0 |')


def val_table(lines, rows):
    lines += ['| 조건 | 설정 | 상태 | 진행 epoch | 선택 epoch | QuickVal 최고 aIoU | 최근 Val epoch / aIoU | 전체 Val aIoU |',
              '|---|---|---|---:|---:|---:|---|---:|']
    for row in rows:
        if row['kind'] not in ('train', 'baseline'):
            continue
        lines.append('| ' + ' | '.join([text(row['id']), text(row['setting']),
            STATE_KO.get(row['status'], row['status']), number(row['epoch'], 2),
            text(first(row['best_epoch'], row['selected_epoch'])), number(row['best_quick_val_aIoU']),
            f"{text(row['latest_val_epoch'])} / {number(row['latest_quick_val_aIoU'])}",
            number(row['full_val_aIoU'])]) + ' |')


def test_table(lines, rows):
    lines += ['| 조건 | 설정 | 상태 | 고정 epoch | Test 표본 수 | Test aIoU | 대상 물체 IoU |',
              '|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        if row['kind'] not in ('test', 'baseline'):
            continue
        lines.append('| ' + ' | '.join([text(row['id']), text(row['setting']),
            STATE_KO.get(row['status'], row['status']), text(row['selected_epoch']),
            text(row['test_n']), number(row['test_aIoU']), number(row['object_test_iou'])]) + ' |')


def report(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = read(root / 'plan.json')
    parent_root = Path(plan.get('parent', DEFAULT_PARENT))
    parent_plan = read(parent_root / 'plan.json')
    current = queue_snapshot(root, plan)
    parent = queue_snapshot(parent_root, parent_plan)
    selected = read(root / 'selected_method.json') or plan.get('selected_method', {})
    parent_selection = read(parent_root / 'method_selection.json')
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')
    waiting = current['phase'] in ('waiting_for_parent', 'plan_missing')
    failed = current['failed'] or waiting and parent['failed']
    terminal = 'failed' if failed else 'complete' if current['complete'] else None
    candidates = []
    for label, jid, weight in CANDIDATES:
        job = next((job for job in parent_plan.get('jobs', []) if job['id'] == jid), None)
        row = job_row(parent_root, job) if job else {}
        candidates.append(dict(label=label, train_id=jid, object_weight=weight,
            training_complete=row.get('result_complete', False),
            quick_val_aIoU=row.get('best_quick_val_aIoU')))
    summary = dict(at=stamp, phase=current['phase'], terminal=terminal, waiting_for_parent=waiting,
        root=str(root), parent_root=str(parent_root), allowed_gpus=[0, 1, 2], forbidden_gpus=[3],
        selection_uses_test=False, method_selection_performed_by_reporter=False,
        selection_policy='F/J/K의 완료 Seen QuickVal 최고 aIoU; 동률은 작은 λ; Seen/Unseen 공통 λ',
        selected_method=selected, parent_method_selection=parent_selection, candidates=candidates,
        parent=parent, current=current)
    lines = ['# 대상 물체 조건화 후속 실험 진행', '', f'갱신: {stamp}', '',
        'GPU 0·1·2만 사용함. GPU3 사용 금지. seed 반복 없음. 이 보고서는 CPU에서 기존 기록만 읽으며 '
        '학습·checkpoint 선택·Test 기준 재선택을 수행하지 않음.', '',
        f"상태: {'실패 확인 — 자동 보고 종료' if failed else '전체 완료' if terminal else '선행 작업 완료 대기' if waiting else '후속 작업 진행'}", '']
    if not plan:
        lines += ['아직 후속 plan.json이 없음. 작업표가 생길 때까지 대기하며 보고서를 계속 갱신함.', '']
    lines += ['## 선행 queue', '', f'경로: `{parent_root}`', '']
    count_table(lines, parent)
    lines += ['', '선행 Test는 14개 학습과 Val 기준 방법 선택을 마친 뒤 작업표에 추가됨. '
              '현재 Test 작업 수가 0이면 완료된 것으로 해석하지 않음.', '', '### 선행 Val', '']
    val_table(lines, parent['rows'])
    lines += ['', '### 선행 Test', '']
    test_table(lines, parent['rows'])
    lines += ['', '## 후속 구성 선택', '',
        '**F(λ=1), J(λ=1/3), K(λ=3)의 Seen QuickVal 최고 aIoU로 양수 λ를 하나 선택하고 '
        'Seen/Unseen에 공통 적용함. 동률이면 작은 λ를 선택함. 전체 Val이나 Test로 선택하지 않음.**', '',
        '| 후보 | λ | 학습 완료 | Seen QuickVal 최고 aIoU |', '|---|---:|---|---:|']
    for candidate in candidates:
        lines.append(f"| {candidate['label']} | {candidate['object_weight']:.6g} | "
                     f"{'완료' if candidate['training_complete'] else '미완료/기록 대기'} | {number(candidate['quick_val_aIoU'])} |")
    if selected:
        lines += ['', f"확정 구성: **{text(selected.get('label'))}, λ={text(selected.get('object_weight'))}**, "
                  f"conditioning=`{text(selected.get('conditioning'))}`. 저장된 선택 기록을 그대로 표시함."]
    else:
        lines += ['', '후속 구성은 아직 확정되지 않았음. 표의 진행 중 수치로 임의 선정하지 않음.']
        if parent_selection:
            lines.append(f"선행 선택 기록은 존재함: λ={text(parent_selection.get('object_weight'))}. "
                         '후속 selected_method.json 생성까지 확정 표시를 보류함.')
    lines += ['', '## 후속 queue', '']
    count_table(lines, current)
    lines += ['', '### GPU별 실행 기록', '', '| GPU | queue | 현재 작업 | 단계 | 진행 |', '|---:|---|---|---|---|']
    for gpu in (0, 1, 2):
        active = [(label, row) for label, snapshot in (('후속', current), ('선행', parent))
                  for row in snapshot['rows'] if row['status'] == 'running' and row.get('gpu') == gpu]
        if active:
            for label, row in active:
                progress = (f"epoch {number(row['epoch'], 2)}" if row['epoch'] is not None else
                            f"{text(row['completed_samples'])}/{text(row['total_samples'])}")
                lines.append(f"| {gpu} | {label} | {text(row['id'])} | {text(row['phase'] or row['kind'])} | {progress} |")
        else:
            worker = current['workers'][str(gpu)]
            lines.append(f"| {gpu} | 후속 | 실행 작업 기록 없음 | {text(worker.get('phase'))} | — |")
    lines += ['', 'GPU 사용량을 직접 조회한 표가 아니라 queue와 status 파일의 실행 기록임.', '',
              '### 후속 Val', '', 'QuickVal은 학습 조건에 따라 1,200/600/400개이며 전체 Val은 7,290개임. '
              '조건별 QuickVal 표본이 다르므로 서로 같은 평가셋 수치처럼 순위를 매기지 않음.', '']
    val_table(lines, current['rows'])
    lines += ['', '### 후속 Test', '', '선택된 checkpoint를 고정해 전체 Test 14,496개에서 평가함. '
              'Val 수치와 별도 표로 표시하며 Test 결과를 순위 재선정에 사용하지 않음.', '']
    test_table(lines, current['rows'])
    controls = [row for row in current['rows'] if row['kind'] == 'controls']
    if controls:
        lines += ['', '### Test 크기·위치 진단', '', '| 설정 | 상태 | 입력/채점 조건 | aIoU |', '|---|---|---|---:|']
        for row in controls:
            if not row['control_views']:
                lines.append(f"| {text(row['setting'])} | {STATE_KO.get(row['status'], row['status'])} | 평가 대기/진행 | — |")
            for view, value in row['control_views'].items():
                lines.append(f"| {text(row['setting'])} | {STATE_KO.get(row['status'], row['status'])} | {VIEW_KO.get(view, view)} | {number(value['aIoU'])} |")
    lines += ['', '### 실행 검사와 기타 작업', '', '| 작업 | 종류 | 상태 | 단계 |', '|---|---|---|---|']
    for row in current['rows']:
        if row['kind'] in ('smoke', 'controls', 'baseline'):
            lines.append(f"| {text(row['id'])} | {KIND_KO.get(row['kind'], row['kind'])} | "
                         f"{STATE_KO.get(row['status'], row['status'])} | {text(row['phase'])} |")
    errors = [f"{label}/{row['id']}: {text(row['error'])}" for label, snapshot in
              (('선행', parent), ('후속', current)) for row in snapshot['rows'] if row['status'] == 'failed']
    for label, snapshot in (('선행', parent), ('후속', current)):
        errors.extend(f"{label}/GPU{gpu}: {text(worker.get('error', worker.get('phase')))}"
                      for gpu, worker in snapshot['workers'].items()
                      if worker.get('phase') in ('failed', 'halted_for_failure'))
    if errors:
        lines += ['', '## 확인된 실패', ''] + [f'- {error[:1500]}' for error in errors]
    lines += ['', '대상 물체 IoU는 물체 전체 mask의 threshold0.5 진단이며 affordance aIoU와 다른 지표임. '
              '완료 결과가 없는 칸은 대시로 표시하고, smoke 수치를 정식 Val/Test 표에 넣지 않음.', '']
    atomic_write(root / 'report.md', '\n'.join(lines))
    atomic_write(root / 'summary.json', json.dumps(clean_json(summary), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval은 양의 초 단위 값이어야 함')
    while True:
        terminal = report(args.root)
        if args.once or terminal is not None:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()

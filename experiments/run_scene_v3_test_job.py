"""학습 시 Val로 선택된 checkpoint를 고정한 뒤 Test 평가만 실행한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    job = next(j for j in plan['jobs'] if j['id'] == args.job_id)
    if job['kind'] != 'test':
        raise ValueError('Test 평가 작업만 실행할 수 있음')
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(job['checkpoint']).resolve()
    selection = dict(job_id=job['id'], condition=job['condition'], setting=job['setting'],
                     checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                     test_manifest=job['manifest'], test_manifest_sha256=digest(job['manifest']),
                     selection_uses_test=False)
    if job.get('source_run'):
        result_path = Path(job['source_run']) / 'results.json'
        train = json.loads(result_path.read_text())
        if not train.get('done') or train.get('test_used') is not False:
            raise ValueError('학습 완료 또는 Test 미사용 기록 확인 실패')
        if Path(train['best_checkpoint']).resolve() != checkpoint:
            raise ValueError('학습 결과의 Val 선택 checkpoint와 경로 불일치')
        if train['setting'] != job['setting']:
            raise ValueError('Seen/Unseen 설정 불일치')
        selection.update(source_run=job['source_run'], training_results_sha256=digest(result_path),
                         selected_epoch=train['best_epoch'],
                         selection_metric='Quick Val 1,200개 aIoU 최대 (epoch 0 포함)',
                         selected_quick_val_aIoU=train['best_quick_val_aIoU'],
                         full_val=train.get('final_full_validation'),
                         source_checkpoint=train['source_checkpoint'],
                         source_checkpoint_sha256=train['source_checkpoint_sha256'])
    else:
        if selection['checkpoint_sha256'] != job['expected_checkpoint_sha256']:
            raise ValueError('고정 baseline checkpoint SHA256 불일치')
        selection.update(selected_epoch=job['selected_epoch'],
                         selection_metric='단일 물체 LASO Val 1,215개 aIoU 최대',
                         source_checkpoint=str(checkpoint),
                         source_checkpoint_sha256=selection['checkpoint_sha256'])
    selection_path = out / 'selection.json'
    if selection_path.exists():
        previous = json.loads(selection_path.read_text())
        if any(previous.get(k) != v for k, v in selection.items()):
            raise ValueError('이미 고정한 checkpoint/평가 조건이 변경됨')
    else:
        atomic(selection_path, dict(selection, frozen_at=datetime.now(timezone.utc).isoformat()))
    result_path = out / 'results.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if (result.get('done') and result.get('finished') and result.get('split') == 'test'
                and result.get('n_samples') == 14496 and result.get('setting') == job['setting']
                and result.get('checkpoint_sha256') == selection['checkpoint_sha256']
                and result.get('selected_epoch') == selection['selected_epoch']
                and result.get('manifest_sha256') == selection['test_manifest_sha256']
                and result.get('metrics_sha256') == digest(out / 'sample_metrics.npz')):
            print('동일 checkpoint의 완료한 Test 결과 유지', flush=True)
            return
        raise ValueError('기존 결과를 자동으로 덮어쓰지 않음')
    command = [sys.executable, '-u', '-m', 'experiments.evaluate_scene_v3_test',
               '--checkpoint', str(checkpoint), '--setting', job['setting'],
               '--manifest', job['manifest'], '--feature-cache', job['feature_cache'],
               '--neighbor-cache', job['neighbor_cache'], '--out', str(out),
               '--microbatch', '32', '--cpu-threads', '2',
               '--expected-checkpoint-sha256', selection['checkpoint_sha256']]
    print(json.dumps(dict(selection=selection, command=command), ensure_ascii=False), flush=True)
    subprocess.run(command, check=True)
    result = json.loads(result_path.read_text())
    if not result.get('done') or result.get('split') != 'test' or result.get('n_samples') != 14496:
        raise ValueError('전체 Test 14,496개 완료 확인 실패')
    if (result.get('checkpoint_sha256') != selection['checkpoint_sha256']
            or result.get('selected_epoch') != selection['selected_epoch']
            or result.get('setting') != job['setting']
            or result.get('manifest_sha256') != selection['test_manifest_sha256']):
        raise ValueError('선택 checkpoint와 Test 결과 식별자 불일치')
    if digest(checkpoint) != selection['checkpoint_sha256']:
        raise ValueError('평가 도중 checkpoint 변경 감지')


if __name__ == '__main__':
    main()

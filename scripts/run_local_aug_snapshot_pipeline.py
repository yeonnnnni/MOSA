"""기존 50 epoch 학습을 유지하며 고정 snapshot의 cache·추가학습을 순서대로 실행한다."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'runs/local_aug_finetuned_20261207_2133'
CONDITIONS = ['clean', 'rotate_z_m45', 'rotate_z45', 'rotate_x45', 'rotate_x_m45', 'anisotropic_train']


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, payload):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def guard(uuid, allowed_pid):
    gpu = subprocess.check_output(['nvidia-smi', f'--id={uuid}', '--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True).strip().split(',')
    if gpu[0].strip() != uuid or float(gpu[1]) / 1024 < 44:
        raise RuntimeError('cache/추가학습 시작에 필요한 GPU 여유 메모리 44GiB가 없음')
    output = subprocess.check_output(['nvidia-smi', f'--id={uuid}', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader,nounits'], text=True)
    for row in csv.reader(io.StringIO(output)):
        if row and (row[0].strip() != uuid or int(row[1]) != allowed_pid):
            raise RuntimeError(f'허용하지 않은 GPU 프로세스가 있음: {row}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--setting', choices=['seen', 'unseen'], required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / 'protocol.json').read_text())
    assignment = plan['resources'][args.setting]
    uuid, allowed = assignment['uuid'], assignment['allowed_training_pid']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', MPLCONFIGDIR=str(ROOT / '.cache/matplotlib'))
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    state_path = root / f'pipeline_status_{args.setting}.json'
    if state_path.exists():
        raise RuntimeError('기존 pipeline 상태가 있음. 중복 실행을 거부함')
    state = dict(setting=args.setting, pid=os.getpid(), started_at=now(), updated_at=now(),
                 gpu=assignment['gpu'], gpu_uuid=uuid, allowed_training_pid=allowed,
                 done=False, stage='starting', jobs=[])
    save(state_path, state)
    summary = ROOT / 'scripts/summarize_local_aug_snapshot.py'

    def update():
        state['updated_at'] = now()
        save(state_path, state)
        if summary.exists() and (root / 'code_ready.json').exists():
            subprocess.run([sys.executable, str(summary)], cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=''),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=30)

    def run(name, command):
        guard(uuid, allowed)
        log_path = logs / f'{args.setting}_{name}.log'
        job = dict(name=name, command=command, log=str(log_path), started_at=now(), state='running')
        state['jobs'].append(job)
        state['stage'] = name
        with log_path.open('x') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            job['pid'] = child.pid
            update()
            while True:
                try:
                    code = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    update()
            job.update(returncode=code, finished_at=now(), state='complete' if code == 0 else 'failed')
            update()
            if code:
                raise RuntimeError(f'{name} 실행 실패: exit={code}, log={log_path}')

    checkpoint = root / 'snapshots' / args.setting / 'best.pt'
    cache = root / 'cache' / args.setting
    common_cache = [sys.executable, '-u', '-m', 'experiments.cache_espresso_snapshot',
                    '--checkpoint', str(checkpoint), '--setting', args.setting, '--out', str(cache),
                    '--batch-size', '16', '--threads', '2', '--memory-cap-gib', '28']
    try:
        run('cache_val', common_cache + ['--split', 'val', '--conditions', 'clean'])
        run('cache_train', common_cache + ['--split', 'train', '--conditions', *CONDITIONS])
        state['stage'] = 'waiting_for_verified_training_code'
        while not (root / 'code_ready.json').exists():
            update()
            time.sleep(10)
        ready = json.loads((root / 'code_ready.json').read_text())
        for relative, expected in ready['source_sha256'].items():
            actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f'검증 후 코드가 바뀜: {relative}')
        common_train = [sys.executable, '-u', '-m', 'experiments.train_local_aug_snapshot',
                        '--checkpoint', str(checkpoint), '--setting', args.setting, '--cache-root', str(cache),
                        '--epochs', '12', '--batch-size', '64', '--microbatch', '32', '--seed', '42',
                        '--threads', '2', '--workers', '2', '--memory-cap-gib', '28']
        smoke = root / 'checks' / f'{args.setting}_local_aug_smoke'
        run('smoke', common_train + ['--out', str(smoke), '--arm', 'local_aug', '--smoke-steps', '2',
                                     '--smoke-val-samples', '32', '--wandb-mode', 'disabled'])
        smoke_state = json.loads((smoke / 'status.json').read_text())
        if smoke_state.get('state') != 'smoke_passed':
            raise RuntimeError('추가 학습 smoke 통과 상태가 없음')
        for arm in plan['execution_order']:
            out = root / 'runs' / f'{args.setting}_{arm}'
            run(arm, common_train + ['--out', str(out), '--arm', arm, '--wandb-mode', 'online',
                                    '--wandb-entity', 'ljy5786-', '--wandb-project', 'LASO-baseline',
                                    '--run-name', f'local-snapshot-{args.setting}-{arm}-12ep'])
            result = json.loads((out / 'status.json').read_text())
            if not result.get('done'):
                raise RuntimeError(f'{arm} 정상 학습 완료 기록이 없음')
        state.update(done=True, stage='complete', finished_at=now())
    except Exception as exc:
        state.update(done=False, stage='failed', error=f'{type(exc).__name__}: {exc}', failed_at=now())
        raise
    finally:
        update()


if __name__ == '__main__':
    main()

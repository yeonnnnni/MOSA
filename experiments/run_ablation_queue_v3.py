"""합의된 비교 실험을 GPU별 단일 작업으로 실행하는 재개 가능한 공용 큐."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def alive(pid):
    try:
        os.kill(int(pid), 0)
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.split(') ', 1)[1][0] != 'Z'
    except (ProcessLookupError, FileNotFoundError):
        return False


def occupied(gpu):
    """현재 GPU에 다른 계산 프로세스가 남아 있으면 새 실험을 겹치지 않는다."""
    uuid = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid',
                                    '--format=csv,noheader'], text=True).strip()
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader'], text=True)
    return [int(row.split(',')[1].strip()) for row in rows.splitlines()
            if row.split(',')[0].strip() == uuid]


def claim(plan_path, gpu, state_path):
    with plan_path.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads(plan_path.read_text())
        states = json.loads(state_path.read_text()) if state_path.exists() else {}
        for job in sorted(plan['jobs'], key=lambda item: item['priority']):
            jid = job['id']
            old = states.get(jid, {})
            if old.get('status') in ('complete', 'failed', 'blocked'):
                continue
            if old.get('status') == 'running':
                if alive(old.get('worker_pid', 0)) or alive(old.get('child_pid', 0)):
                    continue
                old.update(status='failed', error='이전 큐/학습 프로세스 종료 감지', finished_at=now())
                states[jid] = old
                continue
            if any(states.get(dep, {}).get('status') in ('failed', 'blocked')
                   for dep in job.get('dependencies', [])):
                states[jid] = dict(status='blocked', error='선행 작업 실패', finished_at=now())
                continue
            if any(states.get(dep, {}).get('status') != 'complete'
                   for dep in job.get('dependencies', [])):
                continue
            if not all(Path(p).exists() for p in job.get('requires', [])):
                continue
            if job.get('gpus') and gpu not in job['gpus']:
                continue
            states[jid] = dict(status='running', gpu=gpu, worker_pid=os.getpid(),
                               started_at=now(), out=job.get('out'), command=job['command'])
            atomic(state_path, states)
            return job
        atomic(state_path, states)
        unfinished = [j['id'] for j in plan['jobs']
                      if states.get(j['id'], {}).get('status') not in ('complete', 'failed', 'blocked')]
        return None if unfinished else False


def update(state_path, plan_path, jid, **values):
    with plan_path.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text())
        state[jid].update(values)
        atomic(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=range(4), required=True)
    args = parser.parse_args()
    directory = args.plan.parent
    state_path = directory / 'queue_state.json'
    worker_path = directory / f'gpu{args.gpu}_worker.json'
    # 동일 GPU에 큐 관리자가 중복 실행되는 것을 방지한다.
    lease = (directory / f'gpu{args.gpu}.lock').open('a+')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
    while True:
        active = occupied(args.gpu)
        if active:
            atomic(worker_path, dict(pid=os.getpid(), gpu=args.gpu, phase='waiting_for_existing_job',
                                      active_pids=active, at=now()))
            time.sleep(10)
            continue
        job = claim(args.plan, args.gpu, state_path)
        if job is False:
            atomic(worker_path, dict(pid=os.getpid(), gpu=args.gpu, phase='complete', at=now()))
            return
        if job is None:
            atomic(worker_path, dict(pid=os.getpid(), gpu=args.gpu, phase='waiting_for_dependencies', at=now()))
            time.sleep(10)
            continue
        jid = job['id']
        atomic(worker_path, dict(pid=os.getpid(), gpu=args.gpu, phase='running', job=jid, at=now()))
        started = time.monotonic()
        try:
            with (directory / f'{jid}.log').open('a') as log:
                child = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                update(state_path, args.plan, jid, child_pid=child.pid)
                rc = child.wait()
            if rc:
                raise RuntimeError(f'exit={rc}; 로그: {directory / (jid + ".log")}')
            if not all(Path(p).exists() for p in job.get('produces', [])):
                raise RuntimeError('프로세스가 종료됐으나 필수 결과 파일이 없음')
            update(state_path, args.plan, jid, status='complete', finished_at=now(),
                   elapsed_seconds=time.monotonic() - started, returncode=rc)
        except Exception:
            update(state_path, args.plan, jid, status='failed', finished_at=now(),
                   elapsed_seconds=time.monotonic() - started, error=traceback.format_exc())


if __name__ == '__main__':
    main()

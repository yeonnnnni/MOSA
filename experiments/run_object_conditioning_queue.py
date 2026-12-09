"""대상 조건화 고정 실험표를 GPU 0/1/2에서 실행하고 Val 선택 후 Test한다."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/4T/data/affordance')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


@contextmanager
def locked(root):
    with (root / 'queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def initialize(root):
    root.mkdir(parents=True, exist_ok=True)
    with locked(root):
        if (root / 'plan.json').exists():
            return
        configurations = [
            ('decoder_w1_local', 'decoder', 1.0, 'full'),
            ('aux_w1_local', 'none', 1.0, 'full'),
            ('product_w1_local', 'product', 1.0, 'full'),
            ('decoder_w0_local', 'decoder', 0.0, 'full'),
            ('decoder_w033_local', 'decoder', 1.0 / 3, 'full'),
            ('decoder_w3_local', 'decoder', 3.0, 'full'),
            ('decoder_w1_no_local', 'decoder', 1.0, 'none'),
        ]
        jobs = []
        for name, conditioning, weight, variant in configurations:
            for setting in ('seen', 'unseen'):
                jobs.append(dict(id=f'{name}_{setting}', phase='train', status='pending',
                                 setting=setting, conditioning=conditioning,
                                 object_weight=weight, variant=variant))
        plan = dict(created_at=now(), allowed_gpus=[0, 1, 2], forbidden_gpus=[3],
                    question='대상 물체 전체 감독 및 decoder conditioning의 추가 효과',
                    initial_checkpoint='동일 LASO-only single-object baseline; 기존 E에서 이어학습하지 않음',
                    epochs=12, seed=42, batch_size=64, microbatch=32,
                    affordance_coefficient=1.0, object_weights=[0, 1/3, 1, 3],
                    weight_selection='Seen Quick Val 최대인 양수 weight를 공통 선택; 동률은 작은 weight',
                    selection_uses_test=False, main_predeclared_weight=1.0,
                    count_generalization='추가 방법 확정 후 별도; 현재 queue에는 없음',
                    checkpoint_selection='각 실행 Quick Val aIoU 최대(epoch0 포함)',
                    jobs=jobs)
        write(root / 'plan.json', plan)


def command(root, job):
    dataset = BASE / 'datasets/laso_scene_v3_20261208'
    cache = BASE / 'cache/scene_v3_20261208' / job['setting']
    neighbors = BASE / 'cache/scene_v3_neighbors_20261208'
    if job['phase'] == 'train':
        return [sys.executable, '-u', '-m', 'experiments.train_object_conditioning_v3',
                '--checkpoint', str(BASE/'checkpoints/laso_finetuned_baseline'/job['setting']/'best.pt'),
                '--train-manifest', str(dataset/f"{job['setting']}_train.json"),
                '--quick-val-manifest', str(dataset/'quick_val.json'), '--val-manifest', str(dataset/'val.json'),
                '--train-cache', str(cache/'train'), '--val-cache', str(cache/'val'),
                '--train-neighbor-cache', str(neighbors/f"{job['setting']}_train"),
                '--val-neighbor-cache', str(neighbors/'val'),
                '--out', str(root/job['id']), '--setting', job['setting'],
                '--variant', job['variant'], '--conditioning', job['conditioning'],
                '--object-weight', str(job['object_weight']), '--attention-strength', '1',
                '--attention-floor', '0.1', '--epochs', '12', '--patience', '0',
                '--batch-size', '64', '--microbatch', '32', '--workers', '4', '--threads', '2',
                '--seed', '42', '--wandb-mode', 'online', '--wandb-entity', 'ljy5786-',
                '--wandb-project', 'LASO-baseline']
    return [sys.executable, '-u', '-m', 'experiments.evaluate_object_conditioning_v3',
            '--checkpoint', job['checkpoint'], '--expected-checkpoint-sha256', job['checkpoint_sha256'],
            '--manifest', str(dataset/'test.json'), '--feature-cache', str(cache/'test'),
            '--neighbor-cache', str(neighbors/'test'), '--out', str(root/'test'/job['train_id']),
            '--setting', job['setting'], '--microbatch', '32', '--workers', '4', '--cpu-threads', '2']


def create_test_jobs(root, plan):
    """모든 학습 실행의 Val 선택을 Test 전에 고정한다."""
    train_jobs = [j for j in plan['jobs'] if j['phase'] == 'train']
    if any(j['status'] != 'done' for j in train_jobs):
        return
    if any(j['phase'] == 'test' for j in plan['jobs']):
        return
    candidates = []
    for job in train_jobs:
        result = json.loads((root/job['id']/'results.json').read_text())
        if job['setting'] == 'seen' and job['conditioning'] == 'decoder' and job['variant'] == 'full' and job['object_weight'] > 0:
            candidates.append((result['best_quick_val_aIoU'], -job['object_weight'], job['id']))
    chosen = max(candidates)
    choice = dict(at=now(), choice_train_id=chosen[2], object_weight=-chosen[1],
                  selection_metric='Seen Quick Val aIoU; same chosen weight for Seen/Unseen',
                  selection_uses_test=False, candidate_scores=candidates)
    write(root/'method_selection.json', choice)
    manifest = BASE/'datasets/laso_scene_v3_20261208/test.json'
    for job in train_jobs:
        source = root/job['id']
        result = json.loads((source/'results.json').read_text())
        checkpoint = source/'ckpt/best.pt'
        output = root/'test'/job['id']
        output.mkdir(parents=True, exist_ok=True)
        selection = dict(job_id='test_'+job['id'], condition=job['id'], setting=job['setting'],
                         checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                         test_manifest=str(manifest), test_manifest_sha256=sha(manifest),
                         selection_uses_test=False, selected_epoch=result['best_epoch'],
                         selection_metric='Quick Val aIoU max incl epoch0', frozen_at=now(),
                         source_run=str(source), training_results_sha256=sha(source/'results.json'),
                         method_selection_sha256=sha(root/'method_selection.json'))
        write(output/'selection.json', selection)
        plan['jobs'].append(dict(**{k: job[k] for k in ('setting','conditioning','object_weight','variant')},
                                phase='test', status='pending', id='test_'+job['id'], train_id=job['id'],
                                checkpoint=str(checkpoint), checkpoint_sha256=selection['checkpoint_sha256']))
    plan['method_selection'] = choice


def worker(root, gpu):
    if gpu not in ('0', '1', '2'):
        raise ValueError('GPU 3 사용 금지')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONUNBUFFERED='1')
    with (root/f'gpu{gpu}.lock').open('a+') as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            with locked(root):
                plan = json.loads((root/'plan.json').read_text())
                for running in [j for j in plan['jobs'] if j['status'] == 'running']:
                    try:
                        os.kill(running['worker_pid'], 0)
                    except ProcessLookupError:
                        running.update(status='failed', error='worker process disappeared', finished_at=now())
                        write(root/'plan.json', plan)
                if any(j['status'] == 'failed' for j in plan['jobs']):
                    write(root/f'gpu{gpu}_worker.json', dict(phase='halted_for_failure', at=now()))
                    return
                create_test_jobs(root, plan)
                job = next((j for j in plan['jobs'] if j['status'] == 'pending'), None)
                if job is None and all(j['status'] == 'done' for j in plan['jobs']):
                    write(root/'complete.json', dict(at=now(), jobs=len(plan['jobs']), done=True))
                    return
                if job is not None:
                    job.update(status='running', gpu=int(gpu), started_at=now(), worker_pid=os.getpid())
                    job['command'] = command(root, job)
                write(root/'plan.json', plan)
            if job is None:
                time.sleep(10)
                continue
            write(root/f'gpu{gpu}_worker.json', dict(job_id=job['id'], phase=job['phase'], at=now()))
            result_path = (root/job['id']/'results.json' if job['phase']=='train'
                           else root/'test'/job['train_id']/'results.json')
            error = None
            try:
                with (root/(job['id']+'.log')).open('a') as log:
                    process = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    write(root/f'gpu{gpu}_process.json', dict(pid=process.pid, job_id=job['id'], at=now()))
                    returncode = process.wait()
                valid = returncode == 0 and result_path.exists() and json.loads(result_path.read_text()).get('done')
            except Exception:
                returncode, valid, error = -1, False, traceback.format_exc()
            with locked(root):
                plan = json.loads((root/'plan.json').read_text())
                stored = next(j for j in plan['jobs'] if j['id']==job['id'])
                stored.update(status='done' if valid else 'failed', returncode=returncode,
                              finished_at=now(), results=str(result_path), error=error)
                write(root/'plan.json', plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', choices=('0','1','2'))
    parser.add_argument('--initialize-only', action='store_true')
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(BASE):
        parser.error('실험 출력은 /4T/data/affordance 아래로 제한함')
    initialize(args.root)
    if not args.initialize_only:
        if args.gpu is None:
            parser.error('--gpu가 필요함')
        worker(args.root, args.gpu)

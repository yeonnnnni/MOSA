"""GPU별로 v3 장면 특징 추출과 고정 PartField 추가학습을 순차 실행한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setting', choices=('seen', 'unseen'), required=True)
    p.add_argument('--gpu', choices=('0', '2'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--phase', choices=('cache', 'train', 'all'), default='all')
    p.add_argument('--cache-batch', type=int, default=8)
    p.add_argument('--microbatch', type=int, default=32)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--wait-cache-seconds', type=int, default=21600)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    status_path = args.out / f'{args.setting}_{args.phase}_queue_status.json'
    state = dict(setting=args.setting, gpu=args.gpu, phase=args.phase,
                 started_at=now(), pid=os.getpid(), finished=False, stages=[])
    write_json(status_path, state)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu,
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    source = BASE / 'datasets/laso_scene_v3_20261208'
    cache = BASE / 'cache/scene_v3_20261208' / args.setting
    checkpoint = BASE / 'checkpoints/laso_finetuned_baseline' / args.setting / 'best.pt'

    def run(stage, command):
        row = dict(stage=stage, started_at=now(), command=command)
        state['stages'].append(row)
        state['current_stage'] = stage
        write_json(status_path, state)
        print(json.dumps(dict(stage=stage, event='start', time=now()), ensure_ascii=False), flush=True)
        with (args.out / f'{args.setting}_{stage}.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            row['pid'] = process.pid
            write_json(status_path, state)
            rc = process.wait()
        row.update(returncode=rc, finished_at=now())
        write_json(status_path, state)
        if rc:
            raise RuntimeError(f'{stage} 실행 실패: exit={rc}; 로그를 확인해야 함')
        print(json.dumps(dict(stage=stage, event='complete', time=now()), ensure_ascii=False), flush=True)

    try:
        if args.phase in ('cache', 'all'):
            for split, manifest in [('val', 'val'), ('train', args.setting + '_train')]:
                run('cache_' + split, [sys.executable, '-u', '-m', 'experiments.cache_scene_v3_training',
                    '--setting', args.setting, '--manifest', str(source / (manifest + '.json')),
                    '--checkpoint', str(checkpoint), '--out', str(cache / split),
                    '--batch-size', str(args.cache_batch), '--workers', '8', '--threads', '4', '--parity'])
        if args.phase in ('train', 'all'):
            state['current_stage'] = 'waiting_for_verified_cache'
            write_json(status_path, state)
            deadline = time.monotonic() + args.wait_cache_seconds
            while not all((cache / s / 'complete.json').is_file() for s in ('train', 'val')):
                if time.monotonic() > deadline:
                    raise TimeoutError('캐시 완료 대기 시간이 초과됨')
                cache_status = args.out / f'{args.setting}_cache_queue_status.json'
                if cache_status.exists() and json.loads(cache_status.read_text()).get('failed'):
                    raise RuntimeError('특징 추출이 실패하여 학습을 시작하지 않음')
                time.sleep(10)
            command = [sys.executable, '-u', '-m', 'experiments.train_scene_v3_frozen',
                '--setting', args.setting, '--checkpoint', str(checkpoint),
                '--train-manifest', str(source / f'{args.setting}_train.json'),
                '--quick-val-manifest', str(source / 'quick_val.json'),
                '--val-manifest', str(source / 'val.json'),
                '--train-cache', str(cache / 'train'), '--val-cache', str(cache / 'val'),
                '--out', str(args.out / args.setting), '--epochs', str(args.epochs),
                '--min-epochs', '6', '--patience', '3', '--batch-size', '64',
                '--microbatch', str(args.microbatch), '--workers', '8', '--threads', '4',
                '--lr', '1e-4', '--text-lr', '5e-6', '--warmup', '300', '--seed', '42',
                '--wandb-mode', 'online', '--wandb-entity', 'ljy5786-', '--wandb-project', 'LASO-baseline']
            if (args.out / args.setting / 'ckpt/last.pt').exists():
                command += ['--resume']
            run('train', command)
        state.update(finished=True, finished_at=now(), current_stage='complete')
        write_json(status_path, state)
    except BaseException as exc:
        state.update(failed=True, finished_at=now(), error=str(exc))
        write_json(status_path, state)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()

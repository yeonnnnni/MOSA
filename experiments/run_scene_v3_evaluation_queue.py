"""합성 장면의 설정별 평가를 지정 GPU에서 순차 실행한다."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--setting', required=True, choices=['seen', 'unseen'])
    p.add_argument('--gpu', required=True)
    p.add_argument('--wait-for-val', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    base = Path('/4T/data/affordance/runs/scene_v3_baseline_20261208')
    source = Path('/4T/data/affordance/datasets/laso_scene_v3_20261208')
    base.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1')
    if args.wait_for_val:
        deadline = time.monotonic() + 900
        while not (base / f'{args.setting}_val/results.json').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('기존 Val 평가 완료를 15분 내 확인하지 못함.')
            time.sleep(5)
        splits = ['test', 'diagnostic_controls', 'diagnostic_orders']
    else:
        splits = ['val', 'test', 'diagnostic_controls', 'diagnostic_orders']
    for split in splits:
        out = base / f'{args.setting}_{split}'
        if (out / 'results.json').exists():
            print(json.dumps({'already_complete': str(out)}), flush=True)
            continue
        command = [sys.executable, '-u', str(root / 'experiments/evaluate_scene_dataset_v3.py'),
                   '--manifest', str(source / f'{split}.json'), '--setting', args.setting,
                   '--out', str(out)]
        if split == 'diagnostic_controls':
            command += ['--controls-geometries', '1000000']
        if out.exists() and any(out.iterdir()):
            command += ['--resume']
        print(json.dumps({'starting': split, 'setting': args.setting, 'gpu': args.gpu}), flush=True)
        with (base / f'{args.setting}_{split}.log').open('a') as log:
            subprocess.run(command, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((out / 'results.json').read_text())
        print(json.dumps({'completed': split, 'setting': args.setting,
                          'seconds': result['elapsed_seconds'],
                          'scene_aIoU': result['summary']['all']['scene_aIoU']}), flush=True)


if __name__ == '__main__':
    main()

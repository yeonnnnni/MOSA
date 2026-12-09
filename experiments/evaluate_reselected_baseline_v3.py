"""감사에서 고정한 기존 E subset checkpoint의 전체 Val와 Test만 평가한다.

학습이나 checkpoint 재선택은 하지 않는다. 원래 선택 방식과 사후 감사 이력을
보존하며, GPU0/1/2 중 지정된 한 개만 허용한다. CPU 검사는 --cpu-audit를 쓴다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'espresso'))
sys.path.insert(0, str(ROOT))
DEFAULT_AUDIT = ROOT / 'doc/object_followup_baseline_selection_audit_20261208.json'
DATA_ROOT = Path('/4T/data/affordance')
MANIFEST_ROOT = DATA_ROOT / 'datasets/laso_scene_v3_20261208'
CACHE_ROOT = DATA_ROOT / 'cache/scene_v3_20261208'
NEIGHBOR_ROOT = DATA_ROOT / 'cache/scene_v3_neighbors_20261208'


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def args_parser(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--setting', choices=('seen', 'unseen'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--audit-provenance', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--microbatch', type=int, default=32)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cpu-audit', action='store_true', help='GPU나 출력 파일 없이 출처만 검사')
    args = parser.parse_args(argv)
    if min(args.microbatch, args.cpu_threads) < 1 or args.workers < 0:
        parser.error('microbatch/threads는 양수, workers는 0 이상이어야 함')
    return args


def inspect_selection(args):
    from experiments.evaluate_scene_v3_test import checkpoint_info, digest
    payload = read_json(args.audit_provenance)
    if payload.get('selection_uses_test') is not False or payload.get('audit_type') != 'retrospective_selection_audit':
        raise ValueError('사후 Val 선택 감사 파일이 아님')
    matches = [row for row in payload['rows']
               if Path(row['selected_checkpoint']).resolve() == args.checkpoint.resolve()
               and row['setting'] == args.setting]
    if len(matches) != 1:
        raise ValueError('요청 checkpoint와 일치하는 감사 기록이 정확히 하나여야 함')
    row = matches[0]
    info = checkpoint_info(args.checkpoint, args.setting, row['selected_checkpoint_sha256'])
    if (info['source_format'] != 'frozen_partfield_scene_subset_ablation_v3'
            or info['selected_epoch'] != row['audited_best_epoch']
            or info['source_checkpoint_sha256'] != row['source_checkpoint_sha256']
            or info['scene_subset'] != row['scene_subset'] or info['variant'] != 'full'):
        raise ValueError('감사와 실제 checkpoint 출처/선택 epoch가 다름')
    for name, expected in row['input_sha256'].items():
        if digest(Path(row['source_run']) / name) != expected:
            raise ValueError(f'감사 후 원래 학습 기록이 변경됨: {name}')
    val_manifest = MANIFEST_ROOT / 'val.json'
    test_manifest = MANIFEST_ROOT / 'test.json'
    if digest(val_manifest) != row['manifests']['val']:
        raise ValueError('전체 Val manifest가 감사 기준과 다름')
    original_test = read_json(row['old_test_results'])
    if digest(test_manifest) != original_test['manifest_sha256']:
        raise ValueError('기존 대조군과 다른 Test manifest임')
    identity = dict(checkpoint=info, audit_provenance=str(args.audit_provenance.resolve()),
        audit_sha256=digest(args.audit_provenance), audit_row=row,
        val_manifest=str(val_manifest), val_manifest_sha256=digest(val_manifest),
        test_manifest=str(test_manifest), test_manifest_sha256=digest(test_manifest),
        source_code_sha256=digest(__file__), microbatch=args.microbatch,
        cpu_threads=args.cpu_threads, workers=args.workers,
        selection_uses_test=False, prior_test_exposure=True, training_run=False)
    return info, row, identity


def full_validation(args, info, identity):
    import numpy as np
    import torch
    from experiments.evaluate_scene_v3_test import atomic_json, digest, load_model
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.train_scene_subset_ablation_v3 import evaluate
    output = args.out / 'full_validation.json'
    metrics = args.out / 'full_validation_metrics.npz'
    if output.exists():
        old = read_json(output)
        if (old.get('identity') != identity or not old.get('done') or not metrics.exists()
                or digest(metrics) != old['metrics_sha256']):
            raise ValueError('기존 전체 Val 평가의 출처/완료 상태가 다름')
        return old['full_validation']
    source = SceneDatasetV3(Path(identity['val_manifest']))
    if len(source.samples) != 7290:
        raise ValueError('전체 Val 7,290개가 아님')
    cache = SceneFeatureCache(CACHE_ROOT / args.setting / 'val', source,
                              checkpoint_sha256=info['source_checkpoint_sha256'])
    if not cache.metadata.get('all_features_finite'):
        raise ValueError('Val feature cache의 finite 검사가 완료되지 않음')
    neighbors = LocalNeighborCache(NEIGHBOR_ROOT / 'val', source, mode='nearest', view='scene')
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(info['seed'])
    np.random.seed(info['seed'])
    torch.manual_seed(info['seed'])
    torch.cuda.manual_seed_all(info['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = load_model(info).cuda().eval().requires_grad_(False)
    options = argparse.Namespace(microbatch=args.microbatch, workers=args.workers,
        seed=info['seed'], variant=info['variant'], scene_subset=info['scene_subset'],
        _val_neighbors=neighbors)
    result = evaluate(model, source, cache, options, output=metrics)
    if result['overall']['n'] != 7290:
        raise ValueError('전체 Val 평가 표본 수 불일치')
    atomic_json(output, dict(done=True, identity=identity, full_validation=result,
        metrics_sha256=digest(metrics), finished_at=now(), selection_uses_test=False,
        used_for_checkpoint_selection=False, checkpoint_fixed_before_evaluation=True))
    del model, source, cache, neighbors
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(args):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if args.cpu_audit:
        if visible != '':
            raise ValueError("CPU 검사는 CUDA_VISIBLE_DEVICES=''로 실행해야 함")
    elif visible not in ('0', '1', '2'):
        raise ValueError('GPU0/1/2 중 정확히 한 개만 지정해야 함; GPU3 사용 금지')
    from experiments.evaluate_scene_v3_test import atomic_json, digest
    info, row, identity = inspect_selection(args)
    if args.cpu_audit:
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU 감사 중 CUDA가 초기화됨')
        print(json.dumps(dict(cpu_audit_passed=True, selected_epoch=info['selected_epoch'],
            scene_subset=info['scene_subset'], setting=args.setting,
            checkpoint_sha256=info['checkpoint_sha256'], cuda_initialized=False,
            output_created=False), ensure_ascii=False))
        return
    if not args.out.resolve().is_relative_to(DATA_ROOT):
        raise ValueError('평가 출력은 /4T/data/affordance 아래 새 폴더에 저장해야 함')
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists():
        if read_json(protocol_path)['identity'] != identity:
            raise ValueError('기존 출력의 checkpoint/감사/설정과 다름')
    else:
        if any(args.out.iterdir()):
            raise FileExistsError('protocol 없는 기존 출력 폴더는 덮어쓰지 않음')
        atomic_json(protocol_path, dict(identity=identity, started_at=now(),
            original_selection=row['old_selection_rule'], audited_selection=row['audited_selection_rule'],
            retrospective=True, prior_test_exposure=True, training_run=False,
            checkpoint_fixed_before_evaluation=True, selection_uses_test=False))
    result_path = args.out / 'results.json'
    if result_path.exists():
        old = read_json(result_path)
        if (not old.get('done') or old.get('checkpoint_sha256') != info['checkpoint_sha256']
                or old.get('identity') != identity):
            raise ValueError('기존 완료 결과가 현재 고정 checkpoint와 다름')
        print(json.dumps(dict(already_finished=True, out=str(args.out)), ensure_ascii=False))
        return old
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('지정한 CUDA GPU 한 개가 필요함')
    started = time.perf_counter()
    atomic_json(args.out / 'status.json', dict(done=False, phase='full_validation', updated_at=now()))
    val_result = full_validation(args, info, identity)
    test_out = args.out / 'test'
    test_out.mkdir(exist_ok=True)
    selection = dict(checkpoint=info['checkpoint'], checkpoint_sha256=info['checkpoint_sha256'],
        selected_epoch=info['selected_epoch'], source_checkpoint_sha256=info['source_checkpoint_sha256'],
        setting=args.setting, test_manifest_sha256=identity['test_manifest_sha256'],
        selection_uses_test=False, selection_metric=row['audited_selection_rule'],
        source_run=row['source_run'], retrospective=True, prior_test_exposure=True,
        audit_provenance=str(args.audit_provenance.resolve()), audit_sha256=identity['audit_sha256'])
    selection_path = test_out / 'selection.json'
    if selection_path.exists():
        if read_json(selection_path) != selection:
            raise ValueError('기존 Test 선택 기록이 현재 감사 결과와 다름')
    else:
        atomic_json(selection_path, selection)
    atomic_json(args.out / 'status.json', dict(done=False, phase='test', updated_at=now()))
    # 별도 프로세스에서 기존 정식 평가기를 그대로 사용한다. thread/CUDA 설정도 격리한다.
    command = [sys.executable, '-m', 'experiments.evaluate_scene_v3_test',
        '--checkpoint', str(args.checkpoint), '--setting', args.setting,
        '--manifest', identity['test_manifest'], '--feature-cache', str(CACHE_ROOT / args.setting / 'test'),
        '--neighbor-cache', str(NEIGHBOR_ROOT / 'test'), '--out', str(test_out),
        '--microbatch', str(args.microbatch), '--cpu-threads', str(args.cpu_threads),
        '--workers', str(args.workers), '--expected-checkpoint-sha256', info['checkpoint_sha256']]
    subprocess.run(command, cwd=ROOT, check=True)
    test = read_json(test_out / 'results.json')
    if (not test.get('done') or test['n_samples'] != 14496
            or test['checkpoint_sha256'] != info['checkpoint_sha256']
            or test['selected_epoch'] != info['selected_epoch']
            or test['manifest_sha256'] != identity['test_manifest_sha256']):
        raise ValueError('전체 Test 결과의 고정 checkpoint/표본 수 검증 실패')
    if digest(args.checkpoint) != info['checkpoint_sha256']:
        raise ValueError('평가 도중 checkpoint 변경 감지')
    result = dict(done=True, finished=True, setting=args.setting, split='test', n_samples=14496,
        selected_epoch=info['selected_epoch'], checkpoint=info['checkpoint'],
        checkpoint_sha256=info['checkpoint_sha256'], source_checkpoint=info['source_checkpoint'],
        source_checkpoint_sha256=info['source_checkpoint_sha256'], scene_subset=info['scene_subset'],
        overall=test['overall'], full_validation=val_result, test_result=str(test_out / 'results.json'),
        original_selection=dict(rule=row['old_selection_rule'], epoch=row['old_best_epoch']),
        audited_selection=dict(rule=row['audited_selection_rule'], epoch=row['audited_best_epoch'],
                               quick_val_aIoU=row['audited_best_quick_val_aIoU']),
        identity=identity, retrospective=True, prior_test_exposure=True, training_run=False,
        selection_uses_test=False, checkpoint_fixed_before_evaluation=True,
        elapsed_seconds=time.perf_counter() - started, finished_at=now())
    atomic_json(result_path, result)
    atomic_json(args.out / 'status.json', dict(done=True, phase='completed', updated_at=now()))
    print(json.dumps(dict(done=True, selected_epoch=info['selected_epoch'],
        val_aIoU=val_result['overall']['aIoU'], test_aIoU=test['overall']['aIoU']), ensure_ascii=False))
    return result


if __name__ == '__main__':
    run(args_parser())

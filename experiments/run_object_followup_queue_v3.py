"""현재 대상 조건화 queue 완료 뒤 고정된 Val 선택 구성의 후속 실험을 실행한다.

GPU 0/1/2만 허용하며 원래 queue의 GPU lease가 반환되기 전 실행하지 않는다.
Test 수치는 모델 선택에 사용하지 않는다. 각 후속 학습은 단일 LASO baseline에서 시작한다.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/4T/data/affordance')
DATA = BASE/'datasets/laso_scene_v3_20261208'
NEIGHBORS = BASE/'cache/scene_v3_neighbors_20261208'
VARIANTS = ('k8', 'k24', 'distance_only', 'feature_only', 'center_only', 'random',
            'mean_only', 'max_only', 'no_center', 'distance_mean', 'distance_rms',
            'distance_max', 'absolute_neighbor')
LABELS = {'decoder_w1_local_seen': 'F', 'decoder_w033_local_seen': 'J',
          'decoder_w3_local_seen': 'K'}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


@contextmanager
def locked(root):
    with (root/'queue.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def alive(pid):
    if not pid or int(pid) < 1:
        return False
    try:
        state = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0]
        return state != 'Z'
    except FileNotFoundError:
        return False


def initialize(root, parent):
    if (root/'cancellation.json').exists():
        raise RuntimeError('사용자가 취소한 후속 예약이므로 다시 시작하지 않음')
    root.mkdir(parents=True, exist_ok=True)
    with locked(root):
        path = root/'plan.json'
        if path.exists():
            if read(path)['parent'] != str(parent.resolve()):
                raise ValueError('다른 parent queue를 덮어쓸 수 없음')
            return
        write(path, dict(created_at=now(), parent=str(parent.resolve()), phase='waiting_for_parent',
            allowed_gpus=[0, 1, 2], forbidden_gpus=[3], jobs=[],
            selection_policy='기존 사전 계획 유지: F/J/K 중 Seen QuickVal 최대 양수 loss weight; 양 설정 공통',
            selection_uses_test=False, seed=42, seed_repeats=False,
            training_policy='모든 학습은 같은 LASO-only single checkpoint에서 시작, frozen PartField, 12epoch',
            expected_training_jobs='40; 선택 weight가1이 아니면 no-local 대조군2개 추가하여42',
            priorities=['smoke 검사', '선택 모델 Test 크기/위치 진단', 'k8/k24 및 feature/distance',
                        '엄격한2/3개 일반화', '간격/단일학습', '나머지 local 구성'],
            count_selection='학습한 count의 QuickVal600개', gap_selection='학습한 gap의 QuickVal400개',
            single_selection='기존 B/D와 같이 장면 QuickVal1200개; 단일학습 domain 대조군',
            checkpoint_selection='각 조건 QuickVal best를 고정 후 전체 Test; Test로 재선택 없음'))


def verify_ready(root):
    if (root/'cancellation.json').exists():
        raise RuntimeError('사용자가 취소한 후속 예약이므로 실행하지 않음')
    ready = read(root/'ready.json')
    if ready.get('cpu_checks_passed') is not True:
        raise ValueError('CPU 사전 검사가 완료되지 않음')
    for relative, expected in ready['source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError(f'사전 검사 뒤 코드 변경: {relative}')
    return ready


def selected_configuration(parent):
    """선택 함수는 parent Test 결과를 열지 않고 Val 결과만 읽는다."""
    plan = read(parent/'plan.json')
    candidates = []
    for job in plan['jobs']:
        if job['phase'] == 'train' and job['id'] in LABELS:
            result = read(parent/job['id']/'results.json')
            if not result.get('done') or result.get('test_used') is not False:
                raise ValueError('Test를 쓰지 않은 완료 Val 결과가 필요함')
            candidates.append((result['best_quick_val_aIoU'], -job['object_weight'], job['id']))
    if len(candidates) != 3:
        raise ValueError('사전 지정 F/J/K 후보 누락')
    chosen = max(candidates)
    original = read(parent/'method_selection.json')
    if original['choice_train_id'] != chosen[2] or not math.isclose(original['object_weight'], -chosen[1]):
        raise ValueError('기존 Val 사전 선택과 재검증 결과가 다름')
    return dict(label=LABELS[chosen[2]], condition_prefix=chosen[2].removesuffix('_seen'),
                object_weight=-chosen[1], conditioning='decoder',
                selection_uses_test=False, candidate_scores=candidates,
                parent_selection_sha256=sha(parent/'method_selection.json'),
                parent_selected_at=original['at'], frozen_at=now())


def build_jobs(root, parent, selected, audit):
    jobs = []
    weight = selected['object_weight']
    smoke_ids = ['smoke_feature', 'smoke_count', 'smoke_single']
    for jid, variant, subset, domain in (
            ('smoke_feature', 'absolute_neighbor', 'all', 'scene'),
            ('smoke_count', 'full', 'two_only', 'scene'),
            ('smoke_single', 'full', 'all', 'single')):
        jobs.append(dict(id=jid, kind='smoke', status='pending', priority=0, setting='seen',
                         variant=variant, scene_subset=subset, train_domain=domain, dependencies=[],
                         out=str(root/'smoke'/jid), object_weight=weight))

    def training(jid, setting, variant='full', subset='all', domain='scene', priority=20):
        jobs.append(dict(id=jid, kind='train', status='pending', priority=priority, setting=setting,
                         variant=variant, scene_subset=subset, train_domain=domain, object_weight=weight,
                         dependencies=smoke_ids[:], out=str(root/'training'/jid)))
        jobs.append(dict(id='test_'+jid, kind='test', status='pending', priority=5, setting=setting,
                         train_id=jid, dependencies=[jid], out=str(root/'test'/jid)))

    for setting in ('seen', 'unseen'):
        main_id = selected['condition_prefix']+'_'+setting
        jobs.append(dict(id='controls_'+setting, kind='controls', status='pending', priority=1,
            setting=setting, dependencies=smoke_ids[:], out=str(root/'controls'/setting),
            checkpoint=str(parent/main_id/'ckpt/best.pt'),
            reference_test_results=str(parent/'test'/main_id/'results.json')))
    if not math.isclose(weight, 1.0):
        for setting in ('seen', 'unseen'):
            training('local_none_'+setting, setting, variant='none', priority=10)
    for i, variant in enumerate(VARIANTS[:4]):
        for setting in ('seen', 'unseen'):
            training('local_'+variant+'_'+setting, setting, variant=variant, priority=20+i)
    for subset in ('two_only', 'three_only'):
        for variant in ('full', 'none'):
            for setting in ('seen', 'unseen'):
                training('count_'+subset+'_'+variant+'_'+setting, setting, variant=variant,
                         subset=subset, priority=30)
    for gap in ('touch_only', 'moderate_only'):
        for setting in ('seen', 'unseen'):
            training('gap_'+gap+'_'+setting, setting, subset=gap, priority=40)
    for setting in ('seen', 'unseen'):
        training('single_full_'+setting, setting, domain='single', priority=41)
    for i, variant in enumerate(VARIANTS[4:]):
        for setting in ('seen', 'unseen'):
            training('local_'+variant+'_'+setting, setting, variant=variant, priority=50+i)
    # 감사 스크립트가 검증한 사후 조건별 Val 선택의 baseline만 재평가한다.
    for row in audit:
        if not row['reuse_existing_test']:
            jobs.append(dict(id='baseline_reselected_'+row['run'], kind='baseline', status='pending',
                priority=2, setting=row['setting'], checkpoint=row['selected_checkpoint'],
                checkpoint_sha256=row['selected_checkpoint_sha256'], dependencies=smoke_ids[:],
                out=str(root/'reselected_baselines'/row['run']), selection_audit=row))
    return jobs


def activate(root, parent):
    """선행 queue의 전체 Test 종료 후 고정 실험표를 한 번만 생성한다."""
    plan = read(root/'plan.json')
    if plan['jobs']:
        return plan
    verify_ready(root)
    selected = selected_configuration(parent)
    audit = read(root/'baseline_reuse.json')['rows']
    jobs = build_jobs(root, parent, selected, audit)
    reused = []
    for setting in ('seen', 'unseen'):
        for label, prefix in [('full', selected['condition_prefix'])] + (
                [('none', 'decoder_w1_no_local')] if math.isclose(selected['object_weight'], 1.0) else []):
            path = parent/'test'/(prefix+'_'+setting)/'results.json'
            result = read(path)
            if not result.get('done'):
                raise ValueError('재사용할 parent Test가 미완료임')
            reused.append(dict(setting=setting, local=label, results=str(path),
                               results_sha256=sha(path), checkpoint_sha256=result['checkpoint_sha256']))
    write(root/'selected_method.json', selected)
    write(root/'reused_results.json', dict(main_and_no_local=reused, prior_baselines=audit))
    plan.update(phase='active', selected_method=selected, jobs=jobs, activated_at=now(),
                training_jobs=sum(j['kind']=='train' for j in jobs),
                total_jobs=len(jobs), reused_results=str(root/'reused_results.json'))
    write(root/'plan.json', plan)
    return plan


def train_command(job):
    setting, variant, domain = job['setting'], job['variant'], job['train_domain']
    cache = BASE/'cache/scene_v3_20261208'/setting
    cmd = [sys.executable, '-u', '-m', 'experiments.train_object_followup_v3',
        '--checkpoint', str(BASE/'checkpoints/laso_finetuned_baseline'/setting/'best.pt'),
        '--train-manifest', str(DATA/f'{setting}_train.json'), '--quick-val-manifest', str(DATA/'quick_val.json'),
        '--val-manifest', str(DATA/'val.json'), '--train-cache', str(cache/'train'), '--val-cache', str(cache/'val'),
        '--out', job['out'], '--setting', setting, '--variant', variant, '--train-domain', domain,
        '--scene-subset', job['scene_subset'], '--conditioning', 'decoder',
        '--object-weight', str(job['object_weight']), '--attention-strength', '1', '--attention-floor', '0.1',
        '--epochs', '12', '--patience', '0', '--batch-size', '64', '--microbatch', '32',
        '--workers', '4', '--threads', '2', '--seed', '42', '--lr', '1e-4', '--text-lr', '5e-6',
        '--warmup', '300', '--wandb-mode', 'disabled' if job['kind']=='smoke' else 'online',
        '--wandb-entity', 'ljy5786-', '--wandb-project', 'LASO-baseline']
    if domain == 'single':
        cmd += ['--single-cache', str(ROOT/f'runs/local_aug_final50_20261207_2154/cache/{setting}/train_clean')]
    if variant not in ('none', 'random'):
        cmd += ['--val-neighbor-cache', str(NEIGHBORS/'val'), '--train-neighbor-cache',
                str(NEIGHBORS/(f'single_{setting}_train' if domain=='single' else f'{setting}_train'))]
    if job['kind'] == 'smoke':
        cmd += ['--smoke-steps', '2', '--smoke-val-samples', '16']
    return cmd


def freeze_test_selection(root, job):
    directory = root/'training'/job['train_id']
    result = read(directory/'results.json')
    if not result.get('done') or result.get('test_used') is not False:
        raise ValueError('학습 완료 및 Test 미사용 선택 확인 실패')
    checkpoint = directory/'ckpt/best.pt'
    selection = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        setting=job['setting'], selected_epoch=result['best_epoch'], selection_uses_test=False,
        test_manifest_sha256=sha(DATA/'test.json'), source_checkpoint_sha256=result['source_checkpoint_sha256'],
        source_training_results_sha256=sha(directory/'results.json'),
        selected_method_sha256=sha(root/'selected_method.json'), frozen_at=now())
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    write(out/'selection.json', selection)
    job.update(checkpoint=str(checkpoint), checkpoint_sha256=selection['checkpoint_sha256'])


def command(root, job):
    if job['kind'] in ('train', 'smoke'):
        return train_command(job)
    if job['kind'] == 'test':
        freeze_test_selection(root, job)
        return [sys.executable, '-u', '-m', 'experiments.evaluate_object_followup_v3',
            '--checkpoint', job['checkpoint'], '--expected-checkpoint-sha256', job['checkpoint_sha256'],
            '--manifest', str(DATA/'test.json'), '--feature-cache',
            str(BASE/'cache/scene_v3_20261208'/job['setting']/'test'), '--neighbor-cache', str(NEIGHBORS/'test'),
            '--out', job['out'], '--setting', job['setting'], '--microbatch', '32', '--workers', '4', '--cpu-threads', '2']
    if job['kind'] == 'controls':
        return [sys.executable, '-u', '-m', 'experiments.evaluate_object_controls_v3',
                '--checkpoint', job['checkpoint'], '--setting', job['setting'], '--out', job['out'],
                '--reference-test-results', job['reference_test_results']]
    if job['kind'] == 'baseline':
        return [sys.executable, '-u', '-m', 'experiments.evaluate_reselected_baseline_v3',
                '--checkpoint', job['checkpoint'], '--setting', job['setting'], '--out', job['out'],
                '--audit-provenance', str(root/'baseline_reuse.json')]
    raise ValueError(job['kind'])


def parent_finished(parent):
    p = read(parent/'plan.json')
    if any(j['status']=='failed' for j in p['jobs']):
        raise RuntimeError('선행 queue 실패; 임의로 건너뛰지 않음')
    for j in p['jobs']:
        if j['status']=='running' and not alive(j.get('worker_pid')):
            raise RuntimeError('선행 queue 실행 프로세스가 사라짐')
    return (parent/'complete.json').exists() and all(j['status']=='done' for j in p['jobs'])


def occupied(gpu):
    identifier = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid',
                                         '--format=csv,noheader'], text=True).strip()
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader'], text=True)
    return [int(row.split(',')[1].strip()) for row in rows.splitlines()
            if row.split(',')[0].strip()==identifier]


def worker(root, parent, gpu):
    if gpu not in ('0', '1', '2'):
        raise ValueError('GPU3 사용 금지')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    state_path = root/f'gpu{gpu}_worker.json'
    with (root/f'gpu{gpu}.lock').open('a+') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while not parent_finished(parent):
                write(state_path, dict(phase='waiting_for_parent', pid=os.getpid(), gpu=int(gpu), at=now()))
                time.sleep(15)
            # 같은 GPU의 선행 worker가 완전히 종료됐는지 lease로도 확인한다.
            with (parent/f'gpu{gpu}.lock').open('a+') as parent_lease:
                fcntl.flock(parent_lease, fcntl.LOCK_EX)
                with locked(root):
                    activate(root, parent)
                while True:
                    verify_ready(root)
                    active = occupied(gpu)
                    if active:
                        write(state_path, dict(phase='waiting_for_existing_gpu_process', gpu=int(gpu),
                                              pid=os.getpid(), active_pids=active, at=now()))
                        time.sleep(15)
                        continue
                    with locked(root):
                        plan = read(root/'plan.json')
                        for old in plan['jobs']:
                            if old['status']=='running' and not alive(old.get('worker_pid')):
                                old.update(status='failed', error='worker 프로세스가 사라짐', finished_at=now())
                        if any(j['status']=='failed' for j in plan['jobs']):
                            plan['phase']='halted_for_failure';write(root/'plan.json', plan)
                            write(state_path, dict(phase='halted_for_failure', at=now()))
                            return
                        by_id = {j['id']:j for j in plan['jobs']}
                        eligible = [j for j in plan['jobs'] if j['status']=='pending' and
                                    all(by_id[d]['status']=='done' for d in j['dependencies'])]
                        job = min(eligible, key=lambda j:(j['priority'], plan['jobs'].index(j))) if eligible else None
                        if job is None and all(j['status']=='done' for j in plan['jobs']):
                            plan.update(phase='complete', finished_at=now());write(root/'plan.json', plan)
                            write(root/'complete.json', dict(done=True, at=now(), jobs=len(plan['jobs'])))
                            write(state_path, dict(phase='complete', at=now()))
                            return
                        if job is not None:
                            if shutil.disk_usage(BASE).free < 25*2**30:
                                raise RuntimeError('/4T 여유가25GiB 미만임; 기존 파일을 자동 삭제하지 않음')
                            job.update(status='running', gpu=int(gpu), worker_pid=os.getpid(), started_at=now())
                            try:
                                job['command']=command(root, job)
                            except Exception:
                                job.update(status='failed', error=traceback.format_exc(), finished_at=now())
                                plan['phase']='halted_for_failure'
                                write(root/'plan.json', plan)
                                raise
                        write(root/'plan.json', plan)
                    if job is None:
                        time.sleep(10)
                        continue
                    write(state_path, dict(phase='running', job_id=job['id'], pid=os.getpid(), gpu=int(gpu), at=now()))
                    started = time.monotonic()
                    error = None
                    try:
                        with (root/(job['id']+'.log')).open('a') as log:
                            process = subprocess.Popen(job['command'], cwd=ROOT, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                            write(root/f'gpu{gpu}_process.json', dict(pid=process.pid, job_id=job['id'], at=now()))
                            rc = process.wait()
                        path = Path(job['out'])/('benchmark.json' if job['kind']=='smoke' else 'results.json')
                        valid = rc==0 and path.exists() and read(path).get('done') is True
                        if job['kind']=='smoke' and valid:
                            smoke = read(path)
                            valid = smoke.get('checkpoint_reload_max_absolute_error')==0 and smoke.get('vision_parameters')==0
                    except Exception:
                        rc, valid, error = -1, False, traceback.format_exc()
                    with locked(root):
                        plan = read(root/'plan.json')
                        stored = next(j for j in plan['jobs'] if j['id']==job['id'])
                        stored.update(status='done' if valid else 'failed', finished_at=now(), returncode=rc,
                                      error=error, elapsed_seconds=time.monotonic()-started)
                        write(root/'plan.json', plan)
        except Exception:
            write(state_path, dict(phase='failed', at=now(), error=traceback.format_exc()))
            raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--gpu', choices=('0', '1', '2'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(BASE) or not args.parent.resolve().is_relative_to(BASE):
        parser.error('실험 경로는 /4T/data/affordance 아래여야 함')
    if args.root.resolve()==args.parent.resolve():
        parser.error('선행 결과와 후속 결과 경로를 분리해야 함')
    initialize(args.root, args.parent)
    if not args.prepare_only:
        if args.gpu is None:
            parser.error('--gpu 필요')
        worker(args.root, args.parent, args.gpu)

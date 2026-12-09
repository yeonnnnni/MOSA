"""E를 고정한 물체 수·배치 ablation을 GPU 0/1/2에서 실행한다.

원본 데이터/기존 E/기존 cache는 수정하지 않는다. 새 n4 학습용 임시 cache만
해당 checkpoint의 두 Test 진단이 완료된 뒤 정리하고 n5 추출을 시작한다.
F~L 재개·중간 checkpoint 정리로 공간을 확보했으며 n5 Seen/Unseen도 병렬 실행한다.
완료된 새 학습용 임시 cache는 평가를 마친 뒤 정리한다.
GPU마다 학습 또는 특징 추출 하나와 평가 하나를 겹치거나 평가 둘을 실행한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/4T/data/affordance')
DATA = BASE / 'datasets/scene_count_layout_v4_20261208'
CACHE = BASE / 'cache/count_layout_v4_20261208'
OLD = BASE / 'cache/scene_v3_20261208'
NEIGHBORS = BASE / 'cache/scene_v3_neighbors_20261208'
PYTHON = '/home/user/anaconda3/envs/LASO/bin/python'


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def command(script, **kwargs):
    cmd = [PYTHON, str(ROOT / 'experiments' / script)]
    for name, value in kwargs.items():
        if value is None or value is False:
            continue
        cmd.append('--' + name.replace('_', '-'))
        if value is not True:
            cmd.append(str(value))
    return cmd


def make_plan(out):
    jobs = []

    def add(name, kind, deps=(), **kw):
        jobs.append(dict(id=name, kind=kind, deps=list(deps), **kw))
        return name

    # 같은 좌표의 이웃은 Seen/Unseen이 같은 평가 manifest에서 공유한다.
    for part in ['val', 'test', 'test_layout']:
        add('neighbors_' + part, 'cpu', priority=100,
            command=command('cache_local_neighbors_v3.py', manifest=DATA / f'{part}.json',
                            out=CACHE / 'neighbors' / part, workers=8),
            marker=str(CACHE / 'neighbors' / part / 'complete.json'))

    for setting in ['seen', 'unseen']:
        source = BASE / 'checkpoints/laso_finetuned_baseline' / setting / 'best.pt'
        for part in ['val', 'test']:
            for n in ([4, 5] if part == 'val' else [4, 5, 6]):
                dest = CACHE / setting / f'{part}_n{n}'
                add(f'cache_{setting}_{part}_n{n}', 'gpu', priority=85 if part == 'val' else 75,
                    command=command('cache_count_layout_v4.py', manifest=DATA / f'{part}_n{n}.json',
                        checkpoint=source, setting=setting, out=dest, batch_size=8, workers=3,
                        threads=2, parity=True), marker=str(dest / 'complete.json'))
        dest = CACHE / setting / 'test_layout'
        add(f'cache_{setting}_test_layout', 'gpu', priority=75,
            command=command('cache_count_layout_v4.py', manifest=DATA / 'test_layout.json',
                checkpoint=source, setting=setting, out=dest, batch_size=8, workers=3,
                threads=2, parity=True), marker=str(dest / 'complete.json'))
        bundle = CACHE / 'bundles' / setting / 'test'
        add(f'bundle_{setting}_test', 'bundle',
            deps=[f'cache_{setting}_test_n{n}' for n in [4, 5, 6]],
            manifest=str(DATA / 'test.json'), out=str(bundle),
            components=[str(OLD / setting / 'test')] + [str(CACHE / setting / f'test_n{n}') for n in [4, 5, 6]],
            marker=str(bundle / 'cache_bundle.json'))

        def evaluation(label, checkpoint, deps):
            ids = []
            for suite in ['count', 'layout']:
                is_count = suite == 'count'
                cache_dep = f'bundle_{setting}_test' if is_count else f'cache_{setting}_test_layout'
                part = 'test' if is_count else 'test_layout'
                dest = out / 'eval' / f'{label}_{setting}_{suite}'
                ids.append(add(f'eval_{label}_{setting}_{suite}', 'gpu',
                    deps=[*deps, cache_dep, 'neighbors_' + part],
                    priority=95 if label in ['E_count4', 'E_count5'] else 90,
                    command=command('evaluate_count_layout_v4.py', checkpoint=checkpoint,
                        setting=setting, manifest=DATA / f'{part}.json',
                        feature_cache=bundle if is_count else CACHE / setting / 'test_layout',
                        neighbor_cache=CACHE / 'neighbors' / part, out=dest,
                        microbatch=12, cpu_threads=2, workers=3, label=label),
                    marker=str(dest / 'results.json')))
            return ids

        for label in ['A', 'C', 'E']:
            checkpoint = (source if label == 'A' else
                BASE / 'runs/scene_v3_frozen_control_20261208_0937' / f'C_scene_none_{setting}' / 'ckpt/best.pt'
                if label == 'C' else BASE / 'runs/scene_v3_ablation_20261208_1021' / f'E_scene_full_{setting}_s42' / 'ckpt/best.pt')
            # C 경로는 기존 공식 Test provenance로 결정한다.
            if label == 'C':
                record = json.loads((BASE / 'runs/scene_v3_test_20261208_1350' / f'C_scene_none_{setting}' / 'results.json').read_text())
                checkpoint = Path(record['checkpoint'])
            evaluation(label, checkpoint, [])

        for n in [2, 3, 4, 5]:
            deps = []
            if n <= 3:
                train_cache = CACHE / 'bundles' / setting / f'train_n{n}'
                val_cache = CACHE / 'bundles' / setting / f'val_n{n}'
                train_neighbors = NEIGHBORS / f'{setting}_train'
                val_neighbors = NEIGHBORS / 'val'
            else:
                stage = ['cleanup_seen_n4', 'cleanup_unseen_n4'] if n == 5 else []
                train_cache = CACHE / setting / f'train_n{n}'
                val_cache = CACHE / setting / f'val_n{n}'
                train_neighbors = CACHE / 'neighbors' / f'{setting}_train_n{n}'
                val_neighbors = CACHE / 'neighbors' / 'val'
                add(f'cache_{setting}_train_n{n}', 'gpu', deps=stage, priority=95 if n == 4 else 80,
                    command=command('cache_count_layout_v4.py', manifest=DATA / f'{setting}_train_n{n}.json',
                        checkpoint=source, setting=setting, out=train_cache, batch_size=8,
                        workers=3, threads=2, parity=True), marker=str(train_cache / 'complete.json'))
                add(f'neighbors_{setting}_train_n{n}', 'cpu', deps=stage, priority=85,
                    command=command('cache_local_neighbors_v3.py', manifest=DATA / f'{setting}_train_n{n}.json',
                                    out=train_neighbors, workers=8), marker=str(train_neighbors / 'complete.json'))
                deps = [f'cache_{setting}_train_n{n}', f'cache_{setting}_val_n{n}',
                        f'neighbors_{setting}_train_n{n}', 'neighbors_val']
            dest = out / 'training' / f'E_count{n}_{setting}'
            jid = add(f'train_n{n}_{setting}', 'gpu', deps=deps, priority=105,
                command=command('train_count_layout_v4.py', checkpoint=source, setting=setting,
                    train_counts=n, train_manifest=DATA / f'{setting}_train_n{n}.json',
                    val_manifest=DATA / f'val_n{n}.json', train_cache=train_cache,
                    val_cache=val_cache, train_neighbors=train_neighbors, val_neighbors=val_neighbors,
                    out=dest, workers=8 if n == 5 else 4, threads=2, epochs=12, seed=42, batch_size=64,
                    microbatch=32, max_microbatch_points=131072, wandb_mode='offline'),
                marker=str(dest / 'results.json'))
            eval_ids = evaluation(f'E_count{n}', dest / 'ckpt/best.pt', [jid])
            if n in [4, 5]:
                add(f'cleanup_{setting}_n{n}', 'cleanup', deps=eval_ids, priority=100,
                    paths=[str(train_cache), str(train_neighbors)],
                    marker=str(out / 'cleanup' / f'{setting}_n{n}.json'))

    identities = {j['id'] for j in jobs}
    assert len(identities) == len(jobs)
    assert all(set(j['deps']) <= identities for j in jobs)
    files = ['run_count_layout_v4.py', 'cache_count_layout_v4.py', 'scene_count_layout_v4.py',
             'train_count_layout_v4.py', 'evaluate_count_layout_v4.py', 'report_count_layout_v4.py',
             'cache_scene_v3_training.py', 'cache_local_neighbors_v3.py', 'scene_dataset_v3.py']
    return dict(created_at=now(), fixed_ours='E: 기존 n2/n3 혼합 학습 checkpoint 고정',
        gpus=[0, 1, 2], forbidden_gpu=3, jobs=jobs,
        concurrency=dict(max_jobs_per_gpu=2, max_heavy_jobs_per_gpu=1,
                         max_feature_cache_jobs=2,
                         note='학습/특징 추출과 Test 평가를 겹침. 동일 GPU의 학습 두 개 또는 특징 추출 두 개는 제한'),
        training_protocol='전체 annotation, 세 gap, 12epoch, epoch당 annotation 1회, 동일 batch/step, seed42',
        new_training_runs=8, evaluation='고정된 공통 subset에서 n2..6, n3 6순서×line/bent×2gap',
        limitations=['seed 반복 없음', '새 Test는 전체 Test가 아닌 성능과 무관하게 선택한 진단 subset',
                    '개수와 배치가 변하면 장면 정규화 후 크기도 변함', '미측정 개수 일반화 보장 불가'],
        source_sha256={f'experiments/{f}': digest(ROOT / 'experiments' / f) for f in files},
        manifest_sha256={p.name: digest(p) for p in DATA.glob('*.json') if 'audit' not in p.name})


def cleanup(job, out):
    records = []
    for raw in job['paths']:
        path = Path(raw)
        expected = {CACHE / s / f'train_n{n}' for s in ['seen', 'unseen'] for n in [4, 5]} | {
            CACHE / 'neighbors' / f'{s}_train_n{n}' for s in ['seen', 'unseen'] for n in [4, 5]}
        if path not in expected or path.is_symlink() or not path.resolve().is_relative_to(CACHE):
            raise ValueError('허용한 새 n4/n5 임시 cache 이외 삭제 거부')
        if not (path / 'complete.json').exists():
            raise ValueError('완료하지 않은 cache 삭제 거부')
        audit = out / 'cache_archive' / path.relative_to(CACHE)
        audit.mkdir(parents=True, exist_ok=True)
        files = []
        for p in path.iterdir():
            if p.suffix in ['.json', '.jsonl']:
                shutil.copy2(p, audit / p.name)
            files.append(dict(name=p.name, bytes=p.stat().st_size))
        records.append(dict(path=str(path), complete_sha256=digest(path / 'complete.json'), files=files))
        shutil.rmtree(path)
    write(job['marker'], dict(finished=True, at=now(), deleted_generated_cache=records,
                             reason='해당 train 및 두 Test 진단 완료; 다음 작업 공간 확보'))


class AdoptedProcess:
    """관리기만 재시작했을 때 실행 중인 학습을 중단하지 않고 추적한다."""
    def __init__(self, pid, job):
        self.pid, self.job = pid, job
        cmdline = Path(f'/proc/{pid}/cmdline')
        if cmdline.exists():
            actual = [s.decode() for s in cmdline.read_bytes().split(b'\0') if s]
            if actual != job['command']:
                raise RuntimeError(f'재연결 PID 명령 불일치: {pid}')

    def poll(self):
        stat = Path(f'/proc/{self.pid}/stat')
        if stat.exists():
            state = stat.read_text().rsplit(')', 1)[1].split()[0]
            if state != 'Z':
                return None
        marker = Path(self.job['marker'])
        if marker.exists():
            value = json.loads(marker.read_text())
            if value.get('done') or value.get('finished'):
                return 0
        return 1


def gpu_role(job):
    if job['id'].startswith('train_'):
        return 'train'
    if job['id'].startswith('cache_'):
        return 'cache'
    if job['id'].startswith('eval_'):
        return 'eval'
    raise ValueError('GPU 작업 종류 확인 필요: ' + job['id'])


def select_gpu(job, active, plan):
    """빈 GPU 우선, 그다음 CPU 대기 구간이 있는 평가와 한 작업을 공유한다."""
    if plan['gpus'] != [0, 1, 2] or plan['forbidden_gpu'] != 3:
        raise ValueError('이 실행은 GPU 0/1/2만 허용')
    limits = plan.get('concurrency', {})
    max_jobs = limits.get('max_jobs_per_gpu', 1)
    max_heavy = limits.get('max_heavy_jobs_per_gpu', 1)
    role = gpu_role(job)
    gpu_active = [v for v in active.values() if v['gpu'] is not None]
    if role == 'cache' and sum(gpu_role(v['job']) == 'cache' for v in gpu_active) >= limits.get('max_feature_cache_jobs', 2):
        return None
    choices = []
    for gpu in plan['gpus']:
        occupants = [v for v in gpu_active if v['gpu'] == gpu]
        heavy = sum(gpu_role(v['job']) != 'eval' for v in occupants)
        if len(occupants) >= max_jobs or role != 'eval' and heavy >= max_heavy:
            continue
        choices.append((len(occupants), heavy, gpu))
    return min(choices)[2] if choices else None


def run(out, adopt_running=False):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'controller.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_path = out / 'plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else make_plan(out)
    write(plan_path, plan)
    for file, sha in plan['source_sha256'].items():
        if digest(ROOT / file) != sha:
            raise ValueError('실행 소스 변경: ' + file)
    for file, sha in plan['manifest_sha256'].items():
        if digest(DATA / file) != sha:
            raise ValueError('manifest 변경: ' + file)
    state_path = out / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(started_at=now(), jobs={})
    if not adopt_running and any(v.get('status') == 'running' for v in state['jobs'].values()):
        raise RuntimeError('이전 실행 중 job 확인 없이 재시작 거부')
    for job in plan['jobs']:
        state['jobs'].setdefault(job['id'], dict(status='pending'))
    active = {}
    if adopt_running:
        by_id = {j['id']: j for j in plan['jobs']}
        for jid, entry in state['jobs'].items():
            if entry['status'] != 'running':
                continue
            elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(entry['started_at'])).total_seconds()
            active[jid] = dict(process=AdoptedProcess(entry['pid'], by_id[jid]),
                stream=open(os.devnull, 'w'), gpu=entry['gpu'], job=by_id[jid],
                started=time.monotonic()-elapsed)
    last_report = 0
    (out / 'logs').mkdir(exist_ok=True)
    while True:
        if (out / 'STOP').exists():
            state['stop_requested'] = True
        for jid, item in list(active.items()):
            status = item['process'].poll()
            if status is None:
                continue
            item['stream'].close()
            entry = state['jobs'][jid]
            marker = Path(item['job']['marker'])
            entry.update(status='done' if status == 0 and marker.exists() else 'failed',
                         exit_code=status, ended_at=now(), elapsed_seconds=time.monotonic() - item['started'])
            del active[jid]
        failed = [k for k,v in state['jobs'].items() if v['status'] == 'failed']
        if not failed and not state.get('stop_requested'):
            done = {k for k,v in state['jobs'].items() if v['status'] == 'done'}
            pending = sorted((j for j in plan['jobs'] if state['jobs'][j['id']]['status'] == 'pending'
                              and set(j['deps']) <= done), key=lambda j: -j.get('priority', 0))
            for job in pending:
                kind = job['kind']
                gpu = select_gpu(job, active, plan) if kind == 'gpu' else None
                cpu_busy = any(v['gpu'] is None for v in active.values())
                if kind == 'gpu' and gpu is None or kind == 'cpu' and cpu_busy:
                    continue
                jid = job['id']
                if kind in ['bundle', 'cleanup']:
                    try:
                        if kind == 'bundle':
                            from experiments.cache_count_layout_v4 import write_bundle
                            write_bundle(job['out'], job['manifest'], job['components'])
                        else:
                            cleanup(job, out)
                        state['jobs'][jid].update(status='done', ended_at=now())
                    except Exception as exc:
                        state['jobs'][jid].update(status='failed', error=repr(exc), ended_at=now())
                    continue
                if kind == 'gpu' and 'cache_' in jid:
                    manifest = job['command'][job['command'].index('--manifest') + 1]
                    data = json.loads(Path(manifest).read_text())
                    size = sum(g['n_points'] * 448 * 2 for g in data['geometries'].values())
                    if shutil.disk_usage(CACHE).free < size + 12 * 2**30:
                        state['jobs'][jid]['waiting_reason'] = '새 cache 전체 크기와 12GiB 여유 확보 대기'
                        continue
                env = os.environ.copy()
                env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else '',
                           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                           TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
                log = out / 'logs' / (jid + '.log')
                stream = log.open('a')
                proc = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                active[jid] = dict(process=proc, stream=stream, gpu=gpu, job=job, started=time.monotonic())
                state['jobs'][jid].update(status='running', gpu=gpu, pid=proc.pid, started_at=now(), log=str(log))
        state.update(updated_at=now(), free_gib=shutil.disk_usage(CACHE).free / 2**30,
                     failed=failed, controller_pid=os.getpid(),
                     gpu_slots={str(g): [jid for jid, item in active.items() if item['gpu'] == g]
                                for g in plan['gpus']}, concurrency=plan.get('concurrency', {}))
        write(state_path, state)
        if time.monotonic() - last_report > 60:
            subprocess.run(command('report_count_layout_v4.py', root=out / 'eval', out=out / 'report.md'),
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            last_report = time.monotonic()
        if not active:
            if all(v['status'] == 'done' for v in state['jobs'].values()):
                write(out / 'complete.json', dict(finished=True, at=now(), jobs=len(plan['jobs'])))
                subprocess.run(command('report_count_layout_v4.py', root=out / 'eval', out=out / 'report.md'), cwd=ROOT)
                return
            if failed or state.get('stop_requested'):
                write(out / 'halted.json', dict(at=now(), failed=failed, stop_requested=state.get('stop_requested',False)))
                return
            ready = [j for j in plan['jobs'] if state['jobs'][j['id']]['status'] == 'pending' and
                     set(j['deps']) <= {k for k,v in state['jobs'].items() if v['status'] == 'done'}]
            if not ready:
                raise RuntimeError('실행 가능한 job이 없는 의존성 오류')
        time.sleep(3)


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--adopt-running', action='store_true')
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(BASE / 'runs'):
        raise ValueError('/4T/data/affordance/runs 내부 출력 필요')
    if args.prepare_only:
        path = args.out / 'plan.json'
        if path.exists():
            raise ValueError('기존 plan 덮어쓰기 거부')
        write(path, make_plan(args.out))
    else:
        run(args.out, adopt_running=args.adopt_running)

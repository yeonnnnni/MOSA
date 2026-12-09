"""12월 8일 local 방법의 통제 실험과 진단 평가 실행 목록을 생성한다."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/4T/data/affordance')
DATA = BASE / 'datasets/laso_scene_v3_20261208'
NEIGHBORS = BASE / 'cache/scene_v3_neighbors_20261208'
OLD = BASE / 'runs/scene_v3_frozen_control_20261208_0937'


def make_plan(out):
    jobs = []

    def training(setting, variant, domain, label, priority, seed=42,
                 module='experiments.train_scene_v3_ablation'):
        jid = f'{label}_{domain}_{variant}_{setting}_s{seed}'
        destination = out / jid
        cache = BASE / 'cache/scene_v3_20261208' / setting
        cmd = [sys.executable, '-u', '-m', module,
               '--setting', setting, '--variant', variant, '--train-domain', domain,
               '--checkpoint', str(BASE / 'checkpoints/laso_finetuned_baseline' / setting / 'best.pt'),
               '--train-manifest', str(DATA / f'{setting}_train.json'),
               '--quick-val-manifest', str(DATA / 'quick_val.json'),
               '--val-manifest', str(DATA / 'val.json'),
               '--train-cache', str(cache / 'train'), '--val-cache', str(cache / 'val'),
               '--out', str(destination), '--epochs', '12', '--min-epochs', '6', '--patience', '0',
               '--batch-size', '64', '--microbatch', '32', '--workers', '4', '--threads', '2',
               '--seed', str(seed), '--lr', '1e-4', '--text-lr', '5e-6', '--warmup', '300',
               '--wandb-mode', 'online', '--wandb-entity', 'ljy5786-', '--wandb-project', 'LASO-baseline']
        requires = [str(ROOT / 'experiments/train_scene_v3_ablation.py'),
                    str(out / 'validation_ready.json')]
        if module != 'experiments.train_scene_v3_ablation':
            requires += [str(ROOT / (module.replace('.', '/') + '.py')),
                         str(out / (module.rsplit('.', 1)[-1] + '_ready.json'))]
        if domain == 'single':
            single = ROOT / f'runs/local_aug_final50_20261207_2154/cache/{setting}/train_clean'
            cmd += ['--single-cache', str(single)]
            requires += [str(single / 'complete.json')]
        if variant not in ('none', 'random'):
            cmd += ['--val-neighbor-cache', str(NEIGHBORS / 'val')]
            requires += [str(NEIGHBORS / 'val/complete.json')]
            if domain == 'scene':
                path = NEIGHBORS / f'{setting}_train'
                cmd += ['--train-neighbor-cache', str(path)]
                requires += [str(path / 'complete.json')]
            else:
                path = NEIGHBORS / f'single_{setting}_train'
                cmd += ['--train-neighbor-cache', str(path)]
                requires += [str(path / 'complete.json')]
        jobs.append(dict(id=jid, priority=priority, kind='training', setting=setting,
                         variant=variant, train_domain=domain, seed=seed, out=str(destination),
                         command=cmd, requires=requires, produces=[str(destination / 'results.json')]))
        return jid, destination

    # A는 원래 checkpoint. C seed42는 기존 완료 실행을 그대로 참조한다.
    main = {}
    for setting in ('seen', 'unseen'):
        main[setting] = training(setting, 'full', 'scene', 'E', 10)
        training(setting, 'none', 'single', 'B', 20)
        training(setting, 'full', 'single', 'D', 21)
    for i, variant in enumerate(('k8', 'k24', 'distance_only', 'feature_only',
                                  'center_only', 'random', 'mean_only', 'max_only')):
        for setting in ('seen', 'unseen'):
            training(setting, variant, 'scene', 'E', 30 + i)
    for i, variant in enumerate(('no_center', 'distance_mean', 'distance_rms',
                                 'distance_max', 'absolute_neighbor')):
        for setting in ('seen', 'unseen'):
            training(setting, variant, 'scene', 'E', 40 + i,
                     module='experiments.train_local_feature_ablation_v3')
    for i, subset in enumerate(('two_only', 'three_only', 'touch_only', 'moderate_only')):
        variants = ('none', 'full') if subset in ('two_only', 'three_only') else ('full',)
        for variant in variants:
            for setting in ('seen', 'unseen'):
                training(setting, variant, 'scene', 'S_' + subset, 50 + i,
                         module='experiments.train_scene_subset_ablation_v3')
                jobs[-1]['command'] += ['--scene-subset', subset]
                jobs[-1]['scene_subset'] = subset
    # 진단 코드는 완료 표식 이후에만 실행한다. 모델 선택은 Quick Val만 사용한다.
    for setting in ('seen', 'unseen'):
        for label, checkpoint, dependency in (
                ('C', OLD / setting / 'ckpt/best.pt', []),
                ('E', main[setting][1] / 'ckpt/best.pt', [main[setting][0]])):
            jid = f'scale_controls_{label}_{setting}'
            destination = out / jid
            command = [sys.executable, '-u', '-m', 'experiments.evaluate_ablation_controls_v3',
                       '--checkpoint', str(checkpoint), '--setting', setting,
                       '--out', str(destination)]
            jobs.append(dict(id=jid, priority=25, kind='diagnostic', setting=setting,
                             out=str(destination), command=command, dependencies=dependency,
                             requires=[str(checkpoint), str(checkpoint.parent.parent / 'results.json'),
                                       str(out / 'controls_evaluator_ready.json')],
                             produces=[str(destination / 'results.json'),
                                       str(destination / 'single_val_results.json'),
                                       str(destination / 'ablation_evaluation_complete.json')]))
    return dict(created_at=datetime.now(timezone.utc).isoformat(), jobs=jobs,
                policy=dict(train_epochs=12, batch_size=64, microbatch=32, frozen='PartField',
                            selection='Quick Val 1200 aIoU', reporting='전체 Val 7290 및 진단 Val; Test 사용 안 함',
                            variants_same_parameter_count=54508,
                            baseline_C_seed42=str(OLD),
                            seed=42, seed_repeats=False,
                            new_training_jobs=sum(j['kind']=='training' for j in jobs),
                            diagnostic_jobs=sum(j['kind']=='diagnostic' for j in jobs),
                            note='핵심 실험 우선; 기존 GPU 작업 종료 후 큐가 자동 배정. 실제 실행시간에 따라 15시 이후에도 남은 비교를 진행.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'queue_plan.json'
    if path.exists():
        raise FileExistsError('이미 실행 가능한 큐가 있으므로 덮어쓰지 않음')
    plan = make_plan(args.out)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(path=str(path), jobs=len(plan['jobs']), policy=plan['policy']), ensure_ascii=False))

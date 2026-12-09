"""모든 사전 지정 비교 조건의 Test 평가 큐를 작성한다. Test로 조건을 고르지 않는다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/4T/data/affordance')
BASELINE_SHA = dict(seen='0cb03f3e2baf6fc30ad5ac3c9f40c4582371e8cf20bcd84996ae04c42843b393',
                    unseen='07bba3215a4571a8f46ceb4de85fe61fe320a35c22a68c281d13bdead9b8c222')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / 'plan.json'
    if plan_path.exists():
        raise FileExistsError(plan_path)
    manifest = DATA / 'datasets/laso_scene_v3_20261208/test.json'
    neighbors = DATA / 'cache/scene_v3_neighbors_20261208/test'
    source_plan = DATA / 'runs/scene_v3_ablation_20261208_1021/queue_plan.json'
    jobs = []
    for setting in ('seen', 'unseen'):
        cache = DATA / 'cache/scene_v3_20261208' / setting / 'test'
        checkpoint = DATA / 'checkpoints/laso_finetuned_baseline' / setting / 'best.pt'
        cache_id = f'cache_test_{setting}'
        jobs.append(dict(id=cache_id, priority=0, kind='feature_cache', setting=setting, out=str(cache),
            command=[sys.executable, '-u', '-m', 'experiments.cache_scene_v3_training',
                     '--manifest', str(manifest), '--checkpoint', str(checkpoint),
                     '--setting', setting, '--out', str(cache), '--batch-size', '8',
                     '--workers', '4', '--threads', '4', '--parity'],
            requires=[str(checkpoint)], produces=[str(cache / 'complete.json')]))
        conditions = [dict(id=f'A_{setting}', condition='A', priority=10, checkpoint=str(checkpoint),
                           expected_checkpoint_sha256=BASELINE_SHA[setting],
                           selected_epoch=19 if setting == 'seen' else 12, variant='none', train_domain='none'),
                      dict(id=f'C_scene_none_{setting}', condition='C', priority=11, variant='none', train_domain='scene',
                           source_run=str(DATA / 'runs/scene_v3_frozen_control_20261208_0937' / setting))]
        for original in json.loads(source_plan.read_text())['jobs']:
            if original['kind'] != 'training' or original['setting'] != setting:
                continue
            jid = original['id']
            prefix = jid.removesuffix(f'_{setting}_s42')
            condition = {'B_single_none': 'B', 'D_single_full': 'D', 'E_scene_full': 'E'}.get(prefix, prefix)
            conditions.append(dict(id=jid, condition=condition,
                priority=12 if condition == 'E' else 13 if condition in ('B', 'D') else 20 + original['priority'],
                source_run=original['out'], variant=original.get('variant'),
                train_domain=original.get('train_domain'), scene_subset=original.get('scene_subset')))
        for spec in conditions:
            jid = 'test_' + spec.pop('id')
            out = args.out / jid.removeprefix('test_')
            if spec.get('source_run'):
                spec['checkpoint'] = str(Path(spec['source_run']) / 'ckpt/best.pt')
            requires = [str(args.out / 'evaluator_ready.json'), str(cache / 'complete.json'),
                        str(neighbors / 'complete.json'), spec['checkpoint']]
            if spec.get('source_run'):
                requires.append(str(Path(spec['source_run']) / 'results.json'))
            dependencies = [cache_id]
            if spec['condition'] != 'A':
                dependencies.append(f'test_A_{setting}')
            jobs.append(dict(**spec, id=jid, kind='test', setting=setting, manifest=str(manifest),
                             feature_cache=str(cache), neighbor_cache=str(neighbors), out=str(out), result_dir=str(out),
                             dependencies=dependencies, requires=requires, produces=[str(out / 'results.json')],
                             command=[sys.executable, '-u', '-m', 'experiments.run_scene_v3_test_job',
                                      '--plan', str(plan_path), '--job-id', jid]))
    assert len([j for j in jobs if j['kind'] == 'test']) == 48
    payload = dict(created_at=datetime.now(timezone.utc).isoformat(), jobs=jobs, manifest=str(manifest),
                   training_plan=str(source_plan), policy=dict(selection='학습 때 Val로 선택한 checkpoint 고정',
                   use_test_for_selection=False, test_samples=14496, include_all_conditions=True,
                   preserve_existing_training=True, independent_seed_repeats=False))
    plan_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(plan=str(plan_path), test_models=48, feature_cache_jobs=2)))


if __name__ == '__main__':
    main()

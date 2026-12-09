"""이전 E subset 학습의 조건별 QuickVal 선택을 CPU에서 사후 감사한다.

기존 학습 결과와 checkpoint는 읽기만 한다. --out-json/--out-md로 지정한
새 감사 산출물만 쓴다. Test 성능은 checkpoint 선택에 사용하지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path


DEFAULT_RUN = Path('/4T/data/affordance/runs/scene_v3_ablation_20261208_1021')
DEFAULT_TEST = Path('/4T/data/affordance/runs/scene_v3_test_20261208_1350')
CONDITIONS = {
    'two_only': ('groups', 'n2', 600),
    'three_only': ('groups', 'n3', 600),
    'touch_only': ('by_gap', 'touch', 400),
    'moderate_only': ('by_gap', 'moderate', 400),
}
LOCAL_VARIANTS = ['k8', 'k24', 'distance_only', 'feature_only', 'center_only',
                  'random', 'mean_only', 'max_only', 'no_center', 'distance_mean',
                  'distance_rms', 'distance_max', 'absolute_neighbor']


def read_json(path):
    return json.loads(Path(path).read_text())


def audit(run_root, test_root):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError("CPU 감사는 CUDA_VISIBLE_DEVICES=''로 실행해야 함")
    import torch
    torch.set_num_threads(1)
    sha_cache = {}

    def sha(path):
        path = Path(path).resolve()
        if path not in sha_cache:
            with path.open('rb') as stream:
                sha_cache[path] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return sha_cache[path]

    rows = []
    for subset, (group, key, expected_n) in CONDITIONS.items():
        for setting in ('seen', 'unseen'):
            name = f'S_{subset}_scene_full_{setting}_s42'
            directory = run_root / name
            result = read_json(directory / 'results.json')
            protocol = read_json(directory / 'protocol.json')
            logs = [json.loads(line) for line in (directory / 'val_log.jsonl').read_text().splitlines()]
            if (not result['done'] or result['epochs_completed'] != 12
                    or protocol['config']['patience'] != 0):
                raise ValueError(f'{name}: 12epoch 고정 학습 완료 조건 불일치')
            if [row['epoch'] for row in logs] != list(range(13)):
                raise ValueError(f'{name}: epoch0~12 validation 로그가 완전하지 않음')
            for row in logs:
                if row[group][key]['n'] != expected_n or not math.isfinite(row[group][key]['aIoU']):
                    raise ValueError(f'{name}: 조건별 QuickVal 표본수/유한값 불일치')
            # Python max는 동률이면 먼저 등장한 epoch를 유지한다. 원래 > 갱신 규칙과 같음.
            selected = max(logs, key=lambda row: row[group][key]['aIoU'])
            old_best = max(logs, key=lambda row: row['overall']['aIoU'])
            if old_best['epoch'] != result['best_epoch']:
                raise ValueError(f'{name}: 원래 best epoch와 전체 QuickVal argmax 불일치')
            source = Path(protocol['source_checkpoint'])
            source_sha = sha(source)
            if source_sha != protocol['source_checkpoint_sha256']:
                raise ValueError(f'{name}: source checkpoint SHA 불일치')
            candidates = []
            for filename in ('best.pt', 'last.pt', 'epoch06.pt'):
                path = directory / 'ckpt' / filename
                item = {'path': str(path), 'exists': path.exists()}
                if path.exists():
                    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
                    if (saved['source_checkpoint_sha256'] != source_sha
                            or saved['setting'] != setting or saved['scene_subset'] != subset
                            or saved['variant'] != 'full' or saved.get('incomplete_epoch', False)):
                        raise ValueError(f'{name}/{filename}: checkpoint 출처/형식 불일치')
                    item.update(epoch=int(saved['epoch']), embedded_old_best_epoch=int(saved['best_epoch']),
                                format=saved['format'], sha256=sha(path))
                    del saved
                candidates.append(item)
            matching = [item for item in candidates if item.get('epoch') == selected['epoch']]
            if not matching:
                raise ValueError(f'{name}: 새 선택 epoch checkpoint가 보존되어 있지 않음')
            chosen = matching[0]
            test_dir = test_root / name
            test = read_json(test_dir / 'results.json')
            previous_selection = read_json(test_dir / 'selection.json')
            if (not test['done'] or test['n_samples'] != 14496
                    or test['checkpoint_sha256'] != previous_selection['checkpoint_sha256']
                    or sha(test['checkpoint']) != test['checkpoint_sha256']
                    or test['source_checkpoint_sha256'] != source_sha):
                raise ValueError(f'{name}: 기존 Test 출처/완료 조건 불일치')
            rows.append(dict(run=name, setting=setting, scene_subset=subset,
                source_run=str(directory), source_checkpoint=str(source), source_checkpoint_sha256=source_sha,
                old_selection_rule='QuickVal 전체 1200개 overall aIoU 최대; epoch0 포함',
                old_best_epoch=old_best['epoch'], old_best_quick_val_aIoU=old_best['overall']['aIoU'],
                audited_selection_rule=f'학습한 {key} QuickVal {expected_n}개 aIoU 최대; epoch0 포함; 동률은 앞 epoch',
                selection_metric_path=f'{group}.{key}.aIoU', selection_n_samples=expected_n,
                audited_best_epoch=selected['epoch'], audited_best_quick_val_aIoU=selected[group][key]['aIoU'],
                checkpoint_candidates=candidates, selected_checkpoint=chosen['path'],
                selected_checkpoint_sha256=chosen['sha256'],
                selected_checkpoint_embedded_old_best_epoch=chosen['embedded_old_best_epoch'],
                manifests=protocol['identity']['manifests'],
                input_sha256={filename: sha(directory / filename)
                              for filename in ('protocol.json', 'results.json', 'val_log.jsonl')},
                old_test_results=str(test_dir / 'results.json'), old_test_checkpoint_sha256=test['checkpoint_sha256'],
                old_test_selected_epoch=test['selected_epoch'],
                reuse_existing_test=chosen['sha256'] == test['checkpoint_sha256'],
                reuse_existing_full_val=selected['epoch'] == old_best['epoch'],
                training_rerun_required=False,
                selection_uses_test=False))
    if torch.cuda.is_initialized():
        raise RuntimeError('감사 중 예상하지 않은 CUDA 초기화가 발생함')
    return dict(created_at=datetime.now(timezone.utc).isoformat(), audit_type='retrospective_selection_audit',
        training_run=False, cuda_initialized=False, original_files_modified=False,
        selection_uses_test=False, prior_test_exposure=True,
        disclosure='원래는 전체 QuickVal로 checkpoint를 선택하고 Test까지 확인했음. 이번 감사는 새 일반화 비교를 위해 저장된 전 epoch Val 로그의 학습 조건만으로 사후 재선택한 것임. 처음부터 사전등록된 선택 규칙이라고 주장하지 않음.',
        script_sha256=sha(__file__), rows=rows,
        inventory=dict(original_training_runs=44, original_full_test_models=48,
            original_scale_quick_val_evaluations=4, original_full_test_scale_settings=2,
            local_variants_excluding_full=LOCAL_VARIANTS,
            new_followup_training=dict(local_variants=26, count_local_on_off=8,
                gap_touch_moderate=4, single_full=2, total=40),
            excluded='seed43 취소 실행, smoke, Affogato, 과거 임의 local_aug 탐색, close_only(기존 미실행)'))


def markdown(payload):
    rows = payload['rows']
    lines = ['# 새 object 구성 후속 비교용 기존 E baseline 선택 감사', '',
        f"감사 생성 시각(UTC): {payload['created_at']}", '',
        '## 결론', '',
        '**8개 모두 기존 학습을 재사용할 수 있다. 7개는 기존 Test도 그대로 재사용하고, '
        '`moderate_only / Seen`만 epoch12의 `last.pt`로 Test와 전체 Val을 다시 평가해야 한다.** '
        '원래 epoch11의 Test·전체 Val을 epoch12 수치처럼 사용하면 안 된다.', '',
        '이번 작업은 CPU에서 JSON·로그·checkpoint 메타데이터·SHA256을 읽은 감사다. '
        '학습이나 GPU 실행, 기존 파일 변경은 수행하지 않았다.', '',
        '## 선택 규칙과 이력', '', payload['disclosure'], '',
        '모든 기존 실행이 조기 종료 없이 epoch12까지 완료되어 있고 epoch0~12 로그가 남아 있다. '
        '새 비교에서는 2개/3개 학습에 각각 해당 count의 QuickVal 600개, '
        'touch/moderate 학습에 해당 간격의 QuickVal 400개만 사용해 aIoU가 최대인 epoch를 고른다. '
        '동률이면 먼저 나온 epoch를 유지한다. Test 지표는 선택 계산에 사용하지 않는다.', '',
        '| 조건 | 설정 | 기존 전체 QuickVal 선택 | 학습 조건 QuickVal 선택 | 조건별 선택 aIoU(%) | 사용할 파일 | 기존 Test 재사용 |',
        '|---|---|---:|---:|---:|---|---|']
    for row in rows:
        lines.append(f"| {row['scene_subset']} | {row['setting']} | {row['old_best_epoch']} | "
                     f"{row['audited_best_epoch']} | {row['audited_best_quick_val_aIoU']:.6f} | "
                     f"`{Path(row['selected_checkpoint']).name}` | {'가능' if row['reuse_existing_test'] else '재평가 필요'} |")
    lines += ['', '`last.pt`에는 실제 모델 epoch12와 과거 선택 기준의 `best_epoch=11`이 함께 남아 있다. '
        '실제 평가 epoch는 `epoch` 필드를 기준으로 기록해야 한다. 원본 checkpoint를 고쳐 쓰지 않는다.', '',
        '## 출처와 검증', '',
        f'기존 학습 root: `{DEFAULT_RUN}`', f'기존 Test root: `{DEFAULT_TEST}`', '',
        '각 checkpoint의 setting·subset·variant·완료 epoch, source PartField SHA, '
        '기존 Test 완료 여부(14,496개), Test가 참조한 checkpoint SHA를 대조했다. '
        'best/last/epoch06 파일의 존재와 실제 epoch 및 SHA를 모두 JSON에 기록했다.', '']
    for row in rows:
        lines += [f"### {row['scene_subset']} / {row['setting']}", '',
                  f"- 선택 checkpoint: `{row['selected_checkpoint']}`",
                  f"- 선택 checkpoint SHA256: `{row['selected_checkpoint_sha256']}`",
                  f"- source checkpoint: `{row['source_checkpoint']}`",
                  f"- source SHA256: `{row['source_checkpoint_sha256']}`", '']
    lines += ['## 이전 ablation 전체 목록과 중복 제외', '',
        '모든 학습은 Seen/Unseen 각각 seed42 한 번이었다. 원래 44개 학습에 A·C의 기존 checkpoint '
        '4개를 더해 전체 Test 48개를 평가했다. seed43 폴더는 취소된 시도이므로 완료 실험에 포함하지 않는다.', '',
        '| 이전 학습 묶음 | 조건 | 학습 수 | 새 object 구성 후속 실행 |',
        '|---|---|---:|---|',
        '| B | 단일 물체 추가 학습, local 없음 | 2 | 기존 대조군 재사용 |',
        '| D | 단일 물체 추가 학습, local full | 2 | 새 구성으로 2개 |',
        '| E 기본 | 장면 혼합 학습, local full | 2 | 현재 Val로 선택한 새 구성 재사용 |',
        '| local 이웃·입력 | k8, k24, distance_only, feature_only, center_only, random, mean_only, max_only | 16 | 새 구성으로 16개 |',
        '| 추가 feature | no_center, distance_mean, distance_rms, distance_max, absolute_neighbor | 10 | 새 구성으로 10개 |',
        '| 물체 수 | two_only / three_only × local none / full | 8 | 새 구성으로 8개 |',
        '| 간격 | touch_only / moderate_only × local full | 4 | 새 구성으로 4개 |', '',
        '**기존 항목을 새 구성에 모두 적용하면 중복 제외 40개 추가 학습**이다. '
        '물체 수 비교에서 local 없는 4개를 생략하면 최소안은 36개다. 기존 close_only 학습은 없었다. '
        '새 구성의 no-local 대조군은 선택된 object loss 가중치와 conditioning이 현재 L과 같을 때만 재사용한다. '
        '가중치가 바뀌면 일치하는 no-local Seen/Unseen 2개를 추가해야 한다.', '',
        '13개 local 변형은 full의 8/24 이웃 조합을 기준으로 한 번에 한 요소를 바꾸는 조건이다. '
        'distance_only는 중심 feature+거리, feature_only는 중심 feature+이웃 feature 차이를 유지한다. '
        'mean_only/max_only는 feature 차이 요약 하나만 남기며 거리 요약은 유지한다. '
        'no_center는 중심 feature의 별도 직접 연결만 제거하며 차이 계산과 residual의 중심 정보까지 제거하지 않는다. '
        'distance_mean/RMS/max는 feature 차이 mean/max를 유지한다. absolute_neighbor는 '
        'feature 차이 대신 이웃 feature 자체를 요약한다. random은 무작위 24점을 고른 뒤 거리순 정렬하여 앞 8점도 쓴다.', '',
        '## 평가 재사용과 구현 주의', '',
        '- 기존 A/B/C/D/E와 기존 local 변형의 Test는 역사적 대조군으로 재사용한다. '
        '이를 새 object 구성의 결과로 간주하지 않는다.',
        '- 새 구성의 전체 Test에서 물체 수·간격·heldout별 수치를 나누는 데 추가 학습은 필요하지 않다. '
        '특정 물체 수나 간격으로만 학습하는 일반화 실험은 위의 별도 학습이다.',
        '- 크기 진단은 일반 단독 / 축소 단독 / 축소+위치 단독 / 장면 대상 점 채점 / 장면 전체 채점의 5열이다. '
        '기존 A/C/E 결과와 setting별 고정 PartField 특징 cache를 재사용할 수 있다. '
        '새 구성에는 별도 예측·평가가 필요하며 GT 경계를 쓰는 단독 입력은 원인 진단임을 밝힌다.',
        '- 현재 object trainer는 추가 feature 5종과 단일 물체 학습을 그대로 지원하지 않는다. '
        '단일 물체에서는 object target mask를 2,048개의 1로 바꾸어야 하며, 이 정답은 대상 선택을 구분할 negative 물체가 없다는 한계가 있다. '
        '후속용 새 trainer를 사용하고 실행 중인 기존 trainer를 수정하지 않는다.', '',
        '## 예상 비용과 실행 우선순위', '',
        '현재 새 구성 완료 실행의 평균은 Seen 약23.66분, Unseen 약20.26분이었다. '
        '40개 후속 학습은 GPU0/1/2에서 약4.5~6시간, 전체 Test와 크기 진단에 추가20~40분을 잡는 것이 합리적이다. '
        '학습별 점 수·conditioning·CPU/디스크 경합에 따라 달라지며 GPU3는 사용하지 않는다.', '',
        '현재 queue가 18시20분 전후에 끝난다는 추정이 유지되면 후속 결과는 12월8일 23시~12월9일 01시 전후가 예상된다. '
        '12월9일 23시59분 마감 전 문서·발표 작업 시간을 확보할 수 있지만, 예약 자체가 완료를 보장하지는 않는다.', '',
        '우선순위는 선택 구성과 matched no-local/aux 비교, k8/k24·feature/distance·center/random, '
        '2→3 및 3→2 일반화와 크기 진단, 나머지 feature 통계·간격·단일 학습 순서가 적절하다. '
        '기존 8개 E subset 대조군은 이번 감사 결과에 따라 재학습 없이 활용한다.', '',
        '재실행 명령:', '', '```bash',
        "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/user/anaconda3/envs/LASO/bin/python \\",
        '  /home/user/Desktop/JY_workspace/affordance/experiments/audit_object_followup_baselines_v3.py \\',
        '  --out-json /tmp/object_followup_baseline_audit.json \\',
        '  --out-md /tmp/object_followup_baseline_audit.md', '```', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--test-root', type=Path, default=DEFAULT_TEST)
    parser.add_argument('--out-json', type=Path, required=True)
    parser.add_argument('--out-md', type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.run_root, args.test_root)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    args.out_md.write_text(markdown(payload))
    print(json.dumps(dict(audited=len(payload['rows']),
        reusable_test=sum(row['reuse_existing_test'] for row in payload['rows']),
        training_rerun_required=0, cuda_initialized=payload['cuda_initialized'],
        out_json=str(args.out_json), out_md=str(args.out_md)), ensure_ascii=False))


if __name__ == '__main__':
    main()

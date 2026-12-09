"""고정된 A/E Seen Test 결과의 순위로 사례를 골라 정성 패널을 만든다.

기존 학습·평가 파일은 읽기만 한다. 출력과 선택 사례 예측은 별도 문서 폴더에 둔다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'espresso'), str(ROOT / 'experiments')]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/affordance_A_E_panels_mpl')
import numpy as np

RUN = Path('/4T/data/affordance/runs/scene_v3_test_20261208_1350')
OUT = ROOT / 'doc/scene_v3_A_E_test_panels_20261208'
MANIFEST = Path('/4T/data/affordance/datasets/laso_scene_v3_20261208/test.json')
SEED = 20261208
GROUPS = ('high', 'low', 'random')
LABELS = {'A': dict(high='A 상위', low='A 하위', random='A 랜덤'),
          'AE': dict(high='개선폭 상위', low='개선폭 하위', random='개선폭 랜덤')}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def choose(values):
    indices = np.flatnonzero(np.isfinite(values)).tolist()
    high = sorted(indices, key=lambda i: (-float(values[i]), i))[:10]
    low = sorted(set(indices) - set(high), key=lambda i: (float(values[i]), i))[:10]
    remaining = sorted(set(indices) - set(high) - set(low))
    random = np.random.default_rng(SEED).choice(remaining, 10, replace=False).tolist()
    assert len(set(high + low + random)) == 30
    return dict(high=high, low=low, random=random)


def sources():
    from experiments.scene_dataset_v3 import digest, SceneDatasetV3
    dataset = SceneDatasetV3(MANIFEST)
    assert dataset.manifest['source_split'] == 'test' and len(dataset) == 14496
    ids = np.asarray([s['sample_id'] for s in dataset.samples])
    results, values = {}, {}
    for name, folder in [('A', 'A_seen'), ('E', 'E_scene_full_seen_s42')]:
        path = RUN / folder
        result = json.loads((path / 'results.json').read_text())
        assert result['finished'] and result['split'] == 'test' and result['n_samples'] == len(ids)
        assert result['manifest_sha256'] == digest(MANIFEST)
        assert result['metrics_sha256'] == digest(path / 'sample_metrics.npz')
        assert digest(result['checkpoint']) == result['checkpoint_sha256']
        with np.load(path / 'sample_metrics.npz', allow_pickle=False) as saved:
            assert np.array_equal(saved['sample_ids'], ids)
            values[name] = saved['metrics'].copy()
        assert np.isfinite(values[name]).all()
        results[name] = result
    selections = dict(A=choose(values['A'][:, 0]), AE=choose(values['E'][:, 0] - values['A'][:, 0]))
    provenance = dict(manifest=str(MANIFEST), manifest_sha256=digest(MANIFEST), setting='seen',
        seed=SEED, checkpoints={k: {f:r[f] for f in ('checkpoint', 'checkpoint_sha256',
        'selected_epoch', 'metrics_file', 'metrics_sha256')} for k, r in results.items()},
        selections=selections, selection_uses='완료된 전체 Test의 사례 aIoU; checkpoint 선택에 사용하지 않음',
        random_policy='각 문서의 상위/하위 20개를 제외한 나머지에서 10개 비복원 추출',
        ties='동점은 Test manifest index 오름차순', duplicates='동일 형상의 다른 배치·질문을 제외하지 않음')
    OUT.mkdir(exist_ok=True)
    previous = OUT / 'selection.json'
    if previous.exists():
        assert json.loads(previous.read_text()) == provenance, '선정 출처가 기존 출력과 달라졌음'
    else:
        write_json(previous, provenance)
    return dataset, results, values, selections


def infer(dataset, results, selections):
    import torch
    from experiments.evaluate_scene_v3_test import checkpoint_info, load_model
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    from experiments.train_scene_v3_ablation import CachedSamples, homogeneous_groups, loader, forward
    from espresso.metrics import sample_metrics

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    targets = dict(A=sorted(set(sum(selections['A'].values(), []) + sum(selections['AE'].values(), []))),
                   E=sorted(set(sum(selections['AE'].values(), []))))
    predictions = {}
    audit = dict(gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        batch_policy='원래 전체 Test의 microbatch=32 구성과 순서를 그대로 재사용; 선택 사례가 포함된 batch만 재추론',
        precision='공통 FP16 PartField cache + CUDA BF16 decoder', models={})
    for name, wanted in targets.items():
        result = results[name]
        info = checkpoint_info(result['checkpoint'], 'seen', result['checkpoint_sha256'])
        cache = SceneFeatureCache(Path('/4T/data/affordance/cache/scene_v3_20261208/seen/test'), dataset,
                                  checkpoint_sha256=info['source_checkpoint_sha256'])
        neighbors = (LocalNeighborCache(Path('/4T/data/affordance/cache/scene_v3_neighbors_20261208/test'),
                        dataset, mode='nearest', view='scene') if name == 'E' else None)
        data = CachedSamples(dataset, cache, dataset.samples, neighbor_cache=neighbors,
                             neighbor_mode='nearest' if name == 'E' else None, neighbor_seed=42)
        wanted = set(wanted)
        batches = [b for b in homogeneous_groups(dataset.samples, 32) if wanted.intersection(b)]
        model = load_model(info)
        stored = np.load(result['metrics_file'], allow_pickle=False)['metrics']
        differences = []
        with torch.inference_mode():
            for b, batch in enumerate(loader(data, batches, argparse.Namespace(microbatch=32, workers=2, seed=42))):
                logits, gt = forward(model, batch)
                pred = logits.sigmoid().float().cpu().numpy()
                truth = gt.cpu().numpy()
                for j, i in enumerate(batch['indices']):
                    if int(i) in wanted:
                        predictions[f'{name}_{i}'] = pred[j].copy()
                        differences.append(np.abs(np.asarray(sample_metrics(pred[j], truth[j])) - stored[i]))
                if b % 10 == 0:
                    print(f'{name}: batch {b+1}/{len(batches)}, 저장 {len(predictions)}개', flush=True)
        maximum = np.max(differences, axis=0)
        # 지표가 달라지는 경우 기존 순위 수치와 그림을 조용히 혼용하지 않는다.
        if maximum[0] > 1e-8:
            raise RuntimeError(f'{name} 사례 aIoU가 원래 Test와 다름: {maximum.tolist()}')
        audit['models'][name] = dict(n_selected=len(wanted), n_replayed_batches=len(batches),
            max_abs_metric_difference_raw=maximum.tolist(), metric_order=['aIoU', 'AUC', 'SIM', 'MAE'])
        del model, data, cache, neighbors
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / 'selected_predictions.npz', **predictions)
    write_json(OUT / 'prediction_audit.json', audit)
    print('선택 사례 재추론과 원래 Test aIoU 일치 검증 완료', flush=True)


def diagnostics(pred, item):
    truth = item['gt'] >= .5
    predicted = pred >= .5
    return dict(positive=int(truth.sum()), tp=int((truth & predicted).sum()),
                fn=int((truth & ~predicted).sum()), fp=int((~truth & predicted).sum()),
                distractor_fp=int((~item['target_mask'] & predicted).sum()),
                prediction_max=float(pred.max()), soft_nonzero=int((item['gt'] > 0).sum()))


def render(dataset, results, values, selections):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, to_rgb
    from matplotlib.cm import ScalarMappable
    from experiments.render_scene_rule_preview import font, basis, normals, CMAP, PALETTE, INK, SUB
    from experiments.render_scene_v3_failure_panels import CLASS_KO, AFF_KO, GAP_KO, QUERY_KO, QUESTION_NOTES
    font()
    predictions = np.load(OUT / 'selected_predictions.npz', allow_pickle=False)
    audit = json.loads((OUT / 'prediction_audit.json').read_text())
    delta = (values['E'][:, 0] - values['A'][:, 0]) * 100
    views = [('앞쪽 시점', (.28, .35, .89)), ('반대쪽 시점', (-.28, .35, -.89))]
    memo = {}

    def case(index):
        if index in memo:
            return memo[index]
        item = dataset.sample(index)
        key = (item['target_class'], item['affordance'])
        assert item['query_en'] == dataset.questions[key]['Question0']
        xyz = item['normalized_xyz']
        ns = normals(xyz, item['object_index'])
        tones = np.asarray([to_rgb(PALETTE[int(k)]) for k in item['object_index']])
        prepared = []
        for _, direction in views:
            view, right, up = basis(direction)
            xy = xyz @ np.stack([right, up], axis=1)
            order = np.argsort(xyz @ view, kind='stable')
            facing = np.where((ns @ view)[:, None] < 0, -ns, ns)
            light = .72 * view + .6 * up - .34 * right
            light /= np.linalg.norm(light)
            colors = tones * (.68 + .32*np.clip(facing @ light, 0, 1))[:, None]
            span = np.maximum(np.ptp(xy, axis=0), .2)
            center = (xy.min(0) + xy.max(0)) / 2
            prepared.append(dict(xy=xy, order=order, colors=colors,
                limits=[(center[d]-span[d]*.55, center[d]+span[d]*.55) for d in (0, 1)]))
        pa = predictions[f'A_{index}']
        assert pa.shape == item['gt'].shape
        c = dict(item=item, prepared=prepared, A=pa, en=item['query_en'], ko=QUERY_KO[key],
                 note=QUESTION_NOTES.get(key), index=index, A_diag=diagnostics(pa, item))
        if f'E_{index}' in predictions:
            c['E'] = predictions[f'E_{index}']
            c['E_diag'] = diagnostics(c['E'], item)
        memo[index] = c
        return c

    def order_label(c):
        item = c['item']
        return ' → '.join(CLASS_KO[o['cls']] + (' [질문 대상]' if j == item['target_slot'] else '')
                           for j,o in enumerate(item['objects']))

    def draw(ax, prep, heatmap=None, size=5):
        colors = prep['colors'] if heatmap is None else CMAP(np.clip(heatmap, 0, 1))[:, :3]
        idx = prep['order']
        ax.scatter(*prep['xy'][idx].T, c=colors[idx], s=size, linewidths=0, rasterized=True)
        ax.set(xlim=prep['limits'][0], ylim=prep['limits'][1], aspect='equal')
        ax.set_axis_off()

    def columns(c, kind):
        item, i = c['item'], c['index']
        if kind == 'A':
            return [('물체 형태 · 물체별 색', None), ('원본 GT · 연속 점수', item['gt']),
                (f"평가 GT ≥ 0.5 · {c['A_diag']['positive']}점", (item['gt'] >= .5).astype(float)),
                (f"A · aIoU {100*values['A'][i, 0]:.3f}%", c['A'])]
        return [('물체 형태 · 물체별 색', None), ('원본 GT · 연속 점수', item['gt']),
                (f"A · aIoU {100*values['A'][i, 0]:.3f}%", c['A']),
                (f"E · aIoU {100*values['E'][i, 0]:.3f}%", c['E'])]

    def individual(c, kind, group, ordinal):
        item, i = c['item'], c['index']
        title = f"{LABELS[kind][group]} {ordinal:02d} · {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]}"
        if kind == 'AE':
            title += f' · ΔaIoU {delta[i]:+.3f}%p'
        fig = plt.figure(figsize=(19.2, 9.1), facecolor='white')
        fig.text(.034, .974, title, fontsize=21, weight='bold', color=INK, va='top')
        fig.text(.034, .925, f"Seen Test · index {i} · {item['n_objects']}개 물체 · {len(item['gt']):,}점 · "
                 f"{GAP_KO[item['gap_key']]} ({item['gap_ratio']:g}D) · " + order_label(c), fontsize=11.5, color=SUB)
        fig.text(.034, .888, textwrap.fill(c['en'], 154), fontsize=11.5, color=SUB, va='top', linespacing=1.4)
        fig.text(.034, .823, textwrap.fill(c['ko'], 102), fontsize=12.5, color=INK, va='top', linespacing=1.4)
        for j, (heading, heatmap) in enumerate(columns(c, kind)):
            left = .042 + j*.240
            fig.text(left+.112, .747, heading, fontsize=13, weight='bold', ha='center', color=INK)
            for r in (0, 1):
                ax = fig.add_axes([left, .488-r*.265, .225, .24])
                draw(ax, c['prepared'][r], heatmap, size=5.8)
        for r in (0, 1):
            fig.text(.017, .605-r*.265, views[r][0], fontsize=9, rotation=90, va='center', color=SUB)
        d = c['A_diag']
        caption = f"GT≥0.5: {d['positive']}점 | A: 맞춤 {d['tp']} / 놓침 {d['fn']} / 오탐 {d['fp']} (다른 물체 {d['distractor_fp']})"
        if kind == 'AE':
            e = c['E_diag']
            caption += f" | E: 맞춤 {e['tp']} / 놓침 {e['fn']} / 오탐 {e['fp']} (다른 물체 {e['distractor_fp']})"
        fig.text(.034, .191, caption, fontsize=10.5, color=INK)
        for j,o in enumerate(item['objects']):
            fig.text(.034+j*.15, .146, '● '+CLASS_KO[o['cls']] + (' [대상]' if j==item['target_slot'] else ''),
                     color=PALETTE[j], fontsize=10.5)
        cb = fig.colorbar(ScalarMappable(norm=Normalize(0,1), cmap=CMAP),
            cax=fig.add_axes([.65,.139,.31,.013]), orientation='horizontal', ticks=[0,.25,.5,.75,1])
        cb.ax.tick_params(labelsize=8)
        fig.text(.65, .096, 'GT·예측 공통 색 범위: 회색 0 → 빨강 1', fontsize=10, color=SUB)
        note = c['note'] or '동일한 점군·카메라·색 범위. 그림에는 모든 점을 표시함. 수치 진단의 0.5 임계값과 aIoU의 20개 임계값 평균은 다름.'
        fig.text(.034, .064, textwrap.fill(note, 140), fontsize=10, color=SUB, va='top')
        path = OUT / f'{kind}_{group}_{ordinal:02d}.png'
        fig.savefig(path, dpi=145, facecolor='white')
        plt.close(fig)
        return path

    def overview(cases, kind, group):
        fig = plt.figure(figsize=(18, 39), facecolor='white')
        fig.text(.032, .989, f'{LABELS[kind][group]} 10개 · Seen Test', fontsize=23, weight='bold', va='top', color=INK)
        fig.text(.032, .976, '원문 질문 아래 한국어 번역 · 회색 0 → 빨강 1 · 각 사례 전체 점군 표시', fontsize=11, color=SUB)
        for r,c in enumerate(cases):
            top = .961 - r*.093
            i, item = c['index'], c['item']
            score = (f"A {100*values['A'][i,0]:.3f}%" if kind=='A' else
                     f"A {100*values['A'][i,0]:.3f}% → E {100*values['E'][i,0]:.3f}% (Δ {delta[i]:+.3f}%p)")
            fig.text(.032, top, f"{r+1:02d}. {score} · {item['n_objects']}물체 · {GAP_KO[item['gap_key']]} · index {i}",
                     fontsize=12, weight='bold', color=INK, va='top')
            fig.text(.032, top-.008, textwrap.fill(c['en'], 165), fontsize=8.8, color=SUB, va='top')
            fig.text(.032, top-.019, textwrap.fill(c['ko'], 108), fontsize=10, color=INK, va='top')
            for j,(heading,heatmap) in enumerate(columns(c, kind)):
                left=.042+j*.240
                fig.text(left+.112, top-.034, heading, fontsize=9.5, ha='center', color=INK)
                ax=fig.add_axes([left, top-.082, .225, .044])
                draw(ax, c['prepared'][0], heatmap, size=3.1)
            fig.text(.032, top-.087, order_label(c), fontsize=8.7, color=SUB)
        path = OUT / f'{kind}_{group}_overview.jpg'
        fig.savefig(path, dpi=125, facecolor='white', pil_kwargs={'quality':92})
        plt.close(fig)
        return path

    for kind in ('A', 'AE'):
        name = 'scene_v3_A_test_qualitative_seen_20261208.md' if kind=='A' else 'scene_v3_A_vs_E_test_qualitative_seen_20261208.md'
        title = 'A baseline · 합성 다중 물체 Test 정량·정성 결과' if kind=='A' else 'A → E · 합성 다중 물체 Test 개선폭 정량·정성 결과'
        lines = [f'# {title}', '', '**Seen 설정의 전체 Test 14,496개에서 상위 10개·하위 10개·랜덤 10개를 선정한 결과다.** Val 그림이 아니다.', '',
            'A는 LASO 단일 물체로 학습한 Espresso-3D 재구현 baseline이다. PartField를 포함해 단일 물체에서 미세조정한 checkpoint이며, 다중 물체 추가 학습과 local 모듈이 없다. 원 논문 저자의 배포 모델을 뜻하지 않는다.', '',
            '입력은 장면 전체 점군과 LASO Question0다. 물체마다 2,048점을 유지하여 2물체는 4,096점, 3물체는 6,144점이다. 장면 전체의 최장 변을 1.8로 정규화한다. 물체 ID는 그림의 색과 오탐 분석에만 사용하며 모델 입력이나 물체 분리에는 사용하지 않았다.', '']
        if kind=='AE':
            lines += ['E는 A checkpoint에서 출발해 PartField를 고정하고 다중 물체 데이터로 text/decoder와 local 모듈을 추가 학습한 모델이다. local은 가까운 8개·24개 점을 이용하는 full 조건이다. 회전·크기 증강을 넣었던 과거 local_aug와는 구분한다.', '',
                '**A→E는 다중 물체 추가 학습과 local을 합친 전체 변화다. local만의 효과는 같은 다중 물체 학습을 한 C와 E를 비교해야 한다.**', '']
        lines += ['## 전체 Test 정량 결과', '', '| 모델 | 선택 epoch | aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |', '|---|---:|---:|---:|---:|---:|']
        for m in (('A',) if kind=='A' else ('A','E')):
            d=results[m]['overall']
            lines += [f"| {m} | {results[m]['selected_epoch']} | {d['aIoU']:.4f}% | {d['AUC']:.3f}% | {d['SIM']:.3f}% | {d['MAE']:.5f} |"]
        if kind=='AE':
            lines += ['', f"전체 aIoU 차이: **{delta.mean():+.4f}%p**. 개별 장면에서 개선 {(delta>0).sum():,}개, 하락 {(delta<0).sum():,}개, 동일 {(delta==0).sum():,}개다.",
                '', f"개별 변화량 중앙값은 {np.median(delta):+.4f}%p다. 상위·하위 사례는 극단값이므로 아래 30개 평균을 전체 성능으로 쓰지 않는다."]
        else:
            score=values['A'][:,0]*100
            lines += ['', f"사례 aIoU 중앙값 {np.median(score):.4f}%, 25–75백분위 {np.percentile(score,25):.4f}–{np.percentile(score,75):.4f}%. 전체 평균과 극단 사례를 함께 봐야 한다."]
        lines += ['', '| 물체 수·간격 | 사례 수 | A aIoU |'+(' E aIoU | 차이 |' if kind=='AE' else ''),
                  '|---|---:|---:|'+('---:|---:|' if kind=='AE' else '')]
        for n in (2,3):
            for gap in ('touch','close','moderate'):
                key=f'n{n}_{gap}'; a=results['A']['by_n_objects_gap'][key]
                line=f"| {n}개 · {GAP_KO[gap]} | {a['n']:,} | {a['aIoU']:.3f}% |"
                if kind=='AE':
                    e=results['E']['by_n_objects_gap'][key]; line+=f" {e['aIoU']:.3f}% | {e['aIoU']-a['aIoU']:+.3f}%p |"
                lines.append(line)
        lines += ['', '## 선정과 그림을 읽는 방법', '',
            ('- 순위 기준: **A의 전체 장면 aIoU** 내림차순 상위 10개, 오름차순 하위 10개.' if kind=='A' else
             '- 순위 기준: 같은 sample_id의 **E aIoU − A aIoU**. 상위 10개는 가장 크게 개선된 사례, 하위 10개는 가장 크게 하락한 사례다. E 자체의 절대 성능 순위가 아니다.'),
            f'- 동점은 Test manifest index가 작은 순서다. 상위·하위 20개를 제외한 나머지에서 NumPy seed `{SEED}`로 랜덤 10개를 중복 없이 뽑았다.',
            '- 각 문서 안의 30개 sample_id는 중복되지 않는다. 같은 형상의 다른 간격·배치·질문은 서로 다른 Test 사례이므로 제외하지 않았다. 종류 균형이나 보기 좋은 정도로 재선정하지 않았다.',
            '- aIoU는 GT≥0.5와 예측 임계값 0~1의 20개에서 구한 IoU 평균이다. 대상 물체뿐 아니라 장면 전체의 다른 물체 오탐도 포함한다.',
            '- 원본 GT는 0~1 연속값이다. GT·예측은 모든 점을 회색 0 → 빨강 1로 표시하며 사례별 색상 재정규화나 저점수 점 제거를 하지 않았다.',
            ('- 개별 패널 4열: **물체 형태 / 연속 GT / GT≥0.5 / A 예측**. 두 시점은 동일 장면을 반대쪽에서 보는 것이다.' if kind=='A' else
             '- 개별 패널 4열: **물체 형태 / 연속 GT / A 예측 / E 예측**. 두 모델은 같은 점 순서·좌표·시점·색 범위로 비교한다.'),
            '- GT 양성점·맞춤·놓침·오탐 진단만 GT와 예측에 0.5 임계값을 적용한다. 이는 연속 heatmap이나 aIoU 자체를 이진 표시한 것이 아니다.',
            '- 영어는 LASO Question0 원문 그대로이며 바로 아래에 한국어 번역을 넣었다. 원문 오류·잘림이 있으면 해당 사례에 주석을 남겼다.',
            '- checkpoint는 Val에서 이미 선택한 A epoch 19 / E epoch 11로 고정했다. Test 결과로 checkpoint를 다시 고르지 않았다.',
            '- 선택 사례의 예측은 원래 Test와 같은 cache·batch 구성·BF16 추론을 재사용했으며, 저장된 Test aIoU와의 일치를 확인했다.', '',
            '## 30개 목록', '', '| 그룹 | 번호 | index | 대상 / 기능 | 물체 수 | 간격 | A aIoU |'+(' E aIoU | 차이 |' if kind=='AE' else ''),
            '|---|---:|---:|---|---:|---|---:|'+('---:|---:|' if kind=='AE' else '')]
        for group in GROUPS:
            for ordinal,i in enumerate(selections[kind][group],1):
                c=case(i); item=c['item']
                line=f"| {LABELS[kind][group]} | {ordinal:02d} | {i} | {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]} | {item['n_objects']} | {GAP_KO[item['gap_key']]} | {100*values['A'][i,0]:.4f}% |"
                if kind=='AE': line+=f" {100*values['E'][i,0]:.4f}% | {delta[i]:+.4f}%p |"
                lines.append(line)
        case_records=[]
        for group in GROUPS:
            cases=[case(i) for i in selections[kind][group]]
            image=overview(cases,kind,group)
            lines += ['', f'## {LABELS[kind][group]} 10개', '', f'![{LABELS[kind][group]} 한눈에 보기]({image.relative_to(ROOT/"doc")})', '']
            for ordinal,c in enumerate(cases,1):
                i,item=c['index'],c['item']
                image=individual(c,kind,group,ordinal)
                lines += [f"### {LABELS[kind][group]} {ordinal:02d} · {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]}", '',
                    c['en'], '', c['ko'], '', f"Test index `{i}` · sample_id `{item['sample_id']}` · {order_label(c)}", '',
                    f'![{LABELS[kind][group]} {ordinal:02d}]({image.relative_to(ROOT/"doc")})', '',
                    '| 모델 | aIoU | AUC | SIM | MAE |', '|---|---:|---:|---:|---:|']
                for model in (('A',) if kind=='A' else ('A','E')):
                    m=values[model][i]
                    lines += [f'| {model} | {m[0]*100:.4f}% | {m[1]*100:.3f}% | {m[2]*100:.3f}% | {m[3]:.5f} |']
                if kind=='AE': lines += ['',f'**변화량: {delta[i]:+.4f}%p.**']
                lines += ['', '| 모델 | GT≥0.5 | 맞춘 GT | 놓친 GT | 정답 밖 오탐 | 그중 다른 물체 오탐 |', '|---|---:|---:|---:|---:|---:|']
                for model in (('A',) if kind=='A' else ('A','E')):
                    d=c[f'{model}_diag']
                    lines += [f"| {model} | {d['positive']} | {d['tp']} | {d['fn']} | {d['fp']} | {d['distractor_fp']} |"]
                lines += ['', f"GT가 0보다 큰 점은 {c['A_diag']['soft_nonzero']}개이며, GT≥0.5인 점은 {c['A_diag']['positive']}개다.", '']
                if c['A_diag']['positive']<=10:
                    lines += ['평가 양성 영역이 매우 작다. 작은 위치 차이와 낮은 예측 점수의 영향도 함께 봐야 한다.', '']
                if c['note']: lines += [f"원문 주석: {c['note']}", '']
                case_records.append(dict(group=group,ordinal=ordinal,index=i,sample_id=item['sample_id'],
                    target_class=item['target_class'],affordance=item['affordance'],query_en=c['en'],query_ko=c['ko'],
                    a_aiou_percent=float(values['A'][i,0]*100),e_aiou_percent=float(values['E'][i,0]*100),
                    delta_aiou_pp=float(delta[i]),A_diagnostics=c['A_diag'],
                    E_diagnostics=c.get('E_diag'),image=str(image)))
            print(f'{kind} {group}: 패널 10개 완료',flush=True)
        lines += ['## 재현·출처', '',f'- Test manifest: `{MANIFEST}`',
                  f'- 원본 평가 폴더: `{RUN}`',
                  f'- [선정 index·checkpoint SHA 기록]({OUT.name}/selection.json)',
                  f'- [선택 사례 재추론 검증]({OUT.name}/prediction_audit.json)',
                  f'- [사례별 수치와 진단]({OUT.name}/{kind}_cases.json)',
                  '', '이 문서는 결과 확인용 Test 사례 분석이다. 이 사례에 맞춰 메서드를 수정한 뒤 같은 Test 수치를 완전히 새로운 최종 검증처럼 해석하면 안 된다.', '']
        (ROOT/'doc'/name).write_text('\n'.join(lines))
        write_json(OUT/f'{kind}_cases.json',case_records)
    write_json(OUT/'complete.json',dict(finished=True,setting='seen',panels=60,overviews=6,
        finished_at=datetime.now(timezone.utc).isoformat(),prediction_audit=audit))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['infer','render','all'],default='all')
    args=parser.parse_args()
    dataset,results,values,selections=sources()
    if args.phase in ('infer','all'):
        infer(dataset,results,selections)
    if args.phase in ('render','all'):
        render(dataset,results,values,selections)

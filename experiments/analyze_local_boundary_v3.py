"""고정 C/E Test 지표와 실제 이웃 cache의 물체 경계 횡단을 연결하는 CPU 진단."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from experiments.cache_local_neighbors_v3 import LocalNeighborCache

GAPS = ['touch', 'close', 'moderate']
GAP_KO = {'touch': '접촉', 'close': '가까움', 'moderate': '보통'}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def corr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def grouped_mean(values, labels):
    unique, inverse = np.unique(labels, return_inverse=True)
    count = np.bincount(inverse)
    means = np.bincount(inverse, weights=values) / count
    return unique, means, count


def shape_bootstrap_mean(values, shape_ids, repetitions=1000):
    _, inverse = np.unique(shape_ids, return_inverse=True)
    totals = np.bincount(inverse, weights=values)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(20261208)
    estimates = []
    for _ in range(repetitions):
        selected = rng.integers(0, len(sizes), len(sizes))
        estimates.append(totals[selected].sum() / sizes[selected].sum())
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def mean_center(values, labels):
    _, inverse = np.unique(labels, return_inverse=True)
    means = np.bincount(inverse, weights=values) / np.bincount(inverse)
    return values - means[inverse]


def analyze(args):
    start = time.perf_counter()
    torch.set_num_threads(1)
    source = SceneDatasetV3(args.manifest)
    neighbors = LocalNeighborCache(args.neighbors, source, mode='nearest', view='scene')
    args.out.mkdir(parents=True, exist_ok=True)
    samples = source.samples
    sample_ids = np.asarray([s['sample_id'] for s in samples])
    shape_ids = np.asarray([s['target_shape_id'] for s in samples])
    gaps = np.asarray([s['gap_key'] for s in samples])
    n_objects = np.asarray([s['n_objects'] for s in samples])
    annotation_ids = np.asarray([s['source_annotation_index'] for s in samples])
    assert len(samples) == 14496 and len(set(sample_ids)) == len(samples)
    assert len(set(annotation_ids)) == 2416 and len(set(shape_ids)) == 1035
    assert np.all(np.unique(annotation_ids, return_counts=True)[1] == 6)
    manifest_sha = digest(args.manifest)
    metric_inputs = {}
    audits = {}
    for setting in ('seen', 'unseen'):
        metric_inputs[setting] = {}
        audits[setting] = {}
        for label, directory in [('C', f'C_scene_none_{setting}'), ('E', f'E_scene_full_{setting}_s42')]:
            path = args.results / directory
            result = json.loads((path / 'results.json').read_text())
            metrics_path = path / 'sample_metrics.npz'
            assert result['finished'] and result['done'] and result['split'] == 'test'
            assert not result['selection_uses_test'] and result['n_samples'] == len(samples)
            assert result['manifest_sha256'] == manifest_sha
            assert result['metrics_sha256'] == digest(metrics_path)
            if label == 'E':
                protocol = json.loads((path / 'protocol.json').read_text())['identity']
                assert result['neighbor_policy'] == 'verified nearest cache'
                assert Path(protocol['neighbor_cache']).resolve() == args.neighbors.resolve()
                assert protocol['neighbor_identity'] == neighbors.identity
            with np.load(metrics_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['sample_ids'], sample_ids)
                np.testing.assert_array_equal(saved['source_annotation_indices'], annotation_ids)
                np.testing.assert_array_equal(saved['gap_key'], gaps)
                np.testing.assert_array_equal(saved['n_objects'], n_objects)
                values = saved['metrics'][:, 0].copy() * 100
            np.testing.assert_allclose(values.mean(), result['overall']['aIoU'], rtol=0, atol=1e-10)
            metric_inputs[setting][label] = values
            audits[setting][label] = dict(results=str(path / 'results.json'),
                checkpoint_sha256=result['checkpoint_sha256'], metrics_sha256=result['metrics_sha256'],
                mean_aIoU_percent=float(values.mean()))
        assert json.loads((args.results / f'C_scene_none_{setting}' / 'results.json').read_text())['source_checkpoint_sha256'] == json.loads((args.results / f'E_scene_full_{setting}_s42' / 'results.json').read_text())['source_checkpoint_sha256']

    def geometry_statistics(gid):
        record = source.geometries[gid]
        assert record['n_points'] == 2048 * record['n_objects']
        assert all(len(source.objects[o['source_id']]) == 2048 for o in record['objects'])
        index, _ = neighbors.for_geometry(gid)
        assert index.shape == (record['n_points'], 24)
        assert int(index.max()) < record['n_points']
        assert not np.any(index == np.arange(len(index))[:, None])
        # 실제 loader는 각 object의 원본 2,048점을 순서대로 concatenate한다.
        object_id = np.repeat(np.arange(record['n_objects']), 2048)
        crosses = object_id[index] != object_id[:, None]
        slot = record['target_object_index']
        target_crosses = crosses[slot * 2048:(slot + 1) * 2048]
        result = {}
        for k in (8, 24):
            result[f'all_edges_k{k}_pct'] = float(crosses[:, :k].mean() * 100)
            result[f'all_affected_k{k}_pct'] = float(crosses[:, :k].any(1).mean() * 100)
            result[f'target_edges_k{k}_pct'] = float(target_crosses[:, :k].mean() * 100)
            result[f'target_affected_k{k}_pct'] = float(target_crosses[:, :k].any(1).mean() * 100)
        rows = []
        for sample in source.samples_by_geometry[gid]:
            gt = np.asarray(source.annotations[sample['source_annotation_index']]['mask'], dtype=np.float32)
            assert gt.shape == (2048,) and (gt >= .5).any()
            row = dict(sample, **result)
            for k in (8, 24):
                local = target_crosses[:, :k]
                row[f'gt_positive_edges_k{k}_pct'] = float(local[gt >= .5].mean() * 100)
                row[f'gt_weighted_edges_k{k}_pct'] = float(np.average(local.mean(1), weights=gt) * 100)
            rows.append(row)
        return gid, result, rows

    row_by_id, geometry_rows = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for gid, stats, rows in pool.map(geometry_statistics, sorted(source.samples_by_geometry)):
            geometry_rows.append(dict(geometry_id=gid, **stats))
            for row in rows:
                row_by_id[row['sample_id']] = row
    rows = [row_by_id[str(s)] for s in sample_ids]
    columns = [k for k in rows[0] if k.endswith('_pct')]
    x = {key: np.asarray([r[key] for r in rows]) for key in columns}
    results = dict(finished=True, generated_at=datetime.now().isoformat(),
        scope='고정 C/E 전체 Test의 사후 진단. 새 학습 및 GPU 추론 없음.',
        n_samples=len(rows), n_shapes=len(set(shape_ids)), n_annotations=len(set(annotation_ids)),
        n_geometries=len(geometry_rows), manifest=str(args.manifest), manifest_sha256=manifest_sha,
        neighbor_cache=str(args.neighbors), neighbor_complete_sha256=digest(args.neighbors / 'complete.json'),
        code_sha256=digest(__file__), object_id_use='GT object ID는 분석용으로만 사용; 모델 입력 및 이웃 선택에는 사용하지 않음.',
        statistics_policy='표본별 수치는 서술용. CI는 target shape 1,035개 cluster bootstrap 1,000회로 6조건 및 복수 annotation을 묶음. Seed 반복이 아님. 공유 distractor 의존성은 완전히 제거하지 못함.',
        inputs=audits, settings={}, geometry_statistics={})
    for gap in GAPS:
        idx = gaps == gap
        results['geometry_statistics'][gap] = {key: float(np.mean([g[key] for g in geometry_rows if source.geometries[g['geometry_id']]['gap_key'] == gap])) for key in geometry_rows[0] if key != 'geometry_id'}
    for setting in ('seen', 'unseen'):
        c, e = metric_inputs[setting]['C'], metric_inputs[setting]['E']
        delta = e - c
        def summarize(mask):
            shapes = shape_ids[mask]
            target_x = x['target_edges_k24_pct'][mask]
            _, shape_x, _ = grouped_mean(target_x, shapes)
            _, shape_y, _ = grouped_mean(delta[mask], shapes)
            return dict(n=int(mask.sum()), n_shapes=len(set(shapes)), C_aIoU=float(c[mask].mean()),
                E_aIoU=float(e[mask].mean()), delta_aIoU_pp=float(delta[mask].mean()),
                delta_shape_cluster_ci95=shape_bootstrap_mean(delta[mask], shapes),
                improved_pct=float((delta[mask] > 1e-8).mean() * 100),
                worsened_pct=float((delta[mask] < -1e-8).mean() * 100),
                tied_pct=float((np.abs(delta[mask]) <= 1e-8).mean() * 100),
                boundary={key: float(value[mask].mean()) for key, value in x.items()},
                sample_spearman_target_k24_delta=corr(target_x, delta[mask]),
                shape_mean_spearman_target_k24_delta=corr(shape_x, shape_y))
        setting_results = dict(overall=summarize(np.ones(len(rows), dtype=bool)), by_gap={}, by_n_gap={}, boundary_bins={}, correlations={})
        for gap in GAPS:
            setting_results['by_gap'][gap] = summarize(gaps == gap)
            for n in (2, 3):
                setting_results['by_n_gap'][f'n{n}_{gap}'] = summarize((gaps == gap) & (n_objects == n))
        for label, mask in [('0%', x['target_edges_k24_pct'] == 0), ('(0,0.1]%', (x['target_edges_k24_pct'] > 0) & (x['target_edges_k24_pct'] <= .1)), ('(0.1,1]%', (x['target_edges_k24_pct'] > .1) & (x['target_edges_k24_pct'] <= 1)), ('>1%', x['target_edges_k24_pct'] > 1)]:
            if mask.any():
                setting_results['boundary_bins'][label] = summarize(mask)
        for key in ['target_edges_k8_pct', 'target_edges_k24_pct', 'gt_positive_edges_k8_pct', 'gt_positive_edges_k24_pct']:
            _, shape_x, _ = grouped_mean(x[key], shape_ids)
            _, shape_y, _ = grouped_mean(delta, shape_ids)
            # 동일 annotation/count에서 gap만 달라지는 변화: Pearson은 서술용으로만 기록.
            groups = np.asarray([f'{a}:{n}' for a, n in zip(annotation_ids, n_objects)])
            xc, yc = mean_center(x[key], groups), mean_center(delta, groups)
            setting_results['correlations'][key] = dict(sample_spearman=corr(x[key], delta),
                shape_mean_spearman=corr(shape_x, shape_y),
                within_annotation_count_gap_centered_pearson=float(np.corrcoef(xc, yc)[0, 1]) if np.ptp(xc) and np.ptp(yc) else None)
        # 같은 annotation/count의 touch-minus-moderate로 형상·질문·개수를 짝지어 비교한다.
        mapping = {(int(a), int(n), str(g)): i for i, (a, n, g) in enumerate(zip(annotation_ids, n_objects, gaps))}
        paired = [(mapping[(int(a), n, 'touch')], mapping[(int(a), n, 'moderate')]) for a in sorted(set(annotation_ids)) for n in (2, 3)]
        left, right = np.asarray(paired).T
        dx = x['target_edges_k24_pct'][left] - x['target_edges_k24_pct'][right]
        dy = delta[left] - delta[right]
        pair_shapes = shape_ids[left]
        _, sx, _ = grouped_mean(dx, pair_shapes)
        _, sy, _ = grouped_mean(dy, pair_shapes)
        setting_results['paired_touch_minus_moderate'] = dict(n_pairs=len(left),
            target_k24_boundary_difference_pp=float(dx.mean()),
            local_gain_difference_pp=float(dy.mean()),
            local_gain_difference_shape_cluster_ci95=shape_bootstrap_mean(dy, pair_shapes),
            shape_mean_spearman=corr(sx, sy),
            note='같은 annotation/count의 간격 대비. 간격에 따른 정규화·위치 변화도 동반되므로 경계 횡단의 인과효과가 아님.')
        results['settings'][setting] = setting_results
        for i, row in enumerate(rows):
            row[f'{setting}_C_aIoU'] = float(c[i])
            row[f'{setting}_E_aIoU'] = float(e[i])
            row[f'{setting}_delta_aIoU_pp'] = float(delta[i])
    results['elapsed_seconds'] = time.perf_counter() - start
    (args.out / 'results.json').write_text(json.dumps(clean(results), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    with (args.out / 'sample_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    create_figure(args.out, results, rows)
    create_report(args.out, results, rows)
    print(json.dumps(clean({s: results['settings'][s]['overall'] for s in ('seen', 'unseen')}), ensure_ascii=False), flush=True)
    print(f'완료: {args.out}; CPU {time.perf_counter()-start:.1f}초', flush=True)


def create_figure(out, results, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    pos = np.arange(3)
    for k, offset, color in [(8, -.18, '#4477AA'), (24, .18, '#CC6677')]:
        values = [results['settings']['seen']['by_gap'][g]['boundary'][f'target_edges_k{k}_pct'] for g in GAPS]
        axes[0, 0].bar(pos + offset, values, .34, color=color, label=f'k={k}')
    axes[0, 0].set_xticks(pos, [GAP_KO[g] for g in GAPS]); axes[0, 0].set_ylabel('대상점의 타물체 이웃 비율 (%)')
    axes[0, 0].set_title('실제로 다른 물체를 참조하는 이웃'); axes[0, 0].legend()
    for setting, offset, color in [('seen', -.08, '#228833'), ('unseen', .08, '#AA3377')]:
        entries = [results['settings'][setting]['by_gap'][g] for g in GAPS]
        means = np.array([a['delta_aIoU_pp'] for a in entries])
        ci = np.array([a['delta_shape_cluster_ci95'] for a in entries])
        axes[0, 1].errorbar(pos + offset, means, yerr=np.array([means-ci[:, 0], ci[:, 1]-means]), fmt='o', color=color, capsize=4, label=setting.capitalize())
    axes[0, 1].axhline(0, color='gray', linewidth=.8); axes[0, 1].set_xticks(pos, [GAP_KO[g] for g in GAPS])
    axes[0, 1].set_ylabel('E − C aIoU (%p)'); axes[0, 1].set_title('같은 Test 표본에서 local의 추가 변화'); axes[0, 1].legend()
    shapes = np.asarray([r['target_shape_id'] for r in rows])
    x = np.asarray([r['target_edges_k24_pct'] for r in rows])
    _, sx, _ = grouped_mean(x, shapes)
    for ax, setting, color in [(axes[1, 0], 'seen', '#228833'), (axes[1, 1], 'unseen', '#AA3377')]:
        y = np.asarray([r[f'{setting}_delta_aIoU_pp'] for r in rows])
        _, sy, _ = grouped_mean(y, shapes)
        ax.scatter(sx, sy, s=9, alpha=.25, color=color, edgecolors='none', rasterized=True)
        ax.axhline(0, color='gray', linewidth=.8)
        ax.set_xlabel('대상점의 타물체 k24 이웃 비율 (%)\n형상별 모든 annotation·6조건 평균')
        ax.set_ylabel('형상별 평균 E − C aIoU (%p)')
        rho = results['settings'][setting]['correlations']['target_edges_k24_pct']['shape_mean_spearman']
        ax.set_title(f'{setting.capitalize()}: 형상 1,035개, Spearman ρ={rho:.3f}')
    fig.suptitle('local 이웃 경계 횡단과 성능 변화: 사후 상관 진단', fontsize=14)
    fig.savefig(out / 'boundary_diagnostic.png', dpi=180)
    fig.savefig(out / 'boundary_diagnostic.pdf')
    plt.close(fig)


def create_report(out, result, rows):
    seen, unseen = result['settings']['seen'], result['settings']['unseen']
    boundary = seen['by_gap']['touch']['boundary']
    lines = ['# local 이웃의 물체 경계 횡단과 C→E 성능 변화', '',
        'E는 고정된 Ours이며, C는 같은 다중 물체 학습을 한 local 없는 대조군임. **이 분석은 기존 Test 예측 지표와 실제 이웃 cache만 읽었고 새 학습·GPU 추론을 하지 않았음.**', '',
        f"접촉 장면에서는 대상점의 k24 이웃 중 평균 **{boundary['target_edges_k24_pct']:.3f}%**가 다른 물체에 속하고, 대상점 중 **{boundary['target_affected_k24_pct']:.3f}%**가 타물체 이웃을 하나 이상 참조함. 경계를 넘는 연결이 실제로 존재하지만, 전체 대상점 중 일부에 집중되어 있음.", '',
        f"접촉에서 local의 평균 개선은 Seen **+{seen['by_gap']['touch']['delta_aIoU_pp']:.3f}%p**, Unseen **+{unseen['by_gap']['touch']['delta_aIoU_pp']:.3f}%p**로 유지됨. 대상 전체 경계 횡단 비율과 개선폭의 형상 단위 상관은 각각 **{seen['correlations']['target_edges_k24_pct']['shape_mean_spearman']:+.3f} / {unseen['correlations']['target_edges_k24_pct']['shape_mean_spearman']:+.3f}**로 작았음. **현재 결과는 경계 횡단이 local의 실패를 주로 설명한다는 가설을 뒷받침하지 않음.** 모든 접촉 사례에서 개선된다는 뜻은 아님.", '',
        f"기능 부위만 보면 Unseen에서 약한 음의 상관(ρ={unseen['correlations']['gt_positive_edges_k24_pct']['shape_mean_spearman']:+.3f})도 관찰됨. 전체 대상점 결과와 구분해 보존하며, 인과효과나 확정된 실패 원인으로 해석하지 않음.", '',
        '![이웃 경계와 성능 변화](boundary_diagnostic.png)', '',
        '## 분석 범위와 계산', '',
        '- 전체 Test 14,496표본, 원본 annotation 2,416개, 대상 형상 1,035개, geometry 6,210개. 각 annotation은 2/3개 물체 × 3간격으로 6회 대응됨.',
        '- 각 점의 실제 k8/k24 이웃 중 다른 물체에 속한 점의 비율을 계산함. 물체 ID는 분석에만 사용했으며 이웃 선택이나 모델 입력에 넣지 않았음.',
        '- k8은 k24의 앞 8개임. 이 값은 물체 영역의 겹침이나 관통 비율이 아니라 **이웃 연결이 물체 경계를 넘는 비율**임.',
        '- 대상 물체 전체, GT≥0.5인 기능 부위, soft GT 가중 평균을 각각 기록함. 아래 비율은 표본 평균이며 같은 geometry가 여러 질문에 대응할 수 있음. JSON에는 geometry를 한 번씩 센 평균도 보존함.',
        '- C와 E는 같은 source checkpoint·Test manifest·sample ID 순서임을 검증하고, 저장 지표 hash 및 전체 평균을 재확인했음.', '',
        '## 간격별 이웃 비율', '',
        '| 간격 | 대상 k8 이웃 중 타물체 (%) | 대상 k24 (%) | 타물체 이웃이 하나라도 있는 대상점 k24 (%) | 기능 부위 k24 (%) |',
        '|---|---:|---:|---:|---:|']
    for gap in GAPS:
        b = result['settings']['seen']['by_gap'][gap]['boundary']
        lines.append(f"| {GAP_KO[gap]} | {b['target_edges_k8_pct']:.4f} | {b['target_edges_k24_pct']:.4f} | {b['target_affected_k24_pct']:.4f} | {b['gt_positive_edges_k24_pct']:.4f} |")
    lines += ['', '이웃은 좌표만으로 결정되므로 Seen/Unseen에서 동일함.', '',
        '## 같은 표본의 C→E 변화', '',
        '| 설정 | 간격 | C aIoU (%) | E aIoU (%) | E−C (%p) | 형상 cluster bootstrap 95% 구간 | 개선 / 악화 / 동일 표본 (%) |',
        '|---|---|---:|---:|---:|---|---|']
    for setting in ('seen', 'unseen'):
        for gap in GAPS:
            v = result['settings'][setting]['by_gap'][gap]
            ci = v['delta_shape_cluster_ci95']
            lines.append(f"| {setting.capitalize()} | {GAP_KO[gap]} | {v['C_aIoU']:.3f} | {v['E_aIoU']:.3f} | {v['delta_aIoU_pp']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {v['improved_pct']:.1f} / {v['worsened_pct']:.1f} / {v['tied_pct']:.1f} |")
    lines += ['', '## 경계 횡단이 많으면 local이 나빠지는가?', '',
        '아래 상관은 모든 표본을 독립이라고 가정한 유의성 검정이 아님. 표본 수준 Spearman은 서술용으로 보존하고, 본문 표는 같은 대상 형상의 여러 annotation·6조건을 평균한 형상 단위 값을 사용함.', '',
        '| 설정 | 대상 전체 k8와 Δ의 형상 단위 Spearman | 대상 전체 k24와 Δ | 기능 부위 k24와 Δ | 같은 annotation·개수 안의 gap 변화 Pearson |',
        '|---|---:|---:|---:|---:|']
    for setting in ('seen', 'unseen'):
        co = result['settings'][setting]['correlations']
        vals = [co['target_edges_k8_pct']['shape_mean_spearman'], co['target_edges_k24_pct']['shape_mean_spearman'], co['gt_positive_edges_k24_pct']['shape_mean_spearman'], co['target_edges_k24_pct']['within_annotation_count_gap_centered_pearson']]
        lines.append('| '+setting.capitalize()+' | '+' | '.join(f'{v:+.4f}' if v is not None else '계산 불가' for v in vals)+' |')
    lines += ['', '### 같은 질문·형상의 접촉−보통 간격 대비', '',
        '| 설정 | local 이득의 접촉−보통 차이 (%p) | 형상 cluster bootstrap 95% 구간 | 경계 증가와 이득 변화의 형상 단위 Spearman |',
        '|---|---:|---|---:|']
    for setting in ('seen', 'unseen'):
        p = result['settings'][setting]['paired_touch_minus_moderate']
        ci = p['local_gain_difference_shape_cluster_ci95']
        lines.append(f"| {setting.capitalize()} | {p['local_gain_difference_pp']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {p['shape_mean_spearman']:+.4f} |")
    lines += ['', '## 해석의 범위', '',
        '- 상관이 작으면 현재 관찰 범위에서 경계 횡단 비율 하나로 local의 개선·악화를 잘 설명하지 못한다는 뜻임. 모든 접촉 상황에서 안전하다거나, 다른 물체의 특징을 섞어도 무조건 좋다는 증거가 아님.',
        '- 경계 횡단은 local보다 앞선 PartField의 문맥 혼합까지 측정하지 않음. kNN 경계를 넘지 않은 점도 PartField 특징에는 주변 영향이 있을 수 있음.',
        '- 접촉·가까움·보통은 동일한 형상·질문·개수를 짝지었지만 간격에 따라 정규화 배율과 위치도 달라짐. 경계 횡단만의 인과효과로 해석할 수 없음.',
        '- 95% 구간은 대상 형상을 묶어 재표집한 1,000회 bootstrap임. 형상에 속한 여러 annotation과 그 6조건을 함께 뽑아 반복 표본의 상관을 반영함. 학습 seed 반복을 추가한 것이 아니며, 같은 distractor가 여러 대상 장면에 재사용되는 의존성까지 완전히 제거하지는 못함.',
        '- 이 결과를 보고 E checkpoint를 다시 선택하지 않았음. 기존 E와 비교 모델 C의 고정 Test 결과를 해석하는 탐색적 진단임.', '',
        '## 재현 자료', '',
        '- [결과 JSON](results.json): 간격·개수·경계 비율 구간별 수치, 상관, paired 대비, provenance.',
        '- [전체 표본 CSV](sample_metrics.csv): 질문·sample ID·경계 비율·C/E 성능·차이. 원본 점군이나 특징은 포함하지 않음.',
        '- [벡터 그림 PDF](boundary_diagnostic.pdf).',
        '- 코드: `experiments/analyze_local_boundary_v3.py`.', '',
        f"분석 CPU 소요: {result['elapsed_seconds']:.1f}초(그림·문서 생성 전). GPU를 사용하지 않았음.", '']
    (out / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('/4T/data/affordance/datasets/laso_scene_v3_20261208/test.json'))
    parser.add_argument('--neighbors', type=Path, default=Path('/4T/data/affordance/cache/scene_v3_neighbors_20261208/test'))
    parser.add_argument('--results', type=Path, default=Path('/4T/data/affordance/runs/scene_v3_test_20261208_1350'))
    parser.add_argument('--out', type=Path, default=ROOT / 'doc/local_boundary_diagnostic_20261208')
    parser.add_argument('--workers', type=int, default=8)
    analyze(parser.parse_args())

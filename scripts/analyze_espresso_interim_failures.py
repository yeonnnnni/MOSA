"""고정된 Espresso validation 예측을 CPU에서 검증하고 비교 패널을 만든다."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "espresso"))

from experiments.object_first_panels import (  # noqa: E402
    CLASS_KO, SCORE_COLORS, VIEWS, project, shape_data,
)
from experiments.plot_scene_results import _font  # noqa: E402
from espresso.metrics import sample_metrics  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

AUDIT = ROOT / "runs/espresso_repro_audit_20261207"
OUTPUT = ROOT / "doc/espresso_interim_failure_panels_20261207"
REPORT = ROOT / "doc/espresso_interim_failure_analysis_20261207.md"
QUERIES_KO = {
    "StorageFurniture/contain": "수납장 안에 물건을 넣으려면 어느 지점에 놓겠나요?",
    "StorageFurniture/open": "이 수납장을 열려면 문 위의 어느 지점을 이용하겠나요?",
    "Vase/contain": "꽃병에 물을 부으면 물이 떨어져 처음 닿는 곳은 어디인가요?",
    "Vase/pour": "꽃병 안의 물을 따르려면 물이 어느 지점으로 흘러나오나요?",
    "Knife/cut": "이 칼로 무언가를 자르려면 칼날의 어느 지점이 …와 접촉하나요? (원문 미완성)",
    "Microwave/open": "전자레인지를 열려면 문 위의 어느 지점을 이용하겠나요?",
    "Bottle/open": "이 병을 열려면 뚜껑의 어느 지점을 이용하겠나요?",
    "Chair/sit": "이 의자에 앉는다면 어느 지점에 앉겠나요?",
    "Chair/support": "이 의자 위에 물건을 놓으려면 어느 지점에 놓겠나요?",
    "Chair/move": "이 의자를 옮기려면 어느 지점에 힘을 가하겠나요?",
    "Table/move": "이 테이블을 옮기려면 어느 지점에 힘을 가하겠나요?",
}
GROUPS = {"low": "공통 저성능", "high": "공통 고성능", "random": "랜덤", "query": "질문 비교"}


def diagnostic(pred, gt):
    p, g = pred >= .5, gt >= .5
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    return dict(gt_points=int(g.sum()), pred_points=int(p.sum()), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                max_score=float(pred.max()))


def render(row, xyz, gt, predictions, path):
    dense, normals, tones = shape_data([xyz])
    views = [project(xyz, dense, direction) for _, direction in VIEWS]
    spans = np.maximum(np.array([np.ptp(v[2], axis=0) for v in views]).max(axis=0) * .57, .04)
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.2))
    fig.subplots_adjust(left=.055, right=.985, bottom=.16, top=.66, wspace=.04, hspace=.08)
    fig.text(.055, .955, f"{row['title']} · validation #{row['index']}", fontsize=20, weight="bold", va="top")
    heldout = "Unseen 학습에서 제외된 조합" if row['heldout'] else "Unseen 학습에 포함된 조합"
    fig.text(.985, .953, heldout, fontsize=10, ha="right", va="top", color="#405268")
    english = fill(row['query_en'], width=122, break_long_words=False, break_on_hyphens=False)
    fig.text(.055, .89, english, fontsize=10, va="top", color="#405268")
    fig.text(.055, .817, row['query_ko'], fontsize=11, va="top", color="#243b53")
    titles = ["물체 형태", "정답 부위 (GT ≥ 0.5)", "Seen · epoch 9", "Unseen · epoch 5"]
    details = [CLASS_KO[row['label'].split('/')[0].lower()], f"정답 {int((gt >= .5).sum())} / 2,048점"]
    details += [f"aIoU {row[s]['aIoU']:.2f}% · AUC {row[s]['AUC']:.2f}%" for s in ('seen', 'unseen')]
    for ax, title, detail in zip(axes[0], titles, details):
        x = sum(ax.get_position().intervalx) / 2
        fig.text(x, .73, title, ha="center", fontsize=12, weight="bold")
        fig.text(x, .695, detail, ha="center", fontsize=9, color="#405268")
    maps = [(gt >= .5).astype(float), *predictions]
    for r, ((name, _), (points, order, xy, dense_order, basis)) in enumerate(zip(VIEWS, views)):
        view, right, up = basis
        facing = np.where((normals @ view)[:, None] < 0, -normals, normals)
        brightness = .56 + .44 * np.clip(facing @ (.74 * view + .56 * up - .36 * right), 0, 1)
        axes[r, 0].scatter(*xy.T, c=(tones * brightness[:, None])[dense_order], s=7, linewidths=0)
        for ax, scores in zip(axes[r, 1:], maps):
            ax.scatter(*points.T, c=scores[order], cmap=SCORE_COLORS, norm=norm, s=8, linewidths=0)
        for ax in axes[r]:
            ax.set(xlim=(-spans[0], spans[0]), ylim=(-spans[1], spans[1]), aspect="equal")
            ax.set_axis_off()
        fig.text(.035, sum(axes[r, 0].get_position().intervaly) / 2, name, fontsize=10, va="center", ha="right")
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=SCORE_COLORS),
                       cax=fig.add_axes((.32, .105, .36, .016)), orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    bar.set_label("예측 점수: 회색 0 → 빨강 1 · 모든 예측에 같은 범위 적용", fontsize=10)
    bar.ax.tick_params(labelsize=9)
    fig.text(.055, .018, "같은 물체·쿼리 비교 / 서로 다른 학습 설정의 진단이며 제안 방법 ablation이 아님", fontsize=9, color="#405268")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    if not _font():
        raise RuntimeError("한글 폰트가 필요합니다.")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = ROOT / "data/LASO_dataset"
    with (data / 'anno_val.pkl').open('rb') as f:
        annotations = pickle.load(f)
    with (data / 'objects_val.pkl').open('rb') as f:
        objects = pickle.load(f)
    question_frame = pd.read_csv(data / 'Affordance-Question.csv')
    queries = {(r.Object, r.Affordance): r.Question0 for _, r in question_frame.iterrows()}
    packs = {s: np.load(AUDIT / f'vision_probe_20261207_194509_{s}/evaluation_val_probe.npz', allow_pickle=False)
             for s in ('seen', 'unseen')}
    source = {s: json.loads((AUDIT / f'vision_probe_20261207_194509_{s}/evaluation_val_probe.json').read_text())
              for s in packs}
    for s, pack in packs.items():
        assert len(annotations) == len(pack['predictions']) == 1215
        assert np.isfinite(pack['predictions']).all()
        for i, a in enumerate(annotations):
            assert str(a['shape_id']) == str(pack['shape_ids'][i])
            assert f"{a['class']}/{a['affordance']}".lower() == str(pack['labels'][i]).lower()
        assert source[s]['split'] == 'val'
    np.testing.assert_array_equal(packs['seen']['heldout'], packs['unseen']['heldout'])
    mean = (packs['seen']['metrics'][:, 0] + packs['unseen']['metrics'][:, 0]) / 2
    selections = {'low': np.argsort(mean, kind='stable')[:5], 'high': np.argsort(-mean, kind='stable')[:5]}
    remaining = np.setdiff1d(np.arange(len(mean)), np.r_[selections['low'], selections['high']])
    selections['random'] = np.random.default_rng(20261207).choice(remaining, 5, replace=False)
    assert len(np.unique(np.concatenate(list(selections.values())))) == 15
    # 정량 탐색에서 발견한 동일 물체의 서로 다른 질문 두 개를 별도 확인한다.
    selections['query'] = np.array([87, 89])
    rows = []
    for group, indices in selections.items():
        for rank, raw_index in enumerate(indices, 1):
            i = int(raw_index)
            a = annotations[i]
            gt = np.asarray(a['mask'], dtype=np.float32)
            xyz = np.asarray(objects[str(a['shape_id'])], dtype=np.float32)
            xyz = xyz - xyz.mean(axis=0)
            xyz = xyz / np.linalg.norm(xyz, axis=1).max()
            label = str(packs['seen']['labels'][i])
            row = dict(index=i, group=group, rank=rank, title=f'{GROUPS[group]} {rank}',
                       label=label, shape_id=str(a['shape_id']), heldout=bool(packs['seen']['heldout'][i]),
                       query_en=queries[(a['class'], a['affordance'])], query_ko=QUERIES_KO[label],
                       soft_gt_nonzero_points=int((gt > 0).sum()),
                       image=f'{group}_{rank:02d}.png')
            for s, pack in packs.items():
                pred = pack['predictions'][i]
                observed = np.asarray(sample_metrics(pred, gt))
                np.testing.assert_allclose(observed, pack['metrics'][i], rtol=1e-7, atol=1e-8)
                row[s] = {k: float(v * scale) for k, v, scale in zip(('aIoU', 'AUC', 'SIM', 'MAE'), observed, (100, 100, 100, 1))}
                row[s].update(diagnostic(pred, gt))
            render(row, xyz, gt, [packs[s]['predictions'][i] for s in ('seen', 'unseen')], OUTPUT / row['image'])
            rows.append(row)
    index = dict(split='val', seed=20261207, selection='seen/unseen 평균 aIoU 하위 5개·상위 5개, 나머지 랜덤 5개와 별도 질문 비교 2개',
                 source={s: dict(checkpoint_sha256=source[s]['checkpoint_sha256'], selected_epoch=source[s]['selected_epoch']) for s in packs},
                 cases=rows)
    (OUTPUT / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    lines = ['# Espresso 중간 checkpoint의 validation 실패 분석', '',
             '분석 대상은 고정해 둔 **Seen epoch 9 / Unseen epoch 5**이며 validation 1,215개 전체를 같은 순서로 비교했다. 현재 학습 중인 최신 checkpoint와 다르다. Test로 사례를 고르거나 방법을 선택하지 않았다.', '',
             '아래 두 모델은 학습 데이터와 checkpoint epoch가 다르다. 따라서 차이를 특정 모듈의 효과로 해석할 수 없고, 어느 물체·동작에서 예측이 달라지는지 살펴보는 진단용 비교다.', '',
             '## 선정 기준과 그림 읽는 법', '',
             '- 두 모델의 샘플별 aIoU 평균이 낮은 5개와 높은 5개를 선정했다. 나머지 1,205개에서 seed 20261207로 5개를 무작위 추출했다. 범주별 균형 추출이 아니므로 랜덤 5개에 의자·테이블이 몰려 있다.',
             '- 추가로 동일 꽃병에서 질문이 다른 validation 87·89번을 비교한다. 이 두 사례는 위 15개에 포함되지 않은 탐색 사례다.',
             '- 각 그림은 **물체 형태 → GT → Seen → Unseen**의 4열이며 정면·사선 두 시점이다. 예측은 모든 그림에 같은 0~1 회색→빨강 색상 범위를 사용한다.',
             '- GT 그림은 공식 aIoU 기준에 맞게 GT≥0.5로 이진화했다. AUC도 같은 이진 GT를 사용한다. SIM/MAE는 원래 soft GT로 계산한다.',
             '- aIoU는 예측 threshold 20개에서 IoU를 평균한 값이다. 아래 TP·FP·FN은 **예측≥0.5 한 지점의 보조 진단**이며 aIoU와 동일한 지표가 아니다.',
             '- 영어 질문은 데이터 원문이다. 일부 원문에 중복·잘린 문장이 있으며 한국어는 질문의 뜻을 옮겼다. 원문은 수정하지 않았다.', '',
             '## 전체 validation 결과', '',
             '| 모델 | aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |', '|---|---:|---:|---:|---:|']
    for s in packs:
        x = source[s]['overall']
        lines.append(f"| {s} | {x['aIoU']:.2f} | {x['AUC']:.2f} | {x['SIM']:.2f} | {x['MAE']:.4f} |")
    stats_path = AUDIT / 'analysis/interim_failure_statistics_20261207.json'
    stats = json.loads(stats_path.read_text())
    for s in packs:
        assert stats['settings'][s]['checkpoint_sha256'] == source[s]['checkpoint_sha256']
    seen, unseen = (stats['settings'][s] for s in ('seen', 'unseen'))
    lines += ['', '## 첫 분석과 가설 후보', '',
              f"전체에서 aIoU<5인 사례는 seen **{seen['aIoU_count_below_percent']['5']}개**, unseen **{unseen['aIoU_count_below_percent']['5']}개**이며 두 모델 모두 해당하는 사례는 **{stats['paired_comparison']['both_aiou_lt_5_count']}개**다. 극단 사례만으로 전체 실패를 대표하지 않는다.", '',
              '**1. 아주 작은 GT와 예측 영역의 불일치를 구분해야 한다.** 공통 저성능 5개는 GT≥0.5인 점이 2~8개다. 꽃병 130번은 soft GT>0인 점이 1,641개인데 0.5 이상은 7개뿐이다. GT의 soft 분포와 공식 이진 평가를 함께 확인해야 하며, 이런 사례만 보고 전체 모델의 공간 표현이 부족하다고 단정할 수 없다. 반면 고성능 4번 수납장은 GT 9점에도 seen/unseen aIoU가 78.33/75.02다.', '',
              '| GT≥0.5 영역 비율 | 사례 수 | Seen aIoU | Unseen aIoU |', '|---|---:|---:|---:|']
    for key, label in [('0-0.05', '5% 미만'), ('0.05-0.15', '5% 이상·15% 미만')]:
        a, b = seen['gt_area_groups'][key], unseen['gt_area_groups'][key]
        lines.append(f"| {label} | {a['n']} | {a['aIoU']:.2f} | {b['aIoU']:.2f} |")
    lines += ['', '**2. Unseen 학습에서 제외된 물체·동작 조합에 차이가 집중된다.** 아래 heldout은 물체 전체가 아니라 학습에서 제외한 물체·동작 조합을 뜻한다. 두 실행의 학습 epoch도 다르므로 조합 제거만의 인과 효과로 해석하지 않는다.', '',
              '| validation 구분 | 사례 수 | Seen aIoU | Unseen aIoU |', '|---|---:|---:|---:|']
    for key, label in [('heldout', 'Unseen에서 학습 제외'), ('observed', 'Unseen에서 학습 포함')]:
        a, b = seen[key], unseen[key]
        lines.append(f"| {label} | {a['n']} | {a['aIoU']:.2f} | {b['aIoU']:.2f} |")
    q = stats['same_object_query_diagnostics']
    lines += ['', f"**3. 같은 물체에서 질문이 바뀌어도 예측이 충분히 바뀌는지 확인할 필요가 있다.** 동일 물체의 서로 다른 동작 {q['total_pairs']}쌍 중 GT 상관<0.2인데 seen 예측 상관>0.9인 탐색 사례가 {q['matching_pairs_count']}쌍이었다. 이 기준은 진단을 위한 임의 기준이며 일반적인 실패율이나 확정된 오류 판정이 아니다.", '',
              '추가 질문 비교의 꽃병 87·89번은 ‘물을 넣을 때 처음 닿는 곳’과 ‘물을 따를 때 나오는 곳’이다. GT의 점별 평균 절대차는 0.2415지만 예측 차이는 seen 0.0083, unseen 0.0283이다. 두 질문의 seen 예측 상관은 0.9997이다. 예측 표준편차는 약 0.24로 거의 일정한 값의 map에서 나온 상관은 아니었다. 텍스트 무시나 특정 cross-attention 버그라고 단정할 수는 없다.', '',
              f"**4. 순위는 맞아도 예측 강도·영역 크기가 맞지 않을 수 있다.** AUC≥90인데 aIoU<10인 사례가 seen {seen['diagnostic']['auc_ge_90_and_aiou_lt_10']}개, unseen {unseen['diagnostic']['auc_ge_90_and_aiou_lt_10']}개다. AUC는 정답점의 상대적 순위이고 aIoU는 여러 고정 threshold에서의 겹침이므로, 낮은 aIoU를 모두 엉뚱한 부위를 고른 실패로 분류하지 않는다.", '',
              '우선 검증할 가설 후보는 **동일 물체의 다른 동작을 구분하는 query-conditioned 예측이 약한가**이다. 현재는 실패 분석과 후보 발굴까지 완료했으며 새 모델 학습·가설 검증 실험은 수행하지 않았다. 현재 고정 checkpoint에서 같은 초기 가중치·추가 학습 예산의 대조군과 개선 모듈을 비교하며 가설 검증을 시작할 수 있다. 50 epoch 완료 후 최종 checkpoint에서도 같은 실패 유형과 개선 효과가 유지되는지 다시 확인한다. 이 분석만으로 local_aug나 PartField 교체가 필요하다고 결론 내리지 않는다.', '',
              '[전체 범주·동작별 수치와 탐색 근거](../runs/espresso_repro_audit_20261207/analysis/interim_failure_statistics_20261207.json)']
    lines += ['', '## 사례 목록', '', '| 사례 | validation 행 | 물체/동작 | 제외 조합 | GT 점 | Seen aIoU | Unseen aIoU |', '|---|---:|---|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['title']} | {row['index']} | {row['label']} | {'예' if row['heldout'] else '아니오'} | {row['seen']['gt_points']} | {row['seen']['aIoU']:.2f} | {row['unseen']['aIoU']:.2f} |")
    for row in rows:
        lines += ['', f"## {row['title']} · {row['label']}", '',
                  row['query_en'], '', row['query_ko'], '',
                  f"Validation 행 `{row['index']}` · shape `{row['shape_id']}` · GT≥0.5: {row['seen']['gt_points']} / 2,048점 · soft GT>0: {row['soft_gt_nonzero_points']}점.", '',
                  '| 모델 | TP: 맞춘 GT 점 | FP: GT 밖 예측 | FN: 놓친 GT 점 | 최대 예측 점수 |', '|---|---:|---:|---:|---:|']
        for s in packs:
            d = row[s]
            lines.append(f"| {s} | {d['tp']} | {d['fp']} | {d['fn']} | {d['max_score']:.3f} |")
        lines += ['', f"![{row['title']} 비교](./{OUTPUT.name}/{row['image']})"]
    lines += ['', '## 원본과 재실행', '',
              f'- [선정 및 샘플별 지표](./{OUTPUT.name}/index.json)',
              '- [실험 전체 진행 상황](./espresso_reproduction_audit_20261207.md)',
              '- 재생성: `conda activate LASO` 후 프로젝트 루트에서 `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_espresso_interim_failures.py` 실행. GPU 및 학습 checkpoint를 변경하지 않는다.', '']
    REPORT.write_text('\n'.join(lines))
    print(json.dumps({'report':str(REPORT), 'panels':len(rows), 'validation_rows_checked':1215}, ensure_ascii=False))


if __name__ == '__main__':
    main()

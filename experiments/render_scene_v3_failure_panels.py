"""완료된 합성 장면 평가에서 실패·랜덤 15사례의 4열 패널을 생성한다.

실패 선정은 Seen 지표를 기준으로 하며 Unseen 결과는 같은 장면에서 비교한다.
문장 번역은 원문 오류를 임의로 고치지 않고 별도 주석을 붙인다.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import sys
import textwrap

os.environ.setdefault('MPLCONFIGDIR', '/tmp/affordance_scene_v3_panels_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest
from render_scene_rule_preview import CMAP, INK, PALETTE, SUB, basis, font, normals

VIEW = (.28, .35, .89)
GAP_KO = {'touch': '접촉', 'close': '매우 가까움', 'moderate': '적당히 떨어짐'}
CLASS_KO = {
    'bed': '침대', 'bag': '가방', 'bottle': '병', 'bowl': '그릇', 'chair': '의자',
    'clock': '시계', 'dishwasher': '식기세척기', 'display': '모니터', 'door': '문',
    'earphone': '헤드폰', 'faucet': '수도꼭지', 'hat': '모자', 'keyboard': '키보드',
    'knife': '칼', 'laptop': '노트북', 'microwave': '전자레인지', 'mug': '머그컵',
    'refrigerator': '냉장고', 'scissors': '가위', 'storagefurniture': '수납장',
    'table': '책상', 'trashcan': '쓰레기통', 'vase': '꽃병',
}
AFF_KO = {'lay': '눕기', 'sit': '앉기', 'support': '물건 올리기', 'grasp': '잡기',
          'lift': '들기', 'contain': '담기', 'open': '열기', 'wrap_grasp': '감싸 잡기',
          'pour': '따르기', 'move': '이동', 'display': '보기', 'push': '밀기',
          'pull': '당기기', 'listen': '듣기', 'wear': '착용', 'press': '누르기',
          'cut': '자르기', 'stab': '찌르기'}
QUERY_KO = {
    ('bed', 'lay'): '이 침대에 눕는다면, 침대의 어느 점 위에 눕게 될까?',
    ('bed', 'sit'): '이 침대에 앉는다면, 침대의 어느 점 위에 앉게 될까?',
    ('bed', 'support'): '이 침대에 물건을 올려놓는다면, 침대의 어느 점에 놓을까?',
    ('bag', 'grasp'): '가방을 잡으려면, 손바닥은 어느 점에 위치하게 될까?',
    ('bag', 'lift'): '가방을 들어 올리려면, 손가락으로 가방의 어느 점을 잡아 들 가능성이 가장 높을까?',
    ('bag', 'contain'): '가방에 물건을 담는다면, 가방 안의 어느 점에 넣을까?',
    ('bag', 'open'): '가방을 열려면, 가방의 어느 점에서 열기 시작할까?',
    ('bottle', 'grasp'): '병을 잡는다면, 손바닥이 병 손잡이의 어느 점에 닿을까?',
    ('bottle', 'wrap_grasp'): '병을 감싸 잡는다면, 손바닥이 병 벽면의 어느 점에 닿을까?',
    ('bottle', 'contain'): '병에 물을 부으면, 떨어지는 물이 병 안의 어느 점에 먼저 닿을까?',
    ('bottle', 'open'): '이 병을 열려면, 뚜껑의 어느 점에서 열까?',
    ('bottle', 'pour'): '병에 물이 있고 그 물을 따라내려 한다면, 병의 어느 점에서 물이 흘러나올까?',
    ('bowl', 'wrap_grasp'): '그릇을 감싸 잡는다면, 손바닥이 그릇 벽면의 어느 점에 닿을까?',
    ('bowl', 'contain'): '그릇에 물건을 넣으려면, 그릇 안의 어느 점에 놓을까?',
    ('bowl', 'pour'): '그릇에 물이 있고 그 물을 따라내려 한다면, 어느 점에서 물이 흘러나올까?',
    ('chair', 'sit'): '이 의자에 앉는다면, 어느 점 위에 앉게 될까?',
    ('chair', 'support'): '의자에 물건을 올려놓으려면, 의자의 어느 점에 놓을까?',
    ('chair', 'move'): '이 의자를 옮기려면, 의자의 어느 점에 힘을 가할까?',
    ('clock', 'display'): '시간을 확인하려면, 이 시계의 어느 점을 바라볼까?',
    ('dishwasher', 'contain'): '식기세척기에 물건을 넣으려면, 식기세척기 안의 어느 점에 놓을까?',
    ('dishwasher', 'open'): '이 식기세척기를 열려면, 식기세척기 문의 어느 점에서 열까?',
    ('display', 'display'): '화면을 본다면, 화면의 어느 점을 바라볼까?',
    ('door', 'push'): '문을 밀려면, 손바닥이 문의 어느 점에 닿을까?',
    ('door', 'open'): '문을 연다면, 문의 어느 점에서 열까?',
    ('door', 'pull'): '문을 당기려면, 손가락으로 문의 어느 점을 당길까?',
    ('earphone', 'grasp'): '이 헤드폰을 잡으려면, 손바닥은 어디에 위치하게 될까?',
    ('earphone', 'listen'): '헤드폰으로 음악을 들으려면, 헤드폰의 어느 점이 귀를 향하게 될까?',
    ('faucet', 'grasp'): '이 수도꼭지를 잡으려면, 손바닥이 수도꼭지의 어느 점에 닿을까?',
    ('faucet', 'open'): '물을 끓이려면, 수도꼭지의 어느 점에서 물 밸브를 열까?',
    ('hat', 'grasp'): '이 모자를 잡으려면, 손바닥이 모자의 어느 점에 닿을까?',
    ('hat', 'wear'): '이 모자를 쓰려면, 모자의 어느 점이 머리에 닿게 될까?',
    ('keyboard', 'press'): '키보드의 키를 누르려면, 키보드의 어느 점을 누를까?',
    ('knife', 'grasp'): '이 칼을 잡으려면, 손바닥이 손잡이의 어느 점에 닿을까?',
    ('knife', 'cut'): '이 칼로 무언가를 자르려면, 칼날의 어느 점이 …와 접촉하게 될까?',
    ('knife', 'stab'): '이 칼로 물체를 찌른다면, 칼날의 어느 점이 물체에 닿게 될까?',
    ('laptop', 'display'): '컴퓨터 화면을 본다면, 화면의 어느 점을 바라볼까?',
    ('laptop', 'press'): '누르기. 컴퓨터 키보드의 키를 누르려면, 키보드의 어느 점을 누를까?',
    ('microwave', 'open'): '전자레인지를 열려면, 전자레인지 문의 어느 점에서 열까?',
    ('microwave', 'contain'): '전자레인지에 물건을 넣는다면, 전자레인지 안의 어느 점에 놓을까?',
    ('mug', 'pour'): '따르기. 머그컵에 물이 있고 그 물을 따라내려 한다면, 머그컵의 어느 점에서 물이 흘러나올까?',
    ('mug', 'contain'): '머그컵에 물을 부으면, 떨어지는 물이 머그컵 안의 어느 점에 먼저 닿을까?',
    ('mug', 'wrap_grasp'): '머그컵에 물을 부으면, 떨어지는 물이 어느 점에 먼저 닿을까? 머그컵의 어느 점에서 물이 흘러나올까?',
    ('mug', 'grasp'): '이 머그컵을 잡는다면, 손바닥이 머그컵 손잡이의 어느 점에 닿을까?',
    ('refrigerator', 'contain'): '냉장고에 물건을 넣는다면, 냉장고 안의 어느 점에 놓을까?',
    ('refrigerator', 'open'): '냉장고를 열려면, 냉장고 문의 어느 점에서 열까?',
    ('scissors', 'grasp'): '이 가위를 잡으려면, 손바닥이 가위 손잡이의 어느 점에 닿을까?',
    ('scissors', 'cut'): '가위로 무언가를 자르려면, 가위 날의 어느 점이 물체에 닿을까?',
    ('scissors', 'stab'): '이 가위로 물체를 찌른다면, 날의 어느 점이 물체에 닿게 될까?',
    ('storagefurniture', 'contain'): '수납장에 물건을 넣으려면, 수납장 안의 어느 점에 놓을까? 만약 당신이…',
    ('storagefurniture', 'open'): '이 수납장을 열려면, 수납장 문의 어느 점에서 열까?',
    ('table', 'support'): '책상에 물건을 올려놓으려면, 책상의 어느 점에 놓을까?',
    ('table', 'move'): '이 책상을 옮기려면, 책상의 어느 점에 힘을 가할까?',
    ('trashcan', 'contain'): '쓰레기통에 쓰레기를 넣으면, 떨어지는 쓰레기가 어느 점에 먼저 닿을까?',
    ('trashcan', 'pour'): '쓰레기통 안의 쓰레기를 쏟아내려면, 쓰레기통의 어느 점에서 쓰레기가…',
    ('trashcan', 'open'): '이 쓰레기통의 뚜껑을 열려면, 쓰레기통의 어느 점에서 열까?',
    ('vase', 'contain'): '꽃병에 물을 부으면, 떨어지는 물이 꽃병 안의 어느 점에 먼저 닿을까?',
    ('vase', 'pour'): '꽃병에 물이 있고 그 물을 따라내려 한다면, 어느 점에서 물이 흘러나올까?',
    ('vase', 'wrap_grasp'): '이 꽃병을 손으로 감싸 잡는다면, 손바닥이 꽃병의 어느 점에 닿을까?',
}
QUESTION_NOTES = {
    ('mug', 'wrap_grasp'): '원문 오류: GT 기능은 감싸 잡기지만 Question0는 물 붓기·따르기를 질문함. 원문과 GT를 수정하지 않았음.',
    ('knife', 'cut'): '원문 오류: 문장이 with에서 잘려 접촉 대상이 빠져 있음. 번역의 …는 이 누락을 표시함.',
    ('trashcan', 'pour'): '원문 오류: 문장이 the trash에서 잘려 있음. 번역의 …는 이 누락을 표시함.',
    ('storagefurniture', 'contain'): '원문 오류: 끝에 미완성 구절 if you가 붙어 있음. 번역에도 표시했음.',
    ('laptop', 'press'): '원문 잡음: 문장 앞에 press가 한 번 더 붙어 있음. 번역에서도 누르기로 남겼음.',
    ('mug', 'pour'): '원문 잡음: 문장 앞에 pour가 한 번 더 붙어 있음. 번역에서도 따르기로 남겼음.',
    ('faucet', 'open'): '원문 표현: 물을 끓인다는 도입 뒤 수도 밸브를 여는 부위를 질문함. 임의로 고치지 않았음.',
}
GROUPS = (
    ('drop', '단독 대비 큰 하락', '단독 aIoU 30% 이상에서 대상 aIoU 하락이 큰 사례'),
    ('false_positive', '주변 물체 오탐', '주변 물체 점의 예측값이 0.5 이상인 비율이 높은 사례'),
    ('random', '고정 시드 랜덤', '앞선 두 그룹을 제외하고 고정 시드로 뽑은 사례'),
)


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def metric(value, digits=2):
    return '계산 불가' if value is None or not np.isfinite(value) else f'{value:.{digits}f}'


def unique_pick(ranked, count, used_shapes, *, touch_minimum=0):
    """순위 내에서 형상 중복을 피하고 가능한 서로 다른 종류를 우선한다."""
    picked, local_classes = [], set()
    for only_touch, quota in ((True, touch_minimum), (False, count)):
        for require_new_class in (True, False):
            for row in ranked:
                if len(picked) >= quota:
                    break
                if only_touch and row['gap_key'] != 'touch':
                    continue
                if row['target_shape_id'] in used_shapes:
                    continue
                if require_new_class and row['target_class'] in local_classes:
                    continue
                picked.append(row)
                used_shapes.add(row['target_shape_id'])
                local_classes.add(row['target_class'])
    assert len(picked) == count, f'서로 다른 형상으로 {count}개를 선정할 수 없음.'
    return picked


def select_cases(seen, seed):
    rows = seen.to_dict('records')
    valid = [r for r in rows if np.isfinite(r['target_aIoU'])]
    dropped = [r for r in valid if r['isolated_aIoU'] >= 30 and r['target_minus_isolated_aIoU_pp'] < 0]
    dropped.sort(key=lambda r: (r['target_minus_isolated_aIoU_pp'], r['sample_id']))
    fp = sorted(valid, key=lambda r: (-r['non_target_positive_rate'], -r['non_target_score_mass_fraction'], r['sample_id']))
    used_shapes = set()
    selected = {'drop': unique_pick(dropped, 5, used_shapes, touch_minimum=2),
                'false_positive': unique_pick(fp, 5, used_shapes, touch_minimum=2)}
    candidates = [r for r in rows if r['target_shape_id'] not in used_shapes]
    candidates.sort(key=lambda r: r['sample_id'])
    rng = np.random.default_rng(seed)
    candidates = [candidates[i] for i in rng.permutation(len(candidates))]
    random_rows = []
    for row in candidates:
        if row['target_shape_id'] in used_shapes:
            continue
        random_rows.append(row)
        used_shapes.add(row['target_shape_id'])
        if len(random_rows) == 5:
            break
    assert len(random_rows) == 5
    selected['random'] = random_rows
    assert len({r['target_shape_id'] for group in selected.values() for r in group}) == 15
    assert sum(r['gap_key'] == 'touch' for group in selected.values() for r in group) >= 4
    return selected


@lru_cache(maxsize=40)
def prediction(path, sample_id, row_number):
    with np.load(path, allow_pickle=False) as data:
        assert str(data['sample_ids'][row_number]) == sample_id
        result = data['predictions'][row_number].astype(np.float32)
    assert np.isfinite(result).all()
    return result


def prepare_geometry(item):
    xyz, labels = item['normalized_xyz'], item['object_index']
    view, right, up = basis(VIEW)
    projection = np.stack((right, up), axis=1)
    xy = xyz @ projection
    order = np.argsort(xyz @ view, kind='stable')
    ns = normals(xyz, labels)
    ns = np.where((ns @ view)[:, None] < 0, -ns, ns)
    light = .72 * view + .6 * up - .34 * right
    light /= np.linalg.norm(light)
    colors = np.array([to_rgb(PALETTE[int(i)]) for i in labels])
    colors *= (.68 + .32 * np.clip(ns @ light, 0, 1))[:, None]
    cube = np.array(list(itertools.product((-.9, .9), repeat=3))) @ projection
    limits = [(float(cube[:, d].min()) - .04, float(cube[:, d].max()) + .04) for d in range(2)]
    return dict(xy=xy, order=order, colors=colors, limits=limits)


def draw(axis, prep, values=None, marker_size=6.):
    colors = prep['colors'] if values is None else CMAP(np.clip(values, 0, 1))[:, :3]
    idx = prep['order']
    axis.scatter(*prep['xy'][idx].T, c=colors[idx], s=marker_size, linewidths=0, rasterized=True)
    axis.set(xlim=prep['limits'][0], ylim=prep['limits'][1], aspect='equal')
    axis.set_axis_off()


def source_order(item):
    return ' / '.join(CLASS_KO[o['cls']] + (' [대상]' if i == item['target_slot'] else '')
                      for i, o in enumerate(item['objects']))


def load_case(row, counterpart, dataset, samples):
    sample_id = row['sample_id']
    other = counterpart[sample_id]
    item = dataset.sample(samples[sample_id])
    for key in ('geometry_id', 'target_shape_id', 'source_annotation_index', 'query_en',
                'n_objects', 'gap_key', 'target_slot'):
        assert row[key] == other[key] == item[key], (key, sample_id)
    key = (item['target_class'], item['affordance'])
    assert item['query_en'] == dataset.questions[key]['Question0']
    result = dict(seen=row, unseen=other, item=item, query_ko=QUERY_KO[key],
                  source_question_note=QUESTION_NOTES.get(key), prepared=prepare_geometry(item))
    for setting, result_row in (('seen', row), ('unseen', other)):
        result[setting + '_pred'] = prediction(result_row['prediction_file'], sample_id,
                                               int(result_row['prediction_row']))
        assert result[setting + '_pred'].shape == item['gt'].shape
    return result


def colorbar(fig, rect):
    axis = fig.add_axes(rect)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=axis,
                      orientation='horizontal', ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=9, length=2)
    return cb


def captions(case):
    seen, unseen, item = case['seen'], case['unseen'], case['item']
    a = (f"Seen 단독 {metric(seen['isolated_aIoU'])}% → 장면 대상 {metric(seen['target_aIoU'])}% "
         f"(차이 {metric(seen['target_minus_isolated_aIoU_pp'])}%p). "
         f"장면 전체 {metric(seen['scene_aIoU'])}%, 주변 오탐 {100*seen['non_target_positive_rate']:.2f}%.")
    b = (f"Unseen 단독 {metric(unseen['isolated_aIoU'])}% → 장면 대상 {metric(unseen['target_aIoU'])}%. "
         f"장면 전체 {metric(unseen['scene_aIoU'])}%, 주변 오탐 {100*unseen['non_target_positive_rate']:.2f}%.")
    c = f"대상 길이: 원래 단독 입력의 {100*seen['target_scale_ratio']:.1f}%. "
    c += ('Unseen 학습에서 제외된 종류–기능 조합임.' if bool(item['heldout'])
          else 'Unseen 학습에도 포함된 종류–기능 조합임.')
    return a, b, c


def individual_panel(case, group, ordinal, output, split):
    item = case['item']
    group_title = next(g[1] for g in GROUPS if g[0] == group)
    fig = plt.figure(figsize=(19.2, 8.7), facecolor='white')
    title = f"{group_title} {ordinal:02d}  |  {CLASS_KO[item['target_class']]} · {AFF_KO[item['affordance']]}"
    fig.text(.035, .968, title, fontsize=23, weight='bold', color=INK, va='top')
    fig.text(.035, .913, f"{split} · 물체 {item['n_objects']}개 · {GAP_KO[item['gap_key']]} · "
             f"표면 간격 {item['gap_ratio']:g}D · {len(item['xyz']):,}점 · {source_order(item)}", fontsize=12, color=SUB)
    fig.text(.035, .871, textwrap.fill(item['query_en'], width=155), fontsize=11.5, color=SUB, va='top', linespacing=1.4)
    fig.text(.035, .806, textwrap.fill(case['query_ko'], width=95), fontsize=13.3, color=INK,
             weight='bold', va='top', linespacing=1.4)
    columns = ('물체 구분', '정답 GT', 'Seen baseline', 'Unseen baseline')
    for j, (name, value) in enumerate(zip(columns, (None, item['gt'], case['seen_pred'], case['unseen_pred']))):
        left = .035 + j * .242
        axis = fig.add_axes([left, .255, .228, .45])
        draw(axis, case['prepared'], value)
        fig.text(left + .114, .713, name, ha='center', fontsize=15, weight='bold', color=INK)
        if j >= 2:
            row = case['seen' if j == 2 else 'unseen']
            fig.text(left + .114, .248, f"장면 aIoU {metric(row['scene_aIoU'])}%  |  대상 {metric(row['target_aIoU'])}%",
                     ha='center', fontsize=11.3, color=INK, weight='bold')
            fig.text(left + .114, .220, f"단독 {metric(row['isolated_aIoU'])}%  |  주변 오탐 {100*row['non_target_positive_rate']:.2f}%",
                     ha='center', fontsize=10.6, color=SUB)
    for i, obj in enumerate(item['objects']):
        label = CLASS_KO[obj['cls']] + (' [대상]' if i == item['target_slot'] else '')
        fig.text(.04 + i*.14, .179, '● ' + label, color=PALETTE[i], fontsize=11.5)
    colorbar(fig, [.62, .168, .31, .015])
    fig.text(.62, .137, 'GT·예측 색상 공통: 회색 0 → 빨강 1', fontsize=10.5, color=SUB)
    fig.text(.035, .116, captions(case)[2], fontsize=11.5, color=INK)
    note = case['source_question_note'] or '같은 모델 입력 좌표·카메라·색 범위. 장면 점수는 다른 물체 오탐도 반영하며 대상 점수는 같은 원본 2,048점만 평가함.'
    fig.text(.035, .067, textwrap.fill(note, width=140), fontsize=10.2, color=SUB, va='top')
    path = output / f'{group}_{ordinal:02d}.png'
    fig.savefig(path, dpi=155, facecolor='white')
    plt.close(fig)
    return path


def overview_panel(cases, group, output, split):
    group_title, description = next((g[1], g[2]) for g in GROUPS if g[0] == group)
    fig = plt.figure(figsize=(20, 24), facecolor='white')
    fig.text(.035, .981, f'{group_title} 5사례  |  {split}', fontsize=24, weight='bold', color=INK, va='top')
    fig.text(.035, .952, description + ' · Seen 기준 선정 · 서로 다른 대상 형상', fontsize=12, color=SUB)
    for j, label in enumerate(('물체 구분', '정답 GT', 'Seen baseline', 'Unseen baseline')):
        fig.text(.035 + j*.242 + .114, .927, label, ha='center', fontsize=15, weight='bold', color=INK)
    for i, case in enumerate(cases):
        top = .901 - i * .169
        item = case['item']
        fig.text(.035, top, f"{i+1:02d}. " + textwrap.fill(item['query_en'], width=190), fontsize=10.3, color=SUB, va='top')
        fig.text(.035, top-.023, textwrap.fill(case['query_ko'], width=120), fontsize=12.2,
                 color=INK, weight='bold', va='top')
        fig.text(.035, top-.045, f"{item['n_objects']}물체 · {GAP_KO[item['gap_key']]} · {source_order(item)}",
                 fontsize=10, color=SUB)
        for j, value in enumerate((None, item['gt'], case['seen_pred'], case['unseen_pred'])):
            axis = fig.add_axes([.035 + j*.242, top-.139, .228, .089])
            draw(axis, case['prepared'], value, marker_size=3.4)
            if j >= 2:
                row = case['seen' if j == 2 else 'unseen']
                label = f"장면 {metric(row['scene_aIoU'])}% · 대상 {metric(row['target_aIoU'])}% · 오탐 {100*row['non_target_positive_rate']:.1f}%"
                fig.text(.035 + j*.242 + .114, top-.147, label, ha='center', fontsize=10.0, color=INK)
        if case['source_question_note']:
            fig.text(.035, top-.158, textwrap.shorten(case['source_question_note'], width=130, placeholder='…'),
                     fontsize=8.6, color='#A33B35')
    colorbar(fig, [.62, .030, .31, .008])
    fig.text(.035, .033, '같은 좌표·시점·축 배율 · GT/예측 색상은 회색 0 → 빨강 1', fontsize=11, color=SUB)
    fig.text(.035, .014, '접촉은 저장된 표면점 사이 거리 0이며 물리적 변형·가림을 모사하지 않음. 자세한 단일 성능·원문 주석은 개별 패널 참조.', fontsize=10, color=SUB)
    path = output / f'{group}_overview.png'
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args()
    out = args.out.resolve() / f'{args.split}_panels'
    assert out.is_relative_to(Path('/4T/data/affordance'))
    data_root = args.dataset.resolve()
    dataset = SceneDatasetV3(data_root / f'{args.split}.json')
    samples = {s['sample_id']: s for s in dataset.samples}
    assert len(QUERY_KO) == 58
    assert set(dataset.questions).issubset(QUERY_KO)
    source_hashes = {str(data_root / f'{args.split}.json'): digest(data_root / f'{args.split}.json'),
                     str(Path(__file__)): digest(__file__)}
    frames = {}
    for setting in ('seen', 'unseen'):
        path = args.runs / f'{setting}_{args.split}'
        results = json.loads((path / 'results.json').read_text())
        assert results['finished'] is True and results['n_selected_samples'] == len(dataset), '전체 완료 후에만 렌더링함.'
        assert results['fingerprint']['manifest_sha256'] == source_hashes[str(data_root / f'{args.split}.json')]
        frames[setting] = pd.read_csv(path / 'cases.csv')
        assert len(frames[setting]) == len(dataset)
        assert frames[setting]['sample_id'].is_unique
        assert set(frames[setting]['sample_id']) == set(samples)
        source_hashes[str(path / 'cases.csv')] = digest(path / 'cases.csv')
    selected = select_cases(frames['seen'], args.seed)
    counterpart = frames['unseen'].set_index('sample_id', drop=False).to_dict('index')
    font()
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        split=args.split, seed=args.seed, source_sha256=source_hashes,
        selection='Seen 기준 큰 하락 5개·주변 오탐 5개·고정 시드 랜덤 5개. 총 15개 대상 형상 중복 없음.',
        ranking_note='실패 2그룹은 각각 접촉 최소 2개와 가능한 서로 다른 종류를 우선함. 전체 단순 상위 5개는 아님.',
        random_note='실패 사례 대상 형상을 제외하고 sample_id 정렬 후 고정 시드 섞기. 중복 형상은 건너뜀.',
        color_range=[0, 1], view=VIEW, columns=['물체 구분', '정답 GT', 'Seen baseline', 'Unseen baseline'],
        metric_note='전체 장면 aIoU와 같은 대상 원본 2048점 aIoU를 구분. 오탐은 주변 점에서 예측>=0.5 비율.',
        question_policy='LASO Question0 원문 그대로. 한국어는 원문을 번역하며 잘림·기능 불일치·중복을 주석으로 표시.',
        groups={},
    )
    lines = [f'# 합성 {args.split} 장면의 baseline 정성 비교', '',
             '물체 구분 / 정답 GT / Seen / Unseen의 4열이며, 모든 열은 같은 좌표·시점·0~1 색 범위를 사용함.', '',
             'Seen 성능 기준으로 단독 대비 큰 하락 5개·주변 오탐 5개·고정 시드 랜덤 5개를 선정함. 실패 그룹마다 접촉을 최소 2개 포함하고 형상 중복을 제거했으므로 단순 상위 5개와는 다름.', '',
             '큰 하락은 단독 aIoU 30% 이상인 사례의 **대상 aIoU 하락**을 기준으로 함. 주변 오탐은 대상 외 점에서 예측값이 0.5 이상인 비율임.', '',
             'Test 그림은 결과 보고용임. 메서드·checkpoint 선택과 가설 검증은 Val로 수행해야 함.' if args.split == 'test'
             else 'Val 그림은 실패 유형 탐색용임. 개별 사례만으로 전체 성능이나 원인을 단정하지 않음.', '']
    for group, title, description in GROUPS:
        prepared_cases = [load_case(row, counterpart, dataset, samples) for row in selected[group]]
        overview = overview_panel(prepared_cases, group, out, args.split)
        lines += [f'## {title}', '', description + '.', '', f'![{title} 5사례]({overview})', '']
        group_rows = []
        for i, case in enumerate(prepared_cases, 1):
            path = individual_panel(case, group, i, out, args.split)
            item = case['item']
            caption = captions(case)
            info = dict(ordinal=i, sample_id=item['sample_id'], geometry_id=item['geometry_id'],
                        query_en=item['query_en'], query_ko=case['query_ko'],
                        source_question_note=case['source_question_note'],
                        target_shape_id=item['target_shape_id'], target_class=item['target_class'],
                        affordance=item['affordance'], n_objects=item['n_objects'], gap_key=item['gap_key'],
                        seen=case['seen'], unseen=case['unseen'], caption=caption, image=str(path))
            group_rows.append(info)
            lines += [f"### {title} {i:02d} · {CLASS_KO[item['target_class']]} · {GAP_KO[item['gap_key']]}", '',
                      item['query_en'], '', case['query_ko'], '',
                      f'![{title} {i:02d}]({path})', '', *[p + '\n' for p in caption]]
            if case['source_question_note']:
                lines += [case['source_question_note'], '']
            lines += [f"사례 ID: `{item['sample_id']}`", '']
        metadata['groups'][group] = dict(overview=str(overview), cases=group_rows)
    (out / 'selection.json').write_text(json.dumps(clean_json(metadata), ensure_ascii=False, indent=2, allow_nan=False))
    (out / 'captions.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'output': str(out), 'panels': 15, 'overviews': 3,
                      'selection': str(out / 'selection.json'), 'captions': str(out / 'captions.md')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

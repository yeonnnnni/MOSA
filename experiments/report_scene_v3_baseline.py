"""합성 LASO 평가 결과를 한국어 정량 보고서와 비교 그림으로 정리한다."""
from pathlib import Path
from datetime import datetime
import json
import os
import sys
os.environ.setdefault('MPLCONFIGDIR', '/tmp/scene_v3_report_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.render_scene_rule_preview import font

BASE = Path('/4T/data/affordance')
RUN = BASE / 'runs/scene_v3_baseline_20261208'
DATA = BASE / 'datasets/laso_scene_v3_20261208'
OUT = BASE / 'reports/scene_v3_baseline_20261208'
LABELS = {'touch':'접촉', 'close':'매우 가까움(3%)', 'moderate':'떨어짐(20%)'}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                       '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                      ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows])


def f(x, digits=2):
    return f'{x:.{digits}f}' if x is not None and np.isfinite(x) else '해당 없음'


def wall_minutes(result):
    return (datetime.fromisoformat(result['finished_at']) - datetime.fromisoformat(result['started_at'])).total_seconds() / 60


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    font()
    summaries, frames, results = {}, {}, {}
    for setting in ('seen', 'unseen'):
        for split in ('val', 'test', 'diagnostic_controls', 'diagnostic_orders'):
            p = RUN / f'{setting}_{split}'
            if not (p / 'results.json').exists():
                raise RuntimeError(f'아직 평가 미완료: {p}')
            key = (setting, split)
            summaries[key] = json.loads((p / 'summary.json').read_text())
            results[key] = json.loads((p / 'results.json').read_text())
            frames[key] = pd.read_csv(p / 'cases.csv')
    lines = [
        '# LASO 합성 다중 물체 baseline 평가와 실패 분석', '',
        '평가일: 2026-12-08. 합의한 새 규칙을 적용한 첫 전체 평가임. '
        '추가 학습이나 local_aug를 적용하지 않고, 기존 LASO 단일 물체 학습을 마친 Espresso 재구현 baseline을 그대로 사용했음.', '',
        '**모델 입력은 장면 전체 점군과 LASO 원문 Question0뿐임.** '
        'GT 물체 경계·object ID는 정답 구성과 분석에만 사용했으며, 물체를 먼저 분리해 추론하지 않았음.', '',
        '## 1. 데이터와 checkpoint', '',
        '장면은 x축 방향으로 물체를 차례로 배치했음. 인접 표면점의 간격을 정확히 맞추기 위해 y/z 평행이동도 사용함. '
        '물체 중심이 한 직선에 놓이거나 바닥 높이가 같다는 조건은 아님. 사용자가 검토한 그림과 같은 배치 방식임.', '',
        '- 물체 2개 또는 3개, 각 물체 원본 2,048점 유지: 전체 4,096/6,144점.',
        '- 개별 회전·추가 크기 증강 없음. 배포 LASO 좌표에 평행이동만 적용하고 장면 전체를 공통 배율로 정규화함.',
        '- 전체 bbox 중심을 원점으로, 가장 긴 변을 1.8로 맞춤. 현실의 물체 크기 관계는 복원하지 않음.',
        '- 간격은 정규화 후 실제 장면 물체들의 bbox 최장변 평균 대비 0/3/20%. 접촉은 표면점 접촉임.',
        '- 정답 물체 1개. 대상에는 LASO 원본 soft GT, 주변 물체에는 GT 0. 질문은 Question0 원문 그대로임.',
        '- 대상과 주변 물체는 같은 원본 split에서만 선택. 같은 종류 중복과 화면·키보드·문처럼 명백히 모호할 수 있는 조합은 보수적으로 제외함.',
        '- 각 원본 형상–기능 쌍마다 2/3물체 × 3간격의 6조건을 고정. 같은 형상의 여러 기능 질문은 같은 geometry를 공유함.',
        '- 정답 2개, 꺾인 배치, 유사 기능 주변 물체만 모은 별도 세트는 이번 기본 평가에 포함하지 않았음.', '',
        table(['분할','원본 형상','원본 형상–기능 쌍','고유 장면 geometry','장면–질문 표본'], [
            ['Seen train',6883,16120,41298,96720], ['Unseen train',6160,11558,36960,69348],
            ['공통 Val',516,1215,3096,7290], ['공통 Test',1035,2416,6210,14496]]), '',
        '학습용 데이터도 생성했지만 이번 작업에서는 학습하지 않았음. 이후 학습은 매 epoch 원본 annotation 수를 유지하고 6조건을 순환하는 규칙임. '
        '학습 질문은 기존처럼 Question1~14 중 선택하며, seed·epoch·annotation으로 재현되게 했음.', '',
        table(['모델','선택 epoch','checkpoint'], [
            [s.title(), results[(s,'test')]['selected_epoch'], f'`{BASE}/checkpoints/laso_finetuned_baseline/{s}/best.pt`']
            for s in ('seen','unseen')]), '',
        '이 checkpoint는 현재 다른 GPU에서 진행 중인 Affogato 초기화 실험과 별개임. '
        '이번에는 PartField·text·decoder 모두 eval 상태로 고정함. 이후 메서드 실험에서도 PartField는 이 미세조정된 가중치를 고정한다는 사용자 결정을 유지함.', '',
        '## 2. 전체 성능', '',
        'aIoU·AUC·SIM은 %이며 클수록 좋음. MAE는 0~1이며 작을수록 좋음. '
        'aIoU는 기존 LASO 구현의 20개 threshold 평균 IoU임. **주 지표는 장면 전체 aIoU**임.', '',
        '대상 aIoU는 장면 예측 중 정답 물체의 2,048점만 채점한 진단 지표임. '
        '단독 aIoU는 같은 물체와 질문을 원래 단일 물체 입력으로 다시 추론한 결과임. '
        '대상 aIoU는 주변 물체 오탐을 제외하므로 장면 전체 성능과 구분해야 함.', '',
        '**단독 LASO와 합성 장면은 평가 문제가 다름.** 따라서 단독→장면 전체 수치 차이는 '
        '모델 자체의 성능이 나빠졌다는 비교나 메서드의 개선량으로 제시하지 않음. '
        '장면 전체 점수는 새 다중 물체 문제에서의 baseline 기준값임. '
        '단독→장면 내 대상 비교는 같은 원본 물체·질문·GT·2,048점에서 입력 환경이 바뀐 영향을 보는 짝지은 진단임. '
        '향후 성능 개선은 같은 합성 manifest와 평가 규칙에서 학습 예산을 맞춘 모델들끼리 비교해야 함.', '',
        table(['분할','모델','단독 aIoU','장면 aIoU','대상 aIoU','장면 AUC','장면 SIM','장면 MAE'], [
            [split.title(), setting.title()] + [f(summaries[(setting,split)]['all'][k], 4 if k == 'scene_MAE' else 2)
                for k in ('unique_isolated_aIoU','scene_aIoU','target_aIoU','scene_AUC','scene_SIM','scene_MAE')]
            for split in ('val','test') for setting in ('seen','unseen')]), '',
        '![물체 수별 전체 장면 성능](summary_object_count.png)', '',
        '### 물체 수와 간격', '',
        table(['분할','모델','물체 수','간격','장면 aIoU','대상 aIoU','주변 오탐률(%)'], [
            [split.title(),setting.title(), row['n_objects'],LABELS[row['gap_key']],
             f(row['scene_aIoU']),f(row['target_aIoU']),f(100*row['non_target_positive_rate'])]
            for split in ('val','test') for setting in ('seen','unseen')
            for row in sorted(summaries[(setting,split)]['by_n_objects_gap_key'],
                              key=lambda x:(x['n_objects'],['touch','close','moderate'].index(x['gap_key'])))]), '',
        '주변 오탐률은 GT가 0인 주변 물체 점 중 예측이 0.5 이상인 비율임. '
        '예측이 전반적으로 낮으면 오탐률도 낮아지므로 이 숫자만으로 주변 물체 구분을 잘한다고 해석하지 않음.', '',
        '### 학습에 관측된 종류–기능 조합과 제외된 조합', '',
        'Seen/Unseen은 서로 다른 학습 조건의 모델명임. 둘 다 같은 Val/Test 장면을 평가함. '
        '아래 heldout은 Unseen 학습에서 제외한 15개 종류–기능 조합을 뜻함. Seen 학습에서는 이 조합을 포함했음.', '',
        table(['분할','모델','Unseen 학습 제외 조합 여부','장면–질문 수','장면 aIoU'], [
            [split.title(),setting.title(),'제외 조합' if row['heldout_pair'] else '관측 조합',row['n_cases'],f(row['scene_aIoU'])]
            for split in ('val','test') for setting in ('seen','unseen')
            for row in summaries[(setting,split)]['by_heldout_pair']]), '',
        '## 3. 실패 유형을 나누는 근거', '',
        '**Val에서는 대상 물체의 점만 채점해도 Seen 22.23→7.84, Unseen 19.03→6.90으로 하락했음.** '
        '주변 물체의 오탐만 지우는 것으로 원래 단독 성능을 되찾을 수 없다는 뜻임. '
        '또한 2→3물체 장면 aIoU는 Seen 7.95→4.21, Unseen 6.57→3.60임. '
        '물체 수 증가와 대상 크기 축소가 동시에 일어나므로 다음 절의 대조군으로 분리해서 봐야 함.', '',
        '간격을 늘렸을 때 평균 성능이 좋아지지는 않았음. Val의 접촉→20% 간격에서 Seen 6.26→5.88, '
        'Unseen 5.38→4.73임. 따라서 접촉만을 주원인으로 단정할 근거는 없음. '
        '장면이 넓어질수록 정규화 후 물체가 작아지는 효과도 함께 포함됨.', '',
        '다음 유형은 수치로 선택한 진단이며 원인을 확정하는 설명이 아님. 조건은 겹칠 수 있음. '
        '주요 가설 선정에는 Val을 사용하고, Test 사례는 결과 설명용으로 구분함.', '',
    ]
    failure_rows=[]
    for split in ('val','test'):
        for setting in ('seen','unseen'):
            d=frames[(setting,split)]
            categories = {
                '원래 단독부터 어려움(단독 aIoU<10)':d.isolated_aIoU<10,
                '단독은 양호하지만 장면에서 급락(단독≥30, 대상 하락≥20%p)':(d.isolated_aIoU>=30)&(d.target_minus_isolated_aIoU_pp<=-20),
                '주변 물체 오탐이 큼(주변 점의≥10%가 score≥0.5)':d.non_target_positive_rate>=.1,
                '대상 양성점 대부분 놓침(score0.5 recall<10%)':d.target_positive_recall<.1,
            }
            for label,mask in categories.items():
                failure_rows.append([split.title(),setting.title(),label,int(mask.sum()),f(100*mask.mean())])
            d.groupby(['target_class','affordance'],dropna=False).agg(
                n_cases=('sample_id','size'),scene_aIoU=('scene_aIoU','mean'),target_aIoU=('target_aIoU','mean'),
                isolated_aIoU=('isolated_aIoU','mean'),target_drop=('target_minus_isolated_aIoU_pp','mean'),
                distractor_fp=('non_target_positive_rate','mean')).sort_values('scene_aIoU').to_csv(OUT/f'{setting}_{split}_category_failures.csv')
    lines += [table(['분할','모델','유형','표본 수','비율(%)'],failure_rows),'',
              '가장 낮은 점수만 고르면 단독에서도 못 찾던 사례만 모일 수 있음. '
              '따라서 정성 패널은 단독 대비 하락·주변 오탐·고정 seed 무작위 사례를 별도로 선택했음.', '',
              '[Val 정성 사례 15개](val_panels/captions.md) · [Test 정성 사례 15개](test_panels/captions.md)', '',
              '### 그림에서 직접 확인한 대표 실패', '',
              '1. **전자레인지 열기 + 헤드폰, 접촉:** 전자레인지 손잡이 GT를 놓치고 헤드폰 쪽에 점수가 나타남. '
              'Seen 단독 81.80 → 장면 내 대상 3.55, 장면 전체 0.36 aIoU임. '
              '단독에서는 풀던 질문을 장면에서 놓친 사례임. [그림](val_panels/drop_01.png)', '',
              '2. **병 감싸 잡기 + 문 + 시계, 접촉:** 정답은 병 몸통인데 Seen 예측이 문과 시계에 퍼짐. '
              '주변 물체 점의 47.05%가 score 0.5 이상임. 질문에 맞는 대상 선택 실패가 뚜렷함. '
              '[그림](val_panels/false_positive_01.png)', '',
              '3. **의자 앉기 + 쓰레기통 + 병, 접촉:** 정답 의자 좌판보다 다른 물체에 강하게 반응함. '
              'Seen 주변 오탐률 41.99%, 장면 전체 aIoU 0.06임. '
              '[그림](val_panels/false_positive_03.png)', '',
              '4. **수납장 열기 + 책상 + 의자, 가까움:** 수납장 자체에는 반응하지만 GT 손잡이 위치를 정확히 찾지 못함. '
              'Seen 단독 79.45 → 대상 0.48임. 대상 길이가 단독의 80.9%로 유지되는 사례에서도 급락했으므로, '
              '모든 실패를 심한 축소 하나로 설명할 수는 없음. 위치와 주변 물체 효과를 분리한 진단이 필요함. '
              '[그림](val_panels/drop_03.png)', '',
              '5. **모자 착용 + 가위, 접촉:** 무작위 사례 중 하나로 Seen 단독 3.17 → 장면 전체 8.36임. '
              '전체 평균은 하락하지만 모든 사례가 하락하지는 않음. 이런 예외도 함께 보존했음. '
              '[그림](val_panels/random_02.png)', '',
              '## 4. 크기와 주변 물체 영향 분리', '',
              'Val의 58개 종류–기능 조합에서 성능을 보지 않고 1개씩 선정한 58쌍·50형상, '
              '348개 장면–질문 표본을 사용함. 전체 Val 성능으로 해석하지 않음.', '',
              '- A: 원래 단독 입력.',
              '- B: 장면에서의 크기로 줄인 뒤 중심을 원점에 둔 단독 입력.',
              '- C: 장면에서의 크기와 위치를 그대로 유지한 단독 입력.',
              '- D: 전체 장면 입력에서 대상 2,048점만 채점.', '',
              'B/C는 vision과 positional encoding 양쪽에서 재정규화를 우회하고 단독 특징을 새로 계산했음. '
              'A→B는 크기 변화 진단, C→D는 대상 좌표가 같은 상태에서 주변 점을 더한 진단임. '
              'C→D에는 전체 점 수 증가도 포함됨.', '',
              table(['모델','A 단독','B 크기 유지','C 크기·위치 유지','D 장면 내 대상','B−A(%p)','D−C(%p)'],[
                  [s.title()]+[f(summaries[(s,'diagnostic_controls')]['all'][k]) for k in (
                      'isolated_aIoU','centered_aIoU','matched_aIoU','target_aIoU',
                      'centered_minus_isolated_aIoU_pp','target_minus_matched_aIoU_pp')]
                  for s in ('seen','unseen')]), '',
              '**이 진단 표본에서는 크기 축소와 주변 물체 추가가 모두 영향을 줌.** '
              'Seen의 A→B는 −5.31%p, C→D는 −9.84%p이고, Unseen은 각각 −3.62%p, −7.89%p임. '
              '대상의 크기·위치를 그대로 둔 C→D에서도 하락하므로 축소만으로 설명할 수 없음. '
              '다만 C→D는 주변 점의 존재와 전체 점 수 증가를 함께 바꾸며, PartField와 cross-attention 중 어디가 원인인지는 이 실험만으로 분리되지 않음.', '',
              '정성 대조는 모든 열의 좌표 축 배율을 같게 고정했음. B/C의 물체를 보기 좋게 다시 확대하지 않았으므로 실제 크기 차이를 볼 수 있음.', '',
              '![크기 영향 대표 대조](controls_case_01.png)', '',
              '![주변 물체 영향 대표 대조](controls_case_02.png)', '',
              '![크기 변화에 상대적으로 안정적인 대조](controls_case_03.png)', '',
              '## 5. 물체 순서를 바꾸면?', '',
              '위와 같은 58개 종류–기능 표본에서 2물체 2순서·3물체 6순서를 모두 평가했음. '
              '총 1,392개 장면–질문 표본임. 동일 형상·질문·물체 수·간격에서 순서만 달라지는 경우를 묶음. '
              '순서에 따라 대상 위치, 접촉 부위, 전체 정규화 배율이 함께 바뀔 수 있어 순수 위치 효과는 아님.', '']
    orderrows=[]
    for setting in ('seen','unseen'):
        d=frames[(setting,'diagnostic_orders')]
        grouped=d.groupby(['source_annotation_index','n_objects','gap_key']).scene_aIoU
        ranges=grouped.max()-grouped.min()
        orderrows.append([setting.title(),len(ranges),f(ranges.mean()),f(ranges.median()),f(ranges.max())])
        ranges.rename('aIoU_range_pp').to_csv(OUT/f'{setting}_order_ranges.csv')
    lines += [table(['모델','동일 조건 묶음 수','순서별 max−min 평균(%p)','중앙값(%p)','최대(%p)'],orderrows), '',
              '![2물체 순서 비교](orders_n2.png)', '',
              '![3물체 순서 비교](orders_n3.png)', '',
              '## 6. 데이터와 해석상의 한계', '',
              '- 합성 점군임. 실제 장면 스캔의 가림·중력·충돌·바닥·센서 노이즈는 구현하지 않았음. 접촉은 관측 표면점 기준이며 mesh 접촉 보장은 아님.',
              '- 같은 종류를 중복하지 않고 모호할 수 있는 조합을 제외한 기본셋이므로 모든 실제 장면을 대표하지 않음.',
              '- **mug/wrap_grasp의 원문 Question0은 감싸잡기가 아니라 물 붓기를 질문함.** 원문을 유지했으므로 이 조합의 오류를 모델 문제로만 해석하면 안 됨. Val36/Test72 장면–질문 표본에 해당함.',
              '- knife/cut·trashcan/pour는 원문 문장 끝이 잘려 있고, storagefurniture/contain에는 불필요한 문장 조각이 남아 있음. 새로 만든 질문 오류가 아니라 배포 원문의 상태임.',
              '- 모든 평가 표본에는 GT≥0.5 양성점이 있음. 원본 train의 양성점이 없는 3개 annotation은 삭제하지 않고 보존했음.',
              '- Seen/Unseen 각 1개 checkpoint 결과임. seed 반복에 따른 불확실성이나 다른 배치 규칙으로의 일반화는 아직 검증하지 않았음.',
              '- GT 경계는 채점과 단독 진단에만 사용했음. C는 대상 물체를 알고 남긴 진단용 대조군이므로 제안 방법 성능으로 제시하지 않음.', '',
              '## 7. 재현 검증·저장·소요 시간', '',
              '원본 LASO 7개 파일과 두 checkpoint의 SHA256 복사 검증을 마쳤음. '
              '생성 manifest에는 원본 hash·seed·물체 ID·변환·질문·GT 참조를 기록했음. '
              '모든 geometry의 분리 평면·간격 기준점과 모든 질문/GT 참조를 검사하고, 분할별 표본에는 실제 float32 좌표의 KD-tree 최소 거리도 확인했음.', '',
              '원본 단일 평가(batch32)와 이번 단독 재평가(geometry batch1, 질문 특징 재사용) 비교:', '',
              table(['분할','모델','기존 단일 aIoU','이번 단독 aIoU','차이(%p)'], [
                  [split.title(),s.title(),f(ref,4),f(summaries[(s,split)]['all']['unique_isolated_aIoU'],4),
                   f(summaries[(s,split)]['all']['unique_isolated_aIoU']-ref,4)]
                  for s,split,ref in [('seen','val',22.2306266886),('seen','test',21.0454885493),
                                     ('unseen','val',19.0402117709),('unseen','test',18.2382269440)]]), '',
              'BF16 연산의 batch 구성 차이로 미세한 수치 차이가 가능함. 원문·원본 GT·checkpoint는 동일함.', '',
              table(['모델','분할','시작부터 완료까지(분)','GPU 최대 할당 메모리(GiB)'], [
                  [s.title(),split,f(wall_minutes(results[(s,split)])),f(results[(s,split)]['peak_gpu_memory_gib'])]
                  for s in ('seen','unseen') for split in ('val','test','diagnostic_controls','diagnostic_orders')]), '',
              'Test 평가 중 프로세스가 한 차례 종료되어 완료된 geometry 기록부터 재개했음. '
              '위 시간은 재개 대기까지 포함한 시작–완료 시각 차이임. 원본 지표·예측의 중복 집계 없이 총 표본 수를 검증했음.', '',
              '과거 캐시 205.56GiB를 SHA256 검증 후 4T로 이전하고 기존 경로는 링크로 유지했음. '
              '주 디스크는 98%에서 87%로 내려갔고 정리 직후 약241GB 여유를 확보했음. '
              '새 합성 데이터·예측·보고서는 모두 `/4T/data/affordance` 아래에 저장함.', '',
              f'- [데이터 규칙과 검증 기록]({DATA}/README.md)',
              f'- [평가 원본 결과 폴더]({RUN})',
              f'- [캐시 이전 검증 영수증]({BASE}/storage_audit/migration_20261208.json)', '',
              '## 8. 다음 실험을 고르는 순서', '',
              '먼저 Val의 A/B/C/D 결과와 정성 사례를 함께 보고, 크기 변화에 약한지·대상 선택에 약한지·기능 부위 위치에 약한지 가설을 하나 정하는 것이 좋음. '
              '이후 미세조정된 PartField를 고정한 채, 기존 Espresso 구조를 같은 합성 데이터로 추가 학습하는 대조군부터 만들고 새 메서드를 같은 학습 예산으로 비교하면 됨. '
              '원본 단일 모델과 비교한 상승만으로 구조 개선의 효과라고 주장하지 않도록, 데이터 추가 학습 효과를 분리해야 함.', '']
    (OUT/'baseline_failure_report.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,split in zip(axes,('val','test')):
        for offset,setting,color in [(-.19,'seen','#2865a8'),(.19,'unseen','#c46a27')]:
            summary=summaries[(setting,split)]
            values=[summary['all']['unique_isolated_aIoU']] + [
                next(r for r in summary['by_n_objects'] if r['n_objects']==n)['scene_aIoU'] for n in (2,3)]
            bars=ax.bar(np.arange(3)+offset,values,width=.36,label=setting.title(),color=color)
            ax.bar_label(bars,labels=[f(v) for v in values],padding=3,fontsize=9)
        ax.set_xticks(range(3),['단독 원본','2물체 장면','3물체 장면'])
        ax.set_ylabel('aIoU (%)');ax.set_title(split.title());ax.legend()
        ax.set_ylim(0,max(ax.get_ylim()[1]*1.2,25));ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/'summary_object_count.png',dpi=160);plt.close(fig)
    print(OUT/'baseline_failure_report.md')


if __name__=='__main__':
    report()

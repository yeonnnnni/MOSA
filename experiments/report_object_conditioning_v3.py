"""대상 조건화 queue의 학습/Val/Test 진행을 CPU에서 집계한다."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, content):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def report(root):
    plan = read(root/'plan.json')
    jobs = plan.get('jobs', [])
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')
    lines = ['# 대상 물체 조건화 진행', '', f'갱신: {stamp}', '',
             'GPU 0/1/2만 허용. PartField 고정, 같은 단일 LASO baseline에서 12epoch. seed42 한 번.',
             '새 모델의 Test는 모든 학습과 Val 기준 loss 비중 선택이 끝난 뒤에만 실행한다.', '',
             '| 조건 | 설정 | 학습 상태 | 진행 epoch | 최상 epoch | Quick Val aIoU | 전체 Val aIoU | Test aIoU | 대상 IoU(Test) |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    rows = []
    def number(value):
        return f'{value:.3f}' if isinstance(value, (int, float)) else '—'
    for job in [j for j in jobs if j['phase']=='train']:
        folder = root/job['id']
        status = read(folder/'status.json')
        result = read(folder/'results.json')
        test = read(root/'test'/job['id']/'results.json')
        latest = status.get('latest_validation', {})
        row = dict(condition=job['id'], setting=job['setting'], status=job['status'],
                   epoch=result.get('epochs_completed',status.get('epoch',0)),
                   best_epoch=result.get('best_epoch',status.get('best_epoch')),
                   quick_val=result.get('best_quick_val_aIoU',status.get('best_val_aIoU')),
                   full_val=result.get('final_full_validation',{}).get('overall',{}).get('aIoU'),
                   test=test.get('overall',{}).get('aIoU') if test.get('finished') else None,
                   object_iou=test.get('object_metrics',{}).get('IoU') if test.get('finished') else None,
                   object_val_iou=latest.get('object_metrics',{}).get('IoU'),
                   elapsed_seconds=result.get('elapsed_seconds',status.get('elapsed_seconds')),
                   peak_cuda_gib=result.get('peak_cuda_gib',status.get('peak_cuda_gib')))
        rows.append(row)
        state={'pending':'대기','running':'진행','done':'완료','failed':'오류'}.get(job['status'],job['status'])
        lines.append('| '+' | '.join([job['id'].removesuffix('_'+job['setting']),job['setting'],state,
                       number(row['epoch']),number(row['best_epoch']),number(row['quick_val']),
                       number(row['full_val']),number(row['test']),number(row['object_iou'])])+' |')
    choice=read(root/'method_selection.json')
    lines += ['', '## 방법 선택', '',
              f"Seen Val 선택 loss 비중: {choice.get('object_weight', '아직 선택하지 않음')}",
              '사전 지정 주 구성은 λ=1이며 비중 선택 결과와 별도로 유지한다.', '', '## 실행 상태', '']
    for gpu in (0,1,2):
        worker=read(root/f'gpu{gpu}_worker.json')
        if worker:
            active=next((j for j in jobs if j.get('gpu')==gpu and j['status']=='running'),None)
            lines.append(f"- GPU {gpu}: {active['id'] if active else '현재 이 queue의 실행 작업 없음'}")
    lines += ['', '대상 IoU는 물체 전체 mask의 threshold0.5 진단이다. affordance aIoU와 다른 지표다.',
              '위 값은 같은 Test의 기존 C/E와 비교해야 하며, Val과 Test를 서로 성능표에 섞지 않는다.', '']
    write(root/'report.md','\n'.join(lines))
    write(root/'summary.json',json.dumps(dict(at=stamp,rows=rows,method_selection=choice),ensure_ascii=False,indent=2)+'\n')
    if rows:
        stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        write(root/'results.csv',stream.getvalue())
    return bool(jobs) and all(j['status']=='done' for j in jobs) and any(j['phase']=='test' for j in jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--watch',type=int,default=0)
    args=parser.parse_args()
    while True:
        complete=report(args.root)
        if not args.watch or complete: break
        time.sleep(max(10,args.watch))

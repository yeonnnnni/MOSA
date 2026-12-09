"""A→E 기준으로 이미 선정한 30개 Test 사례를 A/B/C/D/E 7열로 확장한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'espresso'), str(ROOT / 'experiments')]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/affordance_ABCDE_panels_mpl')
import numpy as np
from experiments import render_A_E_test_panels_20261208 as original
from experiments.scene_dataset_v3 import digest

OUT = ROOT / 'doc/scene_v3_ABCDE_test_panels_20261208'
DOCUMENT = ROOT / 'doc/scene_v3_A_vs_E_test_qualitative_seen_20261208.md'
NAMES = dict(A='A(baseline)', B='B(단일)', C='C(다중)', D='D(단일+local)', E='E(다중+local)')
GROUPS = dict(high='개선폭 상위', low='개선폭 하위', random='개선폭 랜덤')


def load_sources():
    dataset, results, metrics, selections = original.sources()
    ids = np.asarray([s['sample_id'] for s in dataset.samples])
    for name, folder in [('B','B_single_none_seen_s42'), ('C','C_scene_none_seen'), ('D','D_single_full_seen_s42')]:
        path = original.RUN / folder
        result = json.loads((path/'results.json').read_text())
        assert result['finished'] and result['split']=='test' and result['n_samples']==len(ids)
        assert result['manifest_sha256']==digest(original.MANIFEST)
        assert result['metrics_sha256']==digest(path/'sample_metrics.npz')
        assert result['checkpoint_sha256']==digest(result['checkpoint'])
        with np.load(path/'sample_metrics.npz',allow_pickle=False) as saved:
            assert np.array_equal(saved['sample_ids'],ids)
            metrics[name]=saved['metrics'].copy()
        assert np.isfinite(metrics[name]).all()
        results[name]=result
    selected=selections['AE']
    assert len(set(sum(selected.values(),[])))==30
    provenance=dict(setting='seen', selected=selected,
        selection_source=str(original.OUT/'selection.json'), selection_source_sha256=digest(original.OUT/'selection.json'),
        ranking='E aIoU − A aIoU; 기존 사례와 순서 유지', manifest_sha256=digest(original.MANIFEST),
        checkpoints={k:{f:results[k][f] for f in ('checkpoint','checkpoint_sha256','selected_epoch',
                     'metrics_file','metrics_sha256')} for k in NAMES})
    OUT.mkdir(exist_ok=True)
    if (OUT/'selection.json').exists():
        assert json.loads((OUT/'selection.json').read_text())==provenance
    else:
        original.write_json(OUT/'selection.json',provenance)
    return dataset,results,metrics,selected


def infer(dataset,results,selected):
    import torch
    from experiments.evaluate_scene_v3_test import checkpoint_info,load_model
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    from experiments.train_scene_v3_ablation import CachedSamples,homogeneous_groups,loader,forward
    from espresso.metrics import sample_metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    wanted=set(sum(selected.values(),[]))
    with np.load(original.OUT/'selected_predictions.npz',allow_pickle=False) as old:
        predictions={f'{m}_{i}':old[f'{m}_{i}'].copy() for m in ('A','E') for i in wanted}
    original_audit=json.loads((original.OUT/'prediction_audit.json').read_text())
    audit=dict(models={m:dict(original_audit['models'][m],
        reused_from=str(original.OUT/'selected_predictions.npz')) for m in ('A','E')},
        selection_sha256=digest(OUT/'selection.json'),
        batch_policy='기존 전체 Test와 동일한 microbatch=32 구성·순서·BF16 추론; 선택 사례가 있는 batch만 실행',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    for name in ('B','C','D'):
        result=results[name]
        info=checkpoint_info(result['checkpoint'],'seen',result['checkpoint_sha256'])
        cache=SceneFeatureCache(Path('/4T/data/affordance/cache/scene_v3_20261208/seen/test'),dataset,
                               checkpoint_sha256=info['source_checkpoint_sha256'])
        local=info['variant']!='none'
        neighbors=(LocalNeighborCache(Path('/4T/data/affordance/cache/scene_v3_neighbors_20261208/test'),
                   dataset,mode='nearest',view='scene') if local else None)
        data=CachedSamples(dataset,cache,dataset.samples,neighbor_cache=neighbors,
                           neighbor_mode='nearest' if local else None,neighbor_seed=42)
        batches=[b for b in homogeneous_groups(dataset.samples,32) if wanted.intersection(b)]
        model=load_model(info)
        with np.load(result['metrics_file'],allow_pickle=False) as saved:
            stored=saved['metrics'].copy()
        errors=[]
        with torch.inference_mode():
            for b,batch in enumerate(loader(data,batches,argparse.Namespace(microbatch=32,workers=2,seed=42))):
                logits,gt=forward(model,batch)
                pred=logits.sigmoid().float().cpu().numpy()
                truth=gt.cpu().numpy()
                for j,i in enumerate(batch['indices']):
                    if int(i) in wanted:
                        predictions[f'{name}_{i}']=pred[j].copy()
                        errors.append(np.abs(np.asarray(sample_metrics(pred[j],truth[j]))-stored[i]))
                if b%10==0: print(f'{name}: {b+1}/{len(batches)} batch',flush=True)
        maximum=np.max(errors,axis=0)
        if maximum[0]>1e-8: raise RuntimeError(f'{name}: 저장된 Test aIoU와 다름 {maximum.tolist()}')
        audit['models'][name]=dict(n_selected=len(wanted),n_replayed_batches=len(batches),
            max_abs_metric_difference_raw=maximum.tolist(),metric_order=['aIoU','AUC','SIM','MAE'])
        del model,data,cache,neighbors
        gc.collect()
        torch.cuda.empty_cache()
    assert len(predictions)==150
    assert all(np.array_equal(predictions[f'A_{i}'],predictions[f'B_{i}']) for i in wanted)
    audit['A_B_selected_predictions_identical']=True
    np.savez_compressed(OUT/'selected_predictions.npz',**predictions)
    original.write_json(OUT/'prediction_audit.json',audit)
    print('A~E 선택 사례 예측 준비 및 Test aIoU 일치 확인 완료',flush=True)


def render(dataset,results,metrics,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize,to_rgb
    from matplotlib.cm import ScalarMappable
    from experiments.render_scene_rule_preview import font,basis,normals,CMAP,PALETTE,INK,SUB
    from experiments.render_scene_v3_failure_panels import CLASS_KO,AFF_KO,GAP_KO,QUERY_KO,QUESTION_NOTES
    font()
    predictions=np.load(OUT/'selected_predictions.npz',allow_pickle=False)
    audit=json.loads((OUT/'prediction_audit.json').read_text())
    assert audit['selection_sha256']==digest(OUT/'selection.json')
    delta=(metrics['E'][:,0]-metrics['A'][:,0])*100
    local_delta=(metrics['E'][:,0]-metrics['C'][:,0])*100
    columns=['물체 형태','GT']+list(NAMES.values())
    views=[('앞쪽 시점',(.28,.35,.89)),('반대쪽 시점',(-.28,.35,-.89))]
    all_cases={}

    for i in sum(selected.values(),[]):
        item=dataset.sample(i)
        key=(item['target_class'],item['affordance'])
        xyz=item['normalized_xyz']; ns=normals(xyz,item['object_index'])
        tones=np.asarray([to_rgb(PALETTE[int(j)]) for j in item['object_index']])
        prep=[]
        for _,direction in views:
            view,right,up=basis(direction)
            xy=xyz@np.stack([right,up],axis=1)
            order=np.argsort(xyz@view,kind='stable')
            facing=np.where((ns@view)[:,None]<0,-ns,ns)
            light=.72*view+.6*up-.34*right;light/=np.linalg.norm(light)
            colors=tones*(.68+.32*np.clip(facing@light,0,1))[:,None]
            span=np.maximum(np.ptp(xy,axis=0),.2); center=(xy.min(0)+xy.max(0))/2
            prep.append(dict(xy=xy,order=order,colors=colors,
                limits=[(center[d]-span[d]*.55,center[d]+span[d]*.55) for d in (0,1)]))
        pred={m:predictions[f'{m}_{i}'] for m in NAMES}
        assert all(v.shape==item['gt'].shape and np.isfinite(v).all() for v in pred.values())
        all_cases[i]=dict(index=i,item=item,prepared=prep,pred=pred,
            diagnostics={m:original.diagnostics(pred[m],item) for m in NAMES},
            en=item['query_en'],ko=QUERY_KO[key],note=QUESTION_NOTES.get(key))

    def order_label(c):
        item=c['item']
        return ' → '.join(CLASS_KO[o['cls']]+(' [대상]' if j==item['target_slot'] else '')
                          for j,o in enumerate(item['objects']))

    def draw(ax,prep,heatmap,size=6):
        colors=prep['colors'] if heatmap is None else CMAP(np.clip(heatmap,0,1))[:,:3]
        ix=prep['order']
        ax.scatter(*prep['xy'][ix].T,c=colors[ix],s=size,linewidths=0,rasterized=True)
        ax.set(xlim=prep['limits'][0],ylim=prep['limits'][1],aspect='equal')
        ax.set_axis_off()

    def individual(c,group,ordinal):
        i,item=c['index'],c['item']
        fig=plt.figure(figsize=(31.5,10),facecolor='white')
        fig.text(.023,.975,f"{GROUPS[group]} {ordinal:02d} · {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]} · E−A {delta[i]:+.3f}%p",
                 fontsize=24,weight='bold',color=INK,va='top')
        fig.text(.023,.928,f"Seen Test · index {i} · {item['n_objects']}개 물체 · {len(item['gt']):,}점 · {GAP_KO[item['gap_key']]} ({item['gap_ratio']:g}D) · 앞쪽 배치: "+order_label(c),fontsize=13,color=SUB)
        fig.text(.023,.889,textwrap.fill(c['en'],220),fontsize=13,color=SUB,va='top')
        fig.text(.023,.831,textwrap.fill(c['ko'],150),fontsize=14,color=INK,va='top')
        maps=[None,item['gt']]+[c['pred'][m] for m in NAMES]
        for j,(label,heatmap) in enumerate(zip(columns,maps)):
            left=.025+j*.138
            fig.text(left+.0645,.763,label,fontsize=17,weight='bold',ha='center',color=INK)
            if j>=2:
                m=list(NAMES)[j-2]
                subtitle=f"aIoU {100*metrics[m][i,0]:.3f}%"
            elif j==1: subtitle=f"0~1 연속 GT · GT≥0.5: {c['diagnostics']['A']['positive']}점"
            else: subtitle='물체마다 다른 색상'
            fig.text(left+.0645,.731,subtitle,fontsize=12,ha='center',color=SUB)
            for r in (0,1):
                ax=fig.add_axes([left,.480-r*.247,.129,.228])
                draw(ax,c['prepared'][r],heatmap,size=6.2)
        for r in (0,1):
            fig.text(.010,.594-r*.247,views[r][0],fontsize=10,rotation=90,va='center',color=SUB)
        for j,m in enumerate(NAMES,2):
            d=c['diagnostics'][m]; x=.025+j*.138+.0645
            fig.text(x,.210,f"맞춤 {d['tp']} · 놓침 {d['fn']} · 오탐 {d['fp']}",ha='center',fontsize=10.5,color=INK)
            fig.text(x,.185,f"다른 물체 오탐 {d['distractor_fp']}",ha='center',fontsize=10.5,color=SUB)
        for j,o in enumerate(item['objects']):
            fig.text(.023+j*.115,.157,'● '+CLASS_KO[o['cls']]+(' [대상]' if j==item['target_slot'] else ''),color=PALETTE[j],fontsize=11)
        fig.text(.023,.119,'선정 기준은 E−A 유지 · B는 Val에서 epoch 0이 선택되어 A와 동일함 · 진단 수치는 GT/예측 ≥0.5 기준',fontsize=11.5,color=SUB)
        cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=CMAP),
            cax=fig.add_axes([.72,.125,.25,.012]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
        cb.ax.tick_params(labelsize=9)
        fig.text(.72,.084,'GT·모든 모델 공통: 회색 0 → 빨강 1',fontsize=11,color=SUB)
        note=c['note'] or '같은 점군·시점·색 범위로 비교함. 모든 점을 표시하며 사례별 min-max 색상 정규화를 하지 않음.'
        fig.text(.023,.065,textwrap.fill(note,200),fontsize=11,color=SUB,va='top')
        path=OUT/f'ABCDE_{group}_{ordinal:02d}.png'
        fig.savefig(path,dpi=150,facecolor='white');plt.close(fig)
        return path

    def overview(cases,group):
        fig=plt.figure(figsize=(31.5,41),facecolor='white')
        fig.text(.023,.990,f'{GROUPS[group]} 10개 · A / B / C / D / E · Seen Test',fontsize=25,weight='bold',color=INK,va='top')
        fig.text(.023,.977,'기존 E−A 순위·랜덤 사례 유지 · 영어 아래 한국어 · GT·예측은 회색 0 → 빨강 1 · B는 epoch 0 선택으로 A와 동일',fontsize=12,color=SUB)
        for r,c in enumerate(cases):
            top=.961-r*.093;i=c['index'];item=c['item']
            fig.text(.023,top,f"{r+1:02d}. E−A {delta[i]:+.3f}%p · {item['n_objects']}물체 · {GAP_KO[item['gap_key']]} · index {i} · "+order_label(c),fontsize=13,weight='bold',color=INK,va='top')
            fig.text(.023,top-.008,textwrap.fill(c['en'],250),fontsize=10,color=SUB,va='top')
            fig.text(.023,top-.019,textwrap.fill(c['ko'],160),fontsize=11,color=INK,va='top')
            maps=[None,item['gt']]+[c['pred'][m] for m in NAMES]
            for j,(label,heatmap) in enumerate(zip(columns,maps)):
                left=.025+j*.138
                if j>=2: label+=f" · {100*metrics[list(NAMES)[j-2]][i,0]:.3f}%"
                fig.text(left+.0645,top-.033,label,fontsize=11,ha='center',color=INK)
                ax=fig.add_axes([left,top-.085,.129,.047])
                draw(ax,c['prepared'][0],heatmap,size=3.4)
        path=OUT/f'ABCDE_{group}_overview.jpg'
        fig.savefig(path,dpi=125,facecolor='white',pil_kwargs={'quality':93});plt.close(fig)
        return path

    lines=['# A / B / C / D / E · 합성 다중 물체 Test 정량·정성 비교','',
        '**기존 A→E 개선폭 기준으로 선정한 상위 10개·하위 10개·랜덤 10개를 그대로 유지하고, 같은 사례를 A~E 모두로 비교한다. Seen 전체 Test 14,496개에서 고른 30개다.**','',
        '패널은 왼쪽부터 **물체 형태 / GT / A(baseline) / B(단일) / C(다중) / D(단일+local) / E(다중+local)** 순서다. 개별 패널은 앞쪽·반대쪽 두 시점을 제공한다. 가로로 넓으므로 이미지를 열어 확대하면 각 모델의 작은 예측 부위를 볼 수 있다.','',
        '## 모델 조건','',
        '| 표시 | A 이후 추가 학습 데이터 | local | Val로 선택한 epoch |','|---|---|---|---:|',
        f"| {NAMES['A']} | 추가 학습 없음 | 없음 | 원래 단일 학습 {results['A']['selected_epoch']} |",
        f"| {NAMES['B']} | 단일 물체 | 없음 | {results['B']['selected_epoch']} |",
        f"| {NAMES['C']} | 다중 물체 | 없음 | {results['C']['selected_epoch']} |",
        f"| {NAMES['D']} | 단일 물체 | 있음 | {results['D']['selected_epoch']} |",
        f"| {NAMES['E']} | 다중 물체 | 있음 | {results['E']['selected_epoch']} |",'',
        'A는 LASO 단일 물체로 PartField까지 미세조정한 Espresso-3D 재구현 baseline이다. B~E는 같은 A checkpoint에서 출발하며 PartField는 고정한다. 단일/다중은 **추가 학습 데이터**의 구분이며, 여기서는 다섯 모델 모두 같은 다중 물체 Test 장면 전체를 입력받는다. 물체를 따로 분리해 추론하지 않는다.','',
        '**Seen B는 단일 물체 추가 학습을 진행했지만, Val에서 가장 좋은 checkpoint로 추가 학습 전 epoch 0이 선택됐다. 따라서 이 문서의 B는 A와 예측·정량 결과가 동일하다. 이미지를 잘못 복사한 것이 아니다.**','',
        'D/E의 local은 가까운 8개·24개 점을 이용하는 full 조건이다. 과거 회전·크기 증강을 넣었던 local_aug와 구분한다. **A→E에는 다중 물체 추가 학습과 local의 효과가 함께 포함되며, 같은 다중 물체 학습에서 local 추가의 효과는 C→E를 비교한다.**','',
        '## 전체 Test 정량 결과','',
        '| 모델 | aIoU ↑ | AUC ↑ | SIM ↑ | MAE ↓ |','|---|---:|---:|---:|---:|']
    for m in NAMES:
        v=results[m]['overall']
        lines.append(f"| {NAMES[m]} | {v['aIoU']:.4f}% | {v['AUC']:.3f}% | {v['SIM']:.3f}% | {v['MAE']:.5f} |")
    lines += ['',f"전체 aIoU 차이: **E−A {delta.mean():+.4f}%p**, **E−C {local_delta.mean():+.4f}%p**.",
        '',f"E−A 기준으로 개선 {(delta>0).sum():,}개, 하락 {(delta<0).sum():,}개, 동일 {(delta==0).sum():,}개다. 변화량 중앙값은 {np.median(delta):+.4f}%p다. 아래 30개는 극단·랜덤 사례이므로 그 평균을 전체 성능으로 쓰지 않는다.",'',
        '| 물체 수·간격 | 사례 수 | A | B | C | D | E |','|---|---:|---:|---:|---:|---:|---:|']
    for n in (2,3):
        for gap in ('touch','close','moderate'):
            key=f'n{n}_{gap}'
            lines.append(f"| {n}개 · {GAP_KO[gap]} | {results['A']['by_n_objects_gap'][key]['n']:,} | "+
                ' | '.join(f"{results[m]['by_n_objects_gap'][key]['aIoU']:.3f}%" for m in NAMES)+' |')
    lines += ['', '## 선정과 그림을 읽는 방법','',
        '- 순위는 같은 sample_id의 **E aIoU − A aIoU** 기준이다. 이번 수정으로 사례를 다시 뽑지 않았다. B/C/D의 상·하위 사례를 뜻하지 않는다.',
        '- 동점은 Test manifest index 오름차순이다. 상위·하위 20개를 제외한 나머지에서 NumPy seed `20261208`로 랜덤 10개를 비복원 추출했다. 30개 sample_id는 서로 다르며, 같은 형상의 다른 간격·배치·질문은 제외하지 않았다.',
        '- 모든 모델은 같은 장면 전체와 LASO Question0를 입력받는다. 물체당 2,048점을 유지하여 2물체는 4,096점, 3물체는 6,144점이다. 장면 최장 변을 1.8로 정규화한다. 물체 ID는 첫 열의 색과 오탐 분석에만 사용한다.',
        '- aIoU는 GT≥0.5에 대해 예측 임계값 0~1의 20개에서 구한 장면 전체 IoU 평균이다. 다른 물체에 생긴 오탐도 반영한다.',
        '- GT는 원본 0~1 연속값이다. 모든 점을 회색 0 → 빨강 1로 표시하며, 모델·사례마다 색 범위를 재조정하거나 낮은 점수의 점을 숨기지 않는다.',
        '- 맞춤·놓침·오탐 진단에만 GT와 예측의 0.5 임계값을 적용한다. 연속 heatmap과 aIoU는 그대로 유지한다.',
        '- 원문 영어 질문 바로 아래에 한국어 번역을 적었다. 원문 잘림·기능 불일치 등의 주석도 유지했다.',
        '- 모든 checkpoint는 Val에서 이미 선택한 것으로 고정했다. Test로 다시 선택하지 않았다. 선택 사례는 원래 Test batch 구성·cache·BF16 추론으로 검증했다.','',
        '## 30개 목록','',
        '| 그룹 | 번호 | index | 대상 / 기능 | A | B | C | D | E | E−A |','|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for group in GROUPS:
        for ordinal,i in enumerate(selected[group],1):
            item=all_cases[i]['item']
            lines.append(f"| {GROUPS[group]} | {ordinal:02d} | {i} | {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]} | "+
                ' | '.join(f'{100*metrics[m][i,0]:.4f}%' for m in NAMES)+f' | {delta[i]:+.4f}%p |')
    records=[]
    for group in GROUPS:
        cases=[all_cases[i] for i in selected[group]]
        path=overview(cases,group)
        lines += ['',f'## {GROUPS[group]} 10개','',f'![{GROUPS[group]} A~E 한눈에 보기](./{path.relative_to(DOCUMENT.parent)})','']
        for ordinal,c in enumerate(cases,1):
            i,item=c['index'],c['item'];path=individual(c,group,ordinal)
            lines += [f"### {GROUPS[group]} {ordinal:02d} · {CLASS_KO[item['target_class']]} / {AFF_KO[item['affordance']]}",'',
                c['en'],'',c['ko'],'',f"Test index `{i}` · sample_id `{item['sample_id']}` · 앞쪽 배치: {order_label(c)}",'',
                f'![{GROUPS[group]} {ordinal:02d} A~E 비교](./{path.relative_to(DOCUMENT.parent)})','',
                '| 모델 | aIoU | AUC | SIM | MAE |','|---|---:|---:|---:|---:|']
            for m in NAMES:
                v=metrics[m][i]
                lines.append(f'| {NAMES[m]} | {100*v[0]:.4f}% | {100*v[1]:.3f}% | {100*v[2]:.3f}% | {v[3]:.5f} |')
            lines += ['',f'**E−A {delta[i]:+.4f}%p · E−C {local_delta[i]:+.4f}%p.**','',
                '| 모델 | GT≥0.5 | 맞춘 GT | 놓친 GT | 정답 밖 오탐 | 그중 다른 물체 오탐 |','|---|---:|---:|---:|---:|---:|']
            for m in NAMES:
                d=c['diagnostics'][m]
                lines.append(f"| {NAMES[m]} | {d['positive']} | {d['tp']} | {d['fn']} | {d['fp']} | {d['distractor_fp']} |")
            d=c['diagnostics']['A']
            lines += ['',f"GT가 0보다 큰 점은 {d['soft_nonzero']}개, GT≥0.5인 점은 {d['positive']}개다.",'']
            if d['positive']<=10: lines += ['평가 양성 영역이 매우 작으므로 작은 위치 차이와 낮은 예측 점수의 영향도 함께 봐야 한다.','']
            if c['note']: lines += ['원문 주석: '+c['note'],'']
            records.append(dict(group=group,ordinal=ordinal,index=i,sample_id=item['sample_id'],
                metrics={m:metrics[m][i].tolist() for m in NAMES},metric_order=['aIoU','AUC','SIM','MAE'],
                metric_units='raw 0~1',diagnostics=c['diagnostics'],image=str(path)))
        print(f'{group}: 7열 패널 10개 완료',flush=True)
    lines += ['## 재현·출처','',f'- Test manifest: `{original.MANIFEST}`',
        f'- 전체 Test 결과: `{original.RUN}`',
        f'- [선정 사례·checkpoint 기록](./{OUT.relative_to(DOCUMENT.parent)}/selection.json)',
        f'- [선택 사례 예측 검증](./{OUT.relative_to(DOCUMENT.parent)}/prediction_audit.json)',
        f'- [30개 사례의 전체 지표와 진단](./{OUT.relative_to(DOCUMENT.parent)}/cases.json)','',
        '기존 A→E 30개의 sample_id·그룹·순서를 유지했다. Test 사례는 결과 분석용이며, 이 사례를 보고 방법을 수정한 뒤 같은 Test를 완전히 새로운 최종 검증으로 해석하지 않는다.','']
    original.write_json(OUT/'cases.json',records)
    temp=DOCUMENT.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines))
    temp.replace(DOCUMENT)
    original.write_json(OUT/'complete.json',dict(finished=True,panels=30,overviews=3,columns=columns,
        document=str(DOCUMENT),finished_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['infer','render','all'],default='all')
    args=parser.parse_args()
    dataset,results,metrics,selected=load_sources()
    if args.phase in ('infer','all'): infer(dataset,results,selected)
    if args.phase in ('render','all'): render(dataset,results,metrics,selected)

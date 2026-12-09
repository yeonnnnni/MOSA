"""물체 공간 순서에 대한 E의 민감도가 큰 세 사례를 C/E paired 패널로 만든다.

선정은 탐색적 정성 분석이며 모델 선택이나 대표 성능 추정에 사용하지 않는다.
원본 point cloud는 복사하지 않고 예측 점수·출처만 별도 run 폴더에 보관한다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'espresso'), str(ROOT/'experiments')]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/affordance_order_sensitivity_mpl')
import numpy as np
from experiments.evaluate_scene_v3_test import atomic_json, atomic_npz, digest, now

EVAL = Path('/4T/data/affordance/runs/count_layout_v4_20261208_1920/eval')
MANIFEST = Path('/4T/data/affordance/datasets/scene_count_layout_v4_20261208/test_layout.json')
CACHE = Path('/4T/data/affordance/cache/count_layout_v4_20261208')
CONTROLS = Path('/4T/data/affordance/runs/count_scale_controls_v4_20261208')
WORK = Path('/4T/data/affordance/runs/order_sensitivity_v4_20261208')
PANELS = ROOT/'doc/scene_v4_order_sensitivity_panels_20261208'
DOCUMENT = ROOT/'doc/scene_v4_order_sensitivity_20261208.md'
TRANSLATIONS = {
    ('bottle','open'): '이 병을 열려면 뚜껑의 어느 부분을 잡고 열어야 할까?',
    ('faucet','open'): '물을 끓이려고 할 때, 수도꼭지의 어느 부분을 조작해 물을 틀어야 할까?',
    ('door','pull'): '손가락으로 문을 당기려면 문의 어느 부분을 당겨야 할까?',
}


def prepare(work):
    manifest=json.loads(MANIFEST.read_text())
    samples=manifest['samples']
    ids=np.asarray([s['sample_id']for s in samples])
    assert len(ids)==3456 and len(set(ids))==3456
    results,metrics,protocols={}, {}, {}
    for setting in ('seen','unseen'):
        for model in ('C','E'):
            key=f'{model}_{setting}'
            folder=EVAL/f'{key}_layout'
            result=json.loads((folder/'results.json').read_text())
            protocol=json.loads((folder/'protocol.json').read_text())
            assert result['done'] and result['finished'] and result['full_evaluation']
            assert result['manifest_sha256']==digest(MANIFEST) and result['n_samples']==len(ids)
            assert result['metrics_sha256']==digest(folder/'sample_metrics.npz')
            with np.load(folder/'sample_metrics.npz',allow_pickle=False)as z:
                assert np.array_equal(z['sample_ids'],ids)
                metrics[key]=z['metrics'].copy()
            assert np.isfinite(metrics[key]).all()
            results[key]=result
            protocols[key]=protocol
    selected=[];used_shapes=set()
    for setting,count in (('seen',2),('unseen',1)):
        groups=defaultdict(list)
        for i,s in enumerate(samples):
            groups[(s['source_annotation_index'],s['layout'],s['gap_key'])].append(i)
        ranked=[]
        for group,indices in groups.items():
            assert len(indices)==6 and {samples[i]['permutation_index']for i in indices}==set(range(6))
            assert len({samples[i]['target_shape_id']for i in indices})==1
            assert len({samples[i]['query_en']for i in indices})==1
            orders=[sorted(o['source_id']for o in manifest['geometries'][samples[i]['geometry_id']]['objects'])for i in indices]
            assert all(order==orders[0]for order in orders)
            lo=min(indices,key=lambda i:(metrics[f'E_{setting}'][i,0],i))
            hi=min(indices,key=lambda i:(-metrics[f'E_{setting}'][i,0],i))
            spread=float(100*(metrics[f'E_{setting}'][hi,0]-metrics[f'E_{setting}'][lo,0]))
            ranked.append((spread,lo,hi,group,indices))
        chosen=0
        for rank,(spread,lo,hi,group,indices)in enumerate(sorted(ranked,key=lambda x:(-x[0],x[1])),1):
            sample=samples[lo];shape=sample['target_shape_id']
            if shape in used_shapes:continue
            used_shapes.add(shape)
            translation=TRANSLATIONS.get((sample['target_class'],sample['affordance']))
            if translation is None:raise ValueError('선정된 새 쿼리의 한국어 번역 확인 필요')
            selected.append(dict(case=len(selected)+1,setting=setting,rank_within_setting=rank,
                source_annotation_index=group[0],layout=group[1],gap_key=group[2],target_shape_id=shape,
                target_class=sample['target_class'],affordance=sample['affordance'],query_en=sample['query_en'],
                query_ko=translation,spread_pp=spread,min_index=lo,max_index=hi,
                six_orders=[dict(index=i,sample_id=samples[i]['sample_id'],permutation=samples[i]['permutation_index'],
                    target_slot=samples[i]['target_slot'],C_aIoU=float(100*metrics[f'C_{setting}'][i,0]),
                    E_aIoU=float(100*metrics[f'E_{setting}'][i,0]),
                    object_order=[o['source_id']for o in manifest['geometries'][samples[i]['geometry_id']]['objects']])
                    for i in sorted(indices,key=lambda i:samples[i]['permutation_index'])]))
            chosen+=1
            if chosen==count:break
        assert chosen==count
    selection=dict(manifest=str(MANIFEST),manifest_sha256=digest(MANIFEST),n_manifest_samples=len(samples),
        policy='같은 annotation/layout/gap의 6개 공간 순서 중 E aIoU max-min 내림차순; Seen 2/Unseen 1; 대상 형상 중복 제외',
        tie_policy='같은 score는 manifest index 오름차순',
        disclosure='탐색적으로 민감도가 큰 사례를 선정함. 대표성·E 선택·평균 개선의 근거로 사용하지 않음.',
        cases=selected,models={key:{field:r[field]for field in ('checkpoint','checkpoint_sha256','selected_epoch',
            'metrics_file','metrics_sha256','source_checkpoint_sha256')}for key,r in results.items()},
        original_microbatch={key:p['identity']['microbatch']for key,p in protocols.items()})
    work.mkdir(parents=True,exist_ok=True)
    path=work/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selection
    else:atomic_json(path,selection)
    print(json.dumps(dict(prepared=True,cases=[{k:c[k]for k in ('case','setting','spread_pp','min_index','max_index')}for c in selected]),ensure_ascii=False),flush=True)
    return manifest,selection,results,metrics


def controls_finished():
    state=json.loads((CONTROLS/'state.json').read_text())
    if not state.get('done') or any(state['jobs'][s]['status']!='done'for s in ('seen','unseen')):
        raise RuntimeError('GPU2 controls 완료 전이므로 추론하지 않음')
    for setting in ('seen','unseen'):
        r=json.loads((CONTROLS/setting/'results.json').read_text())
        if not r.get('done')or not r.get('finished'):raise RuntimeError('controls 결과 미완료')
        path=Path(r.get('metrics_file',str(CONTROLS/setting/'sample_metrics.npz')))
        if not path.exists():
            candidates=list((CONTROLS/setting).glob('*.npz'))
            if len(candidates)!=1:raise RuntimeError('controls metric 파일 확인 필요')
            path=candidates[0]
        if digest(path)!=r['metrics_sha256']:raise RuntimeError('controls metric SHA 변경')
    return digest(CONTROLS/'state.json')


def infer(args,selection,results,metrics):
    if not args.gpu_approved:raise RuntimeError('root의 GPU 실행 승인 후 --gpu-approved를 지정해야 함')
    controls_sha=controls_finished()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise RuntimeError('이 소규모 추론은 GPU2만 허용함')
    import torch
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.cache_count_layout_v4 import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    from experiments.evaluate_count_layout_v4 import checkpoint_info,load_model,cache_marker_hashes
    from experiments.train_scene_v3_ablation import CachedSamples,homogeneous_groups,loader,forward
    from espresso.metrics import sample_metrics
    assert torch.cuda.is_available()and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    source=SceneDatasetV3(MANIFEST)
    predictions={};audit=dict(started_at=now(),models={},selection_sha256=digest(args.work/'selection.json'),
        controls_complete_state_sha256=controls_sha,gpu=2,
        replay_policy='원래 전체 layout Test microbatch=12와 동일한 batch만 재생; 선택된 6개 표본 점수만 저장',
        ground_truth_policy='GT/object index는 채점·렌더링에만 사용; 모델 입력에 포함하지 않음')
    for setting in ('seen','unseen'):
        wanted={c[k]for c in selection['cases']if c['setting']==setting for k in ('min_index','max_index')}
        for model_name in ('C','E'):
            key=f'{model_name}_{setting}';result=results[key]
            info=checkpoint_info(result['checkpoint'],setting,result['checkpoint_sha256'])
            cache=SceneFeatureCache(CACHE/setting/'test_layout',source,checkpoint_sha256=info['source_checkpoint_sha256'])
            markers=cache_marker_hashes(cache)
            neighbors=LocalNeighborCache(CACHE/'neighbors/test_layout',source,mode='nearest',view='scene')if model_name=='E'else None
            data=CachedSamples(source,cache,source.samples,neighbor_cache=neighbors,
                               neighbor_mode='nearest'if model_name=='E'else None,neighbor_seed=42)
            batchsize=selection['original_microbatch'][key]
            batches=[b for b in homogeneous_groups(source.samples,batchsize)if wanted.intersection(b)]
            model=load_model(info);errors=[];count=0
            with torch.inference_mode():
                for batch in loader(data,batches,argparse.Namespace(microbatch=batchsize,workers=2,seed=42)):
                    assert batch['sample_ids']==[source.samples[i]['sample_id']for i in batch['indices']]
                    logits,target=forward(model,batch)
                    pred=logits.sigmoid().float().cpu().numpy();truth=target.cpu().numpy()
                    assert np.isfinite(pred).all()
                    for j,i in enumerate(batch['indices']):
                        if int(i)in wanted:
                            predictions[f'{key}_{i}']=pred[j].copy()
                            errors.append(np.abs(np.asarray(sample_metrics(pred[j],truth[j]))-metrics[key][i]))
                            count+=1
            maximum=np.max(errors,axis=0)
            if maximum[0]>1e-8:raise RuntimeError(f'{key} 기존 aIoU와 재추론 불일치: {maximum}')
            assert count==len(wanted)
            assert digest(info['checkpoint'])==info['checkpoint_sha256']
            assert all(digest(path)==value for path,value in markers.items())
            audit['models'][key]=dict(selected_samples=count,replayed_batches=len(batches),
                replayed_samples=sum(map(len,batches)),max_abs_metric_difference_raw=maximum.tolist(),
                checkpoint_sha256=info['checkpoint_sha256'],stored_metric_sha256=result['metrics_sha256'])
            print(json.dumps(dict(model=key,**audit['models'][key])),flush=True)
            del model,data,cache,neighbors;gc.collect();torch.cuda.empty_cache()
    assert len(predictions)==12
    assert digest(MANIFEST)==selection['manifest_sha256']
    output=args.work/'selected_prediction_scores.npz'
    atomic_npz(output,**predictions)
    audit.update(done=True,finished_at=now(),prediction_file=str(output),prediction_sha256=digest(output))
    atomic_json(args.work/'prediction_audit.json',audit)


def render(args,selection,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from experiments.scene_dataset_v3 import SceneDatasetV3
    from experiments.render_scene_rule_preview import CMAP,INK,SUB,basis,font,normals
    from experiments.render_scene_v3_failure_panels import CLASS_KO,AFF_KO,GAP_KO
    font()
    audit=json.loads((args.work/'prediction_audit.json').read_text())
    assert audit['done']and audit['selection_sha256']==digest(args.work/'selection.json')
    assert audit['prediction_sha256']==digest(args.work/'selected_prediction_scores.npz')
    with np.load(args.work/'selected_prediction_scores.npz',allow_pickle=False)as z:
        predictions={k:z[k].copy()for k in z.files}
    source=SceneDatasetV3(MANIFEST)
    args.panels.mkdir(parents=True,exist_ok=True)
    view,right,up=basis((.65,.45,.60))
    light=.72*view+.6*up-.34*right;light/=np.linalg.norm(light)
    lines=['# E의 물체 공간 순서 민감도: paired 정성 사례','',
        '**같은 물체 3개·같은 질문·같은 GT·같은 배치 유형과 간격을 유지한 채, 물체를 놓는 공간 순서를 바꾼 비교다. point 배열의 순서만 섞은 실험이 아니다.**','',
        '동일 annotation/layout/gap의 6개 순서에서 E aIoU 최댓값−최솟값이 큰 사례를 탐색적으로 골랐다. Seen 2개와 Unseen 1개이며 대상 형상은 중복되지 않는다. 극단 사례를 의도적으로 선정했으므로 대표 성능, E 모델 선택, 보편적인 개선의 근거로 사용할 수 없다.','',
        '각 패널은 **물체 형태(회색) / GT / C / E**의 4열, **E 최저 순서 / E 최고 순서**의 2행이다. C는 다중 추가학습, E는 같은 조건에 local을 추가한 기존 고정 checkpoint다. 새 count 학습 모델은 사용하지 않았다.','',
        '영어는 LASO 원문이고 바로 아래 한국어는 이해를 돕기 위한 번역이다. 모든 heatmap은 회색 0→빨강 1의 공통 범위이며, 표본별 min-max 색상 조절은 하지 않았다. 각 사례의 두 행은 같은 시점·축 범위를 사용한다.','',
        '**주의:** 공간 순서를 바꾸면 인접 물체와 대상 위치가 바뀌며 전체 장면 정규화 배율도 달라질 수 있다. 순수한 점 순열 불변성 검사가 아니다. 화살표는 생성기의 슬롯 1→2→3 순서이며, 카메라로 투영한 그림의 왼쪽→오른쪽 순서와는 다를 수 있다.','',
        '**읽는 방법:** 이 세 사례에서는 C도 E와 같은 방향으로 크게 변한다. 따라서 local이 공간 순서 민감도를 새로 만들었다는 근거가 아니며, local을 추가한 E에서도 이 문제가 남는 사례로 읽어야 한다.','']
    for case in selection['cases']:
        setting=case['setting'];indices=[case['min_index'],case['max_index']]
        items=[source.sample(i)for i in indices]
        assert items[0]['query_en']==items[1]['query_en']
        np.testing.assert_array_equal(items[0]['target_gt'],items[1]['target_gt'])
        preps=[]
        for item in items:
            xyz=item['normalized_xyz'];ns=normals(xyz,item['object_index'])
            facing=np.where((ns@view)[:,None]<0,-ns,ns)
            shade=.62+.30*np.clip(facing@light,0,1)
            preps.append(dict(xy=xyz@np.stack([right,up],axis=1),order=np.argsort(xyz@view,kind='stable'),
                              gray=np.repeat(shade[:,None],3,axis=1)))
        xy=np.concatenate([p['xy']for p in preps]);center=(xy.min(0)+xy.max(0))/2
        span=max(np.ptp(xy,axis=0))*1.14
        limits=[(center[d]-span/2,center[d]+span/2)for d in (0,1)]
        fig=plt.figure(figsize=(18,11),facecolor='white')
        title=f"사례 {case['case']} · {setting.capitalize()} · {CLASS_KO[case['target_class']]} {AFF_KO[case['affordance']]} · E 순서 민감도 {case['spread_pp']:.2f}%p"
        fig.text(.035,.968,title,fontsize=20,weight='bold',color=INK,va='top')
        fig.text(.035,.918,textwrap.fill(case['query_en'],140),fontsize=12,color=SUB,va='top')
        fig.text(.035,.866,case['query_ko'],fontsize=14,color=INK,va='top')
        for j,label in enumerate(['물체 형태','GT','C · 다중 학습','E · 다중 학습 + local']):
            fig.text(.146+.235*j,.810,label,fontsize=15,ha='center',weight='bold',color=INK)
        for row,(i,item,prep)in enumerate(zip(indices,items,preps)):
            label='E 최저 순서'if row==0 else'E 최고 순서'
            order=' → '.join(CLASS_KO[o['cls']]+(' [대상]'if j==item['target_object_index']else'')for j,o in enumerate(item['objects']))
            header=.768-row*.335
            fig.text(.035,header,f"{label} · p{item['permutation_index']} · index {i} · 슬롯 "+order,fontsize=12.5,color=INK,weight='bold')
            fig.text(.035,header-.023,f"꺾인 배치 · {GAP_KO[item['gap_key']]} ({item['gap_ratio']:g}D) · 대상 위치 {item['target_object_index']+1}/3 · aIoU C {100*metrics[f'C_{setting}'][i,0]:.3f}% / E {100*metrics[f'E_{setting}'][i,0]:.3f}%",fontsize=10.7,color=SUB)
            maps=[None,item['gt'],predictions[f'C_{setting}_{i}'],predictions[f'E_{setting}_{i}']]
            for j,heat in enumerate(maps):
                ax=fig.add_axes([.035+.235*j,.475-row*.335,.222,.240])
                colors=prep['gray']if heat is None else CMAP(np.clip(heat,0,1))[:,:3]
                ix=prep['order'];ax.scatter(*prep['xy'][ix].T,c=colors[ix],s=5.0,linewidths=0,rasterized=True)
                ax.set(xlim=limits[0],ylim=limits[1],aspect='equal');ax.set_axis_off()
        fig.text(.035,.086,'동일 형상·질문·정답을 유지한 공간 순서 변경. 극단 사례를 탐색적으로 선정했으며 대표성을 주장하지 않음.',fontsize=10.5,color=SUB)
        cax=fig.add_axes([.68,.075,.26,.014]);fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=CMAP),cax=cax,orientation='horizontal',ticks=[0,.5,1])
        fig.text(.68,.031,'GT·C·E 공통: 회색 0 → 빨강 1',fontsize=10.5,color=SUB)
        fig.text(.035,.045,'같은 시점·그림 축 범위 · GT/물체 경계는 모델 입력에 사용하지 않음',fontsize=10.5,color=SUB)
        path=args.panels/f"case_{case['case']:02d}_{setting}_{case['target_class']}.png"
        fig.savefig(path,dpi=150,facecolor='white');plt.close(fig)
        lines += [f"## {title}",'',case['query_en'],'',case['query_ko'],'',
            f"대상 형상 `{case['target_shape_id']}`, annotation `{case['source_annotation_index']}`. 해당 설정의 민감도 순위 {case['rank_within_setting']}위에서 선택했다.",'',
            f"![{title}]({path.resolve()})",'',
            '| 순서 | manifest index | 대상 위치 | C aIoU(%) | E aIoU(%) | 선택 |',
            '|---|---:|---:|---:|---:|---|']
        for order in case['six_orders']:
            role='최저 패널'if order['index']==case['min_index']else'최고 패널'if order['index']==case['max_index']else''
            lines.append(f"| p{order['permutation']} | {order['index']} | {order['target_slot']+1}/3 | {order['C_aIoU']:.4f} | {order['E_aIoU']:.4f} | {role} |")
        lines += ['',f"- 최소 순서 sample ID: `{source.samples[case['min_index']]['sample_id']}`",
                  f"- 최대 순서 sample ID: `{source.samples[case['max_index']]['sample_id']}`",'']
    lines += ['## 검증과 출처','',
        '기존 layout Test와 동일한 microbatch를 재생했으며, 선택된 C/E 예측의 aIoU가 저장된 per-case 결과와 raw 단위 1e-8 이내에서 일치함을 확인했다. 표본 ID·순서와 checkpoint SHA도 검사했다. 원본 point cloud는 이 출력에 복사하지 않았다.','',
        f'- 선정 기록: `{args.work/"selection.json"}`',f'- 재추론 감사: `{args.work/"prediction_audit.json"}`',f'- 평가 manifest: `{MANIFEST}`','']
    args.document.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(rendered=True,document=str(args.document),panels=str(args.panels)),ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','infer','render','all'),default='prepare')
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--panels',type=Path,default=PANELS)
    parser.add_argument('--document',type=Path,default=DOCUMENT)
    parser.add_argument('--gpu-approved',action='store_true')
    args=parser.parse_args()
    _,selection,results,metrics=prepare(args.work)
    if args.mode in ('infer','all'):infer(args,selection,results,metrics)
    if args.mode in ('render','all'):render(args,selection,metrics)


if __name__=='__main__':main()

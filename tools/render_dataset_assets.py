"""확정 v3 Test 실제 좌표·GT를 구/조명/그림자로 렌더링한다.

CPU 전용. 새 모델 추론·panel crop·점 삭제·점수 재조정은 없다.
데이터셋/좌표 배열은 출력하지 않으며 셀별 원본 PNG와 전체 panel을 생성한다.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/affordance_dataset_handoff_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb,Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3
from experiments.render_scene_rule_preview import CMAP
from experiments.render_point_spheres_20261209 import prepare,render,basis

def font():
 from matplotlib import font_manager
 preferred=os.environ.get('AFFORDANCE_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 if Path(preferred).is_file():
  font_manager.fontManager.addfont(preferred)
  family=font_manager.FontProperties(fname=preferred).get_name()
 else:
  family='DejaVu Sans'
 plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':11})
COLORS={'mug':'#167FAD','bag':'#D77B20','chair':'#8755B0'}
GAPS=[('touch','Touch',0.),('close','Close',.03),('moderate','Separated',.20)]
VIEWS={'front':(.28,.35,.89),'top':(0.,.9999,.01)}
TARGET='c55077d0b8fd893fdc4d371eb87a65ca'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def bbox(a):
 a=np.asarray(a,dtype=np.float32);low,high=a.min(0),a.max(0)
 return np.ascontiguousarray((a-(low+high)*np.float32(.5))*(np.float32(1.8)/np.maximum((high-low).max(),np.float32(1e-6))))
def standard(a):
 a=np.asarray(a,dtype=np.float32).copy();a-=a.mean(0);a/=np.sqrt((a*a).sum(1)).max()
 return bbox(a)
def shared_bounds(direction):
 view,right,up=basis(direction);cube=np.array(list(itertools.product((-.97,.97),repeat=3)))@np.stack([right,up],axis=1)
 return tuple((float(cube[:,d].min()),float(cube[:,d].max())) for d in range(2))
def export(folder,xyz,labels,classes,gt):
 folder.mkdir(parents=True,exist_ok=True);audit={}
 shape=np.array([to_rgb(COLORS[classes[int(i)]]) for i in labels]);gray=np.tile(to_rgb('#bfc4ca'),(len(xyz),1));heat=CMAP(np.clip(gt,0,1))[:,:3]
 for view,direction in VIEWS.items():
  p=prepare(xyz,direction,labels=labels,canvas=(1800,1080),bounds=shared_bounds(direction))
  for name,colors in [('shape',shape),('shape_gray',gray),('GT',heat)]:render(p,colors,folder/f'{name}_{view}.png')
  audit[view]={'radius_world':p['radius_world'],'radius_pixels':p['radius_pixels'],'canvas':list(p['canvas']),'bounds':shared_bounds(direction)}
 return audit

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,default=ROOT/'outputs/manifests/test.json');ap.add_argument('--out',type=Path,default=ROOT/'outputs/figures/dataset');args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);font()
 # 이전 평면 점 렌더를 같은 폴더에 혼재시키지 않는다. 직접 생성한 출력만 제거한다.
 for folder in [out/'gap_individual',out/'control_individual']:
  if folder.exists():
   for p in folder.rglob('*.svg'):p.unlink()
   for p in folder.rglob('*_frame.png'):p.unlink()
 for p in list(out.glob('gap_overview*.svg'))+list(out.glob('control_overview*.svg')):p.unlink()
 ds=SceneDatasetV3(args.manifest);assert ds.manifest['version']==3
 rows=[];items={}
 for count in [2,3]:
  for key,label,ratio in GAPS:
   index=next(i for i,s in enumerate(ds.samples) if s['target_shape_id']==TARGET and s['affordance']=='sit' and s['n_objects']==count and s['gap_key']==key)
   item=ds.sample(index);classes=[o['cls'] for o in item['objects']];folder=out/'gap_individual'/f'n{count}_{key}'
   assert item['query_en']==ds.questions[(item['target_class'],item['affordance'])]['Question0'];assert item['target_class']=='chair' and len(item['gt'])==count*2048
   np.testing.assert_array_equal(item['gt'][item['target_mask']],item['target_gt']);assert np.count_nonzero(item['gt'][~item['target_mask']])==0
   actual=[]
   for j in range(count-1):
    a=item['normalized_xyz'][j*2048:(j+1)*2048];b=item['normalized_xyz'][(j+1)*2048:(j+2)*2048]
    distance=float(cKDTree(a).query(b,k=1)[0].min());D=float(np.mean([np.ptp(item['normalized_xyz'][k*2048:(k+1)*2048],axis=0).max() for k in range(count)]));actual.append(distance/D)
   assert max(abs(r-ratio) for r in actual)<2e-6
   rendering=export(folder,item['normalized_xyz'],item['object_index'],classes,item['gt'])
   row={'test_index':index,'sample_id':item['sample_id'],'geometry_id':item['geometry_id'],'n_objects':count,'n_points':count*2048,'gap_key':key,'gap_ratio':ratio,'normalized_gap':item['normalized_gap'],'normalized_D':item['normalized_reference_D'],'measured_gap_ratios':actual,'objects':classes,'target':'chair','target_slot':item['target_slot'],'affordance':'sit','query_en':item['query_en'],'query_ko':'이 의자에 앉는다면 어느 부분에 앉을까?','image_folder':str(folder.relative_to(out)),'xyz_sha256':arrsha(item['normalized_xyz']),'gt_sha256':arrsha(item['gt']),'original_point_order_preserved':True,'rendering':rendering}
   dump(folder/'metadata.json',row);(folder/'query_en.txt').write_text(item['query_en']+'\n');(folder/'query_ko.txt').write_text(row['query_ko']+'\n');rows.append(row);items[count,key]=item
   print('간격 입체 이미지 완료',count,key,flush=True)
 for view in VIEWS:
  for kind in ['shape','GT']:
   fig,axes=plt.subplots(2,3,figsize=(15,8.8),dpi=200);fig.subplots_adjust(left=.03,right=.98,top=.87,bottom=.08,hspace=.15,wspace=.02)
   fig.text(.035,.965,'LASO-based multi-object scenes: fixed rules',fontsize=20,weight='bold');fig.text(.035,.922,'Actual Test geometry | 2,048 points/object | Whole-scene longest side = 1.8',fontsize=12,color='#566677')
   for ri,count in enumerate([2,3]):
    for col,(key,label,ratio) in enumerate(GAPS):
     ax=axes[ri,col];ax.imshow(plt.imread(out/'gap_individual'/f'n{count}_{key}'/f'{kind}_{view}.png'));ax.set_axis_off();ax.set_title(f'{count} objects | {label} | d = {ratio:g}D',fontsize=12)
   fig.text(.035,.035,'GT: original chair sitting mask; distractors = 0. Shape colors identify objects, not predictions.',fontsize=10,color='#566677')
   for ext in ['png','pdf']:fig.savefig(out/f'gap_overview_{kind}_{view}.{ext}',dpi=220,facecolor='white')
   plt.close(fig)
 item=items[3,'close'];target=item['normalized_xyz'][item['target_mask']].copy();centered=target-(target.min(0)+target.max(0))*np.float32(.5);isolated=standard(item['target_xyz']);full=item['normalized_xyz'];np.testing.assert_array_equal(target,full[item['target_mask']]);assert np.ptp(isolated,axis=0).max()>1.79999;np.testing.assert_allclose(np.ptp(centered,axis=0),np.ptp(target,axis=0),atol=2e-7)
 conditions=[('I1_standard_single','Standard single','Original single-object scale; centered',isolated,np.zeros(2048,dtype=int),['chair'],item['target_gt']),('I2_scale_matched_single','Scale-matched single','Scene scale; centered',centered,np.zeros(2048,dtype=int),['chair'],item['target_gt']),('I3_scale_position_matched_single','Scale + position matched','Scene scale and scene position',target,np.zeros(2048,dtype=int),['chair'],item['target_gt']),('I4_whole_scene','Whole scene','Same target points + other objects',full,item['object_index'],[o['cls'] for o in item['objects']],item['gt'])]
 controls=[]
 for code,title,desc,xyz,labels,classes,gt in conditions:
  folder=out/'control_individual'/code;rendering=export(folder,xyz,labels,classes,gt)
  controls.append({'input_condition':code,'n_points':len(xyz),'target_points':2048,'target_longest_side':float(np.ptp(xyz if len(xyz)==2048 else xyz[item['target_mask']],axis=0).max()),'description_en':desc,'xyz_sha256':arrsha(xyz),'gt_sha256':arrsha(gt),'query_en':item['query_en'],'image_folder':str(folder.relative_to(out)),'rendering':rendering});print('입력 대조군 입체 이미지 완료',code,flush=True)
 for view in VIEWS:
  for kind in ['shape','GT']:
   fig,axes=plt.subplots(1,4,figsize=(19,6.2),dpi=200);fig.subplots_adjust(left=.02,right=.985,top=.76,bottom=.12,wspace=.02)
   fig.text(.025,.95,'Input controls: scale, position, and additional objects',fontsize=20,weight='bold');fig.text(.025,.88,'Same target chair / query / GT; same camera and coordinate limits. Input illustrations, not model outputs.',fontsize=12,color='#566677')
   for ax,(code,title,desc,xyz,labels,classes,gt) in zip(axes,conditions):
    ax.imshow(plt.imread(out/'control_individual'/code/f'{kind}_{view}.png'));ax.set_axis_off();ax.set_title(f'{code[:2]}: {title}\n{desc}',fontsize=12);pos=ax.get_position();fig.text((pos.x0+pos.x1)/2,.14,f'{len(xyz):,} input points',ha='center',fontsize=11)
   fig.text(.025,.045,'I1 to I2: scale | I2 to I3: position | I3 to I4: other objects (+ number of input points)',fontsize=12,color='#566677')
   for ext in ['png','pdf']:fig.savefig(out/f'control_overview_{kind}_{view}.{ext}',dpi=220,facecolor='white')
   plt.close(fig)
 fig=plt.figure(figsize=(7,1.3),dpi=250);ax=fig.add_axes([.08,.52,.84,.20]);cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=CMAP),cax=ax,orientation='horizontal',ticks=[0,.5,1]);cb.set_label('Original LASO soft GT score',fontsize=12)
 for ext in ['png','svg']:fig.savefig(out/f'GT_colorbar.{ext}',transparent=True,dpi=300)
 plt.close(fig)
 dump(out/'scene_catalog.json',rows);dump(out/'control_catalog.json',{'source_sample_id':item['sample_id'],'source_test_index':next(r['test_index'] for r in rows if r['n_objects']==3 and r['gap_key']=='close'),'conditions':controls})
 files=[x for x in out.rglob('*') if x.suffix.lower() in {'.png','.svg','.pdf'}]
 dump(out/'provenance.json',{'finished':True,'new_model_inference':False,'cpu_only':True,'panel_crop':False,'all_individual_images_directly_rendered_from_coordinates':True,'composite_assembly':'개별 원본 PNG 전체를 같은 비율로 배치; 부분 crop 없음','render_style':'원본 점당 구1개, z-buffer, 고정조명, soft shadow; radius=.62×양수 최근접점거리 중앙값','score_mapping':'GT0~1 공통색범위. 조명·그림자만 추가하며 좌표·점수 변경 없음','source_manifest':str(args.manifest),'manifest_sha256':sha(args.manifest),'source_files_sha256':ds.manifest['source_sha256'],'source_loader_sha256':sha(ROOT/'experiments/scene_dataset_v3.py'),'source_sphere_renderer_sha256':sha(ROOT/'experiments/render_point_spheres_20261209.py'),'source_renderer_sha256':sha(__file__),'n_scenes':len(rows),'n_control_inputs':4,'n_image_files':len(files),'source_point_arrays_in_package':False,'original_query_preserved':True,'scene_normalization':'전체 bbox longest side1.8','gap_definition':'d/D; D는 장면에 포함된 물체의 bbox 최장변 평균. 동일 배율 정규화 후에도 비율 유지.','maximum_measured_gap_ratio_error':max(abs(x-r['gap_ratio']) for r in rows for x in r['measured_gap_ratios']),'image_files':[str(p.relative_to(out)) for p in files]})
 print('전체 입체 렌더 완료',len(files),'이미지',flush=True)
if __name__=='__main__':main()

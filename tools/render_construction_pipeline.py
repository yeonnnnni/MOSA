"""실제 원본 물체→배치→공통 정규화→질문·GT 생성 그림. CPU 렌더만 수행한다."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import render_dataset_assets as common
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from experiments.render_point_spheres_20261209 import prepare,render,basis

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,default=common.ROOT/'outputs/manifests/test.json');ap.add_argument('--out',type=Path,default=common.ROOT/'outputs/figures/dataset');args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);common.font()
 ds=common.SceneDatasetV3(args.manifest);idx=next(i for i,s in enumerate(ds.samples) if s['target_shape_id']==common.TARGET and s['affordance']=='sit' and s['n_objects']==3 and s['gap_key']=='close');item=ds.sample(idx)
 direction=common.VIEWS['front'];source_assets=[];records=[]
 for i,obj in enumerate(item['objects']):
  source=np.asarray(ds.objects[obj['source_id']],dtype=np.float32);assert source.shape==(2048,3)
  gt=item['target_gt'] if i==item['target_slot'] else np.zeros(2048,dtype=np.float32)
  folder=out/'construction_individual'/f'source_{i+1}_{obj["cls"]}';folder.mkdir(parents=True,exist_ok=True)
  # 저장 원점과 크기를 유지하고 같은 축으로 원본 물체들을 그린다.
  p=prepare(source,direction,canvas=(1800,1080),bounds=common.shared_bounds(direction));shape=np.tile(to_rgb(common.COLORS[obj['cls']]),(2048,1))
  for name,colors in [('shape',shape),('GT_assigned',common.CMAP(gt)[:,:3])]:render(p,colors,folder/f'{name}.png')
  source_assets.append(folder/'shape.png');records.append({'stage':'source','object_class':obj['cls'],'source_id':obj['source_id'],'target':i==item['target_slot'],'points':2048,'coordinates':'LASO 저장 좌표 그대로; 재중심화·개별 배율 변경 없음','xyz_sha256':common.arrsha(source),'assigned_gt_sha256':common.arrsha(gt),'image_folder':str(folder.relative_to(out))})
 # 전체를 공통 축소하기 전 실제 평행이동 좌표. source 물체의 상대 크기·배율은 유지한다.
 stage_assets={}
 for stage,xyz in [('placed_raw',item['xyz']),('normalized',item['normalized_xyz'])]:
  folder=out/'construction_individual'/stage;folder.mkdir(parents=True,exist_ok=True)
  p=prepare(xyz,direction,canvas=(1800,1080),bounds=None)
  shape=np.array([to_rgb(common.COLORS[item['objects'][int(i)]['cls']]) for i in item['object_index']])
  for kind,colors in [('shape',shape),('GT',common.CMAP(item['gt'])[:,:3])]:render(p,colors,folder/f'{kind}.png')
  stage_assets[stage]=folder;records.append({'stage':stage,'points':len(xyz),'xyz_sha256':common.arrsha(xyz),'gt_sha256':common.arrsha(item['gt']),'image_folder':str(folder.relative_to(out)),'note':'과정 이해를 위해 stage별 카메라 framing은 장면에 맞춤. 이 과정 그림의 이미지 픽셀 크기로 정규화 배율을 비교하지 않음.'})
 fig=plt.figure(figsize=(18,8.8),dpi=220,facecolor='white')
 fig.text(.03,.957,'Constructing language-guided multi-object scenes from LASO',fontsize=23,weight='bold',color='#20334b')
 fig.text(.03,.905,'Original points and question retained; same target soft GT; distractor GT = 0',fontsize=14,color='#566677')
 source_x=[.03,.165,.30];titles=['Mug','Bag','Chair (target)']
 for x,image,title in zip(source_x,source_assets,titles):
  ax=fig.add_axes([x,.48,.13,.31]);ax.imshow(plt.imread(image));ax.set_axis_off();ax.set_title(title,fontsize=12,color='#20334b')
 fig.text(.03,.82,'1. LASO source objects',fontsize=15,weight='bold',color='#20334b')
 fig.text(.03,.455,'2,048 points per object; original LASO coordinates',fontsize=10,color='#566677')
 for x,stage,title,desc in [(.49,'placed_raw','2. Place in a line','Translation only; gap = 0.03D'),(.755,'normalized','3. Normalize whole scene','One shared scale; longest bbox side = 1.8')]:
  ax=fig.add_axes([x,.48,.225,.31]);ax.imshow(plt.imread(stage_assets[stage]/'shape.png'));ax.set_axis_off();ax.set_title(title,fontsize=15,weight='bold',color='#20334b');fig.text(x,.455,desc,fontsize=10,color='#566677')
 overlay=fig.add_axes([0,0,1,1],frameon=False);overlay.set_axis_off();overlay.annotate('',xy=(.49,.64),xytext=(.44,.64),arrowprops=dict(arrowstyle='->',lw=2,color='#566677'));overlay.annotate('',xy=(.755,.64),xytext=(.72,.64),arrowprops=dict(arrowstyle='->',lw=2,color='#566677'))
 fig.text(.03,.365,'4. Preserve the LASO question (Question0)',fontsize=15,weight='bold',color='#20334b')
 fig.text(.03,.278,'if you were sitting on this chair ,\non which points would you sit ?',fontsize=15,color='#20334b',bbox=dict(boxstyle='round,pad=.7',facecolor='#f4f7fa',edgecolor='#c8d2dc'))
 fig.text(.03,.115,'GT = original target chair soft scores + zeros on all distractor points',fontsize=12,color='#566677')
 ax=fig.add_axes([.56,.045,.41,.33]);ax.imshow(plt.imread(stage_assets['normalized']/'GT.png'));ax.set_axis_off();ax.set_title('5. Assign scene GT (gray 0 to red 1)',fontsize=15,weight='bold',color='#20334b')
 for ext in ['png','svg','pdf']:fig.savefig(out/f'dataset_construction_pipeline.{ext}',dpi=240,facecolor='white')
 plt.close(fig)
 common.dump(out/'construction_catalog.json',{'finished':True,'source_test_index':idx,'sample_id':item['sample_id'],'query_en':item['query_en'],'target':'chair','n_points':6144,'target_points':2048,'no_model_inference':True,'no_panel_crop':True,'source_objects_not_renormalized':True,'source_point_arrays_in_package':False,'stage_pixel_scale_warning':'원본3물체 개별 그림은 같은 축이다. 배치/정규화 과정 scene 그림은 각각 framing하여 픽셀크기로 정규화 배율을 비교할 수 없다. 크기 비교는 control_overview를 사용.','assets':records})
 prov=json.loads((out/'provenance.json').read_text()) if (out/'provenance.json').exists() else {'finished':True,'cpu_only':True,'source_manifest':str(args.manifest),'manifest_sha256':common.sha(args.manifest)};files=[x for x in out.rglob('*') if x.suffix.lower() in {'.png','.svg','.pdf'}];prov['n_image_files']=len(files);prov['image_files']=[str(p.relative_to(out)) for p in files];prov['construction_pipeline']={'source_script_sha256':common.sha(__file__),'catalog':'construction_catalog.json','individual_source_assets':len(records),'point_arrays_exported':False};common.dump(out/'provenance.json',prov)
 print('파이프라인/원본3물체 입체 이미지 완료',len(files),'전체이미지',flush=True)
if __name__=='__main__':main()

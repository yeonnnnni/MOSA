"""A~E를 같은 설정으로 독립 실행한다. 기본은 명령 출력이며 --execute일 때만 실행한다."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]

def build_commands(a):
    work=a.work_root.resolve(); data=a.data_root.resolve()
    scene=work/'datasets/scene_v3'; cache=work/'cache'/a.setting
    neighbors=work/'neighbors'; source=a.source_checkpoint.resolve() if a.source_checkpoint else work/f'A_{a.setting}/ckpt/best.pt'
    target=work/f'{a.condition}_{a.setting}'; commands=[]
    def command(stage,module,*args,cpu=False):
        commands.append(dict(stage=stage,cpu=cpu,argv=[sys.executable,'-B','-u','-m',module,*map(str,args)]))
    if a.condition=='A' and a.stage in ('all','baseline'):
        command('baseline','experiments.train_espresso_vision_finetune','--setting',a.setting,'--data-root',data,'--out',work/f'A_{a.setting}',
                '--epochs',50,'--batch-size',64,'--microbatch',32,'--workers',a.workers,'--threads',4,'--seed',42,
                '--lr',1e-4,'--text-lr',5e-6,'--vision-lr',1e-5,'--weight-decay',1e-3,'--warmup',300,'--wandb-mode','disabled')
    if a.stage in ('all','cache'):
        command('manifest','experiments.scene_dataset_v3','--source',data,'--out',scene,'--seed',42,'--resume',cpu=True)
        for split in ('val','test')+(() if a.condition in ('A','B','D') else (f'{a.setting}_train',)):
            dst='train' if split.endswith('_train') else split
            command('cache','experiments.cache_scene_v3_training','--manifest',scene/f'{split}.json','--checkpoint',source,
                    '--setting',a.setting,'--out',cache/dst,'--batch-size',8,'--workers',a.workers,'--threads',4,'--parity')
        if a.condition in ('B','D'):
            command('cache','experiments.cache_espresso_snapshot','--checkpoint',source,'--setting',a.setting,'--split','train',
                    '--conditions','clean','--data-root',data,'--out',work/'single_cache'/a.setting,'--batch-size',16,'--threads',4,'--seed',42)
        if a.condition in ('D','E'):
            for split in (f'{a.setting}_train','val','test'):
                view='single' if a.condition=='D' and split.endswith('_train') else 'scene'
                dst=f'{split}_single' if view=='single' else split
                command('neighbors','experiments.cache_local_neighbors_v3','--manifest',scene/f'{split}.json',
                        '--out',neighbors/dst,'--view',view,'--mode','nearest','--seed',42,'--workers',a.workers,cpu=True)
    if a.condition!='A' and a.stage in ('all','train'):
        args=['--setting',a.setting,'--checkpoint',source,'--train-manifest',scene/f'{a.setting}_train.json',
              '--quick-val-manifest',scene/'quick_val.json','--val-manifest',scene/'val.json',
              '--train-cache',cache/'train','--val-cache',cache/'val','--out',target,'--epochs',12,'--min-epochs',6,
              '--patience',3 if a.condition=='C' else 0,'--batch-size',64,'--microbatch',32,'--workers',a.workers,'--threads',4,
              '--seed',42,'--lr',1e-4,'--text-lr',5e-6,'--weight-decay',1e-3,'--warmup',300,'--wandb-mode','disabled']
        if a.condition!='C':
            args+=['--train-domain','single' if a.condition in ('B','D') else 'scene','--variant','full' if a.condition in ('D','E') else 'none']
            if a.condition in ('B','D'):args+=['--single-cache',work/'single_cache'/a.setting/'train_clean']
            if a.condition in ('D','E'):
                args+=['--train-neighbor-cache',neighbors/(f'{a.setting}_train_single' if a.condition=='D' else f'{a.setting}_train'),
                       '--val-neighbor-cache',neighbors/'val','--local-chunk-size',1024]
        command('train','experiments.train_scene_v3_frozen' if a.condition=='C' else 'experiments.train_scene_v3_ablation',*args)
    if a.stage in ('all','test'):
        commands.append(dict(stage='test',cpu=False,argv=[sys.executable,'-B','-u','-m','experiments.run_scene_v3_test_job',
                             '--plan',str(work/f'test_plan_{a.condition}_{a.setting}.json'),'--job-id',f'test_{a.condition}_{a.setting}']))
    return commands,source

def write_test_plan(a,source):
    work=a.work_root.resolve(); test_out=work/'test'/f'{a.condition}_{a.setting}'
    job=dict(id=f'test_{a.condition}_{a.setting}',kind='test',condition=a.condition,setting=a.setting,out=str(test_out),
             checkpoint=str(source if a.condition=='A' else work/f'{a.condition}_{a.setting}/ckpt/best.pt'),
             manifest=str(work/'datasets/scene_v3/test.json'),feature_cache=str(work/'cache'/a.setting/'test'),neighbor_cache=str(work/'neighbors/test'))
    if a.condition=='A':
        sys.path[:0]=[str(ROOT),str(ROOT/'espresso')]
        from experiments.evaluate_scene_v3_test import checkpoint_info
        info=checkpoint_info(source,a.setting)
        job.update(expected_checkpoint_sha256=info['checkpoint_sha256'],selected_epoch=info['selected_epoch'])
    else:job['source_run']=str(work/f'{a.condition}_{a.setting}')
    path=work/f'test_plan_{a.condition}_{a.setting}.json'
    path.write_text(json.dumps(dict(jobs=[job]),ensure_ascii=False,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',choices=list('ABCDE'),required=True)
    p.add_argument('--setting',choices=('seen','unseen'),required=True)
    p.add_argument('--gpu',choices=('0','1','2'),default='0')
    p.add_argument('--data-root',type=Path,required=True,help='LASO_dataset 디렉터리 자체')
    p.add_argument('--work-root',type=Path,default=ROOT/'outputs')
    p.add_argument('--source-checkpoint',type=Path,help='같은 설정의 단일 A Val-best. B~E는 각각 여기서 출발')
    p.add_argument('--stage',choices=('all','baseline','cache','train','test'),default='all')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.workers<0:p.error('--workers는 0 이상이어야 함')
    if a.stage=='baseline' and a.condition!='A':p.error('baseline stage는 A 전용')
    commands,source=build_commands(a)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,WANDB_MODE='disabled',PYTHONPATH=f'{ROOT}/espresso:{ROOT}',
             AFFORDANCE_OUTPUT_ROOT=str(a.work_root.resolve()),AFFORDANCE_SOURCE_ROOT=str(a.data_root.resolve()))
    for c in commands:
        print(f"[{c['stage']}] CUDA_VISIBLE_DEVICES={'(CPU)' if c['cpu'] else a.gpu} "+shlex.join(c['argv']),flush=True)
        if a.execute:
            a.work_root.mkdir(parents=True,exist_ok=True)
            if c['stage']=='test':write_test_plan(a,source)
            subprocess.run(c['argv'],cwd=ROOT,env={**env,'CUDA_VISIBLE_DEVICES':'' if c['cpu'] else a.gpu},check=True)
    if not a.execute:print('계획만 출력함. 실제 실행하려면 --execute 추가. A cache만 평가하려면 --stage cache, Test만은 --stage test.')
if __name__=='__main__':main()

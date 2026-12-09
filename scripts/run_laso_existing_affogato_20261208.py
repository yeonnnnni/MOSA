"""기존 Affogato50에서 LASO 고정/미세조정 × seen/unseen을 실행하고 test를 모은다."""
from __future__ import annotations
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
GPUS={0:'GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897',1:'GPU-a49013fb-9237-9e67-2523-368996c5d94a',
      2:'GPU-e0f47558-81e5-d77d-188f-409cab68db12',3:'GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818'}
MODULE='experiments.train_laso_existing_affogato_20261208'

def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()

def dump(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    out=parser.parse_args().out.resolve();manifest=json.loads((out/'pipeline.json').read_text())
    assert not manifest.get('jobs'),'중복 실행 방지'
    prior=json.loads((out/'existing_weight_audit.json').read_text());checkpoint=Path(prior['source_checkpoint'])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==prior['source_checkpoint_sha256']
    assert prior['pretrain_completed_epochs']==50 and prior['package_manifest_sha256_match']
    for name in ['smoke_v2','smoke_laso_seen','smoke_laso_unseen']:
        test=json.loads((Path(manifest['benchmark_root'])/name/'smoke_pass.json').read_text())
        assert test['checkpoint_exact_reload'] and test['gradients_nonzero'] and test['vision_frozen']
    files=[ROOT/'experiments/train_laso_existing_affogato_20261208.py',ROOT/'experiments/train_espresso_baseline.py',
           ROOT/'espresso/espresso/model.py',ROOT/'espresso/espresso/metrics.py',ROOT/'espresso/espresso/data.py',Path(__file__).resolve()]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out/'source').mkdir(exist_ok=True)
    for path in files: shutil.copy2(path,out/'source'/path.name)
    plans=[('frozen_seen','seen',False,[2]),('frozen_unseen','unseen',False,[3]),
           ('finetune_seen','seen',True,[1]),('finetune_unseen','unseen',True,[0,3,2,1])]
    manifest.update(state='running',controller_pid=os.getpid(),started_at=now(),source_sha256=hashes,
        plan='기존 Affogato50 final → LASO 고정/미세조정 × seen/unseen 각50epochs → validation best/final test',
        jobs={},queued=[p[0] for p in plans],wandb='disabled; local JSONL',
        paper_targets={'seen':{'aIoU':21.9,'AUC':85.9,'SIM':63.7,'MAE':.116},
                       'unseen':{'aIoU':20.8,'AUC':82.9,'SIM':61.4,'MAE':.122}})
    dump(out/'pipeline.json',manifest)
    running={}
    try:
        while plans or running:
            for name,process in list(running.items()):
                code=process.poll()
                if code is not None:
                    manifest['jobs'][name].update(state='complete' if code==0 else 'failed',exit_code=code,finished_at=now())
                    del running[name];dump(out/'pipeline.json',manifest)
            active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
            reserved={job['gpu'] for job in manifest['jobs'].values() if job['state']=='running'}
            for plan in list(plans):
                name,setting,finetune,preferred=plan
                free=[gpu for gpu in preferred if gpu not in reserved and GPUS[gpu] not in active]
                if not free: continue
                gpu=free[0]
                for path,digest in hashes.items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
                assert shutil.disk_usage(out).free>20*2**30,'checkpoint 저장 공간 20 GiB 미만'
                command=[sys.executable,'-u','-m',MODULE,'--stage','laso','--setting',setting,
                    '--data-root',str(ROOT/'data/LASO_dataset'),'--out',str(out/name),
                    '--init',str(checkpoint),'--init-nonvision','--prior-protocol',str(out/'existing_weight_audit.json'),
                    '--epochs','50','--workers','8','--microbatch','32','--seed','42']
                if finetune: command.append('--finetune-vision')
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPUS[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='1',
                    TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
                    PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
                with (out/f'{name}_console.log').open('ab',buffering=0) as log:
                    process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                running[name]=process;reserved.add(gpu);plans.remove(plan)
                manifest['jobs'][name]=dict(pid=process.pid,gpu=gpu,command=command,out=str(out/name),state='running',started_at=now())
                manifest['queued']=[p[0] for p in plans];dump(out/'pipeline.json',manifest)
                print(json.dumps(dict(started=name,pid=process.pid,gpu=gpu,time=now()),ensure_ascii=False),flush=True)
            if plans or running: time.sleep(15)
        summary={'runs':{},'paper_targets':manifest['paper_targets'],'prior_protocol':prior,
                 'selection':'각 조건의 validation best와 final을 별도 보고. test로 checkpoint를 선택하지 않음.'}
        for name,job in manifest['jobs'].items():
            p=out/name/'test_metrics.json'
            summary['runs'][name]=json.loads(p.read_text()) if job['exit_code']==0 and p.exists() else {'error':job}
        dump(out/'final_comparison.json',summary)
        manifest.update(state='complete' if all(j['exit_code']==0 for j in manifest['jobs'].values()) else 'failed',finished_at=now())
        dump(out/'pipeline.json',manifest)
    except BaseException as error:
        manifest.update(state='controller_failed',error=str(error),failed_at=now());dump(out/'pipeline.json',manifest)
        raise

if __name__=='__main__': main()

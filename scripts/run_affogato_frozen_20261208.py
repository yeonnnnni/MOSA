"""GPU 2·3의 Affogato 학습 완료 후 LASO seen/unseen 및 test를 순서대로 실행한다."""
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

ROOT = Path(__file__).resolve().parents[1]
GPUS = ['GPU-e0f47558-81e5-d77d-188f-409cab68db12','GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818']
MODULE = 'experiments.train_affogato_frozen_20261208'

def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()

def dump(path, value):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pretrain-epochs',type=int,required=True)
    a=p.parse_args(); out=a.out.resolve()
    manifest=json.loads((out/'pipeline.json').read_text())
    for name in ['smoke_v2','smoke_laso_seen','smoke_laso_unseen']:
        audit=json.loads((out/name/'smoke_pass.json').read_text())
        assert audit['checkpoint_exact_reload'] and audit['gradients_nonzero'] and audit['vision_frozen'],name
    data=Path(manifest['data_root'])
    dataset=json.loads((data/'manifest.json').read_text())
    assert dataset['train_objects']+dataset['val_objects']==dataset['n_objects']
    assert dataset['train_pairs']==dataset['train_objects']*5
    if (out/'pretrain/protocol.json').exists():
        raise RuntimeError('중복 실행 방지: pretrain이 이미 존재함. resume은 저장 상태를 확인해 별도 실행해야 함')
    source_paths=[ROOT/'experiments/train_affogato_frozen_20261208.py',ROOT/'espresso/espresso/model.py',
                  ROOT/'espresso/espresso/metrics.py',ROOT/'experiments/train_espresso_baseline.py',Path(__file__).resolve()]
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    (out/'source').mkdir(exist_ok=True)
    for path in source_paths:
        shutil.copy2(path,out/'source'/path.name)
    manifest.update(state='starting_pretrain',controller_pid=os.getpid(),jobs={},
                    source_sha256=hashes,started_at=now(),data_manifest=dataset,
                    plan=f'GPU2+3 DDP Affogato{a.pretrain_epochs} → GPU2 LASO seen50 / GPU3 LASO unseen50 → 각 best/final test',
                    vision_trainable_in_both_stages=False,selection=f'Affogato epoch{a.pretrain_epochs} final; LASO validation best and final test',
                    wandb='disabled; local JSONL',paper_targets={'seen':21.9,'unseen':20.8})
    dump(out/'pipeline.json',manifest)
    def check_sources():
        for path,digest in hashes.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    def launch(name,command,gpus):
        check_sources()
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if any(gpu in active for gpu in gpus):
            raise RuntimeError(f'{name}: 지정 GPU에 다른 연산이 있음. 기존 작업을 종료하지 않고 중단함')
        if shutil.disk_usage(out).free<20*2**30:
            raise RuntimeError('새 학습 checkpoint를 저장할 여유 공간이 20 GiB 미만임')
        env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=','.join(gpus),CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='1',
            TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
            PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
        with (out/f'{name}_console.log').open('ab',buffering=0) as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        manifest['jobs'][name]=dict(pid=process.pid,command=command,gpu_uuids=gpus,started_at=now(),state='running',out=str(out/name))
        dump(out/'pipeline.json',manifest)
        print(json.dumps(dict(started=name,pid=process.pid,time=now()),ensure_ascii=False),flush=True)
        return process
    try:
        command=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2','--module',MODULE,
                 '--stage','affogato','--data-root',str(data),'--out',str(out/'pretrain'),'--epochs',str(a.pretrain_epochs),'--workers','8']
        process=launch('pretrain',command,GPUS)
        manifest['state']='pretraining';dump(out/'pipeline.json',manifest)
        code=process.wait()
        manifest['jobs']['pretrain'].update(exit_code=code,finished_at=now(),state='complete' if code==0 else 'failed')
        if code: raise RuntimeError(f'Affogato 학습 오류: exit={code}')
        checkpoint=out/'pretrain/ckpt/final.pt'
        assert checkpoint.is_file()
        manifest['state']='finetuning_laso';dump(out/'pipeline.json',manifest)
        jobs=[]
        for setting,gpu in zip(['seen','unseen'],GPUS):
            command=[sys.executable,'-u','-m',MODULE,'--stage','laso','--setting',setting,
                '--data-root',str(ROOT/'data/LASO_dataset'),'--out',str(out/f'laso_{setting}'),
                '--init',str(checkpoint),'--epochs','50','--workers','8','--microbatch','32']
            jobs.append((setting,launch(f'laso_{setting}',command,[gpu])))
        for setting,process in jobs:
            code=process.wait()
            manifest['jobs'][f'laso_{setting}'].update(exit_code=code,finished_at=now(),state='complete' if code==0 else 'failed')
            dump(out/'pipeline.json',manifest)
        assert all(j['exit_code']==0 for j in manifest['jobs'].values()),'LASO 실행 오류'
        summary={s:json.loads((out/f'laso_{s}/test_metrics.json').read_text()) for s in ['seen','unseen']}
        summary['paper_targets']=manifest['paper_targets']
        summary['limitations']=['논문 서플 PartField freeze 적용; 본문 fine-tuning과 상충',
            f'제출 마감을 고려한 Affogato {a.pretrain_epochs} epoch; 논문은 50 epoch',
            'Affogato 공식 test ID 미공개로 자체 holdout 사용', 'decoder 및 optimizer 세부는 공개되지 않아 재구현 가정 사용']
        dump(out/'final_comparison.json',summary)
        manifest.update(state='complete',finished_at=now());dump(out/'pipeline.json',manifest)
    except BaseException as error:
        manifest.update(state='failed',error=str(error),failed_at=now());dump(out/'pipeline.json',manifest)
        raise

if __name__=='__main__':
    main()

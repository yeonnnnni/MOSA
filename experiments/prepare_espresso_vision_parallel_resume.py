"""실행 중인 원 학습을 건드리지 않고 parallel resume smoke 자료만 준비한다."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.train_espresso_vision_finetune import arguments as original_arguments
from experiments.train_espresso_vision_parallel import arguments as parallel_arguments

GPU0='GPU-2c059e6e-4337-fcb1-17d6-edc7e70ac897'
GPU1='GPU-a49013fb-9237-9e67-2523-368996c5d94a'
GPU3='GPU-b1fb191a-5076-af2a-9da6-9fb02eee2818'


def set_option(argv,key,value):
    result=list(argv)
    if key in result:result[result.index(key)+1]=str(value)
    else:result.extend([key,str(value)])
    return result


def prepare(args):
    manifest=json.loads(args.manifest.read_text())
    run=manifest['jobs'][args.run]
    source=Path(run['out']).resolve()
    target=args.out.resolve()
    if target.exists():raise FileExistsError('기존 디렉터리를 덮어쓰지 않음: '+str(target))
    checks={}
    for name,expected in run['source_sha256'].items():
        actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError('원 실행 source hash 불일치: '+name)
        checks[name]=actual
    original_command=run['command']
    original_args=original_command[original_command.index('experiments.train_espresso_vision_finetune')+1:]
    original=original_arguments(original_args)
    target.mkdir(parents=True)
    (target/'ckpt').mkdir()
    destinations=[target/'ckpt/last.pt',target/'ckpt/best.pt',target/'protocol.json']
    sources=[source/'ckpt/last.pt',source/'ckpt/best.pt',source/'protocol.json']
    # 원 trainer는 temp + replace로 checkpoint를 갱신한다. 링크된 inode는 이후에도 보존된다.
    # epoch 갱신 중 last/best 조합이 섞이면 이 디렉터리 안의 링크만 제거하고 다시 취득한다.
    for attempt in range(3):
        for old,new in zip(sources,destinations):os.link(old,new)
        last=torch.load(destinations[0],map_location='cpu',weights_only=False,mmap=True)
        best=torch.load(destinations[1],map_location='cpu',weights_only=False,mmap=True)
        disk_protocol=json.loads(destinations[2].read_text())
        protocol=json.loads(json.dumps(last['protocol'],default=str))
        consistent=(not last.get('incomplete_epoch') and best['epoch']<=last['epoch']
                    and abs(best['best']-last['best'])<1e-10 and disk_protocol==protocol)
        if consistent:break
        del last,best
        for path in destinations:path.unlink()
    else:raise RuntimeError('일관된 last/best/protocol snapshot을 취득하지 못함. 잠시 뒤 새 out으로 재시도')
    saved_epoch,saved_step=int(last['epoch']),int(last['step'])
    train_count=last['protocol']['counts']['train']
    steps_per_epoch=math.ceil(train_count/original.batch_size)
    assert saved_step==saved_epoch*steps_per_epoch
    assert {'optimizer','rng','data_order_state','scheduler'}.issubset(last)
    assert last['total_steps']==original.epochs*steps_per_epoch
    original_config=last['protocol']['config']
    for name in ('setting','epochs','seed','batch_size','microbatch','workers','threads','interop_threads',
                 'lr','text_lr','vision_lr','weight_decay','warmup','memory_cap_gib'):
        assert getattr(original,name)==original_config[name],name
    smoke_args=set_option(original_args,'--out',target)
    smoke_args=set_option(smoke_args,'--log-every',1)
    smoke_args+=['--resume','--vision-devices','2','--smoke-steps',str(saved_step+2)]
    parsed=parallel_arguments(smoke_args)
    allowed={'out','resume','log_every','smoke_steps'}
    compared=[]
    for name,value in vars(original).items():
        if name not in allowed:
            assert getattr(parsed,name)==value,name
            compared.append(name)
    assert parsed.smoke_steps==saved_step+2 and parsed.evaluate_test is False
    production_args=original_args+['--resume','--vision-devices','2']
    parallel_arguments(production_args)
    interpreter=original_command[0]
    prefix=[interpreter,'-u','-m','experiments.train_espresso_vision_parallel']
    smoke_command=prefix+smoke_args
    production_command=prefix+production_args
    entry=ROOT/'experiments/train_espresso_vision_parallel.py'
    entry_hash=hashlib.sha256(entry.read_bytes()).hexdigest()
    source_hash=hashlib.sha256((ROOT/'experiments/train_espresso_vision_finetune.py').read_bytes()).hexdigest()
    gradient_helper=ROOT/'experiments/espresso_parallel_gradients.py'
    gradient_helper_hash=hashlib.sha256(gradient_helper.read_bytes()).hexdigest()
    source_guard=('import hashlib; from pathlib import Path; '
                  f'assert hashlib.sha256(Path({str(entry)!r}).read_bytes()).hexdigest()=={entry_hash!r}, "parallel entry changed"; '
                  f'assert hashlib.sha256(Path({str(ROOT / "experiments/train_espresso_vision_finetune.py")!r}).read_bytes()).hexdigest()=={source_hash!r}, "original entry changed"; '
                  f'assert hashlib.sha256(Path({str(gradient_helper)!r}).read_bytes()).hexdigest()=={gradient_helper_hash!r}, "gradient helper changed"')
    idle_guard='from experiments.benchmark_espresso_vision_parallel import idle_gpu_snapshot; print(idle_gpu_snapshot(2))'
    def shell_script(command,uuids,description):
        return ('#!/usr/bin/env bash\nset -euo pipefail\n# '+description+'\n'
                +'cd '+shlex.quote(str(ROOT))+'\nsource scripts/env.sh\n'
                +'export CUDA_VISIBLE_DEVICES='+shlex.quote(','.join(uuids))+'\n'
                +shlex.join([interpreter,'-c',source_guard])+'\n'
                +shlex.join([interpreter,'-c',idle_guard])+'\n'
                +'exec '+shlex.join(command)+'\n')
    smoke_path=target/'run_smoke_gpu0_gpu3.sh'
    production_path=target/'run_production_resume_gpu1_gpu0.sh'
    smoke_path.write_text(shell_script(smoke_command,[GPU0,GPU3],
        '독립 snapshot에서 2 global step만 재개한다. GPU0/3가 모두 유휴 상태여야 한다.'))
    production_path.write_text(shell_script(production_command,[GPU1,GPU0],
        'benchmark와 smoke 성공 후 운영자가 실행한다. 기존 GPU1 학습이 종료되고 GPU1/0이 유휴 상태여야 한다.'))
    smoke_path.chmod(0o750);production_path.chmod(0o750)
    stats={name:dict(path=str(path),inode=path.stat().st_ino,device=path.stat().st_dev,
                    bytes=path.stat().st_size,links=path.stat().st_nlink)
           for name,path in zip(('last','best','protocol'),destinations)}
    report=dict(prepared_at_unix=time.time(),source_out=str(source),smoke_out=str(target),
                source_run=args.run,source_pid_recorded_only=run.get('pid'),
                snapshot_epoch=saved_epoch,snapshot_step=saved_step,best_epoch=int(best['epoch']),
                best_val_aIoU=float(best['best']),steps_per_epoch=steps_per_epoch,
                smoke_stop_absolute_step=saved_step+2,smoke_additional_global_steps=2,
                original_status_at_preparation=json.loads((source/'status.json').read_text()),
                snapshot_links=stats,source_hashes_match_manifest=checks,
                original_entry_sha256=source_hash,parallel_entry_sha256=entry_hash,
                gradient_helper_sha256=gradient_helper_hash,
                same_arguments=compared,intentionally_changed_arguments=sorted(allowed),
                saved_cuda_rng_count=len(last['rng']['cuda']),
                optimizer_parameter_group_names=[group.get('name') for group in last['optimizer']['param_groups']],
                smoke_command=smoke_command,smoke_visible_gpu_uuids=[GPU0,GPU3],
                production_resume_command=production_command,production_visible_gpu_uuids=[GPU1,GPU0],
                cuda_initialized=torch.cuda.is_initialized(),gpu_execution_performed=False,
                original_model_pid_manifest_modified=False,
                notes=['snapshot은 원본의 같은 inode에 추가 이름만 붙이며 원 checkpoint 내용은 변경하지 않음.',
                       '원 trainer와 새 trainer는 checkpoint 저장 시 temp + replace를 사용하므로 이후 저장은 원본과 snapshot을 서로 덮어쓰지 않음.',
                       'smoke checkpoint는 incomplete_epoch=True이므로 본 학습 재개에 사용하지 않음.',
                       'production 명령은 종료 시점의 원 out/ckpt/last.pt를 다시 읽음. 현재 snapshot의 과거 epoch로 본 학습을 되돌리지 않음.',
                       'GPU0/3 smoke는 원 학습 GPU1을 사용하지 않음. production은 GPU1이 첫 visible primary임.',
                       '실제 CUDA 통신과 GPU optimizer/RNG 복원 검증은 준비된 smoke를 실행한 뒤에만 확인 가능함.'])
    assert report['cuda_initialized'] is False
    (target/'preparation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str)+'\n')
    (target/'README.md').write_text(
        '# PartField 병렬 재개 준비\n\n'
        f'- 고정 snapshot: epoch {saved_epoch}, step {saved_step}, best epoch {best["epoch"]}.\n'
        f'- smoke 종료 조건: `--smoke-steps {saved_step+2}`. 저장 step에서 정확히 2 global step 진행함.\n'
        '- GPU 실행 및 기존 학습 변경은 하지 않았음.\n'
        '- `run_smoke_gpu0_gpu3.sh`: GPU0/3가 비어 있을 때 독립 snapshot에서 실행함.\n'
        '- `run_production_resume_gpu1_gpu0.sh`: 속도 benchmark와 smoke 성공 후, 기존 학습이 epoch checkpoint를 저장하고 종료된 상태에서 실행함.\n'
        '- 두 스크립트 모두 source hash와 GPU idle 상태를 먼저 검사함. 기존 PID를 종료하거나 manifest를 수정하지 않음.\n'
        '- smoke checkpoint는 본 학습에 쓰지 않으며, production은 원 out의 최신 last checkpoint를 읽음.\n'
        '- 학습은 vision만 2 GPU로 나누고 validation은 primary GPU micro32를 유지함.\n')
    del last,best
    print(json.dumps({key:report[key] for key in ('snapshot_epoch','snapshot_step','best_epoch',
          'smoke_stop_absolute_step','smoke_out','cuda_initialized')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'runs/espresso_repro_audit_20261207/manifest.json')
    parser.add_argument('--run',default='vision_finetune_seen')
    parser.add_argument('--out',type=Path,required=True)
    prepare(parser.parse_args())

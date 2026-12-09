"""LASO Espresso vision 미세조정의 공식 초기화 또는 epoch 경계 병렬 재개용 entry.

학습 때만 PartField를 여러 GPU에 분산하고 validation은 primary에서 micro32로 유지한다.
원 protocol과 모델/optimizer state key를 보존하며 별도 parallel provenance를 기록한다.
실측 이득을 확인하고 기존 프로세스가 종료된 뒤에만 운영자가 실행한다.

공식 encoder에서 초기화하며 기존 frozen-vision baseline과 같은 global batch,
질문 선택, decoder, loss, optimizer cadence를 유지한다. Vision은 eval 통계를
유지하고 가중치만 학습한다. 이는 미공개 논문 설정을 확정한 구현이 아니다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'espresso'))
sys.path.insert(0,str(ROOT))
from espresso.model import Espresso3D,PartFieldEncoder
from espresso.metrics import bce_dice_loss,batch_metrics,summarize
from experiments.train_espresso_baseline import (
    EpochLASO,loader_for,check_official_metrics,atomic_json,append_json,
    atomic_checkpoint,rng_state)
from experiments.baseline_logging import BaselineLogger
from experiments.espresso_parallel_gradients import (
    establish_single_gpu_gradient_reference,restore_known_unused_zero_gradients)


class TrainablePartField(PartFieldEncoder):
    """기존 eval 고정은 유지하고 forward의 no_grad decorator만 우회한다."""
    def forward(self,xyz):
        return PartFieldEncoder.forward.__wrapped__(self,xyz)


class EspressoVisionFinetune(Espresso3D):
    def __init__(self,partfield_ckpt,vision_devices=1):
        # 초기화 순서와 decoder RNG 소비를 기존 baseline 그대로 유지한다.
        super().__init__(partfield_ckpt,dim=256,n_layers=3,heads=8)
        self.vision.__class__=TrainablePartField
        self.vision.requires_grad_(True)
        self.vision.eval()
        # 단순 tuple 속성이므로 model/optimizer state key와 parameter ID는 바뀌지 않는다.
        self.vision_device_ids=tuple(range(vision_devices))

    def forward(self,xyz,texts,obj_index=None,point_feat=None):
        if self.training and point_feat is None and len(self.vision_device_ids)>1:
            point_feat=nn.parallel.data_parallel(self.vision,(xyz,),device_ids=self.vision_device_ids,
                                                output_device=0,dim=0)
        return super().forward(xyz,texts,obj_index=obj_index,point_feat=point_feat)


def cuda_rng_mapping(saved_count,active_count):
    if saved_count<1 or active_count<1:
        raise RuntimeError('checkpoint에 primary CUDA RNG가 없음')
    return dict(saved_cuda_rng_count=saved_count,active_cuda_rng_count=active_count,
                restored_device_indices=list(range(min(saved_count,active_count))),
                newly_seeded_device_indices=list(range(saved_count,active_count)),
                discarded_secondary_rng_count=max(0,saved_count-active_count),
                note='추가 GPU는 seed로 초기화되며 vision eval 통계/dropout 비활성 경로만 실행한다. 새로운 secondary RNG를 과거에 존재한 상태처럼 복구했다고 주장하지 않는다.')


def restore_rng(state):
    """primary RNG를 정확히 복구하고 추가 GPU는 사전 초기화된 seed 상태를 유지한다."""
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    saved=state['cuda']
    mapping=cuda_rng_mapping(len(saved),torch.cuda.device_count())
    for device in mapping['restored_device_indices']:
        torch.cuda.set_rng_state(saved[device],device)
    return mapping


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting',choices=['seen','unseen'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=ROOT/'data/LASO_dataset')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--microbatch',type=int,default=32)
    parser.add_argument('--vision-devices',type=int,choices=[1,2,4],default=2)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--interop-threads',type=int,default=1)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--text-lr',type=float,default=5e-6)
    parser.add_argument('--vision-lr',type=float,default=1e-5)
    parser.add_argument('--weight-decay',type=float,default=1e-3)
    parser.add_argument('--warmup',type=int,default=300)
    parser.add_argument('--log-every',type=int,default=25)
    start_mode=parser.add_mutually_exclusive_group(required=True)
    start_mode.add_argument('--resume',action='store_true')
    start_mode.add_argument('--fresh',action='store_true',help='새 out에서 공식 encoder 초기화부터 학습')
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--smoke-steps',type=int,default=0)
    parser.add_argument('--smoke-val-samples',type=int,default=32)
    parser.add_argument('--memory-cap-gib',type=float,default=80)
    parser.add_argument('--evaluate-test',action='store_true',help='설정을 확정한 뒤 명시적으로 선택할 때만 종료 후 test 평가')
    parser.add_argument('--skip-test',dest='evaluate_test',action='store_false')
    parser.set_defaults(evaluate_test=False)
    parser.add_argument('--save-final-val-predictions',action='store_true')
    parser.add_argument('--wandb-mode',choices=['disabled','offline','online'],default='disabled')
    parser.add_argument('--wandb-entity',default='ljy5786-')
    parser.add_argument('--wandb-project',default='LASO-baseline')
    parser.add_argument('--run-name')
    parser.add_argument('--cpu-check',action='store_true',help='GPU 초기화 없이 loss 누적과 설정을 검사')
    args=parser.parse_args(argv)
    if args.batch_size!=64:
        parser.error('baseline과 비교하기 위해 global --batch-size는 64로 고정함')
    if args.microbatch<1 or args.microbatch>64 or args.epochs<1:
        parser.error('microbatch는 1..64, epochs는 양수여야 함')
    if args.smoke_steps<0 or args.smoke_val_samples<1 or args.log_every<1:
        parser.error('smoke/logging 인자가 유효하지 않음')
    if args.resume_from and not args.resume:
        parser.error('--resume-from은 --resume과 함께 사용해야 함')
    if args.resume_from and (args.resume_from.resolve().parent!=(args.out/'ckpt').resolve()
                             or args.resume_from.name not in ('last.pt','best.pt')):
        parser.error('--resume-from은 같은 out/ckpt의 last.pt 또는 best.pt만 지원함. 외부 실행의 best 유실을 방지함')
    if args.microbatch!=32:
        parser.error('기존 실행과 동일한 microbatch32만 지원함')
    if args.fresh and (args.out.exists() or args.out.is_symlink()):
        parser.error('--fresh는 존재하지 않는 새 out만 사용할 수 있음. 부분 결과도 덮어쓰지 않음')
    if args.resume_from and args.resume_from.name!='last.pt':
        parser.error('병렬 전환은 last.pt의 epoch 경계에서만 지원함')
    return args


def micro_slices(count,microbatch):
    for start in range(0,count,microbatch):
        stop=min(start+microbatch,count)
        yield start,stop,(stop-start)/count


def accumulation_cpu_check():
    """마지막 작은 global batch까지 BCE+Dice loss와 gradient 가중 평균을 검증."""
    generator=torch.Generator().manual_seed(8127)
    records=[]
    for count in (64,56,38,17,1):
        logits=torch.randn(count,31,generator=generator,dtype=torch.float64,requires_grad=True)
        target=torch.rand(count,31,generator=generator,dtype=torch.float64)
        whole=bce_dice_loss(logits,target)[0]
        reference=torch.autograd.grad(whole,logits)[0]
        other=logits.detach().clone().requires_grad_(True)
        aggregate=0.0
        for start,stop,weight in micro_slices(count,16):
            loss=bce_dice_loss(other[start:stop],target[start:stop])[0]*weight
            aggregate+=float(loss.detach())
            loss.backward()
        torch.testing.assert_close(other.grad,reference,rtol=1e-12,atol=1e-14)
        assert abs(aggregate-float(whole.detach()))<1e-12
        records.append(dict(global_count=count,microbatch=16,loss_error=abs(aggregate-float(whole.detach())),
                            gradient_max_error=float((other.grad-reference).abs().max())))
    fake=TrainablePartField.__new__(TrainablePartField)
    nn.Module.__init__(fake)
    fake.block=nn.Sequential(nn.BatchNorm1d(3),nn.Dropout(.5),nn.Linear(3,3))
    fake.requires_grad_(True)
    fake.train(True)
    assert all(not child.training for child in fake.modules())
    assert all(parameter.requires_grad for parameter in fake.parameters())
    assert hasattr(PartFieldEncoder.forward,'__wrapped__')
    return dict(accumulation=records,vision_eval_statistics_with_gradients=True,
                no_grad_wrapper_removable=True,cuda_initialized=torch.cuda.is_initialized())


def forward_micro(model,batch,start,stop):
    xyz=batch['xyz'][start:stop].cuda(non_blocking=True)
    target=batch['heatmap'][start:stop].cuda(non_blocking=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        # point_feat를 전달하지 않는다. 학습/평가 모두 현재 vision을 직접 실행한다.
        logits=model(xyz,batch['texts'][start:stop])
    return logits,target


@torch.no_grad()
def evaluate_online(model,loader,microbatch,output=None):
    previous=model.training
    model.eval()
    metrics,heldout,predictions,metadata=[],[],[],[]
    loss_sum=0.0
    sample_count=0
    for batch in loader:
        count=len(batch['texts'])
        for start,stop,_ in micro_slices(count,microbatch):
            logits,target=forward_micro(model,batch,start,stop)
            loss=bce_dice_loss(logits,target)[0]
            pred,gt=logits.sigmoid().float().cpu().numpy(),target.cpu().numpy()
            metrics.append(batch_metrics(pred,gt))
            heldout.append(batch['heldout'][start:stop].numpy())
            loss_sum+=float(loss)*(stop-start)
            sample_count+=stop-start
            if output is not None:
                predictions.append(pred)
                metadata.extend(batch['meta'][start:stop])
    values,mask=np.concatenate(metrics),np.concatenate(heldout)
    result=dict(overall=summarize(values),heldout=summarize(values[mask]),
                observed=summarize(values[~mask]),loss=loss_sum/sample_count,
                vision_features='current checkpoint online; no stored cache',eval_microbatch=microbatch)
    if output is not None:
        np.savez_compressed(output,predictions=np.concatenate(predictions),metrics=values,heldout=mask,
                            shape_ids=np.asarray([m[0] for m in metadata]),labels=np.asarray([m[1] for m in metadata]))
    model.train(previous)
    return result


def gradient_audit(model):
    result={}
    for prefix in ('vision.pvcnn.pc_encoder.encoder.0','vision.pvcnn.pc_encoder.encoder.1',
                   'vision.pvcnn.pc_encoder.encoder.2','vision.pvcnn.pc_encoder.encoder.3',
                   'vision.pvcnn.unet_encoder','vision.triplane_transformer','text','layers'):
        pairs=[(name,p) for name,p in model.named_parameters() if name.startswith(prefix)]
        grads=[p.grad for _,p in pairs if p.grad is not None]
        result[prefix]=dict(parameters=sum(p.numel() for _,p in pairs),
                            gradient_parameters=sum(g.numel() for g in grads),
                            all_finite=all(bool(torch.isfinite(g).all()) for g in grads),
                            nonzero_tensors=sum(bool(g.abs().max()>0) for g in grads))
    return result


def hardlink_checkpoint(source,destination):
    temporary=destination.with_suffix(destination.suffix+'.linktmp')
    if temporary.exists():temporary.unlink()
    os.link(source,temporary)
    os.replace(temporary,destination)


def main():
    args=arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    cpu_audit=accumulation_cpu_check()
    if args.cpu_check:
        print(json.dumps(cpu_audit,indent=2,ensure_ascii=False))
        return
    visible_uuids=[value.strip() for value in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')]
    if len(visible_uuids)!=args.vision_devices or any(not value.startswith('GPU-') for value in visible_uuids):
        raise RuntimeError('CUDA_VISIBLE_DEVICES에 primary부터 사용할 GPU UUID만 정확히 지정해야 함')
    if len(set(visible_uuids))!=len(visible_uuids):
        raise RuntimeError('중복 GPU UUID는 사용할 수 없음')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=args.vision_devices:
        raise RuntimeError('--vision-devices와 실제 노출 GPU 수가 다름')
    torch.cuda.set_device(0)
    if (args.out/'protocol.json').exists() and not args.resume:
        raise RuntimeError('기존 실행을 덮어쓰지 않음. 새 out 또는 --resume을 사용해야 함')
    if args.resume and (not (args.out/'protocol.json').is_file() or not (args.out/'ckpt/best.pt').is_file()):
        raise RuntimeError('resume에는 기존 protocol.json과 best.pt를 포함한 같은 실행 디렉터리가 필요함')
    args.out.mkdir(parents=True,exist_ok=args.resume)
    (args.out/'ckpt').mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    for device in range(args.vision_devices):
        capacity=torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1,args.memory_cap_gib*2**30/capacity),device)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    assets=json.loads((ROOT/'runs/asset_manifest.json').read_text())
    model=EspressoVisionFinetune(assets['partfield']['files']['model_objaverse.ckpt'],args.vision_devices).cuda(0)
    decoder,text=model.trainable_parameters()
    vision=list(model.vision.parameters())
    all_parameters=decoder+text+vision
    assert len({id(p) for p in all_parameters})==len(all_parameters)
    base_lrs=[args.lr,args.text_lr,args.vision_lr]
    optimizer=torch.optim.AdamW([dict(params=decoder,lr=args.lr,name='decoder'),
                                 dict(params=text,lr=args.text_lr,name='text'),
                                 dict(params=vision,lr=args.vision_lr,name='vision')],
                                betas=(.9,.999),weight_decay=args.weight_decay,fused=True)
    data={split:EpochLASO(args.data_root,split,args.setting,args.seed) for split in ('train','val')}
    expected=16120 if args.setting=='seen' else 11558
    assert len(data['train'])==expected and len(data['val'])==1215
    generator=torch.Generator()
    train_loader=loader_for(data['train'],args,True,generator)
    val_loader=loader_for(data['val'],args)
    total_steps=args.epochs*len(train_loader)
    config=dict(vars(args),partfield_frozen=False,vision_frozen=False,train_text=True,
                optimizer='adamw',loss_kind='bce_dice',decoder_layers=3,decoder_dim=256,decoder_heads=8,
                query_mode='pooled_tokens',similarity='cosine',grad_accum_steps=math.ceil(64/args.microbatch),
                clip_grad_norm=1.0,precision='bfloat16',drop_last=False,micro_batch_size=args.microbatch,
                vision_normalization_mode='eval_statistics',online_vision=True,
                vision_parallel_devices=args.vision_devices,validation_vision_devices=1)
    protocol=dict(config=config,model='Espresso-3D LASO-only PartField weight finetune',
                  paper='https://arxiv.org/html/2506.12009v2',
                  condition='LASO-only; official encoder initialization; no supervised warmstart',
                  reproduction_options=dict(freeze_text=False,freeze_vision=False,query_mode='pooled_tokens',
                                            decoder_layers=3,similarity='cosine',loss_kind='bce_dice',
                                            optimizer='adamw',vision_lr=args.vision_lr,
                                            vision_normalization_mode='eval_statistics',online_vision=True,
                                            micro_batch_size=args.microbatch,global_batch_size=args.batch_size),
                  initialization={k:assets[k] for k in ('partfield','recap','tokenizer')},
                  counts={k:len(v) for k,v in data.items()},metrics_audit=check_official_metrics(),
                  accumulation_audit=cpu_audit,
                  parameters={k:sum(p.numel() for p in v) for k,v in [('decoder',decoder),('text',text),('vision',vision)]},
                  source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in [Path(__file__),ROOT/'experiments/train_espresso_vision_finetune.py',ROOT/'experiments/espresso_parallel_gradients.py',ROOT/'espresso/espresso/model.py',ROOT/'experiments/train_espresso_baseline.py']},
                  assumptions=[
                      '본문의 encoder finetune과 서플의 vision freeze 차이를 확인하는 별도 실험이며 논문 공식 설정으로 확정하지 않음.',
                      '기존 frozen baseline과 동일한 초기화/decoder/BCE+Dice/AdamW/seed42/global batch64/질문 선택을 사용함.',
                      'Vision 가중치는 모두 requires_grad=True지만 BN/dropout 등 통계 모드는 eval로 유지함.',
                      '공식 use_point_scatter=True 경로에서 미사용인 후속 PVCNN 3개 block은 loss gradient가 없으며 optimizer도 갱신하지 않음.',
                      'Vision lr1e-5는 공개 논문의 확정값이 아닌 비교 실험 가정임.',
                      'global batch64 순서를 유지하여 microbatch별 loss에 실제 micro 개수/global 개수를 곱한 뒤 한 번 clip/step함.',
                      'BCE와 Dice가 샘플 평균이므로 마지막 seen56/unseen38쌍도 정확한 가중 평균임. BF16 batch shape 수치까지 동일함을 뜻하지 않음.',
                      '학습과 validation/test 모두 현재 vision으로 online 추출하며 과거 feature cache를 사용하지 않음.',
                      'Online feature는 원래 PartField forward의 FP32 반환값이며 기존 cache의 FP16 저장 반올림을 거치지 않음. 별도 정밀도 감사에서 추론 영향은 매우 작았음.',
                      'best/last에는 vision을 포함한 전체 가중치, optimizer, scheduler 정보, RNG를 저장하여 epoch 경계에서 재개함.',
                      '조기 종료 없음. test는 --evaluate-test로 설정을 확정한 경우에만 학습 종료 후 실행함.'])
    step=epoch_completed=0
    best=-1.0
    elapsed_previous=0.0
    parallel_history=[]
    if args.resume:
        resume_path=args.resume_from or args.out/'ckpt/last.pt'
        saved=torch.load(resume_path,map_location='cpu',weights_only=False,mmap=True)
        if not {'model','optimizer','rng','data_order_state','total_steps'}.issubset(saved):
            raise RuntimeError('완전한 epoch checkpoint가 아님')
        old=saved['protocol']['config']
        for key in ('setting','seed','epochs','batch_size','microbatch','lr','text_lr','vision_lr','weight_decay','warmup'):
            if old[key]!=config[key]:raise RuntimeError(f'resume 설정 불일치: {key}')
        if saved.get('incomplete_epoch'):raise RuntimeError('smoke/mid-epoch checkpoint는 정식 epoch resume에 사용할 수 없음')
        if saved['total_steps']!=total_steps:raise RuntimeError('scheduler 길이가 달라짐')
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        step,epoch_completed,best=saved['step'],saved['epoch'],saved['best']
        elapsed_previous=saved['elapsed_seconds']
        rng_mapping=restore_rng(saved['rng'])
        for loader,key in [(train_loader,'train_loader'),(val_loader,'val_loader')]:
            loader.generator.set_state(saved['data_order_state'][key])
        generator.set_state(saved['data_order_state']['sampler'])
        parallel_history=list(saved.get('parallel_history',[]))
        if parallel_history and parallel_history[-1]['visible_gpu_uuids'][0]!=visible_uuids[0]:
            raise RuntimeError('이전 병렬 checkpoint의 primary GPU UUID가 달라짐')
        original_protocol_path=args.out/'protocol.json'
        original_protocol_sha256=hashlib.sha256(original_protocol_path.read_bytes()).hexdigest()
        runtime_source_sha256=protocol['source_sha256']
        protocol=saved['protocol']  # 원 protocol을 checkpoint 내부에서도 그대로 보존한다.
        with resume_path.open('rb') as stream:
            resumed_checkpoint_sha256=hashlib.file_digest(stream,'sha256').hexdigest()
        parallel_provenance=dict(resumed_checkpoint=str(resume_path.resolve()),
                                resumed_checkpoint_sha256=resumed_checkpoint_sha256,
                                resume_epoch=epoch_completed,resume_step=step,
                                recorded_unix_time=time.time(),visible_gpu_uuids=visible_uuids,
                                vision_parallel_devices=args.vision_devices,
                                vision_parallel_only_during_training=True,validation_vision_devices=1,
                                global_batch_size=64,micro_batch_size=32,
                                full_microbatch_vision_per_device=32//args.vision_devices,
                                vision_statistics='eval',rng_mapping=rng_mapping,
                                original_protocol_sha256=original_protocol_sha256,
                                source_sha256=runtime_source_sha256,
                                unused_gradient_policy='실제 single GPU backward에서 None인 block1~3만 확인한 뒤, 병렬 추가 gradient가 정확히 0일 때만 clip/optimizer 전 None으로 복원함. 다른 extra/missing/nonzero는 실패함.',
                                numerical_note='BF16 vision batch 분할과 gradient 합산 순서가 달라짐. 수학적 목적함수/clip/optimizer cadence는 같지만 bitwise 동일 학습이 아님. validation은 원래 single GPU micro32를 유지함.',
                                transition_note='원 학습이 종료된 epoch checkpoint에서 운영자가 전환해야 함. 이 entry가 기존 프로세스를 중단하지 않음.')
        parallel_history.append(parallel_provenance)
        provenance_path=args.out/f'parallel_provenance_step{step}_{time.time_ns()}.json'
        atomic_json(provenance_path,parallel_provenance)
        config['parallel_provenance_file']=str(provenance_path.resolve())
        config['source_sha256']=runtime_source_sha256
        config['visible_gpu_uuids']=visible_uuids
        del saved
    else:
        # 위 공식 asset 생성 경로만 사용한다. 기존 LASO checkpoint는 읽지 않는다.
        fresh_provenance=dict(start_mode='fresh',initial_epoch=0,initial_step=0,
                              recorded_unix_time=time.time(),visible_gpu_uuids=visible_uuids,
                              vision_parallel_devices=args.vision_devices,
                              vision_parallel_only_during_training=True,validation_vision_devices=1,
                              global_batch_size=64,micro_batch_size=32,
                              full_microbatch_vision_per_device=32//args.vision_devices,
                              vision_statistics='eval',supervised_checkpoint_loaded=False,
                              initialization=protocol['initialization'],
                              asset_manifest_sha256=hashlib.sha256((ROOT/'runs/asset_manifest.json').read_bytes()).hexdigest(),
                              source_sha256=protocol['source_sha256'],
                              unused_gradient_policy='첫 batch의 실제 single GPU backward 기준으로 None 집합을 검증하고 병렬 추가 gradient가 정확한 0일 때만 복원함.',
                              numerical_note='BF16 vision batch 분할과 gradient 합산 순서가 달라짐. 수학적 목적함수/clip/optimizer cadence는 같지만 single GPU와 bitwise 동일 학습이 아님. validation은 single GPU micro32를 유지함.')
        config.update(start_mode='fresh',visible_gpu_uuids=visible_uuids,
                      source_sha256=protocol['source_sha256'],supervised_checkpoint_loaded=False)
        protocol['fresh_initialization']=fresh_provenance
        parallel_history.append(fresh_provenance)
    if args.resume:
        atomic_json(args.out/'resume_config.json',config)
    else:
        atomic_json(args.out/'protocol.json',protocol)
    atomic_json(args.out/'status.json',dict(done=False,epoch=epoch_completed,step=step,best_val_aIoU=best,
                                          target_epochs=args.epochs,early_stopping_enabled=False))
    logger=BaselineLogger(args.out,args.run_name or f'espresso-vision-finetune-{args.setting}-s{args.seed}',
                          config,enabled=args.wandb_mode!='disabled',entity=args.wandb_entity,
                          project=args.wandb_project,mode=args.wandb_mode)
    started=time.perf_counter()
    interval_started=started
    interval_loss=interval_data_seconds=0.0
    interval_examples=interval_steps=0
    model.train()
    assert not any(module.training for module in model.vision.modules())
    gradient_reference_checked=False
    unused_gradient_audit_written=False
    unused_smoke_reference={}
    print(f'[init] setting={args.setting} global_batch=64 microbatch={args.microbatch} steps/epoch={len(train_loader)} online vision eval-statistics with gradients',flush=True)

    def checkpoint(full=True,validation=None,incomplete_epoch=False):
        state=dict(model=model.state_dict(),epoch=epoch_completed,step=step,best=best,
                   setting=args.setting,seed=args.seed,total_steps=total_steps,protocol=protocol,
                   incomplete_epoch=incomplete_epoch,elapsed_seconds=elapsed_previous+time.perf_counter()-started,
                   parallel_history=parallel_history,
                   parallel_gradient_reference=getattr(model,'parallel_gradient_reference',None))
        if validation is not None:state['validation']=validation
        if full:
            state.update(optimizer=optimizer.state_dict(),rng=rng_state(),
                         scheduler=dict(kind='warmup_cosine',step=step,warmup=args.warmup,total_steps=total_steps,base_lrs=base_lrs),
                         data_order_state=dict(sampler=generator.get_state(),train_loader=train_loader.generator.get_state(),
                                               val_loader=val_loader.generator.get_state()))
        return state

    try:
        for epoch in range(epoch_completed,args.epochs):
            data['train'].shared_epoch.value=epoch
            generator.manual_seed(args.seed+epoch)
            epoch_started=time.perf_counter()
            next_batch_started=time.perf_counter()
            for batch in train_loader:
                before=time.perf_counter()
                interval_data_seconds+=before-next_batch_started
                if not gradient_reference_checked:
                    # optimizer를 한 번도 진행하지 않고 현재 checkpoint의 single GPU
                    # gradient 집합만 확인한다. 파라미터와 eval 통계, RNG는 보존한다.
                    reference_rng=rng_state()
                    original_devices=model.vision_device_ids
                    model.vision_device_ids=(0,)
                    optimizer.zero_grad(set_to_none=True)
                    try:
                        reference_logits,reference_target=forward_micro(model,batch,0,min(args.microbatch,len(batch['texts'])))
                        reference_loss=bce_dice_loss(reference_logits,reference_target)[0]
                        reference_loss.backward()
                        reference=establish_single_gpu_gradient_reference(model)
                        named_parameters=dict(model.named_parameters())
                        if any(named_parameters[name] in optimizer.state for name in reference['known_unused_names']):
                            raise RuntimeError('원래 unused여야 하는 파라미터에 optimizer state가 이미 존재함')
                        if args.smoke_steps:
                            unused_smoke_reference={name:named_parameters[name].detach().cpu().clone()
                                                    for name in reference['known_unused_names']}
                        atomic_json(args.out/'parallel_gradient_reference.json',reference)
                        del reference_logits,reference_target,reference_loss
                    finally:
                        optimizer.zero_grad(set_to_none=True)
                        model.vision_device_ids=original_devices
                        restore_rng(reference_rng)
                    gradient_reference_checked=True
                multiplier=min(1.0,(step+1)/max(args.warmup,1))*(.01+.99*.5*(1+math.cos(math.pi*step/max(total_steps,1))))
                for group,base in zip(optimizer.param_groups,base_lrs):group['lr']=base*multiplier
                optimizer.zero_grad(set_to_none=True)
                count=len(batch['texts'])
                global_loss=global_bce=global_dice=0.0
                for start,stop,weight in micro_slices(count,args.microbatch):
                    logits,target=forward_micro(model,batch,start,stop)
                    loss,bce,dice=bce_dice_loss(logits,target)
                    if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at step {step}')
                    (loss*weight).backward()
                    global_loss+=float(loss.detach())*weight
                    global_bce+=float(bce)*weight
                    global_dice+=float(dice)*weight
                    del logits,target,loss
                unused_gradient_audit=restore_known_unused_zero_gradients(model)
                if not unused_gradient_audit_written:
                    atomic_json(args.out/'parallel_unused_gradient_audit.json',unused_gradient_audit)
                    unused_gradient_audit_written=True
                gradient=torch.nn.utils.clip_grad_norm_(all_parameters,1.0,error_if_nonfinite=True)
                if step==0:atomic_json(args.out/'gradient_audit.json',gradient_audit(model))
                optimizer.step()
                step+=1
                interval_loss+=global_loss*count
                interval_examples+=count
                interval_steps+=1
                if step%args.log_every==0 or step==1 or (args.smoke_steps and step>=args.smoke_steps):
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-interval_started
                    rec=dict(step=step,epoch=step/len(train_loader),train_loss=interval_loss/interval_examples,
                             bce=global_bce,dice=global_dice,gradient_norm=float(gradient),
                             lr_decoder=optimizer.param_groups[0]['lr'],lr_text=optimizer.param_groups[1]['lr'],
                             lr_vision=optimizer.param_groups[2]['lr'],seconds_per_step=elapsed/interval_steps,
                             examples_per_second=interval_examples/elapsed,global_batch_actual=count,
                             data_wait_seconds_per_step=interval_data_seconds/interval_steps,
                             data_wait_fraction=interval_data_seconds/elapsed,
                             last_compute_step_seconds=time.perf_counter()-before,
                             peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
                             elapsed_seconds=elapsed_previous+time.perf_counter()-started)
                    append_json(args.out/'train_log.jsonl',rec)
                    atomic_json(args.out/'status.json',dict(done=False,best_val_aIoU=best,**rec))
                    logger.log({**{f'train/{k}':v for k,v in rec.items()},'epoch':rec['epoch']},step)
                    print(f"[train] {args.setting} step={step} loss={rec['train_loss']:.4f} {rec['seconds_per_step']:.3f}s/step",flush=True)
                    interval_loss=interval_data_seconds=0.0;interval_examples=interval_steps=0;interval_started=time.perf_counter()
                if args.smoke_steps and step>=args.smoke_steps:
                    tiny=torch.utils.data.Subset(data['val'],range(min(args.smoke_val_samples,len(data['val']))))
                    result=evaluate_online(model,loader_for(tiny,args),args.microbatch)
                    atomic_checkpoint(args.out/'ckpt/smoke.pt',checkpoint(validation=result,incomplete_epoch=True))
                    # 저장/복원은 같은 현재 vision feature를 사용하여 scatter 비결정성을 분리해 확인한다.
                    model.eval()
                    probe=next(iter(loader_for(tiny,args)))
                    xyz=probe['xyz'][:args.microbatch].cuda()
                    texts=probe['texts'][:args.microbatch]
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        fixed_features=model.vision(xyz)
                        reference_logits=model(xyz,texts,point_feat=fixed_features)
                    saved=torch.load(args.out/'ckpt/smoke.pt',map_location='cpu',weights_only=False,mmap=True)
                    with torch.no_grad():
                        next(model.vision.parameters()).add_(.01)
                        next(model.point_in.parameters()).add_(.01)
                        optimizer.state[vision[0]]['exp_avg'].add_(.01)
                    model.load_state_dict(saved['model'],strict=True)
                    optimizer.load_state_dict(saved['optimizer'])
                    vision_name=next(name for name,_ in model.named_parameters() if name.startswith('vision.'))
                    torch.testing.assert_close(vision[0].detach().cpu(),saved['model'][vision_name],rtol=0,atol=0)
                    vision_state_id=saved['optimizer']['param_groups'][2]['params'][0]
                    torch.testing.assert_close(optimizer.state[vision[0]]['exp_avg'].cpu(),
                                               saved['optimizer']['state'][vision_state_id]['exp_avg'],rtol=0,atol=0)
                    restore_rng(saved['rng'])
                    expected_rng=(random.random(),float(np.random.random()),torch.rand(3),torch.rand(3,device='cuda').cpu())
                    restore_rng(saved['rng'])
                    restored_rng=(random.random(),float(np.random.random()),torch.rand(3),torch.rand(3,device='cuda').cpu())
                    assert expected_rng[:2]==restored_rng[:2]
                    assert torch.equal(expected_rng[2],restored_rng[2]) and torch.equal(expected_rng[3],restored_rng[3])
                    restore_rng(saved['rng'])
                    all_cuda_rng_states_restored=all(torch.equal(actual,expected) for actual,expected
                                                     in zip(torch.cuda.get_rng_state_all(),saved['rng']['cuda']))
                    assert all_cuda_rng_states_restored
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        restored_logits=model(xyz,texts,point_feat=fixed_features)
                    torch.testing.assert_close(restored_logits,reference_logits,rtol=0,atol=0)
                    current_parameters=dict(model.named_parameters())
                    for name,reference_weight in unused_smoke_reference.items():
                        torch.testing.assert_close(current_parameters[name].detach().cpu(),reference_weight,rtol=0,atol=0)
                    unused_optimizer_state_count=sum(current_parameters[name] in optimizer.state
                                                     for name in model.parallel_gradient_reference['known_unused_names'])
                    assert unused_optimizer_state_count==0
                    result=dict(done=True,smoke=True,steps=step,validation=result,
                                checkpoint_reload_max_absolute_error=float((restored_logits-reference_logits).abs().max()),
                                checkpoint_includes_vision=True,optimizer_restored=True,rng_restored=True,
                                vision_parameter_reload_exact=True,vision_optimizer_moment_reload_exact=True,
                                all_cuda_rng_states_restored=all_cuda_rng_states_restored,
                                unused_parameters_unchanged=True,unused_optimizer_state_count=unused_optimizer_state_count,
                                unused_zero_gradient_audit=unused_gradient_audit,
                                vision_statistics_training=any(m.training for m in model.vision.modules()),
                                peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30)
                    atomic_json(args.out/'benchmark.json',result)
                    atomic_json(args.out/'status.json',result)
                    print('[smoke] '+json.dumps(result),flush=True)
                    return
                next_batch_started=time.perf_counter()
            epoch_completed=epoch+1
            validation_started=time.perf_counter()
            result=evaluate_online(model,val_loader,args.microbatch)
            result.update(epoch=epoch_completed,step=step,validation_seconds=time.perf_counter()-validation_started,
                          epoch_seconds=time.perf_counter()-epoch_started)
            append_json(args.out/'val_log.jsonl',result)
            improved=result['overall']['aIoU']>best
            if improved:best=result['overall']['aIoU']
            logger.log({**{f'val/{k}':v for k,v in result['overall'].items()},'val/loss':result['loss'],'epoch':epoch_completed},step)
            atomic_checkpoint(args.out/'ckpt/last.pt',checkpoint(validation=result))
            if improved:hardlink_checkpoint(args.out/'ckpt/last.pt',args.out/'ckpt/best.pt')
            atomic_json(args.out/'status.json',dict(done=False,epoch=epoch_completed,step=step,best_val_aIoU=best,
                                                  last_validation=result,elapsed_seconds=elapsed_previous+time.perf_counter()-started))
            print(f'[val] {args.setting} epoch={epoch_completed} aIoU={result["overall"]["aIoU"]:.3f} best={best:.3f}',flush=True)
            interval_started=time.perf_counter()
            interval_loss=interval_data_seconds=0.0;interval_examples=interval_steps=0
        atomic_checkpoint(args.out/'ckpt/final.pt',checkpoint(full=False))
        final=dict(done=True,epoch=epoch_completed,step=step,best_val_aIoU=best,stop_reason='maximum_epochs',
                   elapsed_seconds=elapsed_previous+time.perf_counter()-started,test_evaluated=False)
        if args.save_final_val_predictions or args.evaluate_test:
            selected_checkpoint=(args.out/'ckpt/best.pt').resolve()
            saved=torch.load(selected_checkpoint,map_location='cpu',weights_only=False,mmap=True)
            model.load_state_dict(saved['model'],strict=True)
            selected_epoch=saved['epoch']
            selected_parallel_history=saved.get('parallel_history',[])
            del saved
            with selected_checkpoint.open('rb') as stream:
                checkpoint_sha256=hashlib.file_digest(stream,'sha256').hexdigest()
            provenance=dict(checkpoint=str(selected_checkpoint),checkpoint_sha256=checkpoint_sha256,
                            selected_epoch=selected_epoch,selected_by='validation aIoU',setting=args.setting,
                            condition=protocol['condition'],reproduction_options=protocol['reproduction_options'],
                            num_votes=1,selection_record=None,parallel_history=selected_parallel_history,
                            validation_vision_devices=1)
            if args.save_final_val_predictions:
                result=evaluate_online(model,val_loader,args.microbatch,args.out/'evaluation_val_best.npz')
                result.update(provenance,split='val')
                atomic_json(args.out/'evaluation_val_best.json',result)
            if args.evaluate_test:
                test_data=EpochLASO(args.data_root,'test',args.setting,args.seed)
                assert len(test_data)==2416
                result=evaluate_online(model,loader_for(test_data,args),args.microbatch,args.out/'test_predictions.npz')
                result.update(provenance,split='test')
                atomic_json(args.out/'test_metrics.json',result)
                logger.log({**{f'test/{k}':v for k,v in result['overall'].items()},'epoch':epoch_completed},step)
                final.update(test=result,test_evaluated=True)
        atomic_json(args.out/'status.json',final)
        print('[done] '+json.dumps(final),flush=True)
    except BaseException as exc:
        atomic_json(args.out/'failure.json',dict(error=repr(exc),step=step,completed_epochs=epoch_completed))
        raise
    finally:
        logger.finish()


if __name__=='__main__':main()

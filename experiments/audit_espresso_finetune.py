"""실제 LASO loss로 PartField 미세조정의 gradient/자원 타당성만 점검한다."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from espresso.data import LASO, collate_laso
from espresso.model import Espresso3D, PartFieldEncoder
from espresso.metrics import bce_dice_loss
from partfield.model.PVCNN.encoder_pc import sample_triplane_feat
from partfield.model.PVCNN.pv_module.voxelization import my_voxelization

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/espresso_repro_audit_20261207'


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--microbatches',type=int,nargs='+',default=[1,2],choices=[1,2,4,8,16,32,64])
    parser.add_argument('--memory-cap-gib',type=float,default=44)
    parser.add_argument('--modes',nargs='+',default=['full_vision','triplane_only'],
                        choices=['full_vision','triplane_only'])
    parser.add_argument('--output',type=Path,required=True,help='기존 결과를 덮어쓰지 않는 새 JSON 경로')
    parser.add_argument('--steps',type=int,default=5)
    parser.add_argument('--warmup-steps',type=int,default=2)
    parser.add_argument('--concurrent-training',action='store_true',help='같은 GPU에서 다른 학습과 동시 실행하는 경우 표시')
    parser.add_argument('--dry-run',action='store_true',help='CUDA를 초기화하지 않고 CLI와 경로만 검증')
    args=parser.parse_args(argv)
    if not np.isfinite(args.memory_cap_gib) or args.memory_cap_gib<=0:
        parser.error('--memory-cap-gib는 양의 유한한 값이어야 함')
    if args.warmup_steps<0 or args.steps<=args.warmup_steps:
        parser.error('--steps는 --warmup-steps보다 커야 하며 warmup은 0 이상이어야 함')
    args.output=args.output.resolve()
    if args.output.exists():
        parser.error(f'기존 결과는 덮어쓰지 않음: {args.output}')
    return args


class ProbePartField(PartFieldEncoder):
    def train(self, mode=True):
        nn.Module.train(self,mode)
        if self.probe_mode=='triplane_only':self.pvcnn.eval()
        return self

    def forward(self,xyz):
        pc=self.normalize(xyz.float())
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if self.probe_mode=='triplane_only':
                with torch.no_grad():planes=self.pvcnn(pc,pc)
            else:planes=self.pvcnn(pc,pc)
            planes=self.triplane_transformer(planes)
            feat=sample_triplane_feat(planes[:,:,64:],pc)
        return feat.float()


def gradients(model):
    groups={}
    for prefix in ('vision.pvcnn.pc_encoder.encoder.0','vision.pvcnn.pc_encoder.encoder.1',
                   'vision.pvcnn.pc_encoder.encoder.2','vision.pvcnn.pc_encoder.encoder.3',
                   'vision.pvcnn.unet_encoder','vision.triplane_transformer','text','point_in','layers'):
        params=[p for n,p in model.named_parameters() if n.startswith(prefix)]
        grads=[p.grad for p in params if p.grad is not None]
        groups[prefix]=dict(parameters=sum(p.numel() for p in params),
                           requires_grad=sum(p.numel() for p in params if p.requires_grad),
                           gradient_parameters=sum(g.numel() for g in grads),
                           finite=all(bool(torch.isfinite(g).all()) for g in grads),
                           nonzero=sum(bool(g.abs().max()>0) for g in grads),
                           tensors=len(params))
    return groups


def synchronize():torch.cuda.synchronize()


def probe(mode,batch_size,partfield,data,steps=5,warmup_steps=2):
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    np.random.seed(42)
    row=dict(mode=mode,microbatch=batch_size,global_batch=64,
             accumulation_steps=64//batch_size)
    model=optimizer=parameters=batch=xyz=target=loss=logits=norm=None
    times=[]
    optimizer_times=[]
    try:
        # 초기 모델 이동 또는 optimizer state 생성 중 OOM도 기록하고 다음 구성을 계속한다.
        model=Espresso3D(partfield).cuda()
        model.vision.__class__=ProbePartField
        model.vision.probe_mode=mode
        model.vision.requires_grad_(True)
        if mode=='triplane_only':model.vision.pvcnn.requires_grad_(False)
        model.train()
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=1e-5,weight_decay=1e-3,fused=True)
        batch=collate_laso([data[i] for i in range(batch_size)])
        xyz,target=batch['xyz'].cuda(),batch['heatmap'].cuda()
        row['total_trainable']=sum(p.numel() for p in parameters)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            synchronize(); started=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(xyz,batch['texts'])
                loss,_,_=bce_dice_loss(logits,target)
            loss.backward()
            synchronize(); fb=time.perf_counter()-started
            if step==0:row['gradient_audit']=gradients(model)
            synchronize(); started=time.perf_counter()
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True)
            optimizer.step()
            synchronize(); opt=time.perf_counter()-started
            if step>=warmup_steps:
                times.append(fb);optimizer_times.append(opt)
            print(mode,batch_size,step,'loss',float(loss.detach()),'fb',fb,'opt',opt,flush=True)
        row.update(success=True,forward_backward_seconds=float(np.median(times)),
                   optimizer_clip_seconds=float(np.median(optimizer_times)),
                   forward_backward_seconds_samples=times,optimizer_seconds_samples=optimizer_times,
                   last_loss=float(loss.detach()),last_gradient_norm=float(norm))
        row['estimated_global_batch64_seconds']=row['forward_backward_seconds']*(64//batch_size)+row['optimizer_clip_seconds']
        row['estimated_seen_50epoch_train_hours']=row['estimated_global_batch64_seconds']*252*50/3600
        row['estimated_unseen_50epoch_train_hours']=row['estimated_global_batch64_seconds']*181*50/3600
    except Exception as e:
        row.update(success=False,error_type=type(e).__name__,error=str(e),
                   oom=isinstance(e,torch.cuda.OutOfMemoryError))
    row['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
    row['peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
    del model,optimizer,parameters,batch,xyz,target,loss,logits,norm
    gc.collect();torch.cuda.empty_cache()
    return row


def main():
    args=arguments()
    if args.dry_run:
        print(json.dumps(dict(vars(args),output=str(args.output),split='train',cuda_initialized=torch.cuda.is_initialized()),
                         indent=2,ensure_ascii=False))
        return
    started=time.time()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    capacity=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0,args.memory_cap_gib*2**30/capacity),0)
    result=dict(scope='gradient, timing, memory feasibility only; no accuracy/reproduction comparison',
                precision='bf16 mixed',gpu=torch.cuda.get_device_name(),concurrent_training=args.concurrent_training,
                memory_cap_gib=args.memory_cap_gib,benchmark_steps=args.steps,warmup_steps=args.warmup_steps,
                input_split='train',microbatches=args.microbatches,modes=args.modes,
                estimate_note='microbatch별 계산량 외삽이며 전체 학습의 확정 ETA가 아님')
    features=torch.randn(1,4,20,device='cuda',requires_grad=True)
    coords=torch.randint(0,8,(1,3,20),device='cuda')
    try:
        my_voxelization(features,coords,8).square().mean().backward()
        result['standalone_voxelization_backward']=dict(success=True)
    except Exception as e:
        result['standalone_voxelization_backward']=dict(success=False,error_type=type(e).__name__,error=str(e))
    del features,coords
    assets=json.loads((ROOT/'runs/asset_manifest.json').read_text())
    # 실제 train 입력으로 gradient 계산 가능 여부만 확인하며 점수는 계산하지 않는다.
    data=LASO(str(ROOT/'data/LASO_dataset'),'train','seen')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result['probes']=[]
    for mode in args.modes:
        for batch in args.microbatches:
            result['probes'].append(probe(mode,batch,assets['partfield']['files']['model_objaverse.ckpt'],
                                         data,args.steps,args.warmup_steps))
            args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    result['seconds']=time.time()-started
    result['limitations']=['단기 microbatch 벤치마크 외삽이며 전체 학습의 확정 ETA가 아님. GPU 동시 사용 여부도 확인해야 함.',
                          '예상시간은 forward/backward와 optimizer만 포함하며 val,checkpoint,I/O는 제외함.',
                          'global batch64는 gradient accumulation의 계산량 추정이며 원래 batch64와 모든 수치가 같다는 뜻이 아님.',
                          '기존 PartField 기본 use_point_scatter=True에서는 PVCNN 첫 block 출력만 사용되어 후속 block은 loss gradient가 없을 수 있음.',
                          'probe 가중치는 저장하지 않으며 정량 성능/재현 성공을 판단하지 않음.']
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

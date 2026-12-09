"""기존 Affogato50 가중치로 LASO 학습. PartField 고정/미세조정을 비교한다.

기존 실행을 수정하지 않는 별도 실행기. Affogato는 두 GPU DDP와 정확한 global
batch 64를 사용한다. 같은 물체의 query는 계산만 공유하며 loss는 각 쌍에 동일 가중치다.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'espresso'))
sys.path.insert(0, str(ROOT))
from espresso.model import Espresso3D, PartFieldEncoder
from espresso.data import collate_laso
from espresso.metrics import bce_dice_loss, batch_metrics, summarize
from experiments.train_espresso_baseline import EpochLASO, atomic_json, append_json, check_official_metrics, cached_features


class TrainablePartField(PartFieldEncoder):
    def forward(self, xyz):
        return PartFieldEncoder.forward.__wrapped__(self, xyz)


class TransferEspresso(Espresso3D):
    def __init__(self, checkpoint, finetune_vision=False):
        super().__init__(checkpoint)
        if finetune_vision:
            self.vision.__class__=TrainablePartField
        self.vision.requires_grad_(finetune_vision)
        self.vision.eval()

    def forward(self, xyz, texts, obj_index=None, point_feat=None):
        if obj_index is None:
            return super().forward(xyz, texts, point_feat=point_feat)
        # global 64를 5의 배수로 반올림하지 않는다. 경계의 1..4 query도 그대로 사용한다.
        feature = self.vision(xyz) if point_feat is None else point_feat
        indices = obj_index.tolist()
        by_count = {}
        for obj in range(len(xyz)):
            rows = [i for i, value in enumerate(indices) if value == obj]
            by_count.setdefault(len(rows), []).append((obj, rows))
        predictions, order = [], []
        for count, group in sorted(by_count.items()):
            assert count > 0
            objects = [obj for obj, _ in group]
            rows = [i for _, values in group for i in values]
            predictions.append(super().forward(xyz[objects], [texts[i] for i in rows],
                                                point_feat=feature[objects]))
            order.extend(rows)
        return torch.cat(predictions)[torch.tensor(order, device=xyz.device).argsort()]


class AffogatoPairs(Dataset):
    def __init__(self, root, ids):
        self.root, self.ids = root, ids
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.ids)*5

    def __getitem__(self, index):
        obj, query = divmod(int(index), 5)
        if obj not in self.cache:
            path = self.root/self.ids[obj]
            array = np.load(path/'xyzc.npy', allow_pickle=False).astype(np.float32)
            meta = json.loads((path/'queries.json').read_text())[0]
            assert array.shape == (16384, 8) and np.isfinite(array).all(), self.ids[obj]
            assert array[:, 3:].min() >= 0 and array[:, 3:].max() <= 1, self.ids[obj]
            assert len(meta['queries']) == 5 and all(isinstance(q, str) and q.strip() for q in meta['queries'])
            self.cache[obj] = (torch.from_numpy(array[:, :3].copy()),
                               torch.from_numpy(array[:, 3:].T.copy()), meta['queries'])
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
        xyz, gt, texts = self.cache[obj]
        return dict(xyz=xyz, heatmap=gt[query], text=texts[query], obj=obj, pair_index=int(index))


def collate_affogato(rows):
    objects, xyz, index = {}, [], []
    for row in rows:
        if row['obj'] not in objects:
            objects[row['obj']] = len(xyz)
            xyz.append(row['xyz'])
        index.append(objects[row['obj']])
    return dict(xyz=torch.stack(xyz), heatmap=torch.stack([r['heatmap'] for r in rows]),
                texts=[r['text'] for r in rows], obj_index=torch.tensor(index),
                pair_index=torch.tensor([r['pair_index'] for r in rows]))


class PairBatchSampler(Sampler):
    def __init__(self, objects, batch=64, rank=0, world=1, seed=42, shuffle=True, pairs_per_object=5):
        self.objects, self.batch, self.rank, self.world = objects, batch, rank, world
        self.seed, self.shuffle, self.epoch, self.start_batch = seed, shuffle, 0, 0
        self.pairs_per_object = pairs_per_object

    def __len__(self):
        return math.ceil(self.objects*self.pairs_per_object/self.batch)

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed+self.epoch)
        objs = torch.randperm(self.objects, generator=gen) if self.shuffle else torch.arange(self.objects)
        # query 순서도 epoch마다 섞되 한 epoch에 모든 (object,query)를 정확히 한 번 사용한다.
        k = self.pairs_per_object
        queries = torch.rand((self.objects, k), generator=gen).argsort(1) if self.shuffle else torch.arange(k).expand(self.objects, -1)
        pairs = (objs[:, None]*k+queries).flatten().tolist()
        edges = list(range(0, len(pairs), self.batch)) + [len(pairs)]
        if self.world > 1 and edges[-1]-edges[-2] < self.world:
            # 끝에 한 쌍만 남으면 직전 batch에서 한 쌍을 옮긴다. 중복·유실 없이 최대64 유지.
            edges[-2] = edges[-1]-self.world
        for batch_id in range(self.start_batch, len(edges)-1):
            block = pairs[edges[batch_id]:edges[batch_id+1]]
            left, right = len(block)*self.rank//self.world, len(block)*(self.rank+1)//self.world
            assert right > left, '마지막 global batch가 GPU 수보다 작음'
            yield block[left:right]


def cpu_audit():
    for objects in [7, 13, 31, 64, 150100]:
        a = PairBatchSampler(objects, rank=0, world=2)
        b = PairBatchSampler(objects, rank=1, world=2)
        all_pairs = []
        for x, y in zip(a, b):
            assert len(x)+len(y) <= 64 and not set(x)&set(y)
            all_pairs.extend(x+y)
        assert len(all_pairs) == len(set(all_pairs)) == objects*5
        assert min(all_pairs) == 0 and max(all_pairs) == objects*5-1
    for count in [16120,11558]:
        sampler = PairBatchSampler(count,pairs_per_object=1)
        sampler.epoch = 9
        batches = list(sampler)
        sampler.start_batch = 3
        assert list(sampler) == batches[3:]
    return dict(exact_pair_coverage=True, exact_global_batch=64, no_rank_overlap=True,
                no_drop_last=True, laso_mid_epoch_order_resume=True, metrics=check_official_metrics())


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def restore_rng(value):
    random.setstate(value['python']); np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch']); torch.cuda.set_rng_state(value['cuda'])


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, tmp); tmp.replace(path)


def weights(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['affogato','laso'], required=True)
    p.add_argument('--setting', choices=['seen','unseen'], default='seen')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init', type=Path)
    p.add_argument('--init-nonvision', action='store_true', help='기존 decoder+text 전용 checkpoint; vision만 공식 가중치로 보완')
    p.add_argument('--prior-protocol', type=Path)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--microbatch', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--text-lr', type=float, default=5e-6)
    p.add_argument('--vision-lr', type=float, default=1e-5)
    p.add_argument('--finetune-vision', action='store_true')
    p.add_argument('--cache-root', type=Path, default=ROOT/'runs/architecture_overnight/features')
    p.add_argument('--cache-rms-tolerance', type=float, default=float(torch.finfo(torch.bfloat16).eps))
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--weight-decay', type=float, default=1e-3)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--smoke-steps', type=int, default=0)
    p.add_argument('--smoke-objects', type=int, default=64)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--cpu-check', action='store_true')
    return p.parse_args()


def make_loader(data, sampler, collate, workers, seed):
    return DataLoader(data, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                      persistent_workers=workers>0, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed),
                      **(dict(prefetch_factor=2) if workers else {}))


@torch.no_grad()
def evaluate(model, loader, device, microbatch=32, limit=0, output=None, cache=None):
    model.eval()
    measurements, predictions, targets, heldout = [], [], [], []
    loss_sum, count = 0., 0
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        size = len(batch['texts'])
        # Affogato는 object mapping을 보존해서 평가한다.
        slices = [(0,size)] if batch.get('obj_index') is not None else [(j,min(size,j+microbatch)) for j in range(0,size,microbatch)]
        for left, right in slices:
            grouped = batch.get('obj_index') is not None
            xyz = (batch['xyz'] if grouped else batch['xyz'][left:right]).to(device)
            gt = batch['heatmap'][left:right].to(device)
            features = cache[batch['shape_idx'][left:right].to(device)].float() if cache is not None else None
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(xyz, batch['texts'][left:right], obj_index=batch.get('obj_index'), point_feat=features)
            loss_sum += float(bce_dice_loss(logits, gt)[0])*(right-left)
            pred, target = logits.sigmoid().float().cpu().numpy(), gt.cpu().numpy()
            measurements.append(batch_metrics(pred, target))
            count += len(pred)
            if output:
                predictions.append(pred); targets.append(target)
                if 'heldout' in batch:
                    heldout.extend(batch['heldout'][left:right].tolist())
    values = np.concatenate(measurements)
    result = dict(summarize(values), loss=loss_sum/count)
    if heldout:
        mask = np.array(heldout, dtype=bool)
        result['heldout'] = summarize(values[mask])
        result['retained'] = summarize(values[~mask])
    if output:
        np.savez_compressed(output, prediction=np.concatenate(predictions), target=np.concatenate(targets), metrics=values,
                            heldout=np.array(heldout, dtype=bool))
    model.train()
    return result


def main():
    a = arguments()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    if a.cpu_check:
        print(json.dumps(cpu_audit(), ensure_ascii=False)); return
    rank, world, local = int(os.environ.get('RANK',0)), int(os.environ.get('WORLD_SIZE',1)), int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local); device = torch.device('cuda',local)
    if world > 1:
        from datetime import timedelta
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if (a.out/'protocol.json').exists() and not a.resume:
        raise RuntimeError('기존 실행 덮어쓰기 금지')
    a.out.mkdir(parents=True, exist_ok=True); (a.out/'ckpt').mkdir(exist_ok=True)
    if a.stage == 'affogato':
        if a.smoke_steps:
            completed = sorted((a.data_root/'preparation').glob('*.tar.gz.json'))
            ids = sorted({i for p in completed for i in json.loads(p.read_text())['object_ids']})
            train_ids = [i for i in ids if zlib.crc32(i.encode())%1000>=7][:a.smoke_objects]
            val_ids = [i for i in ids if zlib.crc32(i.encode())%1000<7][:8]
            assert len(train_ids) == a.smoke_objects and val_ids
        else:
            train_ids = (a.data_root/'train_ids.txt').read_text().splitlines()
            val_ids = (a.data_root/'val_ids.txt').read_text().splitlines()
        assert not set(train_ids)&set(val_ids)
        train, val = AffogatoPairs(a.data_root,train_ids), AffogatoPairs(a.data_root,val_ids)
        sampler = PairBatchSampler(len(train_ids), rank=rank, world=world, seed=a.seed)
        loader = make_loader(train,sampler,collate_affogato,a.workers,a.seed+rank)
        val_loader = make_loader(val,PairBatchSampler(len(val_ids),batch=20,shuffle=False),collate_affogato,a.workers,a.seed)
    else:
        assert world == 1 and a.init
        train, val = [EpochLASO(a.data_root,s,a.setting,a.seed) for s in ['train','val']]
        assert len(train) == (16120 if a.setting=='seen' else 11558) and len(val)==1215
        sampler = PairBatchSampler(len(train),seed=a.seed,pairs_per_object=1)
        loader = make_loader(train,sampler,collate_laso,a.workers,a.seed)
        val_loader = DataLoader(val,batch_size=64,shuffle=False,collate_fn=collate_laso,num_workers=a.workers,
                                pin_memory=True,persistent_workers=a.workers>0,generator=torch.Generator().manual_seed(a.seed))
    assets = json.loads((ROOT/'runs/asset_manifest.json').read_text())
    model = TransferEspresso(assets['partfield']['files']['model_objaverse.ckpt'],a.finetune_vision).to(device)
    initialization = {'official_encoders': {k:assets[k] for k in ['partfield','recap','tokenizer']}}
    if a.init:
        state = torch.load(a.init,map_location='cpu',weights_only=False,mmap=True)
        if a.init_nonvision:
            assert a.stage=='laso' and not any(k.startswith('vision.') for k in state['model'])
            expected={k for k in model.state_dict() if k.startswith('vision.')}
            missing,unexpected=model.load_state_dict(state['model'],strict=False)
            assert set(missing)==expected and not unexpected, (missing,unexpected)
            assert len(state['model'])==387
        else:
            model.load_state_dict(state['model'],strict=True)
        initialization.update(checkpoint=str(a.init), epoch=state['epoch'],
                              step=state.get('step'),nonvision_only=a.init_nonvision,
                              checkpoint_sha256=hashlib.sha256(a.init.read_bytes()).hexdigest())
        if a.prior_protocol:
            initialization['prior_protocol']=json.loads(a.prior_protocol.read_text())
        del state
    dec, txt = model.trainable_parameters(); vis = list(model.vision.parameters())
    assert all(p.requires_grad==a.finetune_vision for p in vis)
    parameters = dec+txt+([p for p in vis if p.requires_grad] if a.finetune_vision else [])
    groups=[dict(params=dec,lr=a.lr,name='decoder'),dict(params=txt,lr=a.text_lr,name='text')]
    base_lrs = [a.lr,a.text_lr]
    if a.finetune_vision:
        groups.append(dict(params=vis,lr=a.vision_lr,name='vision'));base_lrs.append(a.vision_lr)
    opt = torch.optim.AdamW(groups,weight_decay=a.weight_decay,fused=True)
    total_steps = len(loader)*a.epochs
    protocol = dict(config=vars(a), stage=a.stage, setting=a.setting, world_size=world,
        counts=dict(train_pairs=len(train),val_pairs=len(val)),global_batch_size=64,drop_last=False,
        vision_trainable=a.finetune_vision,text_trainable=True,decoder_trainable=True,
        vision_mode=('trainable weights, eval statistics' if a.finetune_vision else 'frozen weights and eval statistics'),
        n_points=16384 if a.stage=='affogato' else 2048,augmentation=False,
        paper='https://arxiv.org/html/2506.12009v2',initialization=initialization,
        loss='BCE + positive/negative Dice, equal weights',precision='BF16 autocast, FP32 parameters',
        optimizer='AdamW fused, weight_decay=0.001, betas=(0.9,0.999)',scheduler='300 step warmup + cosine, floor 0.01',
        checkpoint_selection=(f'Affogato final epoch{a.epochs}' if a.stage=='affogato' else
                              'LASO best validation aIoU; also evaluate final epoch50; test is not used for selection'),
        assumptions=['Affogato에서는 고정한 PartField를 LASO에서 고정/미세조정 비교. 본문/서플의 모순은 미해결.',
                     'Affogato 사전학습 이력은 initialization.prior_protocol에 별도 기록. 현재 LASO 조건과 합치지 않음.',
                     'LASO의 고정 PartField 특징은 입력 identity와 실제 encoder 출력 parity 검사 후 기존 cache를 사용.',
                     '공식 decoder 세부값/optimizer/lr/선정 규칙은 미공개. 기존 재구현의 설정을 명시해 사용.',
                     'batch64를 global pair 수로 해석. Affogato object 순서를 섞고 모든 5 query를 epoch마다 사용.',
                     'Affogato validation은 object ID hash에 의한 자체 holdout이며 공식 human-verified test가 아님.',
                     'GT/질문/16,384점을 그대로 사용하며 추가 회전·크기 증강 없음.',
                     'LASO에서는 Question1..14 학습, Question0 검증/test. unseen 조합을 train에서만 제외.'],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'espresso/espresso/model.py',ROOT/'espresso/espresso/metrics.py',ROOT/'experiments/train_espresso_baseline.py']})
    if rank == 0:
        if not a.resume:
            atomic_json(a.out/'protocol.json',protocol)
        atomic_json(a.out/'audit_cpu.json',cpu_audit())
    caches, cache_audit = {}, {}
    if a.stage == 'laso' and not a.finetune_vision:
        caches = {s:cached_features(model,d,a,cache_audit) for s,d in [('train',train),('val',val)]}
        atomic_json(a.out/'cache_audit.json',cache_audit)
    step, start_epoch, start_batch, best, elapsed_before = 0,0,0,-1.,0.
    if a.resume:
        state = torch.load(a.out/'ckpt/last.pt',map_location='cpu',weights_only=False,mmap=True)
        old = state['protocol']
        for name in ['stage','setting','world_size','global_batch_size','source_sha256']:
            assert old[name] == protocol[name], name
        for name in ['epochs','seed','microbatch','lr','text_lr','vision_lr','weight_decay','warmup','finetune_vision']:
            assert old['config'][name] == vars(a)[name], name
        model.load_state_dict(state['model'],strict=True); opt.load_state_dict(state['optimizer'])
        step,start_epoch,start_batch,best,elapsed_before = [state[k] for k in ['step','next_epoch','next_batch','best','elapsed_seconds']]
        restore_rng(state['rng_by_rank'][rank]); del state
    wrapped = DistributedDataParallel(model,device_ids=[local],find_unused_parameters=True,
                                       broadcast_buffers=False,gradient_as_bucket_view=True) if world>1 else model
    started = time.perf_counter(); last_log_time=started; last_log_step=step
    def elapsed(): return elapsed_before+time.perf_counter()-started
    def checkpoint(epoch,next_epoch,next_batch,improved=False):
        states = [None]*world if rank==0 else None
        if world>1: dist.gather_object(rng(),states,dst=0)
        else: states=[rng()]
        if rank==0:
            state = dict(model=weights(model),optimizer=opt.state_dict(),epoch=epoch,step=step,
                next_epoch=next_epoch,next_batch=next_batch,best=best,rng_by_rank=states,
                elapsed_seconds=elapsed(),protocol=protocol,total_steps=total_steps)
            save(a.out/'ckpt/last.pt',state)
            if improved:
                save(a.out/'ckpt/best.pt',dict(model=state['model'],epoch=epoch,step=step,metrics=last_val,protocol=protocol))
        if world>1: dist.barrier()
    last_val = None
    for epoch in range(start_epoch,a.epochs):
        sampler.epoch=epoch; sampler.start_batch=start_batch if epoch==start_epoch else 0
        if a.stage=='laso':
            train.shared_epoch.value=epoch
        model.train()
        for iteration,batch in enumerate(loader):
            batch_id = iteration+(start_batch if epoch==start_epoch else 0)
            optimizer_scale = min(1.,(step+1)/a.warmup)*(.01+.99*.5*(1+math.cos(math.pi*min(1.,step/max(1,total_steps)))))
            for group,base_lr in zip(opt.param_groups,base_lrs): group['lr']=base_lr*optimizer_scale
            opt.zero_grad(set_to_none=True)
            count=len(batch['texts']); global_count=torch.tensor(float(count),device=device)
            if world>1: dist.all_reduce(global_count)
            # Affogato 한 rank의 실제 32쌍을 함께 처리한다. LASO는 microbatch로 메모리를 제한한다.
            slices=[(0,count)] if a.stage=='affogato' else [(s,min(count,s+a.microbatch)) for s in range(0,count,a.microbatch)]
            loss_value=0.
            for left,right in slices:
                grouped=a.stage=='affogato'
                xyz=(batch['xyz'] if grouped else batch['xyz'][left:right]).to(device,non_blocking=True)
                target=batch['heatmap'][left:right].to(device,non_blocking=True)
                features=caches['train'][batch['shape_idx'][left:right].to(device)].float() if caches else None
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=wrapped(xyz,batch['texts'][left:right],obj_index=batch.get('obj_index'),point_feat=features)
                    loss=bce_dice_loss(logits,target)[0]*(right-left)*world/global_count
                if not bool(torch.isfinite(loss)): raise RuntimeError('유한하지 않은 loss')
                loss.backward(); loss_value+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True)
            if step==0:
                gradients={name:dict(trainable=sum(p.numel() for p in group if p.requires_grad),
                    nonzero_tensors=sum(p.grad is not None and bool(p.grad.detach().abs().max()>0) for p in group))
                    for name,group in [('vision',vis),('text',txt),('decoder',dec)]}
                if a.finetune_vision:
                    assert gradients['vision']['nonzero_tensors']>0 and gradients['vision']['trainable']>0
                else:
                    assert gradients['vision']['nonzero_tensors']==0 and gradients['vision']['trainable']==0
                assert gradients['text']['nonzero_tensors']>0 and gradients['decoder']['nonzero_tensors']>0
                if rank==0: atomic_json(a.out/'gradient_audit.json',gradients)
            opt.step(); step+=1
            report=torch.tensor(loss_value,device=device)
            if world>1: dist.all_reduce(report); report/=world
            if step%a.log_every==0 or step<=3 or (a.smoke_steps and step>=a.smoke_steps):
                now=time.perf_counter(); sec=(now-last_log_time)/(step-last_log_step)
                status=dict(state='training',stage=a.stage,setting=a.setting,epoch=epoch+1,batch=batch_id+1,
                    step=step,total_steps=total_steps,steps_per_epoch=len(loader),loss=float(report),
                    grad_norm=float(norm),lr=[g['lr'] for g in opt.param_groups],seconds_per_step=sec,
                    eta_training_seconds=(total_steps-step)*sec,elapsed_seconds=elapsed(),
                    gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30,best_val_aIoU=best,
                    time_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),last_val=last_val)
                if rank==0:
                    append_json(a.out/'train_log.jsonl',status); atomic_json(a.out/'status.json',status)
                    print(json.dumps(status),flush=True)
                last_log_time=now; last_log_step=step
            if a.smoke_steps and step>=a.smoke_steps:
                if rank==0:
                    last_val=evaluate(model,val_loader,device,limit=1,cache=caches.get('val'))
                    atomic_json(a.out/'smoke_validation.json',last_val)
                if world>1: dist.barrier()
                checkpoint(epoch,epoch,batch_id+1)
                if rank==0:
                    cp=torch.load(a.out/'ckpt/last.pt',map_location='cpu',weights_only=False,mmap=True)
                    assert all(torch.equal(v.detach().cpu(),cp['model'][k]) for k,v in model.state_dict().items())
                    atomic_json(a.out/'smoke_pass.json',dict(checkpoint_exact_reload=True,gradients_nonzero=True,vision_frozen=not a.finetune_vision,
                        actual_global_batch=int(global_count),step=step,world_size=world,validation=last_val))
                if world>1: dist.destroy_process_group()
                return
            if step%a.save_every==0 and batch_id+1<len(loader):
                checkpoint(epoch,epoch,batch_id+1)
                last_log_time=time.perf_counter(); last_log_step=step
        val_started=time.perf_counter()
        if rank==0:
            last_val=evaluate(model,val_loader,device,cache=caches.get('val'))
            append_json(a.out/'val_log.jsonl',dict(epoch=epoch+1,step=step,seconds=time.perf_counter()-val_started,**last_val))
            improved=last_val['aIoU']>best
            if improved: best=last_val['aIoU']
        else: improved=False
        if world>1:
            info=[best,improved]; dist.broadcast_object_list(info,src=0); best,improved=info
        checkpoint(epoch+1,epoch+1,0,improved)
        if rank==0:
            atomic_json(a.out/'status.json',dict(state='epoch_complete',epoch=epoch+1,step=step,
                total_steps=total_steps,best_val_aIoU=best,last_val=last_val,elapsed_seconds=elapsed()))
        start_batch=0; last_log_time=time.perf_counter(); last_log_step=step
    if rank==0:
        save(a.out/'ckpt/final.pt',dict(model=weights(model),epoch=a.epochs,step=step,protocol=protocol))
        if a.stage=='laso':
            test=EpochLASO(a.data_root,'test',a.setting,a.seed)
            assert len(test)==2416
            test_cache=cached_features(model,test,a,cache_audit) if not a.finetune_vision else None
            if cache_audit: atomic_json(a.out/'cache_audit.json',cache_audit)
            test_loader=DataLoader(test,batch_size=64,shuffle=False,collate_fn=collate_laso,
                num_workers=a.workers,pin_memory=True,generator=torch.Generator().manual_seed(a.seed))
            results={}
            for name in ['best','final']:
                cp=torch.load(a.out/f'ckpt/{name}.pt',map_location='cpu',weights_only=False,mmap=True)
                model.load_state_dict(cp['model'],strict=True)
                results[name]=dict(checkpoint_epoch=cp['epoch'],**evaluate(model,test_loader,device,
                    output=a.out/f'test_{name}_predictions.npz',cache=test_cache))
                atomic_json(a.out/'test_metrics.json',results)
        atomic_json(a.out/'status.json',dict(state='complete',epoch=a.epochs,step=step,best_val_aIoU=best,
            elapsed_seconds=elapsed(),time_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()))
    if world>1:
        dist.barrier(); dist.destroy_process_group()

if __name__=='__main__':
    main()

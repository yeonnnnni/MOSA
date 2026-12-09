"""PartField만 여러 GPU에 분산하는 독립 속도/수치 진단. 기존 학습은 변경하지 않는다.

--cpu-check는 CUDA 초기화 없이 의미상 분할/합산과 state key를 검사한다.
GPU 실행은 CUDA_VISIBLE_DEVICES로 명시한 GPU가 모두 유휴 상태일 때만 허용한다.
원래 학습 checkpoint, validation, test는 읽지 않으며 공식 encoder로 새로 초기화한다.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'espresso'))
from experiments.train_espresso_vision_finetune import EspressoVisionFinetune, micro_slices
from experiments.train_espresso_baseline import EpochLASO, loader_for, atomic_json, rng_state, restore_rng
from espresso.metrics import bce_dice_loss
from experiments.espresso_parallel_gradients import (
    establish_single_gpu_gradient_reference,restore_known_unused_zero_gradients)


class VisionParallelEspresso(EspressoVisionFinetune):
    """모듈 wrapper 없이 vision만 분산하여 기존 model/optimizer state key를 보존한다."""
    def __init__(self, partfield_ckpt, device_ids=(0,)):
        super().__init__(partfield_ckpt)
        self.vision_device_ids = tuple(device_ids)

    def vision_features(self, xyz):
        if len(self.vision_device_ids) == 1:
            return self.vision(xyz)
        return nn.parallel.data_parallel(self.vision, (xyz,), device_ids=self.vision_device_ids,
                                        output_device=self.vision_device_ids[0], dim=0)

    def forward(self, xyz, texts, obj_index=None, point_feat=None):
        if point_feat is None:
            point_feat = self.vision_features(xyz)
        return super().forward(xyz, texts, obj_index=obj_index, point_feat=point_feat)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='새 결과 JSON 경로; 기존 파일 덮어쓰기 금지')
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--device-counts', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--setting', choices=['seen', 'unseen'], default='seen')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/LASO_dataset')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--microbatch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=6, help='warmup을 제외한 측정 global step 수')
    parser.add_argument('--warmup-steps', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--memory-cap-gib', type=float, default=80)
    args = parser.parse_args()
    if args.batch_size != 64 or args.microbatch != 32:
        parser.error('기존 실행 비교를 위해 global batch64 / microbatch32를 유지해야 함')
    if args.steps < 1 or args.warmup_steps < 1:
        parser.error('측정 및 warmup step은 각각 1 이상이어야 함')
    if args.device_counts[0] != 1 or len(set(args.device_counts)) != len(args.device_counts):
        parser.error('device-counts는 1부터 시작하고 중복이 없어야 함')
    if any(count not in (1, 2, 4) for count in args.device_counts):
        parser.error('지원 GPU 수는 1, 2, 4임')
    if args.out.exists():
        parser.error('기존 결과를 덮어쓰지 않음. 새 --out을 지정해야 함')
    return args


def cpu_check():
    """CPU의 공유 파라미터 합산은 의미상 검사이며 실제 CUDA 통신 검증이 아니다."""
    torch.manual_seed(319)
    toy = VisionParallelEspresso.__new__(VisionParallelEspresso)
    nn.Module.__init__(toy)
    toy.vision = nn.Sequential(nn.Linear(3, 7), nn.BatchNorm1d(7), nn.Dropout(.3), nn.Linear(7, 2)).double().eval()
    toy.vision_device_ids = (0,)
    reference = copy.deepcopy(toy.vision)
    keys_before = list(toy.state_dict())
    ids_before = [id(p) for p in toy.parameters()]
    buffers_before = {name: value.clone() for name, value in toy.named_buffers()}
    optimizer = torch.optim.AdamW(toy.parameters(), lr=1e-5)
    optimizer_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    calls = []

    def cpu_data_parallel(module, inputs, device_ids, output_device, dim):
        assert output_device == device_ids[0] == 0 and dim == 0
        chunks = torch.chunk(inputs[0], len(device_ids), dim=0)
        calls.append([len(chunk) for chunk in chunks])
        return torch.cat([module(chunk) for chunk in chunks], dim=0)

    records = []
    with patch.object(nn.parallel, 'data_parallel', side_effect=cpu_data_parallel):
        for count in (32, 56, 38, 17, 1):
            # 첫 좌표가 sample index이므로 잘못된 gather 순서도 결과 차이로 검출된다.
            xyz = torch.randn(count, 3, dtype=torch.float64)
            xyz[:, 0] = torch.arange(count)
            expected = reference(xyz)
            reference.zero_grad(set_to_none=True)
            (expected.square().sum() / count).backward()
            for devices in (1, 2, 4):
                toy.vision_device_ids = tuple(range(devices))
                toy.zero_grad(set_to_none=True)
                actual = toy.vision_features(xyz)
                (actual.square().sum() / count).backward()
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                maximum = 0.0
                for parameter, original in zip(toy.vision.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, original.grad, rtol=1e-11, atol=1e-11)
                    maximum = max(maximum, float((parameter.grad - original.grad).abs().max()))
                records.append(dict(samples=count,devices=devices,gradient_max_error=maximum,
                                    output_max_error=float((actual-expected).detach().abs().max())))
        # 실제 subclass가 추출한 feature를 원래 head forward에 전달하는지 검사한다.
        with patch.object(EspressoVisionFinetune, 'forward',
                          lambda self, xyz, texts, obj_index=None, point_feat=None: point_feat):
            torch.testing.assert_close(toy(xyz, ['query'] * len(xyz)), reference(xyz))
    assert list(toy.state_dict()) == keys_before
    assert [id(p) for p in toy.parameters()] == ids_before == optimizer_ids
    assert not any(module.training for module in toy.vision.modules())
    assert all(torch.equal(value, buffers_before[name]) for name, value in toy.named_buffers())
    assert not torch.cuda.is_initialized()
    return dict(passed=True,checks=records,state_keys_unchanged=True,parameter_and_optimizer_ids_unchanged=True,
                frozen_statistics_unchanged=True,forward_feature_handoff_passed=True,
                sample_chunk_sizes=calls,cuda_initialized=False,
                limits='CPU는 샘플 순서와 gradient 합산 의미만 검증함. CUDA scatter/replicate/gather/reduce 및 커널은 GPU smoke에서 검증해야 함.')


def idle_gpu_snapshot(required):
    """CUDA 초기화 전에 유휴 여부 검사. 타 프로세스를 중단하거나 예외 허용하지 않는다."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != required or any(not value.strip().startswith('GPU-') for value in visible):
        raise RuntimeError('CUDA_VISIBLE_DEVICES에는 사용할 GPU UUID만 정확히 지정해야 함. 미사용 GPU의 RNG 초기화도 방지함')
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in raw.strip().splitlines():
        index, uuid, memory, utilization = [part.strip() for part in line.split(',')]
        rows.append(dict(index=int(index),uuid=uuid,memory_used_mib=int(memory),utilization=int(utilization)))
    chosen = []
    for token in visible[:required]:
        matches = [row for row in rows if token.strip() == str(row['index']) or row['uuid'].startswith(token.strip())]
        if len(matches) != 1:
            raise RuntimeError(f'GPU mapping이 모호함: {token}')
        chosen.append(matches[0])
    if len({row['uuid'] for row in chosen}) != required:
        raise RuntimeError('동일 GPU가 중복 지정됨')
    process_output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                              '--format=csv,noheader,nounits'], text=True)
    processes = []
    for line in process_output.strip().splitlines():
        parts = [part.strip() for part in line.split(',', 2)]
        if len(parts) == 3 and parts[0] in {row['uuid'] for row in chosen}:
            processes.append(dict(uuid=parts[0],pid=parts[1],process=parts[2]))
    if processes or any(row['memory_used_mib'] > 512 or row['utilization'] > 5 for row in chosen):
        raise RuntimeError('GPU가 유휴 상태가 아님. 기존 작업을 건드리지 않고 종료함: '
                           + json.dumps(dict(gpus=chosen,processes=processes)))
    return dict(visible=visible,selected=chosen,compute_processes=processes)


def synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def parameter_sample(model):
    """각 gradient에서 최대 1024개 값을 균등 추출. 전체 gradient의 동등성 주장은 하지 않는다."""
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            gradient = parameter.grad.detach().flatten()
            result[name] = gradient[::max(1, math.ceil(gradient.numel()/1024))].float().cpu().clone()
    return result


def gradient_difference(reference, actual):
    assert set(reference) == set(actual), 'gradient가 존재하는 파라미터 집합이 달라짐'
    result = {}
    for prefix in ('vision.', 'text.', 'decoder'):
        names = [name for name in reference if (not name.startswith(('vision.', 'text.')) if prefix == 'decoder' else name.startswith(prefix))]
        denominator = difference = 0.0
        maximum = 0.0
        for name in names:
            ref, value = reference[name].double(), actual[name].double()
            assert bool(torch.isfinite(value).all())
            denominator += float(ref.square().sum())
            difference += float((ref-value).square().sum())
            maximum = max(maximum, float((ref-value).abs().max()))
        result[prefix] = dict(sampled_gradient_relative_rms=math.sqrt(difference/max(denominator,1e-30)),
                              sampled_gradient_max_absolute_error=maximum,tensors=len(names))
    return result


def parity_run(model, batch, initial_rng):
    restore_rng(initial_rng)
    model.train()
    model.zero_grad(set_to_none=True)
    xyz, target = batch['xyz'][:32].cuda(), batch['heatmap'][:32].cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features = model.vision_features(xyz)
        logits = model(xyz, batch['texts'][:32], point_feat=features)
        loss = bce_dice_loss(logits, target)[0]
    loss.backward()
    synchronize(model.vision_device_ids)
    if len(model.vision_device_ids)==1:
        establish_single_gpu_gradient_reference(model)
    restored_unused=restore_known_unused_zero_gradients(model)
    if restored_unused['restored_none_count']:
        print(json.dumps(dict(unused_gradient_audit=restored_unused)),flush=True)
    gradients = parameter_sample(model)
    if not any(name.startswith('vision.pvcnn.pc_encoder.encoder.0') for name in gradients):
        raise RuntimeError('primary vision에 backward gradient가 도착하지 않음')
    if any(name.startswith(tuple(f'vision.pvcnn.pc_encoder.encoder.{i}' for i in (1, 2, 3))) for name in gradients):
        raise RuntimeError('원본과 달리 미사용 PVCNN block에 gradient가 생김')
    output = dict(loss=float(loss.detach()),features=features.detach().cpu(),logits=logits.detach().cpu(),gradients=gradients,
                  unused_gradient_audit=restored_unused)
    model.zero_grad(set_to_none=True)
    del features, logits, loss, xyz, target
    return output


def tensor_difference(reference, value):
    reference, value = reference.double(), value.double()
    return dict(relative_rms=float((reference-value).square().mean().sqrt()/reference.square().mean().sqrt().clamp_min(1e-30)),
                max_absolute_error=float((reference-value).abs().max()))


def run_benchmark(args, cpu_result):
    idle = idle_gpu_snapshot(max(args.device_counts))
    if not torch.cuda.is_available() or torch.cuda.device_count() != max(args.device_counts):
        raise RuntimeError('요청한 CUDA GPU가 노출되지 않음')
    devices = list(range(max(args.device_counts)))
    torch.cuda.set_device(0)
    for device in devices:
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1,args.memory_cap_gib*2**30/capacity),device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    assets = json.loads((ROOT/'runs/asset_manifest.json').read_text())
    model = VisionParallelEspresso(assets['partfield']['files']['model_objaverse.ckpt']).cuda(0)
    initial_weights = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    initial_rng = rng_state()
    state_keys = list(model.state_dict())
    parameter_ids = [id(parameter) for parameter in model.parameters()]
    data = EpochLASO(args.data_root,'train',args.setting,args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    batches = list(itertools.islice(loader_for(data,args,True,generator),args.steps+args.warmup_steps))
    assert len(batches) == args.steps+args.warmup_steps
    result = dict(done=False,cpu_audit=cpu_result,config=vars(args),idle_before_cuda=idle,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  gradient_helper_sha256=hashlib.sha256((ROOT/'experiments/espresso_parallel_gradients.py').read_bytes()).hexdigest(),
                  initialization='official PartField and Recap-CLIP; fresh decoder; no training checkpoint',
                  dataset='LASO train only; no validation/test',global_batch=64,microbatch=32,
                  state_keys_preserved=True,parameter_ids_preserved=True,eval_statistics=True,
                  precision_note='2 GPU는 vision 입력이 16+16, 4 GPU는 8+8+8+8이므로 BF16 batch shape와 합산 순서가 달라지는 별도 수치 조건임.',
                  timing_note='동일 train batch를 CPU에 미리 준비함. GPU 통신/복제/forward/backward/clip/optimizer 포함, 실제 data loader 대기는 제외함.',
                  optimizer_note='모든 모드를 동일 초기 가중치/빈 AdamW state/RNG에서 시작함. 각 모드 수치 차이에 따라 이후 moment는 달라질 수 있음.',
                  gpu_modes=[])
    atomic_json(args.out,result)
    reference = None
    for count in args.device_counts:
        active = list(range(count))
        model.vision_device_ids = tuple(active)
        model.load_state_dict(initial_weights,strict=True)
        restore_rng(initial_rng)
        model.train()
        assert not any(module.training for module in model.vision.modules())
        assert list(model.state_dict()) == state_keys and [id(p) for p in model.parameters()] == parameter_ids
        current = parity_run(model,batches[0],initial_rng)
        result['single_gpu_gradient_reference']=model.parallel_gradient_reference
        if reference is None:
            reference = current
            repeated = parity_run(model,batches[0],initial_rng)
            parity = dict(single_gpu_self_repeat_features=tensor_difference(reference['features'],repeated['features']),
                          single_gpu_self_repeat_logits=tensor_difference(reference['logits'],repeated['logits']),
                          single_gpu_self_repeat_gradients=gradient_difference(reference['gradients'],repeated['gradients']))
            del repeated
        else:
            parity = dict(features_vs_single=tensor_difference(reference['features'],current['features']),
                          logits_vs_single=tensor_difference(reference['logits'],current['logits']),
                          loss_absolute_difference=abs(reference['loss']-current['loss']),
                          sampled_gradients_vs_single=gradient_difference(reference['gradients'],current['gradients']),
                          unused_gradient_audit=current['unused_gradient_audit'])
            del current
        decoder,text = model.trainable_parameters()
        vision = list(model.vision.parameters())
        parameters = decoder+text+vision
        optimizer = torch.optim.AdamW([dict(params=decoder,lr=1e-4),dict(params=text,lr=5e-6),
                                      dict(params=vision,lr=1e-5)],betas=(.9,.999),weight_decay=1e-3,fused=True)
        assert not optimizer.state
        restore_rng(initial_rng)
        for device in devices:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        records = []
        for index,batch in enumerate(batches):
            multiplier=min(1.,(index+1)/300)*(.01+.99*.5*(1+math.cos(math.pi*index/(50*math.ceil(len(data)/64)))))
            for group,base in zip(optimizer.param_groups,(1e-4,5e-6,1e-5)):
                group['lr']=base*multiplier
            synchronize(active)
            started=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_total=0.0
            for start,stop,weight in micro_slices(len(batch['texts']),32):
                xyz,target=batch['xyz'][start:stop].cuda(non_blocking=True),batch['heatmap'][start:stop].cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(xyz,batch['texts'][start:stop])
                    loss=bce_dice_loss(logits,target)[0]
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                (loss*weight).backward()
                loss_total+=float(loss.detach())*weight
                del xyz,target,logits,loss
            synchronize(active)
            backward_end=time.perf_counter()
            restored_unused=restore_known_unused_zero_gradients(model)
            norm=nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            assert all(parameters_by_name.grad is None and parameters_by_name not in optimizer.state
                       for name,parameters_by_name in model.named_parameters()
                       if name in model.parallel_gradient_reference['known_unused_names'])
            synchronize(active)
            record=dict(step=index+1,warmup=index<args.warmup_steps,seconds=time.perf_counter()-started,
                        forward_backward_seconds=backward_end-started,loss=loss_total,gradient_norm=float(norm),
                        unused_zero_grads_restored=restored_unused['restored_none_count'])
            records.append(record)
            print(json.dumps(dict(gpus=count,**record)),flush=True)
        measured=records[args.warmup_steps:]
        entry=dict(gpus=count,vision_samples_per_device=32//count,parity=parity,steps=records,
                   median_seconds_per_global_step=statistics.median(row['seconds'] for row in measured),
                   median_forward_backward_seconds=statistics.median(row['forward_backward_seconds'] for row in measured),
                   peak_allocated_gib={str(device):torch.cuda.max_memory_allocated(device)/2**30 for device in active},
                   peak_reserved_gib={str(device):torch.cuda.max_memory_reserved(device)/2**30 for device in active})
        result['gpu_modes'].append(entry)
        atomic_json(args.out,result)
        del optimizer
        model.zero_grad(set_to_none=True)
        gc.collect()
        for device in devices:
            with torch.cuda.device(device):torch.cuda.empty_cache()
    baseline=result['gpu_modes'][0]['median_seconds_per_global_step']
    for entry in result['gpu_modes']:
        entry['speedup_vs_single']=baseline/entry['median_seconds_per_global_step']
    result.update(done=True,changed_existing_training=False,recommendation='실측 속도 및 수치 오차 확인 후 별도 결정. 이 파일은 기존 학습을 전환하지 않음.')
    atomic_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k in ('done','gpu_modes')},default=str),flush=True)


def main():
    args=arguments()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cpu_result=cpu_check()
    if args.cpu_check:
        atomic_json(args.out,cpu_result)
        print(json.dumps(cpu_result,ensure_ascii=False))
        return
    try:
        run_benchmark(args,cpu_result)
    except BaseException as exc:
        result=json.loads(args.out.read_text()) if args.out.exists() else dict(cpu_audit=cpu_result)
        result.update(done=False,error=repr(exc))
        atomic_json(args.out,result)
        raise


if __name__=='__main__':
    main()

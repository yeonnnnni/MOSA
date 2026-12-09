"""DataParallel이 만든 미사용 파라미터의 0 gradient만 원래 None으로 되돌린다."""
from __future__ import annotations
import math
import torch

UNUSED_PREFIXES=tuple(f'vision.pvcnn.pc_encoder.encoder.{index}.' for index in (1,2,3))


def establish_single_gpu_gradient_reference(model):
    """실제 single GPU backward 직후 호출하며 파라미터/optimizer는 변경하지 않는다."""
    parameters=dict(model.named_parameters())
    unused=sorted(name for name in parameters if name.startswith(UNUSED_PREFIXES))
    if not unused or any(parameters[name].grad is not None for name in unused):
        raise RuntimeError('known-unused block이 single GPU에서도 grad=None인지 확인하지 못함')
    reference=dict(known_unused_names=unused,
                   active_gradient_names=sorted(name for name,p in parameters.items() if p.grad is not None))
    model.parallel_gradient_reference=reference
    return reference


def restore_known_unused_zero_gradients(model):
    """0 이외 값 또는 검증하지 않은 extra/missing gradient는 즉시 실패시킨다."""
    reference=getattr(model,'parallel_gradient_reference',None)
    if reference is None:
        raise RuntimeError('single GPU backward의 gradient 기준을 먼저 확인해야 함')
    parameters=dict(model.named_parameters())
    active={name for name,p in parameters.items() if p.grad is not None}
    expected=set(reference['active_gradient_names'])
    unused=set(reference['known_unused_names'])
    unexpected=sorted(active-expected-unused)
    missing=sorted(expected-active)
    if unexpected or missing:
        raise RuntimeError(f'미검증 gradient 집합 차이: extra={unexpected}, missing={missing}')
    names=sorted(active & unused)
    if names:
        norms=torch.stack(torch._foreach_norm([parameters[name].grad.detach() for name in names],float('inf'))).cpu().tolist()
        rows=[dict(name=name,absolute_max=float(value),exactly_zero=value==0.0)
              for name,value in zip(names,norms)]
        if any(not math.isfinite(row['absolute_max']) or not row['exactly_zero'] for row in rows):
            raise RuntimeError(f'미사용 block의 추가 gradient가 정확한 0이 아님: {rows}')
        for name in names:parameters[name].grad=None
    else:rows=[]
    assert {name for name,p in parameters.items() if p.grad is not None}==expected
    return dict(restored_none_count=len(names),restored_gradients=rows,
                active_gradient_names_match_single_gpu=True,
                optimizer_note='원 single GPU의 grad=None과 동일하게 AdamW state 생성 및 weight decay를 건너뜀')

"""질문·가중치·대상점을 고정하고 입력 좌표계와 다른 물체의 영향을 비교한다.

standard: 대상 물체만 입력하고 원래 bbox 정규화.
matched: 전체 장면으로 정규화한 좌표에서 대상점만 남기고 추가 정규화 우회.
scene: 전체 장면을 원래 baseline에 입력. 대상점 지표를 동일하게 비교.
GT 경계를 이용한 matched 조건은 원인 분석용 대조군이며 추론 방법 제안이 아니다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_rule_baseline import build_model, digest, metrics, ORIGINAL_KO
from espresso.model import PartFieldEncoder
from espresso.data import laso_is_heldout


def predict(model, points, query):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(points, [query]).sigmoid().float().cpu().numpy()[0]


def predict_frame(model, points, query):
    """원본 forward를 재사용하면서 두 좌표 정규화 호출만 identity로 대체한다."""
    descriptor = PartFieldEncoder.__dict__['normalize']
    calls = []
    observations = []

    def identity(xyz):
        assert xyz.dtype == torch.float32 and torch.equal(xyz, points)
        calls.append(xyz.shape[1])
        return xyz

    def capture_vision(module, inputs):
        assert torch.equal(inputs[0], points) and torch.equal(inputs[1], points)
        observations.append('vision')

    def capture_position(module, inputs):
        assert torch.equal(inputs[0], points)
        observations.append('position')

    handles = [model.vision.pvcnn.register_forward_pre_hook(capture_vision),
               model.pos.register_forward_pre_hook(capture_position)]
    try:
        with patch.object(PartFieldEncoder, 'normalize', staticmethod(identity)):
            prediction = predict(model, points, query)
    finally:
        for handle in handles:
            handle.remove()
    assert PartFieldEncoder.__dict__['normalize'] is descriptor
    assert calls == [points.shape[1], points.shape[1]]
    assert observations == ['vision', 'position']
    return prediction, dict(normalize_calls=len(calls), vision_position_input_exact=True,
                            normalize_restored=True)


def differences(a, b):
    d = np.abs(a - b)
    return dict(mean=float(d.mean()), max=float(d.max()), p99=float(np.quantile(d, .99)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', choices=['seen', 'unseen'], required=True)
    parser.add_argument('--preview', type=Path, default=ROOT / 'runs/scene_rule_preview_20261208')
    parser.add_argument('--reference', type=Path, default=ROOT / 'runs/scene_rule_baseline_20261208')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/scene_frame_control_20261208')
    args = parser.parse_args()
    out = args.out / args.setting
    out.mkdir(parents=True, exist_ok=False)
    (out / 'predictions').mkdir()
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    manifest_path = args.preview / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    scenes = [s for s in manifest['scenes'] if s['n_targets'] == 1]
    assert len(scenes) == 15
    reference_path = args.reference / args.setting / 'results.json'
    reference = json.loads(reference_path.read_text())
    old_cases = {c['scene_id']: c for c in reference['cases'] if c['query_variant'] == 'original'}
    checkpoint = Path(reference['checkpoint'])
    checksum = digest(checkpoint)
    assert checksum == reference['checkpoint_sha256']
    question_path = ROOT / 'data/LASO_dataset/Affordance-Question.csv'
    table = pd.read_csv(question_path)
    questions = {(str(r.Object).lower(), r.Affordance): r.Question0 for _, r in table.iterrows()}
    source_paths = [Path(__file__), ROOT / 'experiments/evaluate_scene_rule_baseline.py',
                    ROOT / 'espresso/espresso/model.py', ROOT / 'espresso/espresso/metrics.py',
                    manifest_path, question_path, reference_path]
    source_paths += sorted((ROOT / 'espresso/partfield').rglob('*.py'))
    protocol = dict(
        setting=args.setting, checkpoint=str(checkpoint), checkpoint_sha256=checksum,
        metric_units={'aIoU': 'percent', 'AUC': 'percent', 'SIM': 'percent', 'MAE': '0..1'},
        source_sha256={str(p): digest(p) for p in source_paths},
        input_manifest=str(manifest_path), split='val', training_run=False,
        query_policy='LASO Question0 exact, identical in all three conditions',
        scope='15 single-target preview cases; two-target plural wording condition excluded',
        conditions={
            'standard': 'target-only xyz, original per-input bbox normalization',
            'matched': 'target-only xyz in full-scene normalized frame; skip both outer bbox normalizations',
            'scene': 'full scene xyz, original bbox normalization; evaluate target points separately'},
        matched_features='recompute PartField from target points only; never crop full-scene features',
        boundary_usage='known source membership used only for diagnostic target crop and scoring',
        primary_metric_domain='same original 2048 target points and original soft GT in all conditions',
        precision='CUDA BF16 autocast; float32 outputs; TF32 allowed; batch size 1',
        outer_normalization='bbox center to origin, longest side to 1.8',
        internal_normalization='original PVCNN/InstanceNorm/GroupNorm behavior unchanged',
        limitations=[
            'standard to matched changes size and position jointly, not size alone',
            'matched to scene adds all effects of other points including feature statistics and attention',
            'known-boundary matched crop is a diagnostic control, not a deployable proposed method',
            '15 paired examples from four target-shape/affordance pairs, not whole-dataset performance'],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), started_at=datetime.now(timezone.utc).isoformat())
    (out / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    model, epoch = build_model(checkpoint, args.setting)
    assert epoch == reference['selected_epoch']
    print(f'{args.setting}: epoch {epoch} 전체 가중치 복원 완료', flush=True)
    standard_cache, cases = {}, []
    whole_frame_parity = None
    for s in scenes:
        with np.load(s['npz_file'], allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        target = data['target_mask'].astype(bool)
        assert target.sum() == 2048
        pair = (s['target_class'], s['affordance'])
        query = questions[pair]
        old = old_cases[s['scene_id']]
        assert query == old['query_en']
        obj = next(o for o in s['objects'] if o['is_target'])
        isolated = torch.from_numpy(data['isolated_xyz'][obj['object_index']].astype(np.float32)).unsqueeze(0).cuda()
        whole = torch.from_numpy(data['xyz'].astype(np.float32)).unsqueeze(0).cuda()
        standard_xyz = PartFieldEncoder.normalize(isolated)
        scene_xyz = PartFieldEncoder.normalize(whole)
        target_t = torch.from_numpy(target).cuda()
        matched_xyz = scene_xyz[:, target_t].clone()
        assert matched_xyz.shape == (1, 2048, 3)
        assert torch.equal(matched_xyz, scene_xyz[:, target_t])
        assert float(matched_xyz.abs().max()) <= .900001
        cache_key = (obj['source_id'], query)
        if cache_key not in standard_cache:
            standard_cache[cache_key] = predict(model, isolated, query)
        standard_pred = standard_cache[cache_key]
        matched_pred, coordinate_audit = predict_frame(model, matched_xyz, query)
        scene_pred = predict(model, whole, query)
        if whole_frame_parity is None:
            externally_normalized_pred, whole_check = predict_frame(model, scene_xyz, query)
            whole_frame_parity = dict(scene_id=s['scene_id'], **whole_check,
                                     output_difference=differences(scene_pred, externally_normalized_pred))
            # 동일 좌표·동일 forward 비교이며 GPU scatter의 작은 수치 차이를 허용한다.
            assert whole_frame_parity['output_difference']['max'] <= .01
        gt = data['gt']
        gt_target = gt[target]
        values = {'standard': metrics(standard_pred, gt_target),
                  'matched': metrics(matched_pred, gt_target),
                  'scene_target': metrics(scene_pred[target], gt_target),
                  'scene_all': metrics(scene_pred, gt)}
        with np.load(old['prediction_file'], allow_pickle=False) as previous:
            assert np.array_equal(previous['gt'], gt) and np.array_equal(previous['xyz'], data['xyz'])
            parity = {'standard': differences(standard_pred, previous['isolated_pred'][target]),
                      'scene': differences(scene_pred, previous['pred'])}
        assert max(v['max'] for v in parity.values()) <= .03
        standard_np = standard_xyz[0].cpu().numpy()
        matched_np = matched_xyz[0].cpu().numpy()
        scene_np = scene_xyz[0].cpu().numpy()
        # 정규화 후 가장 긴 변을 기준으로 크기 비율을 계산한다.
        ratio = float(np.ptp(matched_np, axis=0).max() / np.ptp(standard_np, axis=0).max())
        path = out / 'predictions' / (s['scene_id'] + '.npz')
        np.savez_compressed(path, standard_xyz=standard_np, matched_xyz=matched_np,
                            scene_xyz=scene_np, gt_target=gt_target, gt_scene=gt,
                            target_mask=target, object_index=data['object_index'],
                            original_point_index=data['original_point_index'][target],
                            pred_standard=standard_pred, pred_matched=matched_pred, pred_scene=scene_pred)
        row = {k: s[k] for k in ('scene_id', 'family', 'layout', 'target_class', 'affordance',
                                 'n_objects', 'n_targets', 'n_points', 'gap')}
        row.update(query_en=query, query_ko=ORIGINAL_KO[pair], query_variant='original',
                   target_source_id=obj['source_id'], heldout_pair=bool(laso_is_heldout(*pair)),
                   prediction_file=str(path.resolve()), metrics=values,
                   geometry={'target_scale_ratio': ratio,
                             'standard_bbox_center': ((standard_np.min(0) + standard_np.max(0)) / 2).tolist(),
                             'matched_bbox_center': ((matched_np.min(0) + matched_np.max(0)) / 2).tolist()},
                   coordinate_audit=coordinate_audit, baseline_parity=parity,
                   differences_aIoU_pp={
                       'matched_minus_standard': values['matched']['aIoU'] - values['standard']['aIoU'],
                       'scene_target_minus_matched': values['scene_target']['aIoU'] - values['matched']['aIoU']})
        cases.append(row)
        print(json.dumps({'scene_id': s['scene_id'],
                          'target_aIoU': {k: values[k]['aIoU'] for k in ('standard', 'matched', 'scene_target')}},
                         ensure_ascii=False), flush=True)
    assert len(cases) == 15 and len(standard_cache) == 4
    assert all(digest(p) == protocol['source_sha256'][str(p)] for p in source_paths)
    result = dict(**protocol, selected_epoch=epoch, cases=cases, whole_frame_parity=whole_frame_parity,
                  elapsed_seconds=time.perf_counter() - start,
                  peak_gpu_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                  finished_at=datetime.now(timezone.utc).isoformat())
    (out / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({'finished': True, 'setting': args.setting,
                      'seconds': result['elapsed_seconds'], 'whole_frame_parity': whole_frame_parity},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

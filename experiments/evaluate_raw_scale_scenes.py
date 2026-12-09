"""원본 크기 합성 장면에서 전체 축소와 크기 유지 입력의 공간 처리·예측을 비교한다.

모델 가중치와 기존 소스는 변경하지 않는다. 크기 유지 조건은 장면 중심만
이동하고 vision과 decoder의 바깥 bbox 정규화 두 곳만 일시적으로 우회한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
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
from experiments.evaluate_scene_rule_baseline import build_model, digest, metrics
from experiments.evaluate_scene_frame_control import predict, predict_frame
from espresso.model import PartFieldEncoder
from espresso.data import laso_is_heldout


def instrumented_predict(model, points, query, preserve, expected_frame):
    """실제 voxel forward의 입력과 clamp 결과, triplane 샘플 좌표를 기록한다."""
    voxel = []
    first_voxel = []
    sampling = []
    module_source = importlib.import_module('espresso.model')
    original_sample = module_source.sample_triplane_feat

    def voxel_hook(name):
        def capture(module, inputs, output):
            coords = inputs[1].detach().float()
            assert module.scale_pvcnn and not module.normalize
            assert torch.allclose(coords.transpose(1, 2), expected_frame, atol=3e-7, rtol=1e-6)
            before = (coords + 1) / 2 * module.r
            after = output[1].detach().float()
            assert torch.equal(after, before.clamp(0, module.r - 1))
            outside = (coords.abs() > 1).any(dim=1)
            clamped = ((before < 0) | (before > module.r - 1)).any(dim=1)
            rounded = after.round()
            spatial = (2 * rounded / module.r - 1).transpose(1, 2)
            voxel.append(dict(
                module=name, r=module.r, n_points=coords.shape[-1],
                outside_cube_fraction=float(outside.float().mean()),
                clamped_fraction=float(clamped.float().mean()),
                in_cube_clamped_fraction=float((clamped & ~outside).float().mean()),
                unique_voxel_count=int(torch.unique(rounded[0].T, dim=0).shape[0]),
                input_min=coords.amin((0, 2)).cpu().tolist(),
                input_max=coords.amax((0, 2)).cpu().tolist(),
                actual_clamp_verified=True))
            if not first_voxel:
                assert module.r == 32
                first_voxel.append(spatial[0].cpu().numpy())
        return capture

    def sample_wrapper(features, positions):
        assert torch.equal(positions, expected_frame)
        pairs = {'xy': (0, 1), 'yz': (1, 2), 'xz': (0, 2)}
        sampling.append({p: float((positions[:, :, list(axes)].abs() > 1).any(-1).float().mean())
                         for p, axes in pairs.items()})
        return original_sample(features, positions)

    handles = [m.register_forward_hook(voxel_hook(n)) for n, m in model.named_modules()
               if m.__class__.__name__ == 'Voxelization']
    assert len(handles) == 4
    try:
        with patch.object(module_source, 'sample_triplane_feat', sample_wrapper):
            if preserve:
                prediction, check = predict_frame(model, points, query)
            else:
                prediction = predict(model, points, query)
                check = {'original_forward': True}
    finally:
        for handle in handles:
            handle.remove()
    assert len(voxel) == 4 and len(sampling) == 1
    diagnostic = dict(
        outside_cube_fraction=float((expected_frame.abs() > 1).any(-1).float().mean()),
        voxel=voxel, triplane_border_sample_fraction=sampling[0],
        triplane_sample_positions_exact=True,
        original_sample_function_restored=module_source.sample_triplane_feat is original_sample,
        coordinate_audit=check)
    return prediction, diagnostic, first_voxel[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', required=True, choices=['seen', 'unseen'])
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/raw_scale_scene_20261208')
    args = parser.parse_args()
    out = args.run / args.setting
    out.mkdir(exist_ok=False)
    (out / 'predictions').mkdir()
    (out / 'geometries').mkdir()
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    manifest_path = args.run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['scenes']) == 21
    checkpoint = ROOT / f'runs/local_aug_final50_20261207_2154/snapshots/{args.setting}/best.pt'
    table = pd.read_csv(ROOT / 'data/LASO_dataset/Affordance-Question.csv')
    questions = {(str(r.Object).lower(), r.Affordance): r.Question0 for _, r in table.iterrows()}
    source_paths = [Path(__file__), ROOT / 'experiments/evaluate_scene_frame_control.py',
                    ROOT / 'experiments/evaluate_scene_rule_baseline.py',
                    ROOT / 'espresso/espresso/model.py', ROOT / 'espresso/espresso/metrics.py',
                    manifest_path, ROOT / 'data/LASO_dataset/Affordance-Question.csv']
    source_paths += sorted((ROOT / 'espresso/partfield').rglob('*.py'))
    protocol = dict(
        setting=args.setting, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        source_sha256={str(p): digest(p) for p in source_paths},
        input_manifest=str(manifest_path), split='val', training_run=False,
        query_policy='LASO Question0 exact, identical for both conditions',
        model_input='whole-scene xyz + query only; no object IDs, GT masks, or boundaries',
        point_policy='2048 original points per object; translation only during assembly',
        conditions={
            'normalized': 'original model forward; full-scene bbox center and longest side 1.8',
            'preserved': 'full-scene bbox center only; skip both outer normalizations; original size retained'},
        spatial_diagnostic='actual forward hooks on all four Voxelization modules and triplane sample call',
        note='clamp changes voxel spatial assignments, not stored point coordinates or point count',
        metric_units={'aIoU': 'percent', 'AUC': 'percent', 'SIM': 'percent', 'MAE': '0..1'},
        precision='CUDA BF16 autocast; float32 outputs; TF32 allowed; batch 1',
        limitations=[
            '21 queries on six geometries from three selected validation objects, not datasetwide performance',
            'no-shrink also changes positional encoding and learned input distribution, not clipping alone',
            'raw LASO normalized sizes are not real-world metric sizes',
            'contact layout is geometric point contact; gravity, occlusion and physical support are not simulated',
            'in-cube voxel clamping can occur near coarse-grid positive borders; distinguish outside-cube points'],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), started_at=datetime.now(timezone.utc).isoformat())
    (out / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    print(f'{args.setting}: 전체 checkpoint 로딩 시작', flush=True)
    model, epoch = build_model(checkpoint, args.setting)
    print(f'{args.setting}: epoch {epoch} 복원 완료', flush=True)
    geometries, cases = {}, []
    for scene in manifest['scenes']:
        with np.load(scene['npz_file'], allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        whole = torch.from_numpy(data['xyz'].astype(np.float32)).unsqueeze(0).cuda()
        center = (whole.amin(1, keepdim=True) + whole.amax(1, keepdim=True)) / 2
        preserved = whole - center
        normalized = PartFieldEncoder.normalize(whole)
        assert len(data['xyz']) == scene['n_objects'] * 2048
        assert scene['n_objects'] in (2, 3)
        query = questions[(scene['target_class'], scene['affordance'])]
        assert query == scene['query_en']
        geometry_id = f"{scene['family']}_{scene['layout']}"
        predictions, diagnostics, voxel_xyz = {}, {}, {}
        for mode, points, frame in [('normalized', whole, normalized), ('preserved', preserved, preserved)]:
            pred, diag, coords = instrumented_predict(model, points, query, mode == 'preserved', frame)
            assert pred.shape == data['gt'].shape and np.isfinite(pred).all()
            predictions[mode], diagnostics[mode], voxel_xyz[mode] = pred, diag, coords
        normalized_np, preserved_np = normalized[0].cpu().numpy(), preserved[0].cpu().numpy()
        if geometry_id not in geometries:
            gp = out / 'geometries' / f'{geometry_id}.npz'
            np.savez_compressed(gp, normalized_xyz=normalized_np, preserved_xyz=preserved_np,
                                object_index=data['object_index'],
                                normalized_voxel32_xyz=voxel_xyz['normalized'],
                                preserved_voxel32_xyz=voxel_xyz['preserved'])
            geometries[geometry_id] = dict(
                geometry_id=geometry_id, family=scene['family'], layout=scene['layout'],
                n_objects=scene['n_objects'], n_points=scene['n_points'],
                npz_file=str(gp.resolve()), diagnostics=diagnostics, assembly_geometry=scene['geometry'])
        else:
            assert diagnostics == geometries[geometry_id]['diagnostics']
            with np.load(geometries[geometry_id]['npz_file']) as prior:
                assert np.array_equal(normalized_np, prior['normalized_xyz'])
                assert np.array_equal(preserved_np, prior['preserved_xyz'])
        gt, target = data['gt'], data['target_mask'].astype(bool)
        assert target.sum() == 2048
        values = {mode: {'target': metrics(pred[target], gt[target]), 'scene': metrics(pred, gt)}
                  for mode, pred in predictions.items()}
        pp = out / 'predictions' / f"{scene['scene_id']}.npz"
        np.savez_compressed(pp, normalized_xyz=normalized_np, preserved_xyz=preserved_np,
                            gt=gt, target_mask=target, object_index=data['object_index'],
                            original_point_index=data['original_point_index'],
                            pred_normalized=predictions['normalized'], pred_preserved=predictions['preserved'])
        row = {k: scene[k] for k in ('scene_id', 'family', 'layout', 'gap', 'query_en', 'query_ko',
                                     'n_objects', 'n_points', 'n_targets', 'target_class', 'affordance')}
        row.update(geometry_id=geometry_id, prediction_file=str(pp.resolve()), metrics=values,
                   heldout_pair=bool(laso_is_heldout(scene['target_class'], scene['affordance'])),
                   source_npz_sha256=digest(scene['npz_file']))
        cases.append(row)
        print(json.dumps({'scene_id': scene['scene_id'], 'target_aIoU': {
            mode: v['target']['aIoU'] for mode, v in values.items()}}, ensure_ascii=False), flush=True)
    assert len(cases) == 21 and len(geometries) == 6
    assert all(digest(p) == protocol['source_sha256'][str(p)] for p in source_paths)
    result = dict(**protocol, selected_epoch=epoch, cases=cases, geometries=geometries,
                  elapsed_seconds=time.perf_counter() - start,
                  peak_gpu_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                  finished_at=datetime.now(timezone.utc).isoformat())
    (out / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({'finished': True, 'setting': args.setting, 'seconds': result['elapsed_seconds']},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

"""같은 LASO 형상·질문·원본 간격으로 일렬/꺾인 배치의 baseline을 비교한다.

기존 단일 물체 checkpoint를 그대로 평가하며 추가 학습은 하지 않는다.
배치 변경으로 장면 정규화 배율과 물체 위치도 달라지는 실제 입력 조건 비교다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_scene_rule_baseline import build_model, digest, metrics, ORIGINAL_KO
from espresso.model import PartFieldEncoder
from espresso.data import laso_is_heldout

PAIRS = [('mug', 'grasp'), ('mug', 'contain'), ('bag', 'lift'), ('chair', 'sit')]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', required=True, choices=['seen', 'unseen'])
    parser.add_argument('--input', type=Path, default=ROOT / 'runs/scene_layout_candidates_20261208')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/layout_baseline_comparison_20261208')
    args = parser.parse_args()
    output = args.out / args.setting
    output.mkdir(parents=True, exist_ok=False)
    (output / 'predictions').mkdir()
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    manifest_path = args.input / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    scenes = [s for s in manifest['scenes'] if s['n_objects'] == 3]
    assert len(scenes) == 6
    anno_path = ROOT / 'data/LASO_dataset/anno_val.pkl'
    with anno_path.open('rb') as stream:
        annotations = pickle.load(stream)
    records, source_classes = {}, {}
    for r in annotations:
        sid, cls, aff = str(r['shape_id']), str(r['class']).lower(), str(r['affordance'])
        key = (sid, aff)
        mask = np.asarray(r['mask'], dtype=np.float32)
        if key in records:
            np.testing.assert_array_equal(records[key], mask)
        records[key] = mask
        if sid in source_classes:
            assert source_classes[sid] == cls
        source_classes[sid] = cls
    questions_path = ROOT / 'data/LASO_dataset/Affordance-Question.csv'
    table = pd.read_csv(questions_path)
    questions = {(str(r.Object).lower(), r.Affordance): r.Question0 for _, r in table.iterrows()}
    input_arrays = {}
    for scene in scenes:
        with np.load(scene['npz_file']) as z:
            data = {k: z[k] for k in z.files}
        assert data['xyz'].shape == (6144, 3)
        np.testing.assert_array_equal(data['object_index'], np.repeat(np.arange(3), 2048))
        np.testing.assert_array_equal(data['original_point_index'], np.tile(np.arange(2048), 3))
        assert [source_classes[o['source_id']] for o in scene['objects']] == ['mug', 'bag', 'chair']
        input_arrays[scene['scene_id']] = data
    lookup = {s['scene_id']: s for s in scenes}
    pair_audit = []
    for gap in ('touch', 'near', 'far'):
        line, bend = lookup[f'line3_{gap}'], lookup[f'bend3_{gap}']
        a, b = input_arrays[line['scene_id']], input_arrays[bend['scene_id']]
        assert line['gap'] == bend['gap'] and line['gap_ratio'] == bend['gap_ratio']
        assert [o['source_id'] for o in line['objects']] == [o['source_id'] for o in bend['objects']]
        np.testing.assert_array_equal(a['isolated_xyz'], b['isolated_xyz'])
        np.testing.assert_array_equal(a['xyz'][:4096], b['xyz'][:4096])
        np.testing.assert_array_equal(a['object_index'], b['object_index'])
        pair_audit.append(dict(gap_key=gap, same_sources=True, same_raw_gap=True,
                               cup_bag_raw_coordinates_exact=True,
                               only_chair_placement_changes_before_normalization=True))
    checkpoint = ROOT / f'runs/local_aug_final50_20261207_2154/snapshots/{args.setting}/best.pt'
    sources = [Path(__file__), ROOT / 'experiments/evaluate_scene_rule_baseline.py',
               ROOT / 'espresso/espresso/model.py', ROOT / 'espresso/espresso/metrics.py',
               manifest_path, anno_path, questions_path]
    sources += sorted((ROOT / 'espresso/partfield').rglob('*.py'))
    protocol = dict(
        setting=args.setting, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        source_sha256={str(p): digest(p) for p in sources}, input_manifest=str(manifest_path),
        data_split='val', training_run=False,
        model_input='whole-scene xyz + LASO Question0 only; no object IDs, masks, or object boundaries',
        geometry_policy='same 3 original LASO shapes; 2048 points each; no objectwise resizing or rotation',
        normalization='original full-scene bbox center and common scale to longest side 1.8',
        question_policy='four exact LASO Question0 strings; identical across both layouts and all gaps',
        gt_policy='target original soft GT; other two object masks are zero; IDs used only for GT and diagnostic metrics',
        vision_features='recomputed from each entire geometry once, reused across its questions without cache rounding',
        precision='CUDA BF16 autocast, float32 scores, TF32 allowed, batch 1',
        metric_units={'aIoU': 'percent', 'AUC': 'percent', 'SIM': 'percent', 'MAE': '0..1'},
        non_target_positive_threshold=0.5,
        pair_audit=pair_audit,
        limitations=[
            'three selected validation shapes and four object-affordance pairs, not a datasetwide benchmark',
            'layout changes relative positions, common normalization scale, and normalized gaps jointly',
            'both layouts are synthetic geometric contact examples, without gravity, ground alignment, or scan occlusion',
            'unseen denotes checkpoint training protocol; not all four target pairs are held out'],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), started_at=datetime.now(timezone.utc).isoformat())
    (output / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    print(f'{args.setting}: checkpoint 복원 시작', flush=True)
    model, epoch = build_model(checkpoint, args.setting)
    print(f'{args.setting}: epoch {epoch} strict 복원 완료', flush=True)
    cases, isolated_cache = [], {}
    for scene in scenes:
        data = input_arrays[scene['scene_id']]
        whole = torch.from_numpy(data['xyz'].astype(np.float32)).unsqueeze(0).cuda()
        normalized = PartFieldEncoder.normalize(whole)[0].cpu().numpy()
        np.testing.assert_allclose(normalized, data['normalized_xyz'], atol=3e-7, rtol=1e-6)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            point_feat = model.vision(whole)
        for cls, aff in PAIRS:
            target_index = next(i for i, obj in enumerate(scene['objects'])
                                if source_classes[obj['source_id']] == cls)
            sid = scene['objects'][target_index]['source_id']
            target = data['object_index'] == target_index
            gt = np.zeros(6144, dtype=np.float32)
            gt[target] = records[(sid, aff)]
            assert target.sum() == 2048 and (gt[target] >= .5).any()
            query = questions[(cls, aff)]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(whole, [query], point_feat=point_feat)
            pred = logits.sigmoid().float().cpu().numpy()[0]
            assert pred.shape == gt.shape and np.isfinite(pred).all()
            key = (sid, query)
            if key not in isolated_cache:
                alone = torch.from_numpy(data['isolated_xyz'][target_index].astype(np.float32)).unsqueeze(0).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    isolated_logits = model(alone, [query])
                isolated_cache[key] = isolated_logits.sigmoid().float().cpu().numpy()[0]
            case_id = f"{scene['scene_id']}_{cls}_{aff}"
            filename = output / 'predictions' / f'{case_id}.npz'
            np.savez_compressed(filename, xyz=data['xyz'], normalized_xyz=normalized,
                                pred=pred, gt=gt, object_index=data['object_index'], target_mask=target,
                                original_point_index=data['original_point_index'],
                                isolated_pred=isolated_cache[key])
            row = dict(scene_id=case_id, geometry_id=scene['scene_id'], layout=scene['layout'],
                       gap_key=scene['gap_key'], gap_ratio=scene['gap_ratio'], gap=scene['gap'],
                       n_objects=3, n_points=6144, target_class=cls, affordance=aff,
                       query_en=query, query_ko=ORIGINAL_KO[(cls, aff)], target_source_id=sid,
                       heldout_pair=bool(laso_is_heldout(cls, aff)),
                       prediction_file=str(filename.resolve()), source_npz_sha256=digest(scene['npz_file']),
                       metrics=metrics(pred, gt), target_metrics=metrics(pred[target], gt[target]),
                       isolated_metrics=metrics(isolated_cache[key], gt[target]),
                       non_target_positive_rate=float((pred[~target] >= .5).mean()),
                       non_target_mean_score=float(pred[~target].mean()),
                       target_gt_positive_points=int((gt[target] >= .5).sum()),
                       normalization_scale=scene['normalization_scale'],
                       target_length_fraction_of_single_input=float(
                           scene['objects'][target_index]['source_longest_side']/scene['scene_longest_side']))
            cases.append(row)
            print(json.dumps({'case': case_id, 'scene_aIoU': row['metrics']['aIoU'],
                              'target_aIoU': row['target_metrics']['aIoU']}, ensure_ascii=False), flush=True)
        del point_feat
    assert len(cases) == 24 and len(isolated_cache) == 4
    matched = {(c['layout'], c['gap_key'], c['target_class'], c['affordance']): c for c in cases}
    comparisons = []
    for gap in ('touch', 'near', 'far'):
        for cls, aff in PAIRS:
            line, bend = [matched[(layout, gap, cls, aff)] for layout in ('line3', 'bend3')]
            comparisons.append(dict(
                gap_key=gap, target_class=cls, affordance=aff,
                line_scene_aIoU=line['metrics']['aIoU'], bend_scene_aIoU=bend['metrics']['aIoU'],
                scene_delta_pp=bend['metrics']['aIoU']-line['metrics']['aIoU'],
                line_target_aIoU=line['target_metrics']['aIoU'], bend_target_aIoU=bend['target_metrics']['aIoU'],
                target_delta_pp=bend['target_metrics']['aIoU']-line['target_metrics']['aIoU']))
    summary = {}
    for gap in ('touch', 'near', 'far', 'all'):
        summary[gap] = {}
        for layout in ('line3', 'bend3'):
            subset = [c for c in cases if c['layout'] == layout and (gap == 'all' or c['gap_key'] == gap)]
            summary[gap][layout] = dict(
                n_cases=len(subset), scene_aIoU=float(np.mean([c['metrics']['aIoU'] for c in subset])),
                target_aIoU=float(np.mean([c['target_metrics']['aIoU'] for c in subset])),
                non_target_positive_rate=float(np.mean([c['non_target_positive_rate'] for c in subset])))
    assert all(digest(p) == protocol['source_sha256'][str(p)] for p in sources)
    result = dict(**protocol, selected_epoch=epoch, cases=cases, comparisons=comparisons, summary=summary,
                  elapsed_seconds=time.perf_counter()-start,
                  peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                  finished_at=datetime.now(timezone.utc).isoformat())
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({'finished': True, 'setting': args.setting, 'summary': summary}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

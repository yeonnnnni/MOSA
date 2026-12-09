"""검토용 다중 물체 장면에 단일 물체 Espresso checkpoint를 그대로 평가한다.

장면 전체 xyz와 질문만 모델에 입력한다. 물체 경계는 독립 물체 대조군과
진단 지표에만 사용한다. 원문 질문 조건은 정답 물체가 하나인 경우에 한정한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from open_clip.model import _build_text_tower
from open_clip.tokenizer import HFTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'espresso'))
from espresso.model import Espresso3D, RecapCLIPText
from espresso.metrics import sample_metrics
from espresso.data import laso_is_heldout

ORIGINAL_KO = {
    ('mug', 'grasp'): '이 머그컵을 잡을 때, 손바닥이 손잡이의 어느 점에 닿을까?',
    ('mug', 'contain'): '머그컵에 물을 부으면, 떨어지는 물이 어느 점에 먼저 닿을까?',
    ('bag', 'lift'): '가방을 들어 올리려면, 손가락으로 어느 점을 잡아 들 가능성이 가장 높을까?',
    ('chair', 'sit'): '이 의자에 앉는다면, 어느 점에 앉게 될까?',
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(pred, gt):
    values = sample_metrics(pred, gt)
    return {k: float(v) * scale for k, v, scale in
            zip(('aIoU', 'AUC', 'SIM', 'MAE'), values, (100, 100, 100, 1))}


def build_model(checkpoint, setting):
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    assert saved['setting'] == setting and not saved.get('incomplete_epoch', False)
    assets = json.loads((ROOT / 'runs/asset_manifest.json').read_text())
    cfg = json.loads(Path(assets['recap']['files']['open_clip_config.json']).read_text())['model_cfg']
    with torch.device('meta'):
        tower = _build_text_tower(cfg['embed_dim'], cfg['text_cfg'])
    text = RecapCLIPText.__new__(RecapCLIPText)
    nn.Module.__init__(text)
    for name in ('token_embedding', 'positional_embedding', 'transformer', 'ln_final',
                 'text_projection', 'attn_mask'):
        setattr(text, name, getattr(tower, name))
    text.text_pool_type = tower.pool_type
    text.width, text.embed_dim = 1024, 768
    tokenizer_root = str(Path(assets['tokenizer']['files']['tokenizer_config.json']).parent)
    text.tokenizer = HFTokenizer(tokenizer_root, context_length=128,
                                strip_sep_token=True, local_files_only=True)
    model = Espresso3D(text_encoder=text)
    model.load_state_dict(saved['model'], strict=True, assign=True)
    model = model.cuda().eval().requires_grad_(False)
    assert all(not p.is_meta for p in model.parameters())
    return model, int(saved['epoch'])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', choices=['seen', 'unseen'], required=True)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/scene_rule_preview_20261208')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/scene_rule_baseline_20261208')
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
    checkpoint = ROOT / f'runs/local_aug_final50_20261207_2154/snapshots/{args.setting}/best.pt'
    manifest_path = args.run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    table = pd.read_csv(ROOT / 'data/LASO_dataset/Affordance-Question.csv')
    original = {(str(r.Object).lower(), r.Affordance): r.Question0 for _, r in table.iterrows()}
    sources = [Path(__file__), ROOT / 'espresso/espresso/model.py',
               ROOT / 'espresso/espresso/metrics.py', manifest_path]
    protocol = dict(
        setting=args.setting, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        source_sha256={str(p): digest(p) for p in sources},
        input_manifest=str(manifest_path), data_split='val', training_run=False,
        model_input='whole-scene xyz + query; no object IDs, GT masks, or boundaries',
        point_count_policy='2048 per object; no subsampling; whole-scene encoder forward',
        vision_feature_policy='current full checkpoint, computed once per identical geometry; no fp16 cache rounding',
        precision='CUDA BF16 autocast, float32 sigmoid and scores; TF32 allowed',
        batch_size=1, seed=42, metric_units='percent',
        non_target_positive_threshold=0.5,
        target_metrics_definition='whole-scene prediction restricted to all target-object points',
        isolated_metrics_definition='same query on each target object alone, then concatenate target predictions',
        query_variants='template: all 18; LASO Question0: 15 single-target cases only',
        limitations=['five selected validation shapes, 18 paired examples; not a benchmark score',
                     'unseen denotes checkpoint training condition, not every preview pair is held out',
                     'scene normalization changes relative object scale even with fixed point count',
                     'template wording differs from LASO Question0; GT is unchanged'],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu=torch.cuda.get_device_name(0), started_at=datetime.now(timezone.utc).isoformat())
    (output / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    print(f'{args.setting}: checkpoint 로딩 시작', flush=True)
    model, epoch = build_model(checkpoint, args.setting)
    print(f'{args.setting}: epoch {epoch} 전체 가중치 strict 로딩 완료', flush=True)
    geometry_cache, isolated_cache, cases = {}, {}, []
    for scene in manifest['scenes']:
        with np.load(scene['npz_file'], allow_pickle=False) as z:
            data = {key: z[key] for key in z.files}
        xyz, gt = data['xyz'], data['gt']
        target = data['target_mask'].astype(bool)
        assert xyz.shape == (scene['n_points'], 3) and len(gt) == len(xyz)
        assert len(xyz) == 2048 * scene['n_objects']
        key = hashlib.sha256(xyz.tobytes()).hexdigest()
        xyz_t = torch.from_numpy(xyz.astype(np.float32)).unsqueeze(0).cuda()
        if key not in geometry_cache:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                geometry_cache[key] = model.vision(xyz_t)
        variants = [('template', scene['query_en'], scene['query_ko'])]
        pair = (scene['target_class'], scene['affordance'])
        if scene['n_targets'] == 1:
            variants.append(('original', original[pair], ORIGINAL_KO[pair]))
        for variant, query, query_ko in variants:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(xyz_t, [query], point_feat=geometry_cache[key])
            pred = logits.sigmoid().float().cpu().numpy()[0]
            assert pred.shape == gt.shape and np.isfinite(pred).all()
            iso = np.full(gt.shape, np.nan, dtype=np.float32)
            for obj in scene['objects']:
                if not obj['is_target']:
                    continue
                cache_key = (obj['source_id'], query)
                if cache_key not in isolated_cache:
                    points = data['isolated_xyz'][obj['object_index']]
                    tensor = torch.from_numpy(points.astype(np.float32)).unsqueeze(0).cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        isolated_logits = model(tensor, [query])
                    isolated_cache[cache_key] = isolated_logits.sigmoid().float().cpu().numpy()[0]
                lo, hi = obj['point_range']
                iso[lo:hi] = isolated_cache[cache_key]
            assert np.isfinite(iso[target]).all() and np.isnan(iso[~target]).all()
            path = output / 'predictions' / f"{scene['scene_id']}__{variant}.npz"
            np.savez_compressed(path, pred=pred, isolated_pred=iso, xyz=xyz, gt=gt,
                                object_index=data['object_index'], target_mask=target)
            row = dict(scene_id=scene['scene_id'], family=scene['family'], layout=scene['layout'],
                       n_objects=scene['n_objects'], n_targets=scene['n_targets'],
                       target_class=scene['target_class'], affordance=scene['affordance'],
                       heldout_pair=bool(laso_is_heldout(*pair)),
                       query_variant=variant, query_en=query, query_ko=query_ko,
                       prediction_file=str(path.resolve()), metrics=metrics(pred, gt),
                       target_metrics=metrics(pred[target], gt[target]),
                       isolated_metrics=metrics(iso[target], gt[target]),
                       non_target_positive_rate=float((pred[~target] >= .5).mean()),
                       non_target_mean_score=float(pred[~target].mean()),
                       npz_sha256=digest(scene['npz_file']))
            cases.append(row)
            print(json.dumps({k: row[k] for k in ('scene_id', 'query_variant', 'metrics')},
                             ensure_ascii=False), flush=True)
    assert len(cases) == 33 and len(geometry_cache) == 9
    assert all(digest(p) == protocol['source_sha256'][str(p)] for p in sources)
    result = dict(**protocol, selected_epoch=epoch, cases=cases,
                  elapsed_seconds=time.perf_counter() - start,
                  peak_gpu_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                  unique_scene_geometries=len(geometry_cache),
                  unique_isolated_shape_query_pairs=len(isolated_cache),
                  finished_at=datetime.now(timezone.utc).isoformat())
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(dict(finished=True, setting=args.setting, seconds=result['elapsed_seconds'],
                          peak_gib=result['peak_gpu_memory_gib']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

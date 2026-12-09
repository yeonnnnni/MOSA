"""S_n 학습의 frame 분리·paired 일정·GT·질문을 GPU 없이 검사한다."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from experiments import train_count_layout_v4 as original
from experiments import train_matched_single_count_v6 as single
from experiments.scene_dataset_v3 import SceneDatasetV3
from experiments.cache_local_neighbors_v3 import compute_neighbors
from espresso.model import PartFieldEncoder

DATA = Path('/4T/data/affordance/datasets/scene_count_layout_v4_20261208')
RUN = Path('/4T/data/affordance/runs/count_layout_v4_20261208_1920/training')


class FrameProbe(nn.Module):
    def __init__(self, corrupt=False):
        super().__init__()
        self.pos = nn.Identity()
        self.weight = nn.Parameter(torch.tensor(.3))
        self.corrupt = corrupt

    def forward(self, xyz, texts, point_feat=None):
        points = PartFieldEncoder.normalize(xyz)
        if self.corrupt:
            points = points * 2
        return self.pos(points).sum(-1) * self.weight


class FakeMatchedCache:
    def __init__(self, source, corrupt=False):
        self.source = source
        self.corrupt = corrupt

    def coordinates_for_geometry(self, gid):
        row = self.source.geometry(gid)
        slot = row['target_object_index']
        xyz = row['normalized_xyz'][slot*2048:(slot+1)*2048].copy()
        if self.corrupt:
            xyz[0, 0] += .001
        return xyz

    def feature_for_geometry(self, gid):
        return np.ones((2048,448), dtype=np.float16)

    def neighbors_for_geometry(self, gid):
        return compute_neighbors(self.coordinates_for_geometry(gid))


class MatchedSingleTest(unittest.TestCase):
    def test_fixed_frame_restored_before_scene_and_backward(self):
        xyz = torch.tensor([[[-.5, -.2, .1], [-.4, .1, .3], [-.2, 0., .2]]])
        original_normalize = PartFieldEncoder.normalize
        model = FrameProbe()
        fixed = single.predict_in_frame(model, xyz, ['query'], torch.ones(1,3,448), {}, fixed_frame=True)
        torch.testing.assert_close(fixed, xyz.sum(-1)*model.weight, rtol=0, atol=0)
        fixed.sum().backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertIs(PartFieldEncoder.normalize, original_normalize)
        scene = single.predict_in_frame(model, xyz, ['query'], torch.ones(1,3,448), {}, fixed_frame=False)
        torch.testing.assert_close(scene, original_normalize(xyz).sum(-1)*model.weight, rtol=0, atol=0)
        self.assertFalse(torch.equal(scene, fixed))
        self.assertEqual(set(model.normalization_frame_audit), {'matched_single_train', 'scene_validation'})
        self.assertFalse(model.normalization_frame_audit['scene_validation']['fixed_frame'])

    def test_failed_frame_restores_normalization_and_hooks(self):
        xyz = torch.randn(1,5,3)
        original_normalize = PartFieldEncoder.normalize
        model = FrameProbe(corrupt=True)
        with self.assertRaisesRegex(ValueError, '좌표 frame'):
            single.predict_in_frame(model, xyz, ['query'], torch.ones(1,5,448), {}, fixed_frame=True)
        self.assertIs(PartFieldEncoder.normalize, original_normalize)
        self.assertFalse(model.pos._forward_pre_hooks)

    def test_actual_manifest_schedules_plans_and_paired_budget(self):
        for setting, expected, updates in [('seen', 16120, 3024), ('unseen', 11558, 2172)]:
            for count in (2,3,4,5):
                path = DATA / f'{setting}_train_n{count}.json'
                m = json.loads(path.read_text())
                source = SimpleNamespace(manifest=m, samples=m['samples'], manifest_path=path)
                pa, pb = original.training_conditions(source,[count]), single.training_conditions(source,[count])
                a = SimpleNamespace(microbatch=32,max_microbatch_points=131072)
                lengths = []
                plans = []
                epochs = []
                for epoch in range(12):
                    left = original.count_epoch_samples(source,epoch,[count],pa)
                    right = single.count_epoch_samples(source,epoch,[count],pb)
                    self.assertEqual([s['sample_id'] for s in left], [s['sample_id'] for s in right])
                    self.assertEqual(len(right), expected)
                    plan = single.training_groups(right,64,seed=42+epoch)
                    self.assertEqual(plan,original.training_groups(left,64,seed=42+epoch))
                    for group in plan:
                        self.assertEqual(single.micro_groups(right,group,a), original.micro_groups(left,group,a))
                    lengths.append(len(plan)); plans.append(plan); epochs.append(right)
                self.assertEqual(sum(lengths),updates)
                self.assertEqual(max(map(len,single.micro_groups(epochs[0],plans[0][0],a))), {2:32,3:21,4:16,5:12}[count])
                previous = json.loads((RUN / f'E_count{count}_{setting}' / 'protocol.json').read_text())
                config = previous['config'].copy()
                config.update(paired_scene_run=RUN / f'E_count{count}_{setting}')
                args = SimpleNamespace(**config)
                sources = {'train':source}
                selections = {}
                for key in ('quick_val','val'):
                    vp=Path(previous['config'][key+'_manifest'])
                    vm=json.loads(vp.read_text())
                    sources[key]=SimpleNamespace(manifest=vm,samples=vm['samples'],manifest_path=vp)
                    selections[key]=single.validation_samples(sources[key],[count])
                    self.assertEqual(len(selections[key]),873)
                report=single.validate_paired_protocol(args,sources,selections,epochs,plans,previous['source_checkpoint_sha256'])
                self.assertEqual(report['selection_sample_counts'], {'quick_val':873,'val':873})
                changed=copy.copy(args);changed.microbatch=16
                with self.assertRaisesRegex(ValueError, '학습 설정'):
                    single.validate_paired_protocol(changed,sources,selections,epochs,plans,previous['source_checkpoint_sha256'])

    def test_real_coordinates_gt_queries_neighbors_and_scene_validation(self):
        # 원본 pickle은 설정별 한 번만 열고, 같은 split의 count별 manifest만 교체한다.
        for setting in ('seen','unseen'):
            initial = SceneDatasetV3(DATA / f'{setting}_train_n2.json')
            for count in (2,3,4,5):
                source = copy.copy(initial)
                source.manifest = json.loads((DATA / f'{setting}_train_n{count}.json').read_text())
                source.samples = source.manifest['samples']; source.geometries = source.manifest['geometries']
                # 각 geometry의 cache key는 count별로 다르므로 기존 lru entry와 충돌하지 않음.
                rows = single.count_epoch_samples(source,4,[count])[:2]
                dataset = single.CachedSamples(source,FakeMatchedCache(source),rows,epoch=4,
                    domain='matched_single',neighbor_mode='nearest')
                item = dataset[0]
                expected = source.sample(rows[0],epoch=4)
                np.testing.assert_array_equal(item['gt'],expected['target_gt'])
                slot=expected['target_object_index']
                np.testing.assert_array_equal(item['xyz'],expected['normalized_xyz'][slot*2048:(slot+1)*2048])
                self.assertEqual(item['text'],expected['query_en'])
                self.assertEqual(item['n_objects'],count)
                self.assertTrue(item['fixed_frame'])
                self.assertEqual(item['features'].shape,(2048,448))
                exact=compute_neighbors(item['xyz'])
                for actual,wanted in zip(item['neighbors'],exact):np.testing.assert_array_equal(actual,wanted)
                batch=single.collate([item,dataset[1]])
                self.assertEqual(tuple(batch['xyz'].shape),(2,2048,3))
                self.assertTrue(batch['fixed_frame'])
                corrupt=single.CachedSamples(source,FakeMatchedCache(source,True),rows,epoch=4,domain='matched_single')
                with self.assertRaisesRegex(ValueError,'대상 크기·위치'):
                    corrupt[0]
            del initial

    def test_cli_and_no_scene_neighbors(self):
        cli=[]
        for key in ('checkpoint','train-manifest','val-manifest','train-cache','val-cache','out'):
            cli += ['--'+key,'/tmp/'+key]
        cli += ['--setting','seen','--train-counts','4','--train-neighbors','/tmp/train-cache']
        args=single.arguments(cli)
        self.assertEqual(args.train_domain,'matched_single')
        self.assertEqual(args.paired_scene_run,RUN/'E_count4_seen')
        self.assertEqual(args.variant,'full')
        with self.assertRaises(SystemExit):single.arguments(cli+['--train-neighbors','/tmp/full-scene'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

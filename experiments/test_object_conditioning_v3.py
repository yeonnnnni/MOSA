"""새 대상 conditioning의 CPU 계약 검증. CUDA_VISIBLE_DEVICES=''로만 실행한다."""
from __future__ import annotations

import ast
import copy
import math
import os
from pathlib import Path
import unittest
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from experiments.object_conditioning_v3 import (
    CONDITIONING_VARIANTS, _biased_cross_attention, attach_object_conditioning,
    probability_product_logits,
)
from experiments.local_field_ablation import LocalFieldAblation


def reference_class():
    """실제 model.py의 클래스를 읽되 무거운 PartField 생성만 대체한다."""
    source = Path(__file__).resolve().parents[1] / "espresso/espresso/model.py"
    names = {"PartFieldEncoder", "FourierPE", "ResidualMLP", "DecoderLayer", "Espresso3D"}
    parsed = ast.parse(source.read_text())
    tree = ast.Module(body=[node for node in parsed.body
                           if isinstance(node, ast.ClassDef) and node.name in names], type_ignores=[])
    namespace = dict(torch=torch, nn=nn, F=F, math=math)
    exec(compile(tree, str(source), "exec"), namespace)
    namespace["PartFieldEncoder"].__init__ = lambda self, ckpt_path=None: nn.Module.__init__(self)
    return namespace["Espresso3D"]


class SmallText(nn.Module):
    width = 24
    embed_dim = 16

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, self.width, padding_idx=0)
        self.projection = nn.Linear(self.width, self.embed_dim)
        self.register_buffer("ids", torch.tensor([[1, 2, 3, 4, 0, 0, 0], [1, 5, 6, 0, 0, 0, 0]]))

    def forward(self, texts, device):
        ids = self.ids[:len(texts)].to(device)
        tokens = self.embedding(ids)
        return self.projection(tokens.mean(dim=1)), tokens, ids == 0


class ObjectConditioningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU 검증은 CUDA_VISIBLE_DEVICES=''를 명시해야 함")
        torch.set_num_threads(2)
        cls.model_class = reference_class()

    def setUp(self):
        torch.random.default_generator.manual_seed(340)
        self.model = self.model_class(dim=32, heads=4, n_layers=2, text_encoder=SmallText()).eval()
        self.xyz = torch.randn(2, 29, 3)
        self.features = torch.randn(2, 29, 448)
        self.texts = ["question zero", "question one"]

    def reference(self, model=None, features=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return (self.model if model is None else model)(
                self.xyz, self.texts, point_feat=self.features if features is None else features)

    def test_initial_parity_aux_shapes_and_cpu_rng(self):
        baseline = self.reference()
        for mode in CONDITIONING_VARIANTS:
            model = copy.deepcopy(self.model)
            before = torch.random.get_rng_state().clone()
            attach_object_conditioning(model, conditioning=mode, attention_floor=.1)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            output, obj, weights = model(self.xyz, self.texts, point_feat=self.features, return_aux=True)
            self.assertEqual(output.shape, (2, 29))
            self.assertTrue(torch.equal(obj, torch.zeros_like(obj)))
            self.assertEqual(weights.shape, (2, 7))
            self.assertEqual(weights.dtype, torch.float32)
            self.assertTrue(torch.equal(weights[self.model.text.ids == 0],
                                        torch.zeros_like(weights[self.model.text.ids == 0])))
            torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2))
            if mode == "product":
                torch.testing.assert_close(output.sigmoid(), baseline.sigmoid() * .5, atol=2e-7, rtol=2e-6)
            else:
                torch.testing.assert_close(output, baseline, atol=2e-6, rtol=2e-6)
            self.assertFalse(torch.cuda.is_initialized())

    def test_sdpa_matches_existing_mha_with_bias_and_gradient(self):
        cross = self.model.layers[0].cross
        query = torch.randn(2, 7, 32)
        key = torch.randn(2, 29, 32)
        bias = torch.randn(2, 29, requires_grad=True)
        expanded = bias[:, None, None, :].expand(2, 4, 7, 29).reshape(8, 7, 29)
        expected = cross(query, key, key, attn_mask=expanded, need_weights=False)[0]
        actual = _biased_cross_attention(cross, query, key, bias)
        torch.testing.assert_close(actual, expected, atol=3e-7, rtol=2e-6)
        grad = torch.autograd.grad(actual.square().sum(), bias)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 1e-7)

    def test_probability_product_is_stable_and_differentiable(self):
        a = torch.tensor([-1000., -5., 0., 4., 1000.], requires_grad=True)
        o = torch.tensor([1000., 2., -3., 6., 1000.], requires_grad=True)
        result = probability_product_logits(a, o)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result.sigmoid(), a.sigmoid() * o.sigmoid(), atol=1e-7, rtol=1e-6)
        result.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(o.grad).all())

    def test_function_loss_reaches_object_head_only_when_conditioned(self):
        for mode in CONDITIONING_VARIANTS:
            model = attach_object_conditioning(copy.deepcopy(self.model), conditioning=mode).train()
            output = model(self.xyz, self.texts, point_feat=self.features)
            F.binary_cross_entropy_with_logits(output, torch.rand_like(output)).backward()
            grad = model.object_conditioning.object_score.weight.grad
            if mode == "none":
                self.assertIsNone(grad)
            else:
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 0)

    def test_joint_training_reaches_learned_query_and_shared_projections(self):
        model = attach_object_conditioning(copy.deepcopy(self.model), conditioning="decoder").train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
        target_object = torch.zeros(2, 29)
        target_object[:, :14] = 1
        target_affordance = target_object * torch.rand_like(target_object)
        for _ in range(2):
            optimizer.zero_grad()
            aff, obj, _ = model(self.xyz, self.texts, point_feat=self.features, return_aux=True)
            loss = (F.binary_cross_entropy_with_logits(aff, target_affordance)
                    + F.binary_cross_entropy_with_logits(obj, target_object))
            loss.backward()
            optimizer.step()
        for parameter in [model.object_conditioning.object_query, model.tok_in.weight,
                          model.point_in[1].weight, model.text.embedding.weight]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_existing_nonzero_local_is_applied_once(self):
        local = LocalFieldAblation(variant="full", chunk_size=11)
        torch.nn.init.normal_(local.head[-1].weight, std=.01)
        normalized = local.normalize_xyz(self.xyz)
        distances = torch.cdist(normalized, normalized)
        distances.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        distance, indices = distances.topk(24, dim=-1, largest=False, sorted=True)
        neighbors = (indices, distance)
        expected = self.reference(features=local(self.xyz, self.features, neighbors))
        model = copy.deepcopy(self.model)
        model.local_adapter = copy.deepcopy(local)
        calls = []
        model.local_adapter.register_forward_hook(lambda *unused: calls.append(1))
        attach_object_conditioning(model, conditioning="none")
        actual = model(self.xyz, self.texts, point_feat=self.features, neighbors=neighbors)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        self.assertEqual(len(calls), 1)

    def test_config_state_roundtrip_and_multiquery_rejection(self):
        first = attach_object_conditioning(copy.deepcopy(self.model), conditioning="decoder", attention_floor=.1)
        torch.nn.init.normal_(first.object_conditioning.object_score.weight, std=.01)
        second = attach_object_conditioning(copy.deepcopy(self.model), **first.object_conditioning.configuration())
        second.load_state_dict(first.state_dict(), strict=True)
        args = (self.xyz, self.texts)
        torch.testing.assert_close(first(*args, point_feat=self.features), second(*args, point_feat=self.features))
        with self.assertRaisesRegex(ValueError, "k=1"):
            first(self.xyz, self.texts * 2, point_feat=self.features)
        with self.assertRaises(ValueError):
            attach_object_conditioning(first)
        with self.assertRaisesRegex(ValueError, "obj_index"):
            first(self.xyz, self.texts, point_feat=self.features, obj_index=torch.tensor([1, 0]))


if __name__ == "__main__":
    unittest.main()

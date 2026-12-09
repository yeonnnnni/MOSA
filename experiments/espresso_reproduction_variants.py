"""Espresso 재현에서 미공개 가정을 하나씩 점검하는 독립 모델 옵션.

기본값은 기존 Espresso3D의 파라미터 이름, 초기화 순서와 forward를 그대로 사용한다.
이 옵션들은 논문의 미공개 구현을 확정하는 공식 설정이 아니라 검증할 가정이다.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from espresso.metrics import bce_dice_loss
from espresso.model import Espresso3D, PartFieldEncoder


class EspressoReproductionVariant(Espresso3D):
    def __init__(self, partfield_ckpt=None, dim=256, n_layers=3, heads=8, text_encoder=None,
                 freeze_text=False, query_mode="pooled_tokens", similarity="cosine"):
        if query_mode not in ("pooled_tokens", "sentence_only"):
            raise ValueError(f"지원하지 않는 query_mode: {query_mode}")
        if similarity not in ("cosine", "dot", "scaled_dot"):
            raise ValueError(f"지원하지 않는 similarity: {similarity}")
        if n_layers < 1:
            raise ValueError("decoder layer는 하나 이상 필요함")
        super().__init__(partfield_ckpt=partfield_ckpt, dim=dim, n_layers=n_layers,
                         heads=heads, text_encoder=text_encoder)
        self.freeze_text = freeze_text
        self.query_mode = query_mode
        self.similarity = similarity
        if similarity == "scaled_dot":
            # checkpoint의 키는 유지하되 이 옵션에서 사용하지 않는 보정값은 학습하지 않는다.
            self.logit_scale.requires_grad_(False)
            self.logit_bias.requires_grad_(False)
        if freeze_text:
            self.text.requires_grad_(False)
            self.text.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_text:
            self.text.eval()
        return self

    def forward(self, xyz, texts, obj_index=None, point_feat=None):
        if self.query_mode == "pooled_tokens" and self.similarity == "cosine":
            # 기본 모델과 계산 순서까지 같게 유지한다.
            return super().forward(xyz, texts, obj_index=obj_index, point_feat=point_feat)
        if point_feat is None:
            point_feat = self.vision(xyz)
        n_obj = xyz.shape[0]
        k = len(texts) // n_obj
        if obj_index is not None:
            assert k * n_obj == len(texts) and torch.equal(
                obj_index, torch.arange(n_obj, device=obj_index.device).repeat_interleave(k))
        pooled, tokens, pad = self.text(texts, xyz.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = self.point_in(point_feat)
            key = self.kv_norm(value + self.pos(PartFieldEncoder.normalize(xyz)))
            if self.query_mode == "sentence_only":
                query = self.pool_in(pooled).unsqueeze(1)
                query_pad = pad.new_zeros(pad.shape[0], 1)
            else:
                query = torch.cat([self.pool_in(pooled).unsqueeze(1), self.tok_in(tokens)], 1)
                query_pad = torch.cat([pad.new_zeros(pad.shape[0], 1), pad], 1)
            for layer in self.layers:
                query = layer(query, query_pad, key, key, k)
            text_repr = self.q_out(query[:, 0])
            point_repr = self.p_out(value)
            if self.similarity == "cosine":
                text_repr = F.normalize(text_repr, dim=-1)
                point_repr = F.normalize(point_repr, dim=-1)
            logits = torch.einsum("ond,okd->okn", point_repr, text_repr.view(n_obj, k, -1))
            logits = logits.reshape(n_obj * k, -1)
        if self.similarity == "scaled_dot":
            # OOAL 형태의 scaled dot: L2 normalize와 learned scale/bias를 적용하지 않는다.
            return logits.float() / math.sqrt(point_repr.shape[-1])
        # raw dot과 기존 cosine은 기존 learned scale/bias를 유지한다.
        return logits.float() * self.logit_scale.exp() + self.logit_bias


def reproduction_options(args):
    return dict(freeze_text=args.freeze_text, query_mode=args.query_mode,
                decoder_layers=args.decoder_layers, similarity=args.similarity, loss_kind=args.loss_kind,
                optimizer=args.optimizer)


def laso_focal_dice_loss(logits, target):
    """LASO 저자 HM_Loss와 같은 alpha=.25, gamma=2 focal + 양음 Dice."""
    pred = logits.sigmoid()
    negative = -0.75 * pred.square() * ((1 - target) * torch.log(1 - pred + 1e-6))
    positive = -0.25 * (1 - pred).square() * (target * torch.log(pred + 1e-6))
    focal = (negative + positive).mean((0, 1)).sum()
    dice_positive = ((pred * target).sum(1) + 1e-6) / (
        (pred.abs() + target.abs()).sum(1) + 1e-6)
    dice_negative = (((1 - pred) * (1 - target)).sum(1) + 1e-6) / (
        (2 - pred.abs() - target.abs()).sum(1) + 1e-6)
    dice = (1.5 - dice_positive - dice_negative).mean(0).sum()
    return focal + dice, focal.detach(), dice.detach()


def reproduction_loss(logits, target, kind="bce_dice"):
    if kind == "bce_dice":
        return bce_dice_loss(logits, target)
    if kind == "laso_focal_dice":
        return laso_focal_dice_loss(logits, target)
    raise ValueError(f"지원하지 않는 loss_kind: {kind}")


def check_laso_focal_dice(source):
    """공식 HM_Loss와 loss·logit gradient를 CPU에서 직접 비교한다."""
    source = Path(source)
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HM_Loss"]
    if len(nodes) != 1:
        raise RuntimeError("공식 HM_Loss를 확인하지 못함")
    namespace = {"torch": torch, "nn": nn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    generator = torch.Generator().manual_seed(7901)
    errors = []
    for dtype in (torch.float32, torch.float64):
        logits = (torch.randn(7, 2048, generator=generator, dtype=dtype) * 4).requires_grad_()
        target = torch.rand(7, 2048, generator=generator, dtype=dtype)
        target[0], target[1] = 0, 1
        target[2] = target[2] >= 0.5
        reference = namespace["HM_Loss"]()(logits.sigmoid(), target)
        reference_grad = torch.autograd.grad(reference, logits)[0]
        candidate, _, _ = laso_focal_dice_loss(logits, target)
        candidate_grad = torch.autograd.grad(candidate, logits)[0]
        torch.testing.assert_close(candidate, reference, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(candidate_grad, reference_grad, rtol=1e-5, atol=1e-10)
        errors.append(dict(dtype=str(dtype), loss_absolute_error=float((reference - candidate).detach().abs()),
                           gradient_max_absolute_error=float((reference_grad - candidate_grad).abs().max())))
    return dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                alpha=0.25, gamma=2, tests=errors)

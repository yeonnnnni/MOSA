"""공식 공개 encoder 연산과 현재 Espresso wrapper의 독립 비교."""
from __future__ import annotations

import ast
import gc
import hashlib
import json
import pickle
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/espresso_repro_audit_20261207"
SOURCES = OUT / "encoder_audit_sources"


def delta(a, b):
    a, b = a.float(), b.float()
    return dict(max_abs=float((a-b).abs().max()),
                relative_rms=float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12)),
                all_finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                exact=bool(torch.equal(a, b)))


def source_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)


def main():
    import open_clip
    from espresso.model import PartFieldEncoder, RecapCLIPText
    from partfield.model.PVCNN import encoder_pc
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "partfield_official_commit": json.loads((SOURCES/"manifest.json").read_text())["commit"]}
    same, different = [], []
    for p in (SOURCES/"partfield/model").rglob("*.py"):
        q = ROOT/"espresso/partfield/model"/p.relative_to(SOURCES/"partfield/model")
        if q.exists():
            (same if p.read_bytes() == q.read_bytes() else different).append(str(p.relative_to(SOURCES)))
    result["source_comparison"] = dict(byte_identical=same, modified=different)

    # 실제 open_clip CLIP.encode_text를 reference로 실행한다. 두 경로가 같은
    # pretrained weights를 참조하게 하되 forward 코드는 서로 독립적이다.
    official, _, _ = open_clip.create_model_and_transforms(RecapCLIPText.HUB)
    del official.visual
    official.cuda().eval()
    with patch.object(open_clip, "create_model_and_transforms", return_value=(official, None, None)):
        current = RecapCLIPText().cuda().eval()
    texts = ["Where should I grasp the handle of this mug?", "Where can I sit?",
             "Which part should be pressed to turn the device on?", ""]
    official_tokenizer = open_clip.get_tokenizer(RecapCLIPText.HUB)
    token = official_tokenizer(texts).cuda()
    result["recap"] = dict(tokenizer_exact=bool(torch.equal(token,current.tokenizer(texts).cuda())),
                           pool_type=official.text_pool_type,
                           causal_mask_none=official.attn_mask is None,
                           context_length=token.shape[1],
                           last_token_ids=token[:,-1].tolist(),
                           transformer_cast_dtype=str(official.transformer.get_cast_dtype()))
    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype!=torch.float32):
                ref = official.encode_text(token, normalize=False)
                ours, tokens, pad = current(texts,"cuda")
            result["recap"][str(dtype)] = delta(ours,ref)
            result["recap"][str(dtype)]["token_shape"] = list(tokens.shape)
            result["recap"][str(dtype)]["pad_exact"] = bool(torch.equal(pad,token==0))
    del official,current,ref,ours,tokens,pad,token
    gc.collect(); torch.cuda.empty_cache()

    ns = dict(torch=torch, Optional=Optional)
    source_functions(SOURCES/"torch_scatter_utils.py", ["broadcast"],ns)
    source_functions(SOURCES/"torch_scatter_scatter.py", ["scatter_sum","scatter_mean"],ns)
    official_scatter = ns["scatter_mean"]
    result["scatter"] = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        src = torch.randn(2,16,2048,device="cuda",dtype=dtype)
        index = torch.randint(0,128,(2,1,2048),device="cuda")
        ref = official_scatter(src,index,out=src.new_zeros(2,16,128))
        ours = encoder_pc.scatter_mean(src,index,out=src.new_zeros(2,16,128))
        result["scatter"][str(dtype)] = delta(ours,ref)
    del src,index,ref,ours

    assets = json.loads((ROOT/"runs/asset_manifest.json").read_text())
    vision = PartFieldEncoder(assets["partfield"]["files"]["model_objaverse.ckpt"]).cuda().eval()
    shapes = pickle.load(open(ROOT/"data/LASO_dataset/objects_val.pkl","rb"))
    ids = sorted(shapes)[:3]
    xyz = torch.from_numpy(np.stack([shapes[i] for i in ids])).cuda()
    pc = vision.normalize(xyz)
    independent = []
    for points in xyz.cpu().numpy():
        low,high=points.min(0),points.max(0)
        independent.append((points-(high+low)*0.5)*(1.8/(high-low).max()))
    result["partfield"] = dict(shape_ids=ids,normalization=delta(pc,torch.from_numpy(np.stack(independent)).cuda()),
                               expected_channels=448,query_points=2048,
                               reference_note="공식 predict_step의 pvcnn→transformer→split64/448→sample 연산을 그대로 실행. 모델 source는 scatter_mean 외 byte 일치. scatter_mean은 공식 소스의 Python 함수 사용.")
    with torch.inference_mode():
        ours = vision(xyz)
        # source-identical modules, official scatter function, official forward order.
        outputs = {}
        for dtype in (torch.bfloat16,torch.float16,torch.float32):
            with patch.object(encoder_pc,"scatter_mean",official_scatter), torch.autocast("cuda",dtype=dtype,enabled=dtype!=torch.float32):
                planes = vision.triplane_transformer(vision.pvcnn(pc,pc))
                sdf_planes,part_planes = torch.split(planes,[64,planes.shape[2]-64],dim=2)
                query = pc.to(torch.float16) if dtype==torch.float16 else pc
                ref = encoder_pc.sample_triplane_feat(part_planes,query).float()
            outputs[str(dtype)] = ref
            result["partfield"]["ours_bf16_vs_official_"+str(dtype)] = delta(ours,ref)
            result["partfield"]["ours_bf16_vs_official_"+str(dtype)]["query_dtype"] = str(query.dtype)
        result["partfield"]["official_fp16_vs_fp32"] = delta(outputs[str(torch.float16)],outputs[str(torch.float32)])
        # sample_triplane_feat에 점 순열만 주었을 때 출력도 같은 순열인지 확인.
        permutation=torch.randperm(pc.shape[1],device=pc.device)
        permuted=encoder_pc.sample_triplane_feat(part_planes,pc[:,permutation]).float()
        result["partfield"]["point_query_order"] = delta(permuted,outputs[str(torch.float32)][:,permutation])
    result["limitations"] = ["Espresso 저자의 실제 PartField checkpoint/precision 설정은 미공개라 동일성 보장 불가.",
                              "PartField 저자 demo는 fp16-mixed, 현재 feature cache는 bf16 추론 후 fp16 저장.",
                              "PartField 전체 lightning predict_step의 파일 출력/PCA는 실행하지 않음.",
                              "CUDA scatter의 비결정성은 수치 오차를 만들 수 있음."]
    result["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"encoder_audit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()

"""지정 GPU에서 공개 checkpoint와 LASO 한 샘플의 추론을 확인한다."""
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch
from espresso.data import LASO
from espresso.model import load_espresso

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_GPU = "GPU-e0f47558-81e5-d77d-188f-409cab68db12"

if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == EXPECTED_GPU
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.manual_seed(20261202)
    manifest = json.loads((ROOT / "runs/asset_manifest.json").read_text())
    weights = manifest["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    partfield = manifest["partfield"]["files"]["model_objaverse.ckpt"]
    t0 = time.time()
    print("loading model", flush=True)
    model = load_espresso(weights, partfield).cuda().eval()
    print(f"model loaded in {time.time()-t0:.1f}s", flush=True)
    ds = LASO(str(ROOT / "data/LASO_dataset"), "test", "seen")
    i = next(i for i,a in enumerate(ds.anno) if a["class"].lower()=="knife" and a["affordance"]=="cut")
    b = ds[i]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(b["xyz"][None].cuda(), [b["text"]]).sigmoid()[0].float().cpu().numpy()
    from espresso.metrics import sample_metrics
    metrics = sample_metrics(pred, b["heatmap"].numpy())
    out = ROOT / "runs/smoke"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"knife_cut.npz", xyz=b["xyz"].numpy(),gt=b["heatmap"].numpy(),pred=pred)
    info = dict(gpu_uuid=EXPECTED_GPU, gpu_name=torch.cuda.get_device_name(0),
        python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        sample_index=i,shape_id=str(b["shape_id"]),query=b["text"],
        metrics=dict(zip(["aiou","auc","sim","mae"],map(float,metrics))),
        elapsed_s=time.time()-t0,peak_memory_mib=torch.cuda.max_memory_allocated()/2**20)
    (out/"result.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)

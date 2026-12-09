"""공개 baseline 가중치를 작업 폴더 캐시에 내려받고 revision을 기록한다."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "espresso": ("LHC0312/espresso-3d-reimplementation", ["espresso3d_laso_seen_best.safetensors"]),
    "partfield": ("mikaelaangel/partfield-ckpt", ["model_objaverse.ckpt"]),
    "recap": ("UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP", None),
    "tokenizer": ("bert-base-uncased", ["tokenizer.json", "tokenizer_config.json", "vocab.txt", "config.json"]),
}

def fetch(item):
    key, (repo, files) = item
    api = HfApi()
    info = api.model_info(repo, files_metadata=True)
    print(f"[{key}] revision={info.sha}", flush=True)
    paths = {}
    if files is None:
        files = [s.rfilename for s in info.siblings if s.rfilename in {
            "open_clip_config.json", "open_clip_pytorch_model.bin", "open_clip_model.safetensors",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"}]
        # open_clip이 우선하는 safetensors가 있으면 같은 모델의 bin 중복 다운로드는 생략.
        if "open_clip_model.safetensors" in files:
            files = [f for f in files if f != "open_clip_pytorch_model.bin"]
    existing = {s.rfilename for s in info.siblings}
    for filename in files:
        if filename not in existing:
            continue
        paths[filename] = hf_hub_download(repo, filename, revision=info.sha)
        print(f"[{key}] ready {filename}", flush=True)
    return key, {"repo": repo, "revision": info.sha, "files": paths}

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = dict(pool.map(fetch, SOURCES.items()))
    out = ROOT / "runs" / "asset_manifest.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}", flush=True)

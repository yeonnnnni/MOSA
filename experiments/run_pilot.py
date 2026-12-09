"""GPU 2에서 baseline 재평가와 사전 고정한 LASO 장면 pilot 비교를 수행한다.

원제안의 Affogato/generic-query benchmark와 구분된 class-qualified pilot이다.
PartField와 text encoder를 동결하고 decoder만 학습한다.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch
from espresso.data import LASO
from espresso.metrics import batch_metrics, summarize
from espresso.model import load_espresso
from experiments.scene_data import LASOSceneDataset
from experiments.scene_metrics import sample_metrics, summarize_records, json_safe
from experiments.plot_scene_results import save_qualitative, save_summary_plots

ROOT = Path(__file__).resolve().parents[1]
GPU_UUID = "GPU-e0f47558-81e5-d77d-188f-409cab68db12"


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def status(out, stage, **kwargs):
    value = dict(stage=stage, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kwargs)
    dump(out/"status.json", value)
    print(json.dumps(json_safe(value), ensure_ascii=False), flush=True)


@torch.no_grad()
def install_text_cache(model, texts, batch_size=32):
    """동결 text encoder의 정확히 같은 입력을 캐시한다. 모델 state_dict 구조는 유지한다."""
    model.text.eval()
    model.text.requires_grad_(False)
    unique = sorted(set(texts))
    original = model.text.forward
    cache = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start+batch_size]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pooled, tokens, pad = original(batch, torch.device("cuda"))
        for j, text in enumerate(batch):
            cache[text] = (pooled[j].detach().clone(), tokens[j].detach().clone(), pad[j].detach().clone())
    def cached_forward(self, batch_texts, device):
        missing = set(batch_texts)-set(cache)
        if missing:
            raise KeyError(f"캐시되지 않은 query: {sorted(missing)[:2]}")
        return tuple(torch.stack([cache[text][j] for text in batch_texts]).to(device) for j in range(3))
    model.text.forward = types.MethodType(cached_forward, model.text)
    print(f"text cache: {len(unique)} queries", flush=True)


@torch.no_grad()
def build_laso_cache(model, ds, batch_size, out, split):
    features = []
    for start in range(0, len(ds.shape_ids), batch_size):
        xyz = torch.stack([ds.shape_points(s) for s in ds.shape_ids[start:start+batch_size]]).cuda()
        feature = model.vision(xyz).half().cpu()
        features.append(feature)
        if start % (batch_size*25) == 0:
            status(out, "cache_laso", split=split, objects_done=start+len(xyz), objects_total=len(ds.shape_ids))
    return torch.cat(features)


@torch.no_grad()
def evaluate_laso(model, ds, features, batch_size=32):
    model.eval()
    scores = []
    for start in range(0, len(ds), batch_size):
        rows = [ds[i] for i in range(start, min(start+batch_size,len(ds)))]
        xyz = torch.stack([b["xyz"] for b in rows]).cuda()
        feat = features[torch.tensor([b["shape_idx"] for b in rows])].float().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xyz, [b["text"] for b in rows], point_feat=feat).sigmoid().float().cpu().numpy()
        scores.append(batch_metrics(pred, np.stack([b["heatmap"].numpy() for b in rows])))
    result = summarize(np.concatenate(scores))
    result["protocol"] = "LASO Seen checkpoint, official test split, cached frozen PartField"
    return result


def metadata(item):
    fields = ("scene_id","family_id","layout","n_objects","target_mode","target_class",
              "affordance","query_source","negative_policy","object_ids","object_classes",
              "sampled_positive_points","text")
    return {k:item[k] for k in fields if k in item}


@torch.no_grad()
def build_scene_cache(model, ds, batch_size, out, split):
    items = [ds[i] for i in range(len(ds))]
    xyz = torch.from_numpy(np.stack([item["xyz"] for item in items]))
    gt = torch.from_numpy(np.stack([item["heatmap"] for item in items]))
    target = torch.from_numpy(np.stack([item["target_mask"] for item in items]))
    features = torch.empty((len(items),ds.n_points,448), dtype=torch.float16)
    teacher = torch.empty((len(items),ds.n_points),dtype=torch.float32)
    texts = [item["text"] for item in items]
    for start in range(0,len(items),batch_size):
        features[start:start+batch_size] = model.vision(xyz[start:start+batch_size].cuda()).half().cpu()
        if start % (batch_size*25)==0:
            status(out,"cache_scene",split=split,scenes_done=min(start+batch_size,len(items)),scenes_total=len(items))
    # 단독 feature를 합쳐 scene feature로 쓰지 않는다. 아래는 동결 teacher의 기준 예측만 계산한다.
    groups = defaultdict(list)
    for i,item in enumerate(items):
        groups[item["n_objects"]].append(i)
    for k,indices in groups.items():
        obj_bs = max(1,batch_size//k)
        for start in range(0,len(indices),obj_bs):
            selected = indices[start:start+obj_bs]
            iso = torch.from_numpy(np.concatenate([items[i]["isolated_xyz"] for i in selected])).cuda()
            qs = [items[i]["text"] for i in selected for _ in range(k)]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred = model(iso,qs).sigmoid().float().cpu().reshape(len(selected),-1)
            teacher[selected] = pred
            if start % (obj_bs*50)==0:
                status(out,"cache_teacher",split=split,n_objects=k,scenes_done=start+len(selected),scenes_total=len(indices))
    rows=[]
    for i,item in enumerate(items):
        item["isolated_target_auc"] = sample_metrics(
            teacher[i].numpy(),item["heatmap"],item["object_index"],item["target_mask"])["target_auc"]
        row=metadata(item)
        row.update(target_objects=item["target_objects"].tolist(),
                   original_point_index=item["original_point_index"].tolist(),
                   isolated_to_scene=item["isolated_to_scene"].tolist(),
                   source_centers=item["source_centers"].tolist(), source_scales=item["source_scales"].tolist())
        rows.append(row)
    dump(out/"manifests"/f"{split}_scenes.json", rows)
    cache=dict(xyz=xyz,features=features,gt=gt,target_mask=target,teacher=teacher,texts=texts,items=items)
    path=out/"cache"/f"{split}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(cache,path)
    return cache


@torch.no_grad()
def evaluate_scene(model, cache, method, seed, batch_size=16):
    model.eval()
    predictions=[]
    for start in range(0,len(cache["texts"]),batch_size):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(cache["xyz"][start:start+batch_size].cuda(),cache["texts"][start:start+batch_size],
                         point_feat=cache["features"][start:start+batch_size].float().cuda())
        predictions.append(logits.sigmoid().float().cpu().numpy())
    predictions=np.concatenate(predictions)
    records=[]
    for i,item in enumerate(cache["items"]):
        row=metadata(item)
        row.update(sample_id=item["scene_id"],method=method,seed=seed,
                   isolated_target_auc=item["isolated_target_auc"],
                   isolated_reference="B0_same_points_same_query")
        row.update(sample_metrics(predictions[i],item["heatmap"],item["object_index"],item["target_mask"]))
        records.append(row)
    return records,predictions


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="runs/pilot_20261202")
    p.add_argument("--train-scenes",type=int,default=512)
    p.add_argument("--val-scenes",type=int,default=128)
    p.add_argument("--test-scenes",type=int,default=256)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--feature-batch-size",type=int,default=4)
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--anchor-weight",type=float,default=1.0)
    p.add_argument("--data-seed",type=int,default=20261202)
    a=p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU_UUID,"물리 GPU 2 UUID를 지정해야 합니다."
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(8)
    torch.manual_seed(a.data_seed);np.random.seed(a.data_seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    out=ROOT/a.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/"completed.json").exists():
        raise RuntimeError("완료된 run을 덮어쓰지 않습니다. 다른 --out을 사용하세요.")
    assets=json.loads((ROOT/"runs/asset_manifest.json").read_text())
    config=vars(a)|dict(gpu_index=2,gpu_uuid=GPU_UUID,torch=torch.__version__,
        baseline_commit=subprocess.check_output(["git","-C",str(ROOT/"espresso"),"rev-parse","HEAD"],text=True).strip(),
        frozen=["PartField","Recap-CLIP"],trainable="decoder only",checkpoint="LASO seen best",
        task="class-qualified LASO synthetic pilot; not original Affogato generic-query benchmark",
        selection="max validation scene aIoU among trained steps 100/200/300; no test tuning",
        anchor="per-sample L1, target-object points only; fixed frozen baseline isolated teacher",
        controls="same initial decoder, data, sampling order, optimizer and steps for B1/M1",
        assets=assets)
    dump(out/"config.json",config)
    datasets={s:LASOSceneDataset(ROOT/"data/LASO_dataset",split=s,n_scenes=n,seed=a.data_seed,
               target_mode="mixed",negative_policy="class_constraint")
              for s,n in (("train",a.train_scenes),("val",a.val_scenes),("test",a.test_scenes))}
    for s,ds in datasets.items():
        dump(out/"protocol"/f"{s}.json",ds.protocol())
    laso=LASO(str(ROOT/"data/LASO_dataset"),"test","seen")
    weights=assets["espresso"]["files"]["espresso3d_laso_seen_best.safetensors"]
    pf=assets["partfield"]["files"]["model_objaverse.ckpt"]
    status(out,"load_model")
    model=load_espresso(weights,pf).cuda().eval()
    model.vision.requires_grad_(False);model.text.requires_grad_(False)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()
             if not k.startswith(("vision.","text."))}
    torch.save({"model":initial,"source_weights":weights},out/"initial_decoder.pt")
    texts=[ds[i]["text"] for ds in datasets.values() for i in range(len(ds))]
    texts += [laso.question(row["class"],row["affordance"]) for row in laso.anno]
    install_text_cache(model,texts)
    lf=build_laso_cache(model,laso,a.feature_batch_size,out,"test")
    status(out,"evaluate_laso_baseline")
    original_laso=evaluate_laso(model,laso,lf)
    dump(out/"baseline_laso.json",original_laso)
    status(out,"laso_baseline_done",metrics=original_laso)
    if abs(original_laso["aIoU"]-19.5)>1.0:
        raise RuntimeError("LASO baseline이 보고값과 1%p 넘게 차이납니다. 학습 전에 설정을 검토하세요.")
    caches={s:build_scene_cache(model,ds,a.feature_batch_size,out,s) for s,ds in datasets.items()}
    base_records,base_pred=evaluate_scene(model,caches["test"],"B0",None,a.batch_size)
    dump(out/"B0_test_records.json",base_records)
    dump(out/"B0_summary.json",summarize_records(base_records))
    np.save(out/"B0_test_predictions.npy",base_pred)
    val_records,_=evaluate_scene(model,caches["val"],"B0",None,a.batch_size)
    dump(out/"B0_val_records.json",val_records)
    all_records=list(base_records)
    results=[]
    from experiments.train_scene import train_one
    started=time.time()
    for seed in a.seeds:
        seed_records=[dict(r,seed=seed) for r in base_records]
        prediction_sets={"B0":base_pred}
        for method,weight in (("B1",0.0),("M1",a.anchor_weight)):
            run=out/f"{method}_seed{seed}"
            status(out,"train",method=method,seed=seed,steps=a.steps)
            trained=train_one(model,caches["train"],caches["val"],initial,run,
                              steps=a.steps,batch_size=a.batch_size,lr=1e-4,
                              lambda_anchor=weight,seed=seed,eval_every=100)
            status(out,"evaluate",method=method,seed=seed)
            records,pred=evaluate_scene(model,caches["test"],method,seed,a.batch_size)
            single=evaluate_laso(model,laso,lf)
            single["aiou_change_from_baseline_pp"]=single["aIoU"]-original_laso["aIoU"]
            dump(run/"test_records.json",records)
            dump(run/"laso_test.json",single)
            np.save(run/"test_predictions.npy",pred)
            seed_records+=records;all_records+=records;prediction_sets[method]=pred
            result=dict(method=method,seed=seed,training=trained,laso=single,
                        scene=summarize_records(records,group_keys=()))
            results.append(result)
            dump(out/"method_results.json",results)
            status(out,"method_done",method=method,seed=seed,laso=single)
        save_summary_plots(seed_records,out/f"figures_seed{seed}")
        # 사전에 고정한 첫 8개를 저장한다. 보기 좋은 사례만 골라 보고하지 않는다.
        for i,item in enumerate(caches["test"]["items"][:8]):
            save_qualitative(item["xyz"],item["heatmap"],{m:pred[i] for m,pred in prediction_sets.items()},
                             out/f"figures_seed{seed}"/f"scene_{i:03d}.png",title=item["text"])
        dump(out/f"seed{seed}_records.json",seed_records)
    dump(out/"all_records.json",all_records)
    dump(out/"completed.json",dict(status="complete",elapsed_training_eval_s=time.time()-started,
                                   runs=len(results),gpu_uuid=GPU_UUID,
                                   peak_memory_mib=torch.cuda.max_memory_allocated()/2**20))
    status(out,"complete",runs=len(results))


if __name__=="__main__":
    main()

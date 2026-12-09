"""전체 Test의 A/C/E 크기·위치 대조군을 공통 PartField 특징으로 평가한다.

단독 대조군은 GT 물체 경계를 이용하는 원인 진단이다. 실제 장면 추론에는
경계를 입력하지 않는다. 원본 Test manifest와 Question0, soft GT는 변경하지
않는다. GPU 0=Seen, GPU 1=Unseen만 허용한다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "espresso"))
sys.path.insert(0, str(ROOT))
from experiments.repro_paths import validate_output_path
from experiments.evaluate_scene_v3_test import (
    atomic_json, atomic_npz, checkpoint_info, digest, grouped_metrics,
    load_model, now, validate_samples,
)

VIEWS = ("isolated", "centered", "matched")
N_POINTS = 2048


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def bbox_normalize(xyz):
    """PartField의 float32 bbox 정규화와 같은 연산 순서."""
    xyz = np.asarray(xyz, dtype=np.float32)
    low, high = xyz.min(0), xyz.max(0)
    return np.ascontiguousarray((xyz - (low + high) * np.float32(.5)) *
        (np.float32(1.8) / np.maximum((high-low).max(), np.float32(1e-6))))


def controls_for_geometry(source, gid):
    geometry = source.geometry(gid)
    slot = int(geometry["target_object_index"])
    sl = slice(slot*N_POINTS, (slot+1)*N_POINTS)
    matched = np.ascontiguousarray(geometry["normalized_xyz"][sl], dtype=np.float32)
    centered = matched - (matched.min(0)+matched.max(0))*np.float32(.5)
    return {"matched": matched, "centered": np.ascontiguousarray(centered)}, sl


def choose_geometries(source, smoke):
    ids = sorted(source.samples_by_geometry)
    if smoke:
        chosen = []
        for n in (2, 3):
            chosen.extend([g for g in ids if source.geometries[g]["n_objects"] == n][:smoke])
        return sorted(chosen)
    return ids


def cpu_audit(source, ids):
    """모든 점 보존, 좌표·정답·질문 정렬을 CPU에서 검사한다."""
    max_center = 0.0
    for gid in ids:
        arrays, sl = controls_for_geometry(source, gid)
        geo = source.geometry(gid)
        np.testing.assert_allclose(bbox_normalize(geo["xyz"]), geo["normalized_xyz"], atol=4e-7)
        np.testing.assert_allclose(np.ptp(arrays["centered"], axis=0),
                                   np.ptp(arrays["matched"], axis=0), atol=2e-7)
        max_center = max(max_center, float(np.abs((arrays["centered"].max(0)+arrays["centered"].min(0))*.5).max()))
        assert arrays["matched"].shape == arrays["centered"].shape == (2048, 3)
        assert np.max(np.abs(arrays["matched"])) <= .900001
        for row in source.samples_by_geometry[gid]:
            item = source.sample(row)
            assert item["query_en"] == row["query_en"]
            np.testing.assert_array_equal(item["gt"][sl], item["target_gt"])
            assert int(item["target_mask"].sum()) == 2048
            assert np.all(item["target_mask"][sl])
            assert np.count_nonzero(item["gt"][~item["target_mask"]]) == 0
    return dict(geometries=len(ids), all_points_preserved=True, target_gt_order_checked=True,
                query_unchanged=True, maximum_center_error=max_center)


def coordinates(source, view, key):
    if view == "isolated":
        from espresso.data import pc_normalize
        return bbox_normalize(pc_normalize(source.objects[key]))
    return controls_for_geometry(source, key)[0][view]


def write_features(path, features, xyz, keys):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, features=features, xyz=xyz, keys=np.asarray(keys))
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def cache_controls(args, source, shape_ids, geometry_ids, source_info, identity):
    import torch
    from espresso.model import PartFieldEncoder
    from experiments.cache_espresso_snapshot import load_snapshot
    directory = args.out / "feature_cache"
    directory.mkdir(exist_ok=True)
    index = {"isolated": shape_ids, "centered": geometry_ids, "matched": geometry_ids}
    cache_identity = dict(identity=identity, index=index, batch_size=args.cache_batch,
                          feature_dtype="float16", feature_shape=[2048, 448],
                          coordinates="모든 단독 좌표를 미리 고정; PartField normalize 우회")
    protocol = directory / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != cache_identity:
        raise ValueError("기존 단독 cache identity가 다름")
    atomic_json(protocol, cache_identity)
    records = []
    missing = []
    for view, keys in index.items():
        (directory/view).mkdir(exist_ok=True)
        for start in range(0, len(keys), args.cache_batch):
            stop = min(start+args.cache_batch, len(keys))
            path = directory/view/f"{start:06d}_{stop:06d}.npz"
            record = dict(view=view, start=start, stop=stop, path=str(path), keys=keys[start:stop])
            stamp = path.with_suffix(".json")
            if path.exists() and stamp.exists():
                saved = json.loads(stamp.read_text())
                if saved["keys"] != record["keys"] or saved["sha256"] != digest(path):
                    raise ValueError("기존 단독 feature chunk 검증 실패")
            else:
                missing.append(record)
            records.append(record)
    total = sum(len(v) for v in index.values())
    completed = total-sum(r["stop"]-r["start"] for r in missing)
    started = time.perf_counter()
    if missing:
        weights, _ = load_snapshot(source_info["source_checkpoint"], args.setting)
        encoder = PartFieldEncoder().cuda().eval()
        encoder.load_state_dict(weights, strict=True)
        del weights
        probes = {}
        with torch.inference_mode(), patch.object(PartFieldEncoder, "normalize", staticmethod(lambda x: x)):
            for number, record in enumerate(missing):
                xyz = np.stack([coordinates(source, record["view"], key) for key in record["keys"]])
                tensor = torch.from_numpy(xyz).cuda()
                observed = []
                handle = (encoder.pvcnn.register_forward_pre_hook(lambda _module, inputs: observed.append(inputs[0].detach()))
                          if record["view"] not in probes else None)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feature = encoder(tensor)
                if handle is not None:
                    handle.remove()
                    if len(observed)!=1 or not torch.equal(observed[0],tensor):
                        raise ValueError("PartField 내부에서 고정 단독 좌표가 재정규화됨")
                values = feature.cpu().numpy().astype(np.float16)
                if values.shape != (len(xyz),2048,448) or not np.isfinite(values).all():
                    raise ValueError("단독 feature shape/finite 실패")
                if record["view"] not in probes:
                    probes[record["view"]] = dict(input_sha256=array_sha(xyz[0]),
                        input_longest_side=float(np.ptp(xyz[0],axis=0).max()),
                        actual_pvcnn_input_exactly_matches_fixed_coordinates=True,
                        normalized_identity_max_error=float((PartFieldEncoder.normalize(tensor)-tensor).abs().max()),
                        quantization_max_error=float(np.abs(feature.cpu().numpy()-values.astype(np.float32)).max()))
                path = Path(record["path"])
                write_features(path, values, xyz, record["keys"])
                atomic_json(path.with_suffix(".json"), dict(keys=record["keys"], sha256=digest(path),
                    xyz_sha256=array_sha(xyz), feature_sha256=array_sha(values), finished=True))
                completed += len(xyz)
                if number % 10 == 0 or number+1 == len(missing):
                    elapsed = time.perf_counter()-started
                    new = completed-(total-sum(r["stop"]-r["start"] for r in missing))
                    progress = dict(phase="feature_cache",setting=args.setting,completed=completed,total=total,
                        elapsed_seconds=elapsed,eta_seconds=elapsed*(total-completed)/max(new,1),updated_at=now())
                    atomic_json(args.out/"status.json",progress)
                    if number % 100 == 0: print(json.dumps(progress),flush=True)
        atomic_json(directory/"probes.json",probes)
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(directory/"complete.json",dict(finished=True,identity=cache_identity,
        units=total,completed_at=now(),elapsed_this_execution=time.perf_counter()-started))
    return records


def predict(model, xyz, features, texts, neighbors=None, fixed_frame=False, frame_label=None):
    import torch
    from espresso.model import PartFieldEncoder
    context = patch.object(PartFieldEncoder,"normalize",staticmethod(lambda x:x)) if fixed_frame else nullcontext()
    kwargs = {"neighbors":neighbors} if hasattr(model,"local_adapter") and neighbors is not None else {}
    if not hasattr(model,"control_frame_audit"):
        model.control_frame_audit={}
    observed=[]
    handle=(model.pos.register_forward_pre_hook(lambda _module,inputs:observed.append(inputs[0].detach()))
            if fixed_frame and frame_label not in model.control_frame_audit else None)
    with context,torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        prediction = model(xyz,texts,point_feat=features,**kwargs).sigmoid().float().cpu().numpy()
    if handle is not None:
        handle.remove()
        if len(observed)!=1 or not torch.equal(observed[0],xyz):
            raise ValueError("decoder PE 내부에서 고정 단독 좌표가 재정규화됨")
        model.control_frame_audit[frame_label]=dict(actual_pe_input_exactly_matches_fixed_coordinates=True,
            local_adapter_present=hasattr(model,"local_adapter"),
            first_longest_side=float((xyz[0].max(0).values-xyz[0].min(0).values).max()))
    if prediction.shape != (len(texts),xyz.shape[1]) or not np.isfinite(prediction).all():
        raise ValueError("예측 shape/finite 실패")
    return prediction


def score_controls(args, source, selected, records, models):
    import torch
    from espresso.metrics import batch_metrics
    from experiments.cache_local_neighbors_v3 import compute_neighbors
    from concurrent.futures import ThreadPoolExecutor
    unique = {}
    samples_by_key = {view:defaultdict(list) for view in VIEWS}
    index_by_id = {s["sample_id"]:i for i,s in enumerate(selected)}
    for sample in selected:
        unique[sample["source_annotation_index"]] = sample
        for view in ("centered","matched"):
            samples_by_key[view][sample["geometry_id"]].append(sample)
    for sample in unique.values():
        samples_by_key["isolated"][sample["target_shape_id"]].append(sample)
    metrics = {name:{view:np.full((len(selected),4),np.nan) for view in VIEWS} for name in models}
    original_metrics = {name:{} for name in models}
    prediction_dir=args.out/"control_predictions"
    prediction_dir.mkdir(exist_ok=True)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record_number,record in enumerate(records):
            view=record["view"]
            destination=prediction_dir/f"{view}_{record['start']:06d}_{record['stop']:06d}.npz"
            if destination.exists():
                with np.load(destination,allow_pickle=False) as saved:
                    rows=[json.loads(v) for v in saved["rows"]]
                    block_metrics={name:saved[name+"_metrics"] for name in models}
            else:
                with np.load(record["path"],allow_pickle=False) as block:
                    keys=block["keys"].tolist();xyz=block["xyz"];features=block["features"]
                if keys != record["keys"]: raise ValueError("cache key 순서 불일치")
                neighbors=list(pool.map(compute_neighbors,xyz))
                rows=[];positions=[]
                for i,key in enumerate(keys):
                    for sample in samples_by_key[view][key]: rows.append(sample);positions.append(i)
                truth=np.stack([source.annotations[s["source_annotation_index"]]["mask"] for s in rows]).astype(np.float32)
                block_metrics={name:[] for name in models};predictions={name:[] for name in models}
                for start in range(0,len(rows),args.eval_batch):
                    stop=min(start+args.eval_batch,len(rows));indices=positions[start:stop]
                    points=torch.from_numpy(xyz[indices]).cuda()
                    feature=torch.from_numpy(features[indices]).cuda().float()
                    pair=tuple(torch.from_numpy(np.stack([neighbors[i][j] for i in indices])).cuda() for j in range(2))
                    texts=[s["query_en"] for s in rows[start:stop]]
                    for name,model in models.items():
                        values=predict(model,points,feature,texts,neighbors=pair,fixed_frame=True,frame_label=view)
                        block_metrics[name].append(batch_metrics(values,truth[start:stop]))
                        predictions[name].append(values)
                block_metrics={k:np.concatenate(v) for k,v in block_metrics.items()}
                payload={name+"_metrics":v for name,v in block_metrics.items()}
                payload.update({name+"_predictions":np.concatenate(v) for name,v in predictions.items()})
                atomic_npz(destination,rows=np.asarray([json.dumps(s,ensure_ascii=False) for s in rows]),**payload)
            for name in models:
                for sample,value in zip(rows,block_metrics[name]):
                    if view=="isolated": original_metrics[name][sample["source_annotation_index"]]=value
                    else:metrics[name][view][index_by_id[sample["sample_id"]]]=value
            if record_number%20==0 or record_number+1==len(records):
                elapsed=time.perf_counter()-started
                atomic_json(args.out/"status.json",dict(phase="controls",setting=args.setting,
                    completed=record_number+1,total=len(records),elapsed_seconds=elapsed,
                    eta_seconds=elapsed*(len(records)-record_number-1)/(record_number+1),updated_at=now()))
    for name in models:
        metrics[name]["isolated"]=np.stack([original_metrics[name][s["source_annotation_index"]] for s in selected])
    return metrics


def score_scenes(args, source, selected, cache, neighbor_cache, models, reference):
    import torch
    from espresso.metrics import batch_metrics
    from experiments.train_scene_v3_ablation import CachedSamples,homogeneous_groups,loader
    data=CachedSamples(source,cache,selected,neighbor_cache=neighbor_cache,neighbor_mode="nearest")
    options=argparse.Namespace(microbatch=args.eval_batch,workers=args.workers,seed=42)
    batches=homogeneous_groups(selected,args.eval_batch)
    metrics={name:{key:np.full((len(selected),4),np.nan) for key in ("scene","target")} for name in models}
    directory=args.out/"scene_predictions";directory.mkdir(exist_ok=True)
    parity={};started=time.perf_counter()
    for number,batch in enumerate(loader(data,batches,options)):
        path=directory/f"{number:06d}.npz";indices=np.asarray(batch["indices"])
        if path.exists():
            with np.load(path,allow_pickle=False) as saved:
                if not np.array_equal(saved["indices"],indices): raise ValueError("재개 batch 순서 불일치")
                for name in models:
                    for key in ("scene","target"):metrics[name][key][indices]=saved[name+"_"+key]
            continue
        xyz=batch["xyz"].cuda();feature=batch["features"].cuda().float()
        neighbor=tuple(v.cuda() for v in batch["neighbors"])
        truth=batch["gt"].numpy()
        slices=[slice(int(source.geometries[selected[i]["geometry_id"]]["target_object_index"])*2048,
                      (int(source.geometries[selected[i]["geometry_id"]]["target_object_index"])+1)*2048) for i in indices]
        gt_target=np.stack([gt[sl] for gt,sl in zip(truth,slices)])
        payload={"indices":indices,"sample_ids":np.asarray(batch["sample_ids"])}
        for name,model in models.items():
            prediction=predict(model,xyz,feature,batch["texts"],neighbors=neighbor)
            target=np.stack([p[sl] for p,sl in zip(prediction,slices)])
            for key,pred,gt in (("scene",prediction,truth),("target",target,gt_target)):
                values=batch_metrics(pred,gt);metrics[name][key][indices]=values;payload[name+"_"+key]=values
            payload[name+"_predictions"]=prediction
            if name not in parity:
                lookup=reference[name]
                expected=np.stack([lookup[s] for s in batch["sample_ids"]])
                delta=np.abs(metrics[name]["scene"][indices]-expected)
                parity[name]=dict(n_samples=len(indices),max_absolute_metric_difference=delta.max(0).tolist(),
                    mean_absolute_metric_difference=delta.mean(0).tolist(),metric_units="raw 0..1",
                    note="같은 cache와 decoder 설정. 정식 전체 실행은 동일 microbatch32/표본 순서; smoke는 batch 크기가 다름")
        atomic_npz(path,**payload)
        if number%20==0 or number+1==len(batches):
            elapsed=time.perf_counter()-started
            atomic_json(args.out/"status.json",dict(phase="scenes",setting=args.setting,
                completed=number+1,total=len(batches),elapsed_seconds=elapsed,
                eta_seconds=elapsed*(len(batches)-number-1)/(number+1),updated_at=now()))
    previous=args.out/"scene_parity.json"
    if previous.exists():parity={**json.loads(previous.read_text()),**parity}
    atomic_json(previous,parity)
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setting",choices=("seen","unseen"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path("/4T/data/affordance/datasets/laso_scene_v3_20261208/test.json"))
    p.add_argument("--test-root",type=Path,default=Path("/4T/data/affordance/runs/scene_v3_test_20261208_1350"))
    p.add_argument("--cache-batch",type=int,default=8)
    p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke-geometries",type=int,default=0,help="각 물체 수의 별도 smoke 표본 수; 정식 결과 아님")
    p.add_argument("--cpu-check",action="store_true")
    args=p.parse_args()
    from experiments.scene_dataset_v3 import SceneDatasetV3
    source=SceneDatasetV3(args.manifest);validate_samples(source)
    ids=choose_geometries(source,args.smoke_geometries)
    audit=cpu_audit(source,ids)
    if args.cpu_check:
        print(json.dumps(audit,ensure_ascii=False));return
    expected_gpu={"seen":"0","unseen":"1"}[args.setting]
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=expected_gpu:
        raise RuntimeError(f"이 작업은 {args.setting}에서 물리 GPU {expected_gpu}만 허용함")
    import torch
    torch.set_num_threads(args.workers);torch.set_num_interop_threads(1)
    torch.manual_seed(42);np.random.seed(42)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("전용 GPU 한 개가 필요함")
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    args.out=args.out.resolve()
    validate_output_path(args.out)
    args.out.mkdir(parents=True,exist_ok=True)
    names={"A":f"A_{args.setting}","C":f"C_scene_none_{args.setting}","E":f"E_scene_full_{args.setting}_s42"}
    infos={};reference={}
    for name,run in names.items():
        result=json.loads((args.test_root/run/"results.json").read_text())
        if not result.get("done") or result["n_samples"]!=14496 or result["manifest_sha256"]!=digest(args.manifest):
            raise ValueError("기존 전체 Test identity 불일치")
        infos[name]=checkpoint_info(result["checkpoint"],args.setting,result["checkpoint_sha256"])
        with np.load(result["metrics_file"],allow_pickle=False) as z:
            values=z["metrics"] if "metrics" in z else z["values"]
            reference[name]=dict(zip(z["sample_ids"].tolist(),values))
    if len({i["source_checkpoint_sha256"] for i in infos.values()})!=1:raise ValueError("A/C/E PartField source가 다름")
    selected=[s for s in source.samples if s["geometry_id"] in set(ids)]
    shape_ids=sorted({s["target_shape_id"] for s in selected})
    identity=dict(manifest=str(args.manifest),manifest_sha256=digest(args.manifest),setting=args.setting,
        checkpoint_info=infos,source_code_sha256=digest(__file__),geometry_ids=ids,
        smoke=bool(args.smoke_geometries),n_samples=len(selected),n_shapes=len(shape_ids),
        n_geometries=len(ids),cache_batch=args.cache_batch,eval_batch=args.eval_batch,
        policy="GT 경계는 단독 진단 및 전체 장면 target crop 채점에만 사용; 전체 장면 모델에는 미입력",
        queries="원본 LASO Question0",training=False,selection_uses_test=False,
        feature_policy="동일 source PartField, 단독 입력마다 1회 추출하여 A/C/E 공유; float16 저장",
        normalization="단독은 정규화된 좌표를 고정한 뒤 PartField와 decoder PE normalize 모두 우회",
        scene_policy="기존 Test PartField cache 재사용, 장면 전체와 대상 crop을 별도로 채점")
    protocol=args.out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=identity:raise ValueError("기존 실행 identity가 다름")
    atomic_json(protocol,identity);atomic_json(args.out/"cpu_audit.json",audit)
    if (args.out/"results.json").exists():
        done=json.loads((args.out/"results.json").read_text())
        if done.get("finished"):print("이미 완료한 동일 평가를 유지함");return
    started=time.perf_counter()
    records=cache_controls(args,source,shape_ids,ids,infos["A"],identity)
    models={name:load_model(info) for name,info in infos.items()}
    from experiments.evaluate_scene_dataset_v3 import install_text_cache
    original_text={name:install_text_cache(model,[s["query_en"] for s in selected])[0]
                   for name,model in models.items()}
    controls=score_controls(args,source,selected,records,models)
    audit_path=args.out/"decoder_frame_audit.json"
    previous=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    atomic_json(audit_path,{name:{**previous.get(name,{}),**getattr(model,"control_frame_audit",{})}
                           for name,model in models.items()})
    # 전체 장면은 기존 Test 평가와 text batch까지 같은 경로를 사용한다.
    for name,model in models.items():model.text.forward=original_text[name]
    from experiments.cache_scene_v3_training import SceneFeatureCache
    from experiments.cache_local_neighbors_v3 import LocalNeighborCache
    scene_cache=SceneFeatureCache(Path("/4T/data/affordance/cache/scene_v3_20261208")/args.setting/"test",source,infos["A"]["source_checkpoint_sha256"])
    neighbors=LocalNeighborCache(Path("/4T/data/affordance/cache/scene_v3_neighbors_20261208/test"),source,mode="nearest",view="scene")
    scenes=score_scenes(args,source,selected,scene_cache,neighbors,models,reference)
    if digest(args.manifest)!=identity["manifest_sha256"] or digest(__file__)!=identity["source_code_sha256"]:
        raise ValueError("평가 도중 원본 manifest 또는 평가 소스 변경 감지")
    if any(digest(info["checkpoint"])!=info["checkpoint_sha256"] for info in infos.values()):
        raise ValueError("평가 도중 고정 checkpoint 변경 감지")
    heldout=np.asarray([s["heldout"] for s in selected]);counts=np.asarray([s["n_objects"] for s in selected]);sample_ids=[s["sample_id"] for s in selected]
    output={};arrays={"sample_ids":np.asarray(sample_ids),"n_objects":counts,"heldout":heldout}
    for name in models:
        output[name]={}
        for view,values in {**controls[name],**scenes[name]}.items():
            output[name][view]=grouped_metrics(values,selected,heldout,counts,sample_ids)
            arrays[name+"_"+view]=values
    atomic_npz(args.out/"sample_metrics.npz",**arrays)
    result=dict(finished=True,done=True,split="test",smoke=bool(args.smoke_geometries),
        n_samples=len(selected),n_unique_annotations=len({s["source_annotation_index"] for s in selected}),
        n_shapes=len(shape_ids),n_geometries=len(ids),setting=args.setting,models=output,
        elapsed_seconds=time.perf_counter()-started,finished_at=now(),protocol_sha256=digest(protocol),
        metrics_sha256=digest(args.out/"sample_metrics.npz"),peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(args.out/"results.json",result)
    lines=["# 전체 Test 크기·위치 진단", "",f"설정: {args.setting}; 표본 {len(selected):,}개. 단독 조건은 GT 경계 기반 진단임.","",
           "| 모델 | 일반 단독 | 크기만 축소 | 크기·위치 유지 | 장면 대상 crop | 장면 전체 |",
           "|---|---:|---:|---:|---:|---:|"]
    for name in models:lines.append("| "+name+" | "+" | ".join(f"{output[name][v]['overall']['aIoU']:.4f}" for v in (*VIEWS,"target","scene"))+" |")
    lines.extend(["","모든 수치는 aIoU(%). 같은 annotation과 GT를 유지함. 원본 단독은 6조건에 반복 대응하며 고유 annotation 평균과 같음.",
        "물체 개수별 결과는 results.json의 각 조건 groups.n2/n3에 기록함. 학습·checkpoint 선택은 수행하지 않음."])
    (args.out/"report.md").write_text("\n".join(lines)+"\n")
    atomic_json(args.out/"status.json",dict(done=True,finished=True,phase="complete",updated_at=now(),elapsed_seconds=result["elapsed_seconds"]))
    print(json.dumps(dict(finished=True,setting=args.setting,elapsed_seconds=result["elapsed_seconds"])),flush=True)


if __name__=="__main__":
    main()

"""고정된 기존 checkpoint의 validation에만 PartField 추론 정밀도 영향을 비교한다."""
from pathlib import Path
import hashlib
import json
import time
from typing import Optional
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from espresso.data import LASO, collate_laso
from espresso.model import Espresso3D
from espresso.metrics import batch_metrics, summarize
from partfield.model.PVCNN import encoder_pc
from experiments.audit_espresso_encoders import source_functions

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/espresso_repro_audit_20261207'


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**24),b''):h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def evaluate(model,loader,cache):
    model.eval()
    values=[]
    predictions=[]
    for batch in loader:
        xyz=batch['xyz'].cuda()
        feat=cache[batch['shape_idx'].cuda()].float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(xyz,batch['texts'],point_feat=feat).sigmoid().float()
        pred=pred.cpu().numpy()
        values.append(batch_metrics(pred,batch['heatmap'].numpy()))
        predictions.append(pred)
    return summarize(np.concatenate(values)),np.concatenate(predictions)


def main():
    started=time.time()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(42)
    assets=json.loads((ROOT/'runs/asset_manifest.json').read_text())
    model=Espresso3D(assets['partfield']['files']['model_objaverse.ckpt']).cuda().eval()
    dataset=LASO(str(ROOT/'data/LASO_dataset'),'val','seen')
    assert len(dataset)==1215 and len(dataset.shape_ids)==516
    reference_path=ROOT/'runs/architecture_overnight/features/val_clean/features.npy'
    reference=np.load(reference_path,mmap_mode='r')
    identity=json.loads(reference_path.with_name('complete.json').read_text())
    assert identity['shapes_sha256']==hashlib.sha256('\n'.join(dataset.shape_ids).encode()).hexdigest()
    ns=dict(torch=torch,Optional=Optional)
    src=OUT/'encoder_audit_sources'
    source_functions(src/'torch_scatter_utils.py',['broadcast'],ns)
    source_functions(src/'torch_scatter_scatter.py',['scatter_sum','scatter_mean'],ns)
    feature_path=OUT/'precision_audit_fp16_features.npy'
    features=np.lib.format.open_memmap(feature_path,mode='w+',dtype=np.float16,shape=reference.shape)
    rms_numerator=rms_denominator=0.0
    max_error=0.0
    with torch.inference_mode(),patch.object(encoder_pc,'scatter_mean',ns['scatter_mean']):
        for start in range(0,516,8):
            xyz=torch.stack([dataset.shape_points(sid) for sid in dataset.shape_ids[start:start+8]]).cuda()
            pc=model.vision.normalize(xyz)
            with torch.autocast('cuda',dtype=torch.float16):
                planes=model.vision.triplane_transformer(model.vision.pvcnn(pc,pc))
                _,part_planes=torch.split(planes,[64,448],dim=2)
                feat=encoder_pc.sample_triplane_feat(part_planes,pc.half()).float()
            array=feat.half().cpu().numpy()
            features[start:start+len(array)]=array
            old=np.array(reference[start:start+len(array)],dtype=np.float32)
            diff=array.astype(np.float32)-old
            rms_numerator+=float(np.square(diff,dtype=np.float64).sum())
            rms_denominator+=float(np.square(old,dtype=np.float64).sum())
            max_error=max(max_error,float(np.abs(diff).max()))
            if start%128==0: print('features',start,'seconds',round(time.time()-started,1),flush=True)
    features.flush()
    result=dict(split='val',num_pairs=1215,num_shapes=516,feature_batch_size=8,
                feature_comparison=dict(relative_rms=(rms_numerator/rms_denominator)**.5,max_absolute_error=max_error),
                input_note='BF16 cache vs official demo FP16 feature/query; decoder/text inference precision unchanged BF16',
                training_or_test_used=False,settings={})
    # Two val caches total < 2GiB. No trainer state is changed.
    cache_old=torch.from_numpy(np.array(reference,copy=True)).cuda()
    cache_new=torch.from_numpy(np.array(features,copy=True)).cuda()
    loader=DataLoader(dataset,batch_size=64,num_workers=0,collate_fn=collate_laso)
    for setting in ('seen','unseen'):
        path=ROOT/f'runs/baseline_reproduction_20261207/espresso_{setting}/ckpt/best.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        missing,unexpected=model.load_state_dict(checkpoint['model'],strict=False)
        assert not unexpected and all(k.startswith('vision.') for k in missing)
        row=dict(checkpoint=str(path),sha256=sha256(path),epoch=checkpoint.get('epoch'))
        row['bf16_cache'],pred_old=evaluate(model,loader,cache_old)
        row['official_fp16_cache'],pred_new=evaluate(model,loader,cache_new)
        row['metric_difference']={k:row['official_fp16_cache'][k]-row['bf16_cache'][k] for k in ('aIoU','AUC','SIM','MAE')}
        row['prediction_mae']=float(np.mean(np.abs(pred_old-pred_new)))
        result['settings'][setting]=row
        print(setting,row,flush=True)
        del checkpoint,pred_old,pred_new
    result['seconds']=time.time()-started
    result['gpu_peak_gib']=torch.cuda.max_memory_allocated()/2**30
    (OUT/'precision_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

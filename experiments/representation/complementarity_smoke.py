#!/usr/bin/env python3
"""Phase I.5 smoke test for latest-checkpoint pooled multiscale features."""
import argparse, io, json, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from run_linear_probe import rows_from_camus, image_data, mask_data, encoder_digest
from sam2.build_sam import build_sam2

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=Path('experiments/representation/complementarity_config_latest.json')); ap.add_argument('--checkpoint',type=Path); ap.add_argument('--device',default='cuda'); ap.add_argument('--output',type=Path,default=Path('outputs/representation/complementarity/smoke')); a=ap.parse_args()
    cfg=json.loads(a.config.read_text()); ck=a.checkpoint or Path(cfg['checkpoint']); assert ck.exists(), ck
    rows=rows_from_camus(cfg['dataset_root']); train=sorted({r['patient_id'] for r in rows if r['split']=='train'})[:5]; val=sorted({r['patient_id'] for r in rows if r['split']=='validation'})[:2]; selected=set(train+val); rows=[r for r in rows if r['patient_id'] in selected]
    assert len(rows)==28 and all(r['phase'] in ('ED','ES') and r['gt_manual'] and r['source']=='endpoint' for r in rows)
    model=build_sam2(cfg['sam2_config'],str(ck),device=a.device,apply_postprocessing=False); model.eval(); model.requires_grad_(False); before=encoder_digest(model)
    pooled=[]; labels=[]
    for r in rows:
        x,im=image_data(r['image']['bytes'],512); mask,orig=mask_data(r['mask']['bytes'],512); assert im.size==orig.size
        with torch.inference_mode():
            h=model.image_encoder.trunk(x[None].to(a.device)); f,_=model.image_encoder.neck(h); f=f[:-model.image_encoder.scalp] if model.image_encoder.scalp else f
        assert [list(t.shape) for t in f]==[[1,256,128,128],[1,256,64,64],[1,256,32,32]]
        pooled.append([torch.nn.functional.adaptive_avg_pool2d(t,(32,32))[0].cpu().numpy().astype('float32') for t in f]); labels.append(mask.numpy())
    assert before==encoder_digest(model)
    arrays=[np.stack([x[k] for x in pooled]) for k in range(3)]
    assert [list(x.shape[1:]) for x in arrays]==[[256,32,32]]*3
    concat=np.concatenate([arrays[0],arrays[2]],axis=1); assert concat.shape==(28,512,32,32)
    train_idx=np.array([i for i,r in enumerate(rows) if r['split']=='train']); tokens=concat[train_idx].transpose(0,2,3,1).reshape(-1,512); sample=tokens[::max(1,len(tokens)//10000)]; mean=sample.mean(0); std=np.maximum(sample.std(0),1e-6); z=(sample-mean)/std; _,s,v=np.linalg.svd(z,full_matrices=False); assert v.shape==(512,512) and np.isfinite(s).all()
    a.output.mkdir(parents=True,exist_ok=True); report={'checkpoint':str(ck),'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'dataset_revision':'6120b33470ab6af797c82922ab1f7e2262a36815','train_patients':5,'validation_patients':2,'rows':len(rows),'fpn_shapes':[[256,128,128],[256,64,64],[256,32,32]],'pooled_shapes':[list(x.shape) for x in arrays],'concat_shape':list(concat.shape),'pca_input_shape':list(z.shape),'pca_components':512,'finite':True,'encoder_unchanged':True,'manual_only':True}
    (a.output/'smoke_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()

#!/usr/bin/env python3
"""Train frozen single-scale dense linear probes on MedSAM2 FPN features."""
from __future__ import annotations
import argparse,csv,hashlib,io,json,random,time
from collections import defaultdict
from pathlib import Path
import sys
if str(Path(__file__).resolve().parents[2]) not in sys.path: sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from sam2.build_sam import build_sam2

REPO=Path(__file__).resolve().parents[2]
LABELS={0:'background',1:'lv_cavity',2:'myocardium',3:'left_atrium'}
METRIC_CLASSES={'background':0,'lv_cavity':1,'myocardium':2,'left_atrium':3,'lv_epi':('lv_cavity','myocardium')}
MEAN=torch.tensor([.485,.456,.406])[:,None,None]; STD=torch.tensor([.229,.224,.225])[:,None,None]

def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def rows_from_camus(root):
 rows=[]
 for split in ('train','validation'):
  for p in sorted((Path(root)/'ed_es').glob(f'{split}-*.parquet')): rows.extend(pq.read_table(p).to_pylist())
 rows=[r for r in rows if r['gt_manual'] and r['source']=='endpoint' and r['phase'] in ('ED','ES')]
 rows.sort(key=lambda r:(r['split'],r['patient_id'],r['view'],0 if r['phase']=='ED' else 1))
 return rows

def image_data(data,res):
 im=Image.open(io.BytesIO(data)).convert('RGB'); arr=np.asarray(im.resize((res,res)))
 x=torch.from_numpy(arr.copy()).permute(2,0,1).float()/255
 return (x-MEAN)/STD,im

def gray_data(data,res):
 im=Image.open(io.BytesIO(data)).convert('L'); arr=np.asarray(im.resize((res,res))).astype('float32')/255
 return torch.from_numpy(arr.copy()),im

def mask_data(data,res):
 im=Image.open(io.BytesIO(data)).convert('L'); arr=np.asarray(im.resize((res,res),Image.Resampling.NEAREST),dtype=np.uint8)
 return torch.from_numpy(arr.copy()),im

def encoder_digest(model):
 h=hashlib.sha256()
 assert not model.training and not any(p.requires_grad for p in model.parameters())
 for tensor in model.image_encoder.state_dict().values():
  h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def build_cache(cfg,out,device,rows=None):
 cache=out/'cache'; cache.mkdir(parents=True,exist_ok=True); rows=rows if rows is not None else rows_from_camus(cfg['dataset_root']); n=len(rows); res=int(cfg['input_resolution'])
 meta_path=cache/'cache_metadata.json'; expected={'n':n,'resolution':res,'checkpoint':cfg['checkpoint'],'checkpoint_sha256':sha256(cfg['checkpoint']),'level2_only':cfg.get('level2_only',False),'cache_features':cfg.get('cache_features'),'rows':[[r['split'],r['patient_id'],r['view'],r['phase'],r['frame_index']] for r in rows]}
 if meta_path.exists():
  old=json.loads(meta_path.read_text())
  if all(old.get(k)==v for k,v in expected.items()) and old.get('encoder_sha256') and not cfg.get('rebuild'):
   valid=True
   for key,shape in old.get('shapes',{}).items():
    p=cache/f'{key}.npy'
    dtype=np.dtype('uint8' if key=='labels512' else 'float16')
    valid &= p.exists() and p.stat().st_size >= int(np.prod(shape))*dtype.itemsize
   if valid:
    return rows,cache
   print('Incomplete feature cache detected. Rebuilding it.')
 model=build_sam2(cfg['sam2_config'],cfg['checkpoint'],device=device,apply_postprocessing=False); model.eval(); model.requires_grad_(False)
 shapes={'fpn_level0':(n,256,128,128),'fpn_level1':(n,256,64,64),'fpn_level2':(n,256,32,32),'labels512':(n,res,res),'coordinates32':(n,2,32,32),'intensity32':(n,2,32,32)}
 before=encoder_digest(model)
 if expected['level2_only']: shapes={k:shapes[k] for k in ('fpn_level2','labels512')}
 if cfg.get('cache_features'):
  keep=set(cfg['cache_features'])|{'labels512'}
  shapes={k:v for k,v in shapes.items() if k in keep}
 mm={k:np.lib.format.open_memmap(cache/f'{k}.npy',mode='w+',dtype='float16' if k not in ('labels512',) else 'uint8',shape=shape) for k,shape in shapes.items()}
 with (cache/'rows.csv').open('w',newline='') as f:
  fields=['index','split','patient_id','view','phase','frame_index','original_height','original_width','spacing_x','spacing_y']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for i,r in enumerate(rows):
   x,im=image_data(r['image']['bytes'],res); gray,_=gray_data(r['image']['bytes'],res); mask,origmask=mask_data(r['mask']['bytes'],res)
   with torch.inference_mode():
    hiera=model.image_encoder.trunk(x[None].to(device)); fpn_all,_=model.image_encoder.neck(hiera); fpn=fpn_all[:-model.image_encoder.scalp] if model.image_encoder.scalp else fpn_all
   assert im.size==origmask.size and set(np.unique(mask.numpy()))=={0,1,2,3}
   expected['fpn_shapes']=[list(t.shape) for t in fpn]
   assert expected['fpn_shapes']==[[1,256,g,g] for g in (128,64,32)]
   for level,tensor in enumerate(fpn):
    key=f'fpn_level{level}'
    if key in mm:
     values=tensor.half().cpu().numpy()[0]
     assert np.isfinite(values).all()
     mm[key][i]=values
   mm['labels512'][i]=mask.numpy()
   if 'coordinates32' in mm:
    yy,xx=np.mgrid[0:32,0:32]; mm['coordinates32'][i]=np.stack([(xx/31*2-1),(yy/31*2-1)]).astype('float16')
   if 'intensity32' in mm:
    g=F.adaptive_avg_pool2d(gray[None,None],(32,32))[0,0].numpy(); mm['intensity32'][i]=np.stack([g,1-g]).astype('float16')
   w.writerow({'index':i,'split':r['split'],'patient_id':r['patient_id'],'view':r['view'],'phase':r['phase'],'frame_index':r['frame_index'],'original_height':im.height,'original_width':im.width,'spacing_x':r['spacing_x'],'spacing_y':r['spacing_y']})
   if (i+1)%50==0: print(f'cached {i+1}/{n}')
 for a in mm.values(): a.flush()
 assert before==encoder_digest(model)
 expected['encoder_sha256']=before
 meta_path.write_text(json.dumps(expected,indent=2)); return rows,cache

def load_mem(cache,name): return np.load(cache/f'{name}.npy',mmap_mode='r')

def split_indices(rows,train_patients=None,val_patients=None):
 train={r['patient_id'] for r in rows if r['split']=='train'} if train_patients is None else set(train_patients)
 val={r['patient_id'] for r in rows if r['split']=='validation'} if val_patients is None else set(val_patients)
 return np.array([i for i,r in enumerate(rows) if r['split']=='train' and r['patient_id'] in train]),np.array([i for i,r in enumerate(rows) if r['split']=='validation' and r['patient_id'] in val])

def compute_norm(feat,idx):
 s=np.zeros(feat.shape[1],dtype=np.float64); ss=np.zeros(feat.shape[1],dtype=np.float64); count=0
 for i in idx:
  x=np.asarray(feat[i],dtype='float32'); s+=x.mean((1,2)); ss+=(x*x).mean((1,2)); count+=1
 mean=s/count; std=np.sqrt(np.maximum(ss/count-mean*mean,1e-6)); return mean.astype('float32'),std.astype('float32')

def prepare_gt(gt, spacing, tol=2.0):
 out={}
 for name,cls in METRIC_CLASSES.items():
  t=np.isin(gt,[1,2]) if isinstance(cls,tuple) else gt==cls
  st=t^ndimage.binary_erosion(t,structure=ndimage.generate_binary_structure(2,1),border_value=0)
  out[name]=(t,st,ndimage.distance_transform_edt(~st,sampling=spacing))
 fg=gt>0; out['_hard']=(~fg,ndimage.distance_transform_edt(~fg,sampling=spacing)<=tol)
 return out

def metrics(pred,gt,spacing,tol=2.0,prepared=None):
 out={}
 for name,cls in METRIC_CLASSES.items():
  if isinstance(cls,tuple): p=np.isin(pred,[1,2]); t=np.isin(gt,[1,2])
  else: p=pred==cls; t=gt==cls
  if prepared is not None: t,st,dt_t=prepared[name]
  den=p.sum()+t.sum(); out[f'{name}_dice']=1.0 if den==0 else float(2*np.logical_and(p,t).sum()/den)
  if not p.any() and not t.any(): out[f'{name}_nsd']=1.0; out[f'{name}_boundary_f1']=1.0; out[f'{name}_hd95']=0.0; continue
  if not p.any() or not t.any(): out[f'{name}_nsd']=0.; out[f'{name}_boundary_f1']=0.; out[f'{name}_hd95']=np.nan; continue
  sp=p^ndimage.binary_erosion(p,structure=ndimage.generate_binary_structure(2,1),border_value=0)
  if prepared is None: st=t^ndimage.binary_erosion(t,structure=ndimage.generate_binary_structure(2,1),border_value=0); dt_t=ndimage.distance_transform_edt(~st,sampling=spacing)
  dt_p=ndimage.distance_transform_edt(~sp,sampling=spacing); pd,td=dt_t[sp],dt_p[st]
  out[f'{name}_nsd']=float((np.count_nonzero(pd<=tol)+np.count_nonzero(td<=tol))/(len(pd)+len(td)))
  prec=float(np.mean(pd<=tol)); rec=float(np.mean(td<=tol)); out[f'{name}_boundary_f1']=0. if prec+rec==0 else 2*prec*rec/(prec+rec)
  out[f'{name}_hd95']=float(max(np.percentile(pd,95),np.percentile(td,95)))
 if prepared is None: fg=gt>0; bg=~fg; dist=ndimage.distance_transform_edt(~fg,sampling=spacing); band=bg&(dist<=tol)
 else: bg,bandmask=prepared['_hard']; band=bg&bandmask
 out['hard_background_fpr']=float(np.mean((pred[band]>0))) if band.any() else np.nan
 out['macro_dice']=float(np.mean([out[f'{n}_dice'] for n in METRIC_CLASSES])); out['macro_nsd']=float(np.mean([out[f'{n}_nsd'] for n in METRIC_CLASSES])); return out

class Probe(nn.Module):
 def __init__(self,channels): super().__init__(); self.head=nn.Conv2d(channels,4,1)
 def forward(self,x): return self.head(x)

def validation_foreground_macro_dice(model,feat,labels,idx,mean,std,device,batch):
 model.eval(); scores=[]
 with torch.inference_mode():
  for start in range(0,len(idx),batch):
   ids=idx[start:start+batch]; x=torch.from_numpy(np.asarray(feat[ids],dtype='float32')).to(device)
   x=(x-torch.from_numpy(mean)[None,:,None,None].to(device))/torch.from_numpy(std)[None,:,None,None].to(device)
   pred=model(x).argmax(1); y=torch.from_numpy(np.asarray(labels[ids],dtype='int64')).to(device)
   y=F.interpolate(y[:,None].float(),size=pred.shape[-2:],mode='nearest')[:,0].long()
   per=[]
   for cls in (1,2,3):
    p=pred==cls; t=y==cls; den=p.sum((1,2))+t.sum((1,2)); inter=(p&t).sum((1,2))
    per.append(torch.where(den>0,2*inter.float()/den.float(),torch.ones_like(den,dtype=torch.float32)))
   scores.append(torch.stack(per,1).mean(1).cpu().numpy())
 return float(np.concatenate(scores).mean())

def train_probe(cfg,cache,rows,name,feature_name,grid,seed,out,device,resume=False):
 torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); train_idx,val_idx=split_indices(rows,cfg.get('_smoke_train_patients'),cfg.get('_smoke_val_patients')); feat=load_mem(cache,feature_name); labels=load_mem(cache,'labels512'); channels=feat.shape[1]; mean,std=compute_norm(feat,train_idx); model=Probe(channels).to(device); opt=torch.optim.Adam(model.parameters(),lr=float(cfg['lr']),weight_decay=float(cfg['weight_decay'])); history=[]; batch=int(cfg['batch_size'])
 def run(indices,training):
  if training:model.train()
  else:model.eval()
  total=0.; n=0
  order=np.array(indices);
  if training: np.random.shuffle(order)
  for start in range(0,len(order),batch):
   ids=order[start:start+batch]; x=torch.from_numpy(np.asarray(feat[ids],dtype='float32')).to(device); x=(x-torch.from_numpy(mean)[None,:,None,None].to(device))/torch.from_numpy(std)[None,:,None,None].to(device); y=torch.from_numpy(np.asarray(labels[ids],dtype='int64')).to(device); logits=model(x); y=F.interpolate(y[:,None].float(),size=logits.shape[-2:],mode='nearest')[:,0].long(); loss=F.cross_entropy(logits,y)
   if not torch.isfinite(loss): raise FloatingPointError('nonfinite CE')
   if training: opt.zero_grad(); loss.backward(); opt.step()
   total+=loss.detach().item()*len(ids); n+=len(ids)
  return total/n
 best=-np.inf; best_epoch=0; stale=0; start_epoch=1; patience=int(cfg.get('patience',5))
 last_path=out/'checkpoints'/f'{name}_seed{seed}_last.pt'
 if resume and last_path.exists():
  last=torch.load(last_path,map_location=device,weights_only=False); model.load_state_dict(last['state_dict']); opt.load_state_dict(last['optimizer']); mean=last['mean']; std=last['std']; history=last.get('history',[]); best=last.get('best',-np.inf); best_epoch=last.get('best_epoch',0); stale=last.get('stale',0); start_epoch=last.get('epoch',0)+1
  np.random.set_state(last['numpy_rng'])
  assert last['feature']==feature_name and last['seed']==seed and last.get('identity')==cfg.get('identity')
  print(f'{name} seed={seed} resumed_from_epoch={start_epoch-1}')
 for epoch in range(start_epoch,int(cfg['epochs'])+1):
  if stale>=patience: break
  tr=run(train_idx,True); va=run(val_idx,False); score=validation_foreground_macro_dice(model,feat,labels,val_idx,mean,std,device,batch)
  history.append({'probe':name,'seed':seed,'epoch':epoch,'train_loss':tr,'validation_loss':va,'validation_foreground_macro_dice':score}); print(f'{name} seed={seed} epoch={epoch} train={tr:.4f} val={va:.4f} foreground_macro_dice={score:.4f}')
  if score>best+float(cfg.get('min_delta',1e-4)):
   best=score; best_epoch=epoch; stale=0
   torch.save({'state_dict':model.state_dict(),'mean':mean,'std':std,'feature':feature_name,'grid':grid,'seed':seed,'best_epoch':best_epoch,'best_validation_foreground_macro_dice':best},out/'checkpoints'/f'{name}_seed{seed}.pt')
  else: stale+=1
  torch.save({'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'mean':mean,'std':std,'feature':feature_name,'grid':grid,'seed':seed,'epoch':epoch,'best':best,'best_epoch':best_epoch,'stale':stale,'history':history,'numpy_rng':np.random.get_state(),'identity':cfg.get('identity')},last_path)
  write_csv(out/'learning_curves.csv',history)
  if stale>=patience: print(f'{name} seed={seed} early_stop epoch={epoch} best_epoch={best_epoch} best_foreground_macro_dice={best:.4f}'); break
 payload=torch.load(out/'checkpoints'/f'{name}_seed{seed}.pt',map_location=device,weights_only=False); model.load_state_dict(payload['state_dict'])
 return model,mean,std,history,val_idx

def evaluate_probe(model,mean,std,cache,rows,val_idx,name,feature_name,grid,out,device,gt_cache):
 feat=load_mem(cache,feature_name); labels=load_mem(cache,'labels512'); records=[]; model.eval()
 for i in val_idx:
  x=torch.from_numpy(np.asarray(feat[i],dtype='float32'))[None].to(device); x=(x-torch.from_numpy(mean)[None,:,None,None].to(device))/torch.from_numpy(std)[None,:,None,None].to(device)
  with torch.inference_mode(): logits=F.interpolate(model(x),size=(512,512),mode='bilinear',align_corners=False)[0].cpu().numpy()
  pred512=logits.argmax(0).astype('uint8'); row=rows[int(i)]; gt512=np.asarray(labels[i]); orig=Image.open(io.BytesIO(row['mask']['bytes'])).convert('L'); gt=np.asarray(orig); oh,ow=gt.shape; pred=np.asarray(Image.fromarray(pred512).resize((ow,oh),Image.Resampling.NEAREST)); m=metrics(pred,gt,(float(row['spacing_y']),float(row['spacing_x'])),prepared=gt_cache[int(i)]); rec={'probe':name,'seed':int(name.split('seed')[-1]) if 'seed' in name else -1,'patient_id':row['patient_id'],'view':row['view'],'phase':row['phase'],'split':row['split'],'original_height':oh,'original_width':ow}; rec.update(m); records.append(rec)
  if int(i)==int(val_idx[0]) or (int(i)-int(val_idx[0]))%20==0:
   pass
 return records

def summarize(rows,keys):
 groups=defaultdict(list)
 for r in rows:
  v=float(r['value'])
  if np.isfinite(v): groups[tuple(r[k] for k in keys)].append(v)
 return [dict(zip(keys,k),mean=float(np.mean(v)),median=float(np.median(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else 0.,iqr=float(np.percentile(v,75)-np.percentile(v,25)),n=len(v)) for k,v in groups.items()]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=Path('experiments/representation/linear_probe_config.json')); ap.add_argument('--rebuild-cache',action='store_true'); ap.add_argument('--reuse-checkpoints',action='store_true'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--train-only',action='store_true'); ap.add_argument('--smoke-test',action='store_true'); ap.add_argument('--spec'); ap.add_argument('--device'); ap.add_argument('--epochs',type=int); ap.add_argument('--patience',type=int); ap.add_argument('--output-root',type=Path); a=ap.parse_args(); cfg=json.loads(a.config.read_text());
 if a.device: cfg['device']=a.device
 if a.epochs is not None: cfg['epochs']=a.epochs
 if a.patience is not None: cfg['patience']=a.patience
 if a.output_root is not None: cfg['output_root']=str(a.output_root)
 all_rows=rows_from_camus(cfg['dataset_root'])
 if a.smoke_test:
  cfg['output_root']=str(Path(cfg['output_root'])/'smoke')
  cfg['seeds']=cfg['seeds'][:1]; cfg['epochs']=2; cfg['patience']=2
  cfg['_smoke_train_patients']=sorted({r['patient_id'] for r in all_rows if r['split']=='train'})[:5]
  cfg['_smoke_val_patients']=sorted({r['patient_id'] for r in all_rows if r['split']=='validation'})[:2]
  selected=set(cfg['_smoke_train_patients'])|set(cfg['_smoke_val_patients'])
  all_rows=[r for r in all_rows if r['patient_id'] in selected]
 if a.spec:
  source_map={'fpn_level0_native':'fpn_level0','fpn_level1_native':'fpn_level1','fpn_level2_native':'fpn_level2','fpn_level0_matched32':'fpn_level0','fpn_level1_matched32':'fpn_level1','coordinates_matched32':'coordinates32','intensity_matched32':'intensity32'}
  if a.spec not in source_map: raise ValueError(f'unknown probe specification: {a.spec}')
  cfg['cache_features']=[source_map[a.spec]]
 out=Path(cfg['output_root']); out.mkdir(parents=True,exist_ok=True); (out/'checkpoints').mkdir(exist_ok=True); (out/'qualitative').mkdir(exist_ok=True)
 requested=cfg.get('device','cpu'); device=('cuda' if torch.cuda.is_available() else 'cpu') if requested=='auto' else requested; cfg['rebuild']=a.rebuild_cache; rows,cache=build_cache(cfg,out,device,all_rows); train_idx,val_idx=split_indices(rows); gt_cache={} if a.train_only else {int(i):prepare_gt(np.asarray(Image.open(io.BytesIO(rows[int(i)]['mask']['bytes'])).convert('L')), (float(rows[int(i)]['spacing_y']),float(rows[int(i)]['spacing_x']))) for i in val_idx}; histories=[]; results=[]
 specs=[('fpn_level0_native','fpn_level0',128),('fpn_level1_native','fpn_level1',64),('fpn_level2_native','fpn_level2',32),('fpn_level0_matched32','fpn_level0',32),('fpn_level1_matched32','fpn_level1',32),('coordinates_matched32','coordinates32',32),('intensity_matched32','intensity32',32)]
 if a.smoke_test: specs=specs[:1]
 if a.spec:
  specs=[s for s in specs if s[0]==a.spec]
  if not specs: raise ValueError(f'unknown probe specification: {a.spec}')
  source=specs[0][1].replace('_matched32','')
  cfg['cache_features']=[source] if source.startswith('fpn_') else [source]
 for name,feature,grid in specs:
  # Pool native FPN maps once into cache for matched specs.
  if name.endswith('matched32') and feature.startswith('fpn_'):
   src=load_mem(cache,feature); path=cache/f'{feature}_matched32.npy'
   if not path.exists():
    mm=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(rows),256,32,32))
    for i in range(len(rows)): mm[i]=F.adaptive_avg_pool2d(torch.from_numpy(np.asarray(src[i],dtype='float32'))[None],(32,32))[0].numpy().astype('float16')
    mm.flush()
   feature=f'{feature}_matched32'
  for seed in cfg['seeds']:
   if a.reuse_checkpoints:
    payload=torch.load(out/'checkpoints'/f'{name}_seed{seed}.pt',map_location=device,weights_only=False); model=Probe(payload['state_dict']['head.weight'].shape[1]).to(device); model.load_state_dict(payload['state_dict']); mean, std, hist=payload['mean'], payload['std'], []
   else:
    model,mean,std,hist,_=train_probe(cfg,cache,rows,name,feature,grid,int(seed),out,device,resume=a.resume)
   histories.extend(hist)
   if not a.train_only: results.extend(evaluate_probe(model,mean,std,cache,rows,val_idx,f'{name}_seed{seed}',feature,grid,out,device,gt_cache))
 # Write metrics and summaries.
 write_csv(out/'learning_curves.csv',histories);
 if a.train_only:
  print(json.dumps({'output_root':str(out),'trained_checkpoints':len(specs)*len(cfg['seeds']),'train_only':True},indent=2)); return write_csv(out/'patient_metrics.csv',results)
 metric_names=[k for k in results[0] if k not in {'probe','seed','patient_id','view','phase','split','original_height','original_width'}]
 long=[]
 for r in results:
  for m in metric_names: long.append({'probe':r['probe'],'seed':r['seed'],'patient_id':r['patient_id'],'view':r['view'],'phase':r['phase'],'metric':m,'value':r[m]})
 write_csv(out/'patient_metrics.csv',results); write_csv(out/'metrics_long.csv',long); write_csv(out/'metric_summary.csv',summarize(long,['probe','metric']))
 # ED/ES and A2C/A4C summaries.
 write_csv(out/'metric_by_phase_view.csv',summarize(long,['probe','metric','phase','view']))
 # Paired patient bootstrap for probe comparisons on patient means.
 patient=defaultdict(list)
 for r in results:
  for m in metric_names: patient[(r['probe'],r['patient_id'],m)].append(float(r[m]))
 pm={(p,pat,m):np.mean(v) for (p,pat,m),v in patient.items()}; probes=sorted({r['probe'] for r in results}); paired=[]; rng=np.random.default_rng(cfg['bootstrap_seed'])
 for m in metric_names:
  for ia in range(len(probes)):
   for ib in range(ia+1,len(probes)):
    diffs=[]
    for pat in {k[1] for k in pm if k[2]==m}:
     if (probes[ia],pat,m) in pm and (probes[ib],pat,m) in pm: diffs.append(pm[(probes[ib],pat,m)]-pm[(probes[ia],pat,m)])
    if len(diffs)<10:continue
    d=np.asarray(diffs); d=d[np.isfinite(d)]
    if len(d)<10: continue
    boots=rng.choice(d,(10000,len(d)),replace=True).mean(axis=1); paired.append({'metric':m,'probe_a':probes[ia],'probe_b':probes[ib],'n_patients':len(d),'mean_difference_b_minus_a':d.mean(),'median_difference':np.median(d),'ci95_low':np.percentile(boots,2.5),'ci95_high':np.percentile(boots,97.5)})
 write_csv(out/'paired_bootstrap.csv',paired)
 # Qualitative figures: validation examples with image, GT, prediction, and foreground error.
 if not a.spec:
  import matplotlib.pyplot as plt
  chosen=[]
  for r in results:
   if r['probe']=='fpn_level2_native_seed'+str(cfg['seeds'][0]) and r['patient_id'] not in chosen: chosen.append(r['patient_id'])
  qpayload=torch.load(out/'checkpoints'/f"fpn_level2_native_seed{cfg['seeds'][0]}.pt",map_location=device,weights_only=False)
  qmodel=Probe(256).to(device); qmodel.load_state_dict(qpayload['state_dict']); qmodel.eval(); qfeat=load_mem(cache,'fpn_level2')
  for pat in chosen[:8]:
   idx=next(i for i,x in enumerate(rows) if x['patient_id']==pat and x['split']=='validation')
   row=rows[idx]; im=Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB'); gt=np.asarray(Image.open(io.BytesIO(row['mask']['bytes'])).convert('L'))
   qx=torch.from_numpy(np.asarray(qfeat[idx],dtype='float32'))[None].to(device)
   qx=(qx-torch.from_numpy(qpayload['mean'])[None,:,None,None].to(device))/torch.from_numpy(qpayload['std'])[None,:,None,None].to(device)
   with torch.inference_mode(): qpred=F.interpolate(qmodel(qx),size=(512,512),mode='bilinear',align_corners=False)[0].argmax(0).cpu().numpy().astype('uint8')
   pred=np.asarray(Image.fromarray(qpred).resize((gt.shape[1],gt.shape[0]),Image.Resampling.NEAREST))
   fig,axs=plt.subplots(1,4,figsize=(12,3)); axs[0].imshow(im); axs[0].set_title(f"{pat} {row['view']} {row['phase']}"); axs[1].imshow(gt,vmin=0,vmax=3,cmap='tab10'); axs[1].set_title('ground truth'); axs[2].imshow(pred,vmin=0,vmax=3,cmap='tab10'); axs[2].set_title('prediction'); error=((pred>0) != (gt>0)); axs[3].imshow(error,cmap='Reds'); axs[3].set_title('foreground error'); [ax.axis('off') for ax in axs]; fig.tight_layout(); fig.savefig(out/'qualitative'/f"{pat}_{row['view']}_{row['phase']}.png",dpi=150); plt.close(fig)
 metadata={'checkpoint':cfg['checkpoint'],'checkpoint_sha256':sha256(cfg['checkpoint']),'train_patients':len({r['patient_id'] for r in rows if r['split']=='train'}),'validation_patients':len({r['patient_id'] for r in rows if r['split']=='validation'}),'manual_samples':len(rows),'seeds':cfg['seeds'],'epochs':cfg['epochs'],'patience':cfg.get('patience',5),'lr':cfg['lr'],'weight_decay':cfg['weight_decay'],'class_weighting':'none','loss':'multiclass_cross_entropy','early_stopping_metric':'foreground-only macro Dice over labels 1,2,3','metric_spacing':'row spacing_y, spacing_x','boundary_tolerance_mm':2.0,'notes':['No prompts, memory attention, or mask decoder predictions used.','All probes are independent single 1x1 convolutions.','Patient-level summaries average ED/ES and views within patient before bootstrap comparisons.']}
 (out/'analysis_metadata.json').write_text(json.dumps(metadata,indent=2)); print(json.dumps({'output_root':str(out),'results':len(results),'probes':len(specs),'seeds':len(cfg['seeds'])},indent=2))

def write_csv(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()

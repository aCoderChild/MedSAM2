"""Build the private Kaggle Phase III.1 adapter experiment notebook."""

from __future__ import annotations
import base64
import io
import json
import zipfile
from pathlib import Path
from os import environ

ROOT = Path(__file__).resolve().parents[2]
TARGET = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / Path(
    "medsam2_phase_iii1_upload"
)
TARGET.mkdir(parents=True, exist_ok=True)
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("sam2", "efficient_track_anything", "experiments/common"):
        for p in (ROOT / root).rglob("*.py"):
            z.write(p, p.relative_to(ROOT))
    for p in (ROOT / "sam2" / "configs").glob("*.yaml"):
        z.write(p, p.relative_to(ROOT))
    for p in (ROOT / "experiments" / "video_propagation").glob("*.py"):
        z.write(p, p.relative_to(ROOT))
    z.write(
        ROOT / "experiments/representation/run_linear_probe.py",
        "experiments/representation/run_linear_probe.py",
    )
    z.write(ROOT / "LICENSE", "LICENSE")
blob = base64.b64encode(buf.getvalue()).decode()
setup = f'''import os,sys,subprocess,io,zipfile,base64,hashlib,json
from pathlib import Path
import tempfile
root=Path(tempfile.mkdtemp(prefix='medsam2-phase-iii1-')); os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))) as z: z.extractall()
subprocess.run([sys.executable,'-m','pip','install','-q','hydra-core==1.3.2','iopath==0.1.10','huggingface_hub','pyarrow','scipy','pandas','pillow','pytest'],check=True)
import torch
print({{'cuda':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu','torch':torch.__version__}})
from huggingface_hub import hf_hub_download, snapshot_download
ck=Path(hf_hub_download('wanglab/MedSAM2',filename='MedSAM2_latest.pt',revision='e4a6f35edd7e091619cbc0750f462f1574e23955',local_dir='checkpoints',repo_type='model'))
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060'
snapshot_download('MedOtter/CAMUS',revision='6120b33470ab6af797c82922ab1f7e2262a36815',local_dir='data/CAMUS',repo_type='dataset',allow_patterns=['ed_es/validation-*.parquet','ed_es/train-*.parquet','half_sequence/train-*.parquet','half_sequence/validation-*.parquet','README*','LICENSE*'])
print('runtime inputs verified',ck)
'''
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Phase III.1 · Full adapter training and native propagation\n",
            "Private GPU run. M0–M3, validation patient-view sequences, no reserved cohort.\n",
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": setup.splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """import subprocess,sys,json
subprocess.run([sys.executable,'-m','pytest','-q','experiments/video_propagation/test_feature_adapters.py'],check=True)
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """from pathlib import Path
out=Path('/kaggle/working/outputs/native_propagation/phase_iii1'); out.mkdir(parents=True,exist_ok=True)
common=['--config','configs/sam2.1_hiera_t512.yaml','--checkpoint','checkpoints/MedSAM2_latest.pt','--sequence-root','data/CAMUS/half_sequence']
for mode in ('M2_coarse','M3_multiscale'):
    subprocess.run([sys.executable,'experiments/video_propagation/train_feature_adapters.py',*common,'--output-root',str(out/'smoke'/mode),'--mode',mode,'--seed','17','--epochs','1','--limit','5'],check=True)
print('smoke gate passed')
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """for mode in ('M2_coarse','M3_multiscale'):
  for seed in (17,29,41):
    run=out/'checkpoints'/f'{mode}_seed{seed}'
    subprocess.run([sys.executable,'experiments/video_propagation/train_feature_adapters.py',*common,'--output-root',str(run),'--mode',mode,'--seed',str(seed),'--epochs','10','--limit','400'],check=True)
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """for mode in ('M0_native','M1_identity'):
  for protocol,script,args in [('endpoint','experiments/video_propagation/evaluate_endpoint_propagation.py',['--dataset-root','data/CAMUS']),('sequential','experiments/video_propagation/evaluate_sequential_propagation.py',['--sequence-root','data/CAMUS/half_sequence','--endpoint-root','data/CAMUS/ed_es'])]:
    dest=out/'evaluation'/mode/protocol
    subprocess.run([sys.executable,script,'--config','configs/sam2.1_hiera_t512.yaml','--checkpoint','checkpoints/MedSAM2_latest.pt','--output-root',str(dest),'--adapter-mode',mode,*args],check=True)
for mode in ('M2_coarse','M3_multiscale'):
  for seed in (17,29,41):
    ckpt=str(out/'checkpoints'/f'{mode}_seed{seed}'/'last.pt')
    for protocol,script,args in [('endpoint','experiments/video_propagation/evaluate_endpoint_propagation.py',['--dataset-root','data/CAMUS']),('sequential','experiments/video_propagation/evaluate_sequential_propagation.py',['--sequence-root','data/CAMUS/half_sequence','--endpoint-root','data/CAMUS/ed_es'])]:
      dest=out/'evaluation'/f'{mode}_seed{seed}'/protocol
      subprocess.run([sys.executable,script,'--config','configs/sam2.1_hiera_t512.yaml','--checkpoint','checkpoints/MedSAM2_latest.pt','--output-root',str(dest),'--adapter-mode',mode,'--adapter-checkpoint',ckpt,*args],check=True)
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """subprocess.run([sys.executable,'experiments/video_propagation/analyze_initial_adapter_results.py','--root',str(out),'--out',str(out)],check=True)
archive=Path('/kaggle/working/phase_iii1_results_only.zip')
if archive.exists(): archive.unlink()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in out.rglob('*'):
        if f.is_file() and f.suffix in {'.csv','.json','.md'}:
            z.write(f,f.relative_to(out))
print(archive,archive.stat().st_size)
""".splitlines(True),
    },
]
import sys

if "--batched" in sys.argv:
    TARGET = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / Path(
        "medsam2_phase_iii1_batched"
    )
    TARGET.mkdir(exist_ok=True)
    cells[0]["source"] = [
        "# Phase III.1 batched pilot — 400 sequences, projected FPN1. Separate from the original runs."
    ]
    cells[2]["source"].insert(0, "assert torch.cuda.is_available()\n")
    cells[3]["source"] = (
        "".join(cells[3]["source"])
        .replace("train_feature_adapters.py", "train_batched_feature_adapters.py")
        .replace("propagation/phase_iii1", "propagation/phase_iii1_batched")
        .replace("'--limit','5'", "'--limit','10'")
        .splitlines(True)
    )
    cells[4]["source"] = """from concurrent.futures import ThreadPoolExecutor
def worker(gpu,jobs):
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for mode,seed in jobs:
        run=out/'checkpoints'/f'{mode}_seed{seed}'
        subprocess.run([sys.executable,'-u','experiments/video_propagation/train_batched_feature_adapters.py',*common,
            '--output-root',str(run),'--mode',mode,'--seed',str(seed),'--epochs','10','--limit','400'],
            env=env,check=True)
jobs=[(mode,seed) for seed in (17,29,41) for mode in ('M2_coarse','M3_multiscale')]
n=min(2,torch.cuda.device_count())
with ThreadPoolExecutor(max_workers=n) as pool:
    futures=[pool.submit(worker,g,jobs[g::n]) for g in range(n)]
    for future in futures:
        future.result()
""".splitlines(True)
    cells[-1]["source"] = [
        line.replace("phase_iii1_results_only", "phase_iii1_batched_results_only")
        for line in cells[-1]["source"]
    ]
slug = "medsam2-camus-native-adapters"
if "--m3-only" in sys.argv:
    if "--batched" in sys.argv:
        raise ValueError(
            "Use the original per-class training protocol for this comparison"
        )
    slug = "medsam2-camus-m3-pilot"
    TARGET = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / Path(
        "medsam2_phase_iii1_m3"
    )
    TARGET.mkdir(exist_ok=True)
    cells = cells[:5]
    cells[0]["source"] = ["# M3 only · CAMUS pilot, 400 sequences, projected FPN1"]
    cells[1]["source"] = setup.replace(
        "['ed_es/validation-*.parquet','ed_es/train-*.parquet','half_sequence/train-*.parquet','half_sequence/validation-*.parquet','README*','LICENSE*']",
        "['half_sequence/train-*.parquet','README*','LICENSE*']",
    ).splitlines(True)
    cells[2]["source"] = """assert torch.cuda.is_available()
subprocess.run([sys.executable,'-m','pytest','-q','experiments/video_propagation/test_feature_adapters.py'],check=True)
""".splitlines(True)
    cells[3]["source"] = """from concurrent.futures import ThreadPoolExecutor
out=Path('/kaggle/working/outputs/native_propagation/phase_iii1_m3')
def train_m3(seed,gpu,smoke=False):
    dest=out/('smoke' if smoke else 'checkpoints')/f'M3_multiscale_seed{seed}'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    print('M3',seed,'GPU',gpu,'smoke',smoke,flush=True)
    subprocess.run([sys.executable,'-u','experiments/video_propagation/train_feature_adapters.py',
        '--config','configs/sam2.1_hiera_t512.yaml','--checkpoint',str(ck),
        '--sequence-root','data/CAMUS/half_sequence','--mode','M3_multiscale',
        '--seed',str(seed),'--output-root',str(dest),'--epochs','1' if smoke else '10',
        '--limit','5' if smoke else '400'],env=env,check=True)
    state=torch.load(dest/'last.pt',map_location='cpu',weights_only=True)
    assert state['mode']=='M3_multiscale' and state['seed']==seed
    assert len(state['history'])==(5 if smoke else 4000)
    assert all(torch.isfinite(t).all() for t in state['adapter'].values())
    if not smoke:
        assert len({r['patient_id'] for r in state['history']})==200
        with zipfile.ZipFile(out.parents[2]/f'M3_seed{seed}.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in ('last.pt','training_history.json','complete.json'):
                z.write(dest/name,f'{dest.name}/{name}')
train_m3(17,0,smoke=True)
""".splitlines(True)
    cells[4]["source"] = """seeds=(17,29,41)
n=min(2,torch.cuda.device_count())
def worker(gpu):
    for seed in seeds[gpu::n]:
        train_m3(seed,gpu)
with ThreadPoolExecutor(max_workers=n) as pool:
    list(pool.map(worker,range(n)))
print('M3 pilot training complete',seeds)
""".splitlines(True)
nb = {
    "cells": cells,
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "accelerator": "GPU",
        "gpuType": "T4",
        "internet": True,
    },
}
(TARGET / "medsam2-phase-iii1.ipynb").write_text(json.dumps(nb))
(TARGET / "kernel-metadata.json").write_text(
    json.dumps(
        {
            "id": "bunnoob2005/" + slug,
            "title": slug,
            "code_file": "medsam2-phase-iii1.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        },
        indent=2,
    )
)
print(TARGET)

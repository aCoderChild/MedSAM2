"""Build a private Kaggle notebook. Run from repo root, pass mode, target and optional checkpoint directory."""
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

mode, destination, *previous = sys.argv[1:]
assert mode in ('first','resume','reference','full','full_latest')
assert mode!='resume' or previous
target=Path(destination)
target.mkdir(parents=True,exist_ok=True)
source=Path('experiments/representation')
latest_model = mode == 'full_latest'
model_name = 'MedSAM2_latest.pt' if latest_model else 'MedSAM2_US_Heart.pt'
model_sha = 'c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060' if latest_model else '295c0ff8912c99947c364287bbecd1cd36963f0c0ac67a042d292f0dedf8d933'
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for root in ('sam2','efficient_track_anything','experiments/common'):
        for p in sorted(Path(root).rglob('*.py')):
            if not p.name.startswith('.'):
                z.write(p)
    for p in ('train_reference_linear_probe.py','run_linear_probe.py'):
        z.write(source/p)
    config=json.loads((source/'linear_probe_config.json').read_text())
    if latest_model:
        config['checkpoint']='checkpoints/'+model_name
    z.writestr('experiments/representation/linear_probe_config.json',json.dumps(config,indent=2))
    z.write('sam2/configs/sam2.1_hiera_t512.yaml')
    z.write('LICENSE')
    if previous:
        for suffix in ('','_last'):
            file='fpn_level2_native_seed17'+suffix+'.pt'
            z.write(Path(previous[0])/file,'restore/'+file)
    partial=Path('outputs/representation/linear_probe/convergence/medsam2_latest/partial_run_disk_full/checkpoints')
    if latest_model and partial.exists():
        for p in partial.glob('*_best_checkpoint.pt'):
            restore_name=p.name.replace('_best_checkpoint.pt','.pt')
            z.write(p,'restore/'+restore_name)
        for p in partial.glob('*_last_checkpoint.pt'):
            restore_name=p.name.replace('_last_checkpoint.pt','_last.pt')
            z.write(p,'restore/'+restore_name)
blob=base64.b64encode(buf.getvalue()).decode()
cells=[]
def add(text,kind='code'):
    cell=dict(cell_type=kind,id=f'cell-{len(cells)}',metadata={},source=text.splitlines(True))
    if kind=='code':
        compile(text,'notebook','exec')
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)

add('''# Frozen native FPN 2 · CAMUS
Private, noncommercial research. Manual train and validation endpoints only.
Leclerc et al., IEEE TMI 2019, doi:10.1109/TMI.2019.2900516. CAMUS CC BY-NC-SA 4.0.
MedSAM2 US Heart from wanglab/MedSAM2. Only a single linear head is trained.''','markdown')
add(f'''RUN_SMOKE = {mode in ('first','resume')}
RUN_FULL = {mode in ('full','full_latest')}
RUN_REFERENCE = {mode=='reference'}
mode = {mode!r}
assert sum((RUN_SMOKE, RUN_FULL, RUN_REFERENCE)) == 1
import os, sys, subprocess, io, zipfile, base64, tempfile, shutil, time, torch
from pathlib import Path
started=time.monotonic()
root=Path(tempfile.mkdtemp(prefix='medsam2-'))
os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))) as archive:
    archive.extractall()
out=Path('/kaggle/working/outputs/representation/convergence')/mode
if Path('restore').exists():
    shutil.copytree('restore',out/'checkpoints',dirs_exist_ok=True)
''')
add(f'''subprocess.run([sys.executable,'-m','pip','install','-q','hydra-core==1.3.2','iopath==0.1.10','huggingface_hub','pyarrow','scipy','matplotlib','pillow'],check=True)
from huggingface_hub import hf_hub_download
import hashlib
def fetch(repo,revision,name,dest,digest,kind):
    p=Path(hf_hub_download(repo,filename=name,revision=revision,local_dir=dest,repo_type=kind))
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, name
    print(name,revision,digest)
for split,sha in [('train','c540c95041eb5bea5775afbe3eb498d4f2476c5b54c5cccca516f0a5d3fb962f'),('validation','1514c18ebde284cf24609bf91a4c2ce04a1adfb062ba827dcb72608a2264cdc8')]:
    fetch('MedOtter/CAMUS','6120b33470ab6af797c82922ab1f7e2262a36815',f'ed_es/{{split}}-00000-of-00001.parquet','data/CAMUS',sha,'dataset')
fetch('wanglab/MedSAM2','e4a6f35edd7e091619cbc0750f462f1574e23955','{model_name}','checkpoints','{model_sha}','model')
''')
add('''if RUN_FULL:
    assert torch.cuda.is_available(), 'GPU is required for the full run'
    print('CUDA:', torch.cuda.get_device_name(0), torch.version.cuda)
    specs=['fpn_level0_native','fpn_level1_native','fpn_level2_native',
           'fpn_level0_matched32','fpn_level1_matched32',
           'coordinates_matched32','intensity_matched32']
    for spec in specs:
        spec_out=out/spec
        restore=Path('restore')
        if restore.exists():
            files=list(restore.glob(spec+'_seed*.pt'))+list(restore.glob(spec+'_seed*_last.pt'))
            if files:
                (spec_out/'checkpoints').mkdir(parents=True,exist_ok=True)
                for src in files:
                    shutil.copy2(src,spec_out/'checkpoints'/src.name)
        subprocess.run([sys.executable,'-u','experiments/representation/run_linear_probe.py',
                        '--config','experiments/representation/linear_probe_config.json',
                        '--device','cuda','--epochs','30','--patience','5',
                        '--resume','--spec',spec,'--output-root',str(spec_out)],check=True)
        shutil.rmtree(spec_out/'cache',ignore_errors=True)
else:
    assert mode==('reference' if RUN_REFERENCE else ('resume' if Path('restore').exists() else 'first'))
    subprocess.run([sys.executable,'-u','experiments/representation/train_reference_linear_probe.py',mode,str(out)],check=True)
print('Total seconds',time.monotonic()-started)
''')
slug='medsam2-camus-linear-probe'
(target/(slug+'.ipynb')).write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))))
(target/'kernel-metadata.json').write_text(json.dumps(dict(id='bunnoob2005/'+slug,title=slug,code_file=slug+'.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])))

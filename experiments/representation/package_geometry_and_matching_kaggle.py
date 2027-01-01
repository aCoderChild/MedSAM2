"""Package a private Kaggle job for Phase I.6 and Phase II."""

import base64
import io
import json
import zipfile
from pathlib import Path
from os import environ

source = Path("experiments/representation")
target = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / Path(
    "medsam2_phase_i6_upload"
)
target.mkdir(parents=True, exist_ok=True)
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("sam2", "efficient_track_anything", "experiments/common"):
        for p in Path(root).rglob("*.py"):
            z.write(p)
    for p in (
        "run_linear_probe.py",
        "complementarity_config_latest.json",
        "complementarity_pca.py",
        "complementarity_driver.py",
        "complementarity_matrix.py",
        "run_complementarity.py",
        "run_feature_geometry_controls.py",
        "feature_geometry_config.json",
    ):
        z.write(source / p)
    z.write("experiments/frame_matching/transfer_endpoint_masks.py")
    z.write("sam2/configs/sam2.1_hiera_t512.yaml")
    z.write("LICENSE")
blob = base64.b64encode(b.getvalue()).decode()
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Phase I.6 and Phase II · MedSAM2 Latest\n",
            "Transformation controls and frozen ED-to-ES correspondence. Validation patients only.\n",
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": f'''import os,sys,subprocess,io,zipfile,base64,tempfile,hashlib,json
from pathlib import Path
root=Path(tempfile.mkdtemp(prefix="medsam2-phase-i6-")); os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))) as z:z.extractall()
sys.path.insert(0,str(root/"experiments/representation"))
subprocess.run([sys.executable,"-m","pip","install","-q","hydra-core==1.3.2","iopath==0.1.10","huggingface_hub","pyarrow","scipy","pandas","pillow"],check=True)
from huggingface_hub import hf_hub_download
Path("checkpoints").mkdir(exist_ok=True)
ck=Path(hf_hub_download("wanglab/MedSAM2",filename="MedSAM2_latest.pt",revision="e4a6f35edd7e091619cbc0750f462f1574e23955",local_dir="checkpoints",repo_type="model")); assert hashlib.sha256(ck.read_bytes()).hexdigest()=="c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
for split in ("train","validation"): hf_hub_download("MedOtter/CAMUS",filename=f"ed_es/{{split}}-00000-of-00001.parquet",revision="6120b33470ab6af797c82922ab1f7e2262a36815",local_dir="data/CAMUS",repo_type="dataset")
'''.splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """from run_complementarity import pooled_cache
from run_linear_probe import rows_from_camus
cfg=json.loads(Path("experiments/representation/complementarity_config_latest.json").read_text()); cfg["checkpoint"]="checkpoints/MedSAM2_latest.pt"; cfg["dataset_root"]="data/CAMUS"
rows=rows_from_camus("data/CAMUS"); cache,meta=pooled_cache(cfg,Path("/kaggle/working/outputs/representation/phase_i6_temporal"),"cuda",rows); print(meta)
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """subprocess.run([sys.executable,"-u","experiments/representation/run_feature_geometry_controls.py","--config","experiments/representation/complementarity_config_latest.json","--cache",str(cache),"--output-root","/kaggle/working/outputs/representation/phase_i6_temporal/controls","--device","cuda"],check=True)
subprocess.run([sys.executable,"-u","experiments/frame_matching/transfer_endpoint_masks.py","--config","experiments/representation/complementarity_config_latest.json","--cache",str(cache),"--output-root","/kaggle/working/outputs/representation/phase_i6_temporal/correspondence","--device","cuda"],check=True)
""".splitlines(True),
    },
]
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
    },
}
(target / "medsam2-phase-i6-temporal.ipynb").write_text(json.dumps(nb))
(target / "kernel-metadata.json").write_text(
    json.dumps(
        {
            "id": "bunnoob2005/medsam2-phase-i6-temporal",
            "title": "medsam2-phase-i6-temporal",
            "code_file": "medsam2-phase-i6-temporal.ipynb",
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
print(target)

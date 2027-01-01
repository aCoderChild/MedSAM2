"""Build the private Kaggle notebook for complete Phase I.5."""

import base64
import io
import json
import zipfile
from pathlib import Path
from os import environ

source = Path("experiments/representation")
target = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / Path(
    "medsam2_complementarity_upload"
)
target.mkdir(parents=True, exist_ok=True)
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("sam2", "efficient_track_anything", "experiments/common"):
        for p in sorted(Path(root).rglob("*.py")):
            if not p.name.startswith("."):
                z.write(p)
    for p in (
        "run_linear_probe.py",
        "complementarity_config_latest.json",
        "complementarity_matrix.py",
        "complementarity_pca.py",
        "complementarity_driver.py",
        "run_complementarity.py",
        "analyze_complementarity.py",
    ):
        z.write(source / p)
    z.write("sam2/configs/sam2.1_hiera_t512.yaml")
    z.write("LICENSE")
blob = base64.b64encode(buf.getvalue()).decode()
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Phase I.5 · MedSAM2 Latest multiscale complementarity\n",
            "Private CAMUS research. Complete resumable matrix. B1 reuses A3.\n",
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": f'''import os,sys,subprocess,io,zipfile,base64,tempfile,hashlib
from pathlib import Path
root=Path(tempfile.mkdtemp(prefix="medsam2-complementarity-")); os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))) as z: z.extractall()
print("repository root",root)
'''.splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """subprocess.run([sys.executable,"-m","pip","install","-q","hydra-core==1.3.2","iopath==0.1.10","huggingface_hub","pyarrow","scipy","scikit-learn","matplotlib","pillow"],check=True)
from huggingface_hub import hf_hub_download
Path("checkpoints").mkdir(exist_ok=True)
ck=Path(hf_hub_download("wanglab/MedSAM2",filename="MedSAM2_latest.pt",revision="e4a6f35edd7e091619cbc0750f462f1574e23955",local_dir="checkpoints",repo_type="model"))
assert hashlib.sha256(ck.read_bytes()).hexdigest()=="c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
for split,sha in [("train","c540c95041eb5bea5775afbe3eb498d4f2476c5b54c5cccca516f0a5d3fb962f"),("validation","1514c18ebde284cf24609bf91a4c2ce04a1adfb062ba827dcb72608a2264cdc8")]:
 p=Path(hf_hub_download("MedOtter/CAMUS",filename=f"ed_es/{split}-00000-of-00001.parquet",revision="6120b33470ab6af797c82922ab1f7e2262a36815",local_dir="data/CAMUS",repo_type="dataset")); assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
print("pinned assets verified")
""".splitlines(True),
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """import torch, subprocess
assert torch.cuda.is_available(), "GPU required"
print(torch.cuda.get_device_name(0), torch.version.cuda)
subprocess.run([sys.executable,"-u","experiments/representation/run_complementarity.py","--config","experiments/representation/complementarity_config_latest.json","--device","cuda","--output-root","/kaggle/working/outputs/representation/complementarity/full_latest","--resume"],check=True)
subprocess.run([sys.executable,"-u","experiments/representation/analyze_complementarity.py","/kaggle/working/outputs/representation/complementarity/full_latest","--bootstrap","10000"],check=True)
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
(target / "medsam2-camus-multiscale-probe.ipynb").write_text(json.dumps(nb))
(target / "kernel-metadata.json").write_text(
    json.dumps(
        {
            "id": "bunnoob2005/medsam2-camus-multiscale-probe",
            "title": "medsam2-camus-multiscale-probe",
            "code_file": "medsam2-camus-multiscale-probe.ipynb",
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

"""Build isolated private Kaggle workers. No data or weights in the source archive."""

from pathlib import Path
from os import environ
import argparse
import base64
import json
import io
import zipfile

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("batch", choices=["17", "29", "41", "m2", "eval"])
parser.add_argument("--resume", help="Private notebook slug with progress.pt")
args = parser.parse_args()
slug = "medsam2-camus-iii2-" + args.batch
if args.resume:
    slug += "-resume" if not args.resume.endswith("-resume") else "-restart"
target = Path(environ.get("MEDSAM_PACKAGE_DIR", "/tmp")) / slug
target.mkdir(exist_ok=True)
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for folder in [
        "sam2",
        "efficient_track_anything",
        "experiments/common",
        "experiments/video_propagation",
    ]:
        for path in sorted((ROOT / folder).rglob("*.py")):
            z.write(path, path.relative_to(ROOT))
    for path in (ROOT / "sam2/configs").glob("*.yaml"):
        z.write(path, path.relative_to(ROOT))
    for f in ["experiments/representation/run_linear_probe.py", "LICENSE"]:
        z.write(ROOT / f, f)
bundle = base64.b64encode(buf.getvalue()).decode()
setup = f"""import os,sys,subprocess,io,zipfile,base64,hashlib,json,tempfile
from pathlib import Path
os.chdir(tempfile.mkdtemp(prefix="phase32-"))
zipfile.ZipFile(io.BytesIO(base64.b64decode("{bundle}"))).extractall()
subprocess.run([sys.executable,"-m","pip","install","-q","hydra-core==1.3.2","iopath==0.1.10","huggingface_hub","pyarrow","pytest"],check=True)
import torch
assert torch.cuda.is_available()
print(torch.__version__,torch.cuda.get_device_name(0))
from huggingface_hub import snapshot_download,hf_hub_download
ck=Path(hf_hub_download("wanglab/MedSAM2","MedSAM2_latest.pt",revision="e4a6f35edd7e091619cbc0750f462f1574e23955",local_dir="checkpoints"))
assert hashlib.sha256(ck.read_bytes()).hexdigest()=="c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
snapshot_download("MedOtter/CAMUS",repo_type="dataset",revision="6120b33470ab6af797c82922ab1f7e2262a36815",local_dir="data/CAMUS",allow_patterns=["half_sequence/train-*.parquet","half_sequence/validation-*.parquet","ed_es/validation-*.parquet"])
out=Path("/kaggle/working/phase_iii2")
out.mkdir(exist_ok=True)
batch={args.batch!r}
resume={args.resume!r}
"""
if args.batch == "eval":
    # Carry only the user's five trained adapter states to their private worker.
    import csv
    import hashlib
    import torch

    private = io.BytesIO()
    with zipfile.ZipFile(private, "w", zipfile.ZIP_DEFLATED) as archive:
        for row in csv.DictReader(
            (
                ROOT
                / "outputs/native_propagation/phase_iii2/configurations/verified.csv"
            ).open()
        ):
            f = Path("checkpoints") / row["run"] / "last.pt"
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == row["sha256"]
            state = torch.load(ROOT / f, map_location="cpu", weights_only=True)
            b = io.BytesIO()
            torch.save(
                {k: state[k] for k in ("adapter", "seed", "mode", "checkpoint_sha256")},
                b,
            )
            archive.writestr(str(f), b.getvalue())
    setup += f'zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(private.getvalue()).decode()}"))).extractall("verified")\n'
    pins = {
        f.parent.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (ROOT / "outputs/native_propagation/phase_iii2/checkpoints").glob(
            "*/last.pt"
        )
    }
    setup += f"""
pins={pins!r}
assert len(pins)==7, "Missing verified adapter hashes"
for name,digest in pins.items():
    paths=list(Path('/kaggle/input').glob('**/checkpoints/'+name+'/last.pt'))
    assert len(paths)==1 and hashlib.sha256(paths[0].read_bytes()).hexdigest()==digest, name
"""
body = (
    ROOT / "experiments/video_propagation/adapter_grid_notebook_cell.py"
).read_text()
cells = [
    dict(
        cell_type="code",
        execution_count=None,
        metadata={},
        outputs=[],
        source=s.splitlines(True),
    )
    for s in (setup, body)
]
(target / "phase32.ipynb").write_text(
    json.dumps(
        dict(
            cells=cells,
            metadata={
                "kernelspec": dict(
                    display_name="Python 3", name="python3", language="python"
                )
            },
            nbformat=4,
            nbformat_minor=4,
        )
    )
)
sources = [args.resume] if args.resume else []
if args.batch in ("eval", "29", "41"):
    lookup = ROOT / "outputs/native_propagation/phase_iii2/configurations/workers.json"
    ids = json.loads(lookup.read_text()) if lookup.exists() else {}
    if args.batch == "eval":
        sources += [
            ids.get(s, "medsam2-camus-iii2-" + s) for s in ("17", "29", "41", "m2")
        ]
    elif not args.resume:
        sources.append(ids["17"])
sources = ["bunnoob2005/" + s for s in sources]
(target / "kernel-metadata.json").write_text(
    json.dumps(
        dict(
            id="bunnoob2005/" + slug,
            title=slug,
            code_file="phase32.ipynb",
            language="python",
            kernel_type="notebook",
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=[],
            competition_sources=[],
            kernel_sources=sources,
        ),
        indent=2,
    )
)
print(target)

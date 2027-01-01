# Second cell of the private Kaggle notebook. Setup supplies paths and batch.
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import subprocess
import torch
from pathlib import Path

batch = globals()["batch"]
resume = globals()["resume"]
out = globals()["out"]
ck = globals()["ck"]
import shutil


def run(*cmd, gpu=0):
    subprocess.run(
        [sys.executable, "-u", *map(str, cmd)],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        ),
        check=True,
    )


run(
    "-m",
    "pytest",
    "-q",
    "experiments/video_propagation/test_feature_adapters.py",
    "experiments/video_propagation/test_adapter_grid.py",
    "experiments/video_propagation/test_initial_adapter_analysis.py",
)
if batch == "eval":
    if resume:
        sources = list(Path("/kaggle/input").glob("**/phase_iii2/eval_progress"))
        assert len(sources) == 1
        shutil.copytree(sources[0].parent, out, dirs_exist_ok=True)
    run("experiments/video_propagation/evaluate_unique_frame_grid.py", out)
else:
    seed = 41 if batch == "m2" else int(batch)
    modes = ["M2_coarse"] if batch == "m2" else ["M3a_pre", "M4_white"]
    if batch == "17":
        run("experiments/video_propagation/probe_feature_geometry.py", "probe", out)

    if (resume or batch in ("29", "41")) and batch != "m2":
        fits = list(Path("/kaggle/input").glob("**/phase_iii2/fit.pt"))
        assert len(fits) == 1
        shutil.copyfile(fits[0], out / "fit.pt")

    def train(mode, gpu, smoke):
        name = f"{mode}_seed{seed}"
        dest = out / ("smoke" if smoke else "checkpoints") / name
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [
            "experiments/video_propagation/train_feature_adapters.py",
            "--config",
            "configs/sam2.1_hiera_t512.yaml",
            "--checkpoint",
            ck,
            "--output-root",
            dest,
            "--mode",
            mode,
            "--seed",
            seed,
            "--epochs",
            1 if smoke else 10,
            "--limit",
            2 if smoke else 400,
        ]
        if mode == "M4_white":
            cmd += ["--whitening", out / "fit.pt"]
        if smoke:
            cmd += ["--verify-update"]
            run(*cmd, "--stop-after", 1, gpu=gpu)
            assert (
                len(
                    torch.load(
                        dest / "progress.pt", map_location="cpu", weights_only=True
                    )["history"]
                )
                == 1
            )
        elif resume:
            src = list(
                Path("/kaggle/input").glob("**/checkpoints/" + name + "/progress.pt")
            )
            assert len(src) == 1
            shutil.copyfile(src[0], dest / "progress.pt")
        run(*cmd, gpu=gpu)
        assert (dest / "complete.json").is_file()
        s = torch.load(dest / "last.pt", map_location="cpu", weights_only=True)
        assert (
            s["mode"] == mode
            and s["seed"] == seed
            and len(s["history"]) == (2 if smoke else 4000)
        )
        assert all(torch.isfinite(v).all() for v in s["adapter"].values())
        resources = dest / "resources.json"
        if resources.exists():
            print(name, "smoke", smoke, resources.read_text(), flush=True)

    for mode in modes:
        train(mode, 0, True)
    print("GPU smoke and recovery passed", flush=True)
    n = min(len(modes), torch.cuda.device_count())

    def worker(g):
        for mode in modes[g::n]:
            train(mode, g, False)

    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(worker, range(n)))

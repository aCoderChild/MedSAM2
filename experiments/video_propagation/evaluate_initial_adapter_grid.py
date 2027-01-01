"""Run the matched CAMUS validation grid using existing native predictors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = Path("checkpoints/MedSAM2_latest.pt")
MODES = [
    "M0_native",
    "M1_identity",
    "M2_coarse_seed17",
    "M2_coarse_seed29",
    "M3_multiscale_seed17",
    "M3_multiscale_seed29",
    "M3_multiscale_seed41",
]
SCRIPTS = {
    "endpoint": "evaluate_endpoint_propagation.py",
    "sequential": "evaluate_sequential_propagation.py",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/native_propagation/phase_iii1")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with (args.root / "checkpoint_audit.csv").open() as f:
        audit = {row["run"]: row for row in csv.DictReader(f)}
    base_hash = hashlib.sha256(BASE.read_bytes()).hexdigest()
    for run in MODES[2:]:
        ck = Path("checkpoints") / run / "last.pt"
        if (
            hashlib.sha256(ck.read_bytes()).hexdigest() != audit[run]["sha256"]
            or audit[run]["base_sha256"] != base_hash
        ):
            raise ValueError(f"Checkpoint mismatch for {run}")

    def evaluate(job):
        run, protocol = job
        dest = args.root / "evaluation" / run / protocol
        dest.mkdir(parents=True, exist_ok=True)
        mode, _, seed = run.partition("_seed")
        cmd = [
            sys.executable,
            "-u",
            str(HERE / SCRIPTS[protocol]),
            "--device",
            args.device,
            "--config",
            "configs/sam2.1_hiera_t512.yaml",
            "--checkpoint",
            str(BASE),
            "--adapter-mode",
            mode,
            "--output-root",
            str(dest),
        ]
        if seed:
            cmd.extend(
                ["--adapter-checkpoint", str(Path("checkpoints") / run / "last.pt")]
            )
        print("Running", run, protocol, flush=True)
        with (dest / "run.log").open("w") as log:
            subprocess.run(
                cmd,
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="3",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print("Finished", run, protocol, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                evaluate, [(run, protocol) for protocol in SCRIPTS for run in MODES]
            )
        )
    subprocess.run(
        [
            sys.executable,
            str(HERE / "analyze_initial_adapter_results.py"),
            "--root",
            str(args.root),
            "--out",
            str(args.root / "analysis"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

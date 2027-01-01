"""Private, sequential follow-up workers gated by the verified unified grid."""

import json
import sys
import time
import subprocess
import shutil
import fcntl
import tempfile
from pathlib import Path
from pathway_dependencies import OUT, ROOT, C, N, P, A, W
import monitor_adapter_jobs as queue


def build(seed, resume=None):
    # Reuse the pinned restricted-download bootstrap and verified adapter-only payload.
    folder = Path(
        subprocess.check_output(
            [
                sys.executable,
                "experiments/video_propagation/package_adapter_grid_kaggle.py",
                "eval",
            ],
            text=True,
        ).strip()
    )
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"]
    slug = f"medsam2-camus-iii3-{seed}" + ("-replay" if resume else "")
    target = Path(tempfile.mkdtemp(prefix=slug))
    nb = json.loads((folder / "phase32.ipynb").read_text())
    setup = "".join(nb["cells"][0]["source"]).replace(
        "/kaggle/working/phase_iii2", "/kaggle/working/phase_iii3"
    )
    previous = ""
    if resume:
        meta["kernel_sources"].append("bunnoob2005/" + resume)
        previous = """import shutil
old=list(Path('/kaggle/input').glob('**/phase_iii3'))
assert len(old)==1
shutil.copytree(old[0],out,dirs_exist_ok=True)
"""
    nb["cells"][0]["source"] = setup.splitlines(True)
    nb["cells"][1]["source"] = (
        previous
        + f"""subprocess.run([sys.executable,'-u','experiments/video_propagation/memory_pathways/evaluate_memory_interventions.py',str(out),'{seed}'],check=True,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='1'))
"""
    ).splitlines(True)
    meta.update(id="bunnoob2005/" + slug, title=slug)
    (target / "kernel-metadata.json").write_text(json.dumps(meta))
    (target / "phase32.ipynb").write_text(json.dumps(nb))
    return target, slug


def launch(seed, resume):
    from kaggle_quota import available

    with queue.api.build_kaggle_client() as client:
        remaining, refresh = available(client)
    if remaining < 7200:
        raise queue.PendingQuota(refresh)
    target, slug = build(seed, resume)
    try:
        result = queue.call("kaggle", "kernels", "push", "-p", target)
        if "successfully pushed" not in result:
            raise RuntimeError("Submission rejected")
    finally:
        shutil.rmtree(target)
    return slug


def advance():
    ids = json.loads((ROOT / "configurations/workers.json").read_text())
    if (
        not (ROOT / "matched_three/RESULTS.md").exists()
        or not (
            ROOT / "training_logs" / (ids.get("eval", "eval") + ".verified")
        ).exists()
    ):
        return False
    from archive_pathway_results import refresh

    if not (OUT / "UNIFIED_RESULTS.md").exists():
        refresh()
    file = OUT / "jobs.json"
    jobs = json.loads(file.read_text()) if file.exists() else {}
    for seed in ["17", "29", "41"]:
        folder = OUT / "downloads" / seed
        if (folder / "verified").exists():
            continue
        if seed not in jobs:
            jobs[seed] = launch(seed, None)
            file.write_text(json.dumps(jobs, indent=2))
            return False
        slug = jobs[seed]
        status = queue.status(slug)
        queue.message(slug, status)
        if status in ("QUEUED", "PENDING", "RUNNING"):
            return False
        queue.call(
            "kaggle",
            "kernels",
            "output",
            "bunnoob2005/" + slug,
            "-p",
            folder,
            "-o",
            "-q",
        )
        if status != "COMPLETE":
            if not slug.endswith("replay") and (
                list(folder.glob("phase_iii3/*/complete.json"))
                or list(folder.glob("phase_iii3/*/path_*.csv"))
            ):
                jobs[seed] = launch(seed, slug)
                file.write_text(json.dumps(jobs, indent=2))
                return False
            raise RuntimeError("Inspect failed worker " + slug)
        for name in ([N] if seed == "17" else []) + [
            m + "_seed" + seed for m in (C, P, A, W)
        ]:
            run = folder / "phase_iii3" / name
            assert json.loads((run / "complete.json").read_text())["name"] == name
            assert (run / "attention.csv").stat().st_size > 200
        (folder / "verified").touch()
    subprocess.run(
        [
            sys.executable,
            "experiments/video_propagation/memory_pathways/analyze_pathway_interventions.py",
            "--full",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "experiments/video_propagation/memory_pathways/plot_pathway_results.py",
        ],
        check=True,
    )
    refresh()
    return True


if __name__ == "__main__":
    lock = (OUT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue.message("Waiting for verified Phase III.2 evaluation")
    for _ in range(2016):
        try:
            if advance():
                break
        except queue.PendingQuota as e:
            queue.message("Awaiting quota", e)
        except (queue.requests.ConnectionError, queue.requests.Timeout):
            queue.message("Connection unavailable")
        time.sleep(300)

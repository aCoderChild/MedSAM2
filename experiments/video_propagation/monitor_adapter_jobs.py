"""Bounded private Kaggle queue. Never re-submit completed configurations."""

import datetime as dt
import json
import subprocess
import sys
import time
import fcntl
from pathlib import Path
from collect_adapter_job_results import ROOT, collect, archive
from kaggle import api
import requests

PREFIX = "medsam2-camus-iii2-"
PLAN = ["m2", "17", "29", "41", "eval"]
FILE = ROOT / "configurations/workers.json"
LOG = ROOT / "training_logs"


def message(*args):
    print(dt.datetime.now().isoformat(), *args, flush=True)


def call(*args):
    p = subprocess.run(
        list(map(str, args)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    message(p.stdout[-600:])
    if (
        "kernels" in args
        and "push" in args
        and (
            "Maximum batch GPU" in p.stdout
            or "quota" in p.stdout.lower()
            and "successfully pushed" not in p.stdout
        )
    ):
        raise PendingQuota(
            (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=15)).isoformat()
        )
    if p.returncode:
        raise RuntimeError("Command failed")
    return p.stdout


def status(slug):
    return api.kernels_status("bunnoob2005/" + slug).status.name


def fetch(slug):
    folder = ROOT / "downloads" / slug
    call("kaggle", "kernels", "output", "bunnoob2005/" + slug, "-p", folder, "-o", "-q")
    return folder / "phase_iii2"


class PendingQuota(Exception):
    pass


def push(batch, resume=None):
    from memory_pathways.kaggle_quota import available

    with api.build_kaggle_client() as client:
        remaining, refresh = available(client)
    message("Remaining GPU seconds after reservations", remaining, refresh)
    if remaining <= 0:
        raise PendingQuota(refresh)
    cmd = [
        sys.executable,
        "experiments/video_propagation/package_adapter_grid_kaggle.py",
        batch,
    ]
    if resume:
        cmd += ["--resume", resume]
    folder = Path(call(*cmd).strip().splitlines()[-1])
    text = call("kaggle", "kernels", "push", "-p", folder)
    if "successfully pushed" not in text:
        raise RuntimeError("Submission refused")
    return folder.name


def advance():
    ids = json.loads(FILE.read_text())
    # Collect both submitted jobs regardless of their completion order.
    waiting = False
    for batch in PLAN:
        if batch not in ids:
            if waiting:
                return False
            ids[batch] = push(batch)
            FILE.write_text(json.dumps(ids, indent=2))
            return False
        slug = ids[batch]
        flag = LOG / (slug + ".verified")
        if flag.exists():
            continue
        s = status(slug)
        message(slug, s)
        if s == "RUNNING":
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "experiments/video_propagation/stream_kaggle_progress.py",
                        slug,
                    ],
                    timeout=20,
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.TimeoutExpired:
                message("No live stream")
        if s in ("RUNNING", "QUEUED", "PENDING"):
            waiting = True
            continue
        folder = fetch(slug)
        if s == "COMPLETE":
            collect(batch, folder)
            archive()
            flag.write_text(dt.datetime.now().isoformat())
            continue
        logs = "".join(p.read_text() for p in folder.parent.glob("*.log"))
        if (
            list(folder.glob("checkpoints/*/progress.pt"))
            or (batch == "eval" and list(folder.glob("eval_progress/*.json")))
        ) and slug == PREFIX + batch:
            ids[batch] = push(batch, slug)
        elif (
            "No kernel name found" in logs and not (LOG / (slug + ".replaced")).exists()
        ):
            ids[batch] = push(batch)
            (LOG / (slug + ".replaced")).touch()
        else:
            raise RuntimeError(f"{slug} {s}. Review {folder.parent} before retrying.")
        FILE.write_text(json.dumps(ids, indent=2))
        return False
    return not waiting


if __name__ == "__main__":
    lock = (LOG / "monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for attempt in range(1440):
        try:
            if advance():
                message("All workers collected")
                break
            archive()
            time.sleep(180)
        except (requests.ConnectionError, requests.Timeout) as err:
            message("Temporary connection failure", type(err).__name__)
            time.sleep(180)
        except PendingQuota as pause:
            refresh = dt.datetime.fromisoformat(str(pause).replace("Z", "+00:00"))
            message("GPU allowance used. Next check after", refresh)
            time.sleep(max(300, min(3600, refresh.timestamp() - time.time() + 60)))

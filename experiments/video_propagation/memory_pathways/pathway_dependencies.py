from pathlib import Path
import sys
import hashlib
import csv
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_feature_geometry as base
from analyze_adapter_grid import (
    ROOT,
    N,
    C as C,
    P as P,
    A as A,
    W as W,
    FG as FG,
    DICE as DICE,
)
from feature_adapters import build_adapter

OUT = ROOT.parent / "phase_iii3"
CACHE = Path("outputs/temporal_correspondence/ii23/cache")


def adapter(name, device="cpu"):
    if name == N:
        return None
    mode, seed = name.split("_seed")
    files = [
        f
        for root in ("verified", "/kaggle/input", "checkpoints", ROOT / "checkpoints")
        for f in Path(root).glob("**/" + name + "/last.pt")
    ]
    assert len(files) == 1, (name, files)
    path = files[0]
    if path.parent.parent == Path("checkpoints"):
        with (ROOT / "configurations/verified.csv").open() as f:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == next(
                r["sha256"] for r in csv.DictReader(f) if r["run"] == name
            )
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert (state["mode"], state["seed"], state["checkpoint_sha256"]) == (
        mode,
        int(seed),
        base.SHA,
    )
    a = build_adapter(mode)
    a.load_state_dict(state["adapter"])
    assert all(torch.isfinite(x).all() for x in a.state_dict().values())
    return a.eval().requires_grad_(False).to(device)

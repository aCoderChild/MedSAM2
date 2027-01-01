"""Only reuse complete protocol blocks for identical code and model state."""

import hashlib
import json
from pathlib import Path
import torch


def fingerprint(model):
    h = hashlib.sha256()
    for key, x in sorted(model.state_dict().items()):
        h.update(str((key, x.dtype, x.shape)).encode())
        h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    for folder in ("sam2", "experiments/video_propagation", "experiments/common"):
        for f in sorted(Path(folder).rglob("*.py")):
            h.update(f.read_bytes())
    return h.hexdigest()


def load(file, signature, keys, name, protocol):
    if not file.exists():
        return None
    d = json.loads(file.read_text())
    rows = d["records"]
    if (
        d["signature"] != signature
        or [(r["patient_id"], r["view"]) for r in rows] != keys
        or any((r["adapter_mode"], r["protocol"]) != (name, protocol) for r in rows)
    ):
        raise ValueError("Incompatible saved evaluation")
    return rows, d["resource"]


def store(file, signature, records, resource):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(signature=signature, records=records, resource=resource),
            default=lambda x: x.item(),
        )
    )
    tmp.replace(file)

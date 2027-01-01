"""Audit the actual historical slices, including reverse ED to ES order."""

import ast
import base64
import io
import json
import zipfile
import hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from select_propagation_frames import select
from analyze_adapter_grid import ROOT
from experiments.common.camus import legacy_training_frames

CFG = ROOT / "configurations"


def parity():
    sources = {
        p.parent.name: p.read_text() for p in CFG.glob("medsam*/phase_iii1_train.py")
    }
    for job in ("m2", "17"):
        saved = CFG / f"worker_{job}_train.py"
        if saved.exists():
            sources[job] = saved.read_text()
            continue
        nb = json.loads(
            next(Path("/tmp/p32-review-" + job).glob("*.ipynb")).read_text()
        )
        setup = "".join(nb["cells"][0]["source"])
        bundle = base64.b64decode(setup.split('b64decode("')[1].split('"')[0])
        # Already-published notebooks contain the historical path; new bundles
        # contain the descriptive path. Never rewrite the archived source.
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            candidates = (
                "experiments/native/phase_iii1_train.py",
                "experiments/video_propagation/train_feature_adapters.py",
            )
            member = next(name for name in candidates if name in archive.namelist())
            sources[job] = archive.read(member).decode()
        saved.write_text(sources[job])

    evidence = {}
    for job, src in sources.items():
        fs = {x.name: x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef)}
        fn = fs["sequence_loss"]
        code = [fs["load_sequences"], *fn.body[:4]]
        assert isinstance(code[-1], ast.If)
        evidence[job] = hashlib.sha256(
            ast.dump(ast.Module(body=code, type_ignores=[])).encode()
        ).hexdigest()
    assert len(evidence) == 4 and len(set(evidence.values())) == 1, evidence
    (CFG / "sequence_policy_hashes.json").write_text(json.dumps(evidence, indent=2))


def audit():
    parity()
    report = []
    manifest = []
    for split in ["train", "validation"]:
        allowed = set(
            pd.read_csv(CFG / (split + "_membership.csv")).itertuples(
                index=False, name=None
            )
        )
        groups = defaultdict(list)
        for f in sorted(Path("data/CAMUS/half_sequence").glob(split + "-*.parquet")):
            for row in pq.read_table(
                f,
                columns=[
                    "patient_id",
                    "view",
                    "phase",
                    "source",
                    "frame_index",
                    "gt_manual",
                    "image",
                ],
            ).to_pylist():
                k = row["patient_id"], row["view"]
                if k in allowed:
                    groups[k].append(row)
        assert set(groups) == allowed
        for key, rows in sorted(groups.items()):
            rows.sort(key=lambda r: r["frame_index"])
            ed, es = [
                next(r for r in rows if r["gt_manual"] and r["phase"] == phase)
                for phase in ("ED", "ES")
            ]
            ids = [r["frame_index"] for r in rows]
            start, end = [ids.index(r["frame_index"]) for r in (ed, es)]
            legacy = ids[start : end + 1] if start < end else ids[end : start + 1][::-1]
            assert legacy == [
                r["frame_index"] for r in legacy_training_frames(rows, ed, es)
            ]
            images, unique = select(rows, ed, es, "sequential")

            def pixels(blob):
                return Image.open(io.BytesIO(blob)).convert("RGB").tobytes()

            equal = all(
                pixels(r["image"]["bytes"]) == pixels(b)
                for r, b in [(ed, images[0]), (es, images[-1])]
            )
            info = dict(patient_id=key[0], view=key[1])
            assert len(legacy) == len(images) + 1 and len(set(legacy)) == len(images)
            report.append(
                dict(
                    **info,
                    split=split,
                    ed=legacy[0],
                    es=legacy[-1],
                    legacy_frames=len(legacy),
                    unique_frames=len(images),
                    repeated="ED" if legacy[0] == legacy[1] else "ES",
                    endpoint_pixels_match=equal,
                    legacy_ids=",".join(map(str, legacy)),
                )
            )
            if split == "validation":
                assert equal
                for protocol in ("endpoint", "sequential"):
                    _, details = select(rows, ed, es, protocol)
                    manifest.append(dict(**info, protocol=protocol, **details))
    df = pd.DataFrame(report)
    df.to_csv(CFG / "timeline_audit.csv", index=False)
    pd.DataFrame(manifest).to_csv(CFG / "evaluation_frames.csv", index=False)
    print(df.groupby(["split", "repeated", "endpoint_pixels_match"]).size())


if __name__ == "__main__":
    audit()

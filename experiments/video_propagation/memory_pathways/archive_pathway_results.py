"""Refresh measured summaries only. Keep raw data, weights and logs outside archive."""

import sys
import platform
import hashlib
import json
import zipfile
from pathlib import Path
from importlib.metadata import version
import pandas as pd
from pathway_dependencies import OUT, ROOT, DICE


def refresh():
    provenance = OUT / "provenance"
    provenance.mkdir(exist_ok=True)
    for name in (
        "verified.csv",
        "data_hashes.csv",
        "train_membership.csv",
        "validation_membership.csv",
        "evaluation_frames.csv",
        "runtime_trace.json",
        "sequence_policy_hashes.json",
        "workers.json",
    ):
        (provenance / name).write_bytes((ROOT / "configurations" / name).read_bytes())
    (provenance / "environment.json").write_text(
        json.dumps(
            dict(
                python=sys.version,
                platform=platform.platform(),
                packages={
                    k: version(k)
                    for k in (
                        "torch",
                        "pandas",
                        "numpy",
                        "scipy",
                        "matplotlib",
                        "Pillow",
                        "hydra-core",
                        "kaggle",
                    )
                },
            ),
            indent=2,
        )
    )
    files = [
        *Path("experiments/video_propagation").rglob("*.py"),
        *Path("sam2").rglob("*.py"),
        Path("sam2/configs/sam2.1_hiera_t512.yaml"),
        *(ROOT / "checkpoints").glob("*/last.pt"),
    ]
    (provenance / "sha256.json").write_text(
        json.dumps(
            {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
            indent=2,
        )
    )
    results = ROOT / "matched_three"
    if (results / "RESULTS.md").exists():
        report = (results / "RESULTS.md").read_text()
        for f in results.glob("*.csv"):
            (provenance / f.name).write_bytes(f.read_bytes())
        for f in (results / "figures").glob("*"):
            if f.suffix in (".pdf", ".png"):
                (OUT / "figures" / f.name).write_bytes(f.read_bytes())
        (OUT / "UNIFIED_RESULTS.md").write_text(report)
    if (OUT / "factorial.csv").exists() and all(
        (OUT / f"downloads/{s}/verified").exists() for s in (17, 29, 41)
    ):
        d = pd.read_csv(OUT / "factorial.csv")
        rows = [
            "# M2 intervention results",
            "",
            "Paired macro Dice effects in points with pointwise 95% intervals. Other contrasts are in factorial.csv.",
            "",
        ]
        for r in d[(d.metric == DICE) & (d.view == "both")].itertuples():
            rows.append(
                f"- {r.mode} {r.contrast} {100 * r.mean_difference:+.2f} [{100 * r.ci95_low:.2f}, {100 * r.ci95_high:.2f}]"
            )
        (OUT / "INTERVENTION_RESULTS.md").write_text("\n".join(rows))
    tmp = OUT / "research.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in (OUT, OUT / "cached", OUT / "figures", provenance):
            for f in sorted(folder.iterdir()):
                if f.suffix in (".md", ".csv", ".json", ".pdf", ".png", ".txt"):
                    z.write(f, f.relative_to(OUT))
    tmp.replace(OUT / "research.zip")


if __name__ == "__main__":
    refresh()

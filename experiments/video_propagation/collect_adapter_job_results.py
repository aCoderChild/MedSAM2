"""Collect private job outputs, validate against the run plan, and summarize."""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
import pandas as pd
import torch
from analyze_adapter_grid import ROOT, A, C, P, W, N
from probe_feature_geometry import SHA
from feature_adapters import build_adapter


def collect(batch, folder):
    if batch == "eval":
        result = ROOT / "matched_three"
        result.mkdir(exist_ok=True)
        for p in folder.glob("*.csv"):
            shutil.copy2(p, result / p.name)
        resources = pd.read_csv(result / "resource_metrics.csv")
        assert len(resources) == 28
        resources.query("protocol=='sequential'").groupby("mode").seconds.mean().to_csv(
            result / "cost.csv"
        )
        import subprocess

        subprocess.run(
            [
                sys.executable,
                "experiments/video_propagation/analyze_adapter_grid.py",
                "--full",
                result / "evaluation.csv",
            ],
            check=True,
        )
        from plot_adapter_grid_results import draw

        draw(result)
        import matplotlib.pyplot as plt
        from PIL import Image

        modes = [N] + [m + "_seed17" for m in (C, P, A, W)]
        fig, ax = plt.subplots(4, 5, figsize=(10, 8))
        for i, idx in enumerate((0, 25, 50, 75)):
            for j, m in enumerate(modes):
                ax[i, j].imshow(
                    Image.open(folder / "qualitative" / f"{idx}_{m}.png"),
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                )
                ax[i, j].set_axis_off()
                if i == 0:
                    ax[i, j].set_title(m.split("_")[0])
        fig.suptitle(
            "Predicted myocardium  /  Sequential, seed 17, fixed validation indices"
        )
        for ext in ["png", "pdf"]:
            fig.savefig(result / "figures" / ("12_myocardium." + ext), dpi=180)
        frames = pd.read_csv(result / "paired_bootstrap.csv")
        text = [
            "# Three matched seeds on unique time points",
            "",
            "Primary sequential contrasts use paired patients and Holm adjustment. Intervals are pointwise.",
        ]
        for r in frames[frames.p_holm.notna()].itertuples():
            text.append(
                f"- {r.target} minus {r.baseline} was {r.mean_difference * 100:+.2f} pp [{r.ci95_low * 100:+.2f}, {r.ci95_high * 100:+.2f}] with adjusted p = {r.p_holm:.5g}."
            )
        assert len(text) == 6
        (result / "RESULTS.md").write_text("\n".join(text))
        return
    seed = 41 if batch == "m2" else int(batch)
    keys = list(
        pd.read_csv(ROOT / "configurations/train_membership.csv").itertuples(
            index=False, name=None
        )
    )
    for m in [C] if batch == "m2" else [A, W]:
        name = f"{m}_seed{seed}"
        src = folder / "checkpoints" / name
        state = torch.load(src / "last.pt", map_location="cpu", weights_only=True)
        assert (
            state["checkpoint_sha256"] == SHA
            and state["mode"] == m
            and state["seed"] == seed
        )
        h = state["history"]
        assert [(v["patient_id"], v["view"]) for v in h] == keys * 10
        assert all(
            0 < v["adapter_grad_l1"] < float("inf") and 0 <= v["loss"] < float("inf")
            for v in h
        )
        assert state["optimizer"]["state"] and h == json.loads(
            (src / "training_history.json").read_text()
        )
        assert all(divmod(i, 400) == (v["epoch"], v["index"]) for i, v in enumerate(h))
        assert all(
            float(v["step"]) == 4000 for v in state["optimizer"]["state"].values()
        )
        a = build_adapter(m)
        a.load_state_dict(state["adapter"])
        assert all(torch.isfinite(v).all() for v in a.state_dict().values())
        if m == W:
            fit = torch.load(folder / "fit.pt", map_location="cpu", weights_only=True)
            assert (
                fit["keys"] == keys and fit["split"] == "train" and fit["base"] == SHA
            )
            if batch != "17":
                reference = torch.load(
                    ROOT / "checkpoints/M4_white_seed17/last.pt",
                    map_location="cpu",
                    weights_only=True,
                )["adapter"]
                assert torch.equal(reference["center"], fit["center"]) and torch.equal(
                    reference["transform"], fit["transform"]
                )
            assert torch.equal(a.transform, fit["transform"]) and torch.equal(
                a.center, fit["center"]
            )
        dest = ROOT / "checkpoints" / name
        if dest.exists():
            assert (dest / "last.pt").read_bytes() == (src / "last.pt").read_bytes()
        else:
            shutil.copytree(src, dest)
        pd.DataFrame(h).groupby("epoch").loss.mean().to_csv(
            ROOT / "training_logs" / (name + ".csv")
        )
    if batch == "17":
        probe = pd.read_csv(folder / "representation_statistics.csv")
        assert set(probe.source) == {
            "R1",
            "R2",
            "R3",
            "R4",
            "R1_pca64",
            "R4_pca64",
            "R4_white",
        }
        val = probe.query("split=='validation'").set_index("source")
        assert (
            len(val) == 7
            and (val.tokens == 12800).all()
            and val.raw_accuracy.between(0, 1).all()
        )
        cache = ROOT / "cached_probe/representation_statistics.csv"
        if cache.exists():
            other = pd.read_csv(cache).query("split=='validation'").set_index("source")
            val.loc[other.index].subtract(other).to_csv(
                ROOT / "cached_probe/gpu_minus_cache.csv"
            )
        for file in ("representation_statistics.csv", "spectra.json"):
            shutil.copy2(folder / file, ROOT / file)
    data = []
    for f in sorted((ROOT / "checkpoints").glob("*/resources.json")):
        data.append(
            dict(
                **json.loads(f.read_text()),
                sha256=hashlib.sha256(f.with_name("last.pt").read_bytes()).hexdigest(),
            )
        )
    pd.DataFrame(data).to_csv(ROOT / "resource_metrics.csv", index=False)


def update_snapshot():
    root = ROOT
    resources = []
    events = []
    for log in sorted((root / "training_logs").glob("*.live.log")):
        lines = log.read_text().splitlines()
        for line in lines:
            if " smoke True {" in line:
                row = json.loads(line.split(" smoke True ")[1])
                resources.append(dict(stage="smoke_resumed_process", **row))
            if " / 4000 " in line:
                events.append(line.split(" {")[0])
    for f in sorted((root / "checkpoints").glob("*/resources.json")):
        resources.append(
            dict(
                stage="train",
                **json.loads(f.read_text()),
                sha256=hashlib.sha256(f.with_name("last.pt").read_bytes()).hexdigest(),
            )
        )
    if resources:
        pd.DataFrame(resources).drop_duplicates().to_csv(
            root / "resource_metrics.csv", index=False
        )
    manifest = root / "experiment_manifest.json"
    if manifest.exists():
        d = json.loads(manifest.read_text())
        d["verified_runs"] = [
            f.parent.name for f in sorted((root / "checkpoints").glob("*/last.pt"))
        ]
        d["smoke_passed"] = [
            r["mode"] + "_seed" + str(r["seed"])
            for r in resources
            if r["stage"].startswith("smoke")
        ]
        d["progress_events"] = events
        d["sequence_policy"] = "unique_ed_es_v1"
        d["cached_probe"] = "cached_probe/representation_statistics.csv"
        if (root / "spectra.json").exists():
            d["pending"] = [v for v in d["pending"] if "R1-R4" not in v]
        if len(d["verified_runs"]) == 7:
            d["pending"] = [v for v in d["pending"] if "seven training" not in v]
        for f in Path("experiments/video_propagation").glob("*.py"):
            d["files"][str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        if (root / "matched_three/RESULTS.md").exists():
            d.update(status="grid analyzed", pending=["scientific review"])
        manifest.write_text(json.dumps(d, indent=2))


def archive():
    update_snapshot()
    dest = ROOT / "phase_iii2_results.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.rglob("*")):
            path = f.relative_to(ROOT)
            if (
                f.suffix in (".csv", ".md", ".pdf", ".png", ".json", ".log")
                and not set(path.parts)
                & {"checkpoints", "downloads", "qualitative", "__pycache__"}
                and "12_myocardium" not in f.name
            ):
                z.write(f, path)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None


if __name__ == "__main__":
    archive()

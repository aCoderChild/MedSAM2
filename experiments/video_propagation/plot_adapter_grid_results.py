"""Plot measured results. Keep incomplete historical and new protocol grids separate."""

from analyze_adapter_grid import ROOT, N, C, P, A, W, DICE, FG
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

colors = {
    N: "#636d79",
    "M1_identity": "#9399a4",
    C: "#2364b5",
    P: "#834bb0",
    A: "#358044",
    W: "#00817d",
}


def label(k):
    return k.split("_")[0]


plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 10,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)


def draw(root):
    out = root / "figures"
    out.mkdir(exist_ok=True)

    def save(name, title):
        fig = plt.gcf()
        fig.suptitle(title, fontsize=14, weight="bold")
        fig.tight_layout(pad=1.4)
        for fmt in ("png", "pdf"):
            fig.savefig(out / (name + "." + fmt), dpi=180, bbox_inches="tight")
        plt.close(fig)

    trace = json.loads((ROOT / "configurations/runtime_trace.json").read_text())

    def chain(name, title, rows):
        fig, ax = plt.subplots(figsize=(10, 1 + len(rows) * 0.92))
        ax.axis("off")
        ax.set(xlim=(0, 4), ylim=(0, len(rows)))
        for i, (mode, row) in enumerate(rows):
            y = len(rows) - i - 0.5
            for j, txt in enumerate(row):
                ax.text(
                    j + 0.5,
                    y,
                    txt,
                    ha="center",
                    va="center",
                    color="white",
                    bbox=dict(
                        boxstyle="round,pad=.55",
                        facecolor=colors[mode],
                        edgecolor="none",
                    ),
                )
                if j:
                    ax.annotate(
                        "",
                        (j + 0.09, y),
                        (j - 0.09, y),
                        arrowprops={"arrowstyle": "->"},
                    )
        save(name, title)

    def shape(x):
        return " × ".join(map(str, x[1:]))

    chain(
        "01_features",
        "MedSAM2   /   Encoder and decoder feature paths",
        [
            (
                N,
                [
                    "FPN" + str(i) + "   ·   raw",
                    shape(x),
                    ["conv_s0", "conv_s1", "unchanged"][i],
                    shape(trace["projected"][i]),
                ],
            )
            for i, x in enumerate(trace["raw"])
        ],
    )
    chain(
        "02_sources",
        "FPN1 residual input   /   Same coarse query grid",
        [
            (
                P,
                [
                    "M3   ·   conv_s1",
                    "64 channels",
                    "Pool, repeat ×4",
                    shape(trace[P]["aligned"]),
                ],
            ),
            (
                A,
                [
                    "M3a   ·   raw",
                    "256 channels",
                    "Pool once",
                    shape(trace[A]["aligned"]),
                ],
            ),
        ],
    )
    chain(
        "03_geometry",
        "FPN2 residual path   /   Original E2 retained in both sums",
        [
            (m, [label(m) + "   ·   raw E2", x, "GroupNorm + MLP", "E2 + γ residual"])
            for m, x in [(C, "Identity"), (W, "PCA whitening")]
        ],
    )
    s = pd.read_csv(root / "metric_summary.csv").set_index(["adapter_mode", "protocol"])
    modes = [k for k in colors if k in s.index.levels[0]]
    seeds = json.loads((root / "statistics.json").read_text())["matched_seeds"]
    tag = "   /   Seeds " + ", ".join(map(str, seeds))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k in modes:
        vals = [100 * s.loc[(k, p), DICE] for p in ("endpoint", "sequential")]
        ax.plot(vals, [label(k)] * 2, color=colors[k])
        ax.scatter(
            vals,
            [label(k)] * 2,
            edgecolors=colors[k],
            facecolors=["white", colors[k]],
            s=75,
        )
    ax.set_xlabel("Foreground Dice (%)     ○ endpoint     ● sequential")
    ax.grid(axis="x", alpha=0.2)
    ax.margins(y=0.18)
    save("07_dice", "Validation overlap" + tag)
    cols = [c + "_dice" for c in FG + ["lv_epi"]]
    z = s.xs("sequential", level=1).loc[modes, cols].values * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.imshow(z, cmap="Blues", vmin=65, vmax=100, aspect="auto")
    for (r, c), v in np.ndenumerate(z):
        ax.text(
            c,
            r,
            f"{v:.2f}",
            color="white" if v > 84 else "black",
            ha="center",
            va="center",
        )
    ax.set_xticks(range(4), ["LV cavity", "Myocardium", "Left atrium", "LV union"])
    ax.set_yticks(range(len(modes)), list(map(label, modes)))
    save("08_class", "Sequential Dice (%)" + tag)
    for file, name, title in [
        ("paired_bootstrap", "09_paired", "Foreground Dice difference"),
        ("temporal_interaction", "10_interaction", "Sequential gain difference"),
    ]:
        d = pd.read_csv(root / (file + ".csv"))
        d = d[d.metric == DICE]
        fig, ax = plt.subplots(figsize=(8, len(d) * 0.42 + 1.5))
        ax.axvline(0, color=".6", ls="--")
        for i, r in enumerate(d.itertuples()):
            x, l, h = np.array([r.mean_difference, r.ci95_low, r.ci95_high]) * 100
            ax.errorbar(
                x,
                i,
                xerr=[[x - l], [h - x]],
                fmt="o",
                capsize=4,
                color=colors[r.target],
            )
            ax.text(
                1.02,
                i,
                f"{x:+.2f}  [{l:+.2f}, {h:+.2f}]",
                transform=ax.get_yaxis_transform(),
                va="center",
            )
        ax.set_yticks(
            range(len(d)),
            [
                label(r.target)
                + " − "
                + label(r.baseline)
                + "  "
                + getattr(r, "protocol", "")
                for r in d.itertuples()
            ],
        )
        ax.invert_yaxis()
        ax.set_xlabel("Percentage points with 95% paired bootstrap intervals")
        save(name, title + tag)
    fig, (ax, b) = plt.subplots(1, 2, figsize=(9, 4))
    for m in (C, P, A, W):
        for seed in seeds:
            k = f"{m}_seed{seed}"
            p = ROOT / "training_logs" / (k + ".csv")
            if not p.exists() or k not in s.index.levels[0]:
                continue
            v = pd.read_csv(p)
            ax.plot(
                v.epoch + 1,
                v.loss,
                color=colors[m],
                ls={17: "-", 29: "--", 41: ":"}[seed],
                label=f"{label(m)} · {seed}",
            )
            b.scatter(
                s.loc[(k, "sequential"), DICE],
                label(m) + " · " + str(seed),
                color=colors[m],
            )
    ax.set(xlabel="Epoch", ylabel="Mean training loss")
    ax.legend(fontsize=8)
    b.set_xlabel("Sequential validation Dice at epoch 10")
    save("11_learning", "Training trajectories and final validation only")
    d = (
        pd.read_csv(root / "patient_metrics.csv")
        .query("protocol=='sequential'")
        .pivot(index="patient_id", columns="adapter_mode", values=DICE)
    )
    fig, ax = plt.subplots(figsize=(9, 3.5))
    delta = ((d[P] - d[C]) * 100).sort_values()
    ax.bar(
        range(len(delta)),
        delta,
        color=[colors[P] if x > 0 else colors[C] for x in delta],
    )
    ax.axhline(0, color=".4", lw=0.8)
    ax.set(
        xlabel="Patients ordered by paired difference", ylabel="Dice difference (pp)"
    )
    save("13_patients", "Sequential M3 − M2" + tag)
    probe = ROOT if (ROOT / "spectra.json").exists() else ROOT / "cached_probe"
    if (probe / "spectra.json").exists():
        data = (
            pd.read_csv(probe / "representation_statistics.csv")
            .query("split=='validation'")
            .set_index("source")
        )
        spectra = json.loads((probe / "spectra.json").read_text())
        origin = "   /   FP16 cache" if probe != ROOT else "   /   GPU probe"
        for k in data.index:
            a = np.array(spectra[k + "_validation"])
            plt.semilogy(np.arange(len(a)) + 1, np.maximum(a / a.sum(), 1e-12), label=k)
        plt.legend()
        plt.xlabel("Component")
        plt.ylabel("Fraction of variance")
        save("04_spectrum", "Validation feature spectra" + origin)
        for col, fn, title in [
            ("effective_rank", "05_rank", "Entropy effective rank"),
            ("raw_accuracy", "06_access", "Cosine 5-NN accuracy"),
        ]:
            data[col].plot.barh(color="#326791")
            save(fn, title + origin)
    if (root / "cost.csv").exists():
        fig, ax = plt.subplots()
        for k, r in pd.read_csv(root / "cost.csv").set_index("mode").iterrows():
            if k in modes:
                ax.scatter(
                    r.seconds,
                    s.loc[(k, "sequential"), DICE],
                    color=colors[k],
                    label=label(k),
                )
        ax.legend()
        ax.set(xlabel="Mean seconds per sequence", ylabel="Dice")
        save("14_cost", "Sequential inference cost")


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)

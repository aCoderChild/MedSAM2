"""Generate paired validation plots without pooling protocols."""

from pathway_dependencies import OUT, ROOT, C, P, A, W, N, DICE
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, json

dest = OUT / "figures"
dest.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
    }
)
blue = "#225ea8"
teal = "#008578"
purple = "#7647a7"
gray = "#586679"


def save(fig, name):
    fig.tight_layout(pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(dest / (name + "." + ext), dpi=220, bbox_inches="tight")
    plt.close(fig)


def diagrams():
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    for i, (head, measure, task, color) in enumerate(
        [
            (
                "Anatomical content",
                "Linear and 5-NN recall",
                "Which labels can we read?",
                blue,
            ),
            ("Geometry", "ED-to-ES label transfer", "Which tokens correspond?", purple),
            (
                "Native utilization",
                "Cross-attention and replay",
                "Which pathway changes ES?",
                teal,
            ),
        ]
    ):
        x = (i + 0.5) / 3
        ax.text(x, 0.82, head, ha="center", color=color, weight="bold", size=13)
        ax.text(x, 0.58, measure, ha="center")
        ax.text(x, 0.36, task, ha="center")
        ax.plot([x - 0.14, x + 0.14], [0.72, 0.72], color=color, lw=3)
    ax.text(
        0.5,
        0.08,
        "Shared patients, token positions and ED prompts   •   Manual ES scoring   •   Patient-paired inference",
        ha="center",
        color=gray,
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    save(fig, "framework")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axis("off")
    for i, row in enumerate(
        [
            ["", "Native write", "Adapted write"],
            ["Native query", "P0   ·   neither", "P2   ·   write only"],
            ["Adapted query", "P1   ·   query only", "P3   ·   both"],
        ]
    ):
        for j, t in enumerate(row):
            if t:
                ax.text(
                    (j + 0.5) / 3,
                    0.88 - i * 0.27,
                    t,
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white" if i * j else gray,
                    bbox=dict(
                        boxstyle="round,pad=.7",
                        fc=(
                            [
                                [None, None, None],
                                [None, gray, purple],
                                [None, blue, teal],
                            ][i][j]
                            if i * j
                            else "white"
                        ),
                        ec="none",
                    ),
                )
    ax.text(
        0.5,
        0.04,
        "Fixed native history   /   ED anchor only   /   Free running      •      Interaction = P3 − P2 − P1 + P0",
        ha="center",
    )
    save(fig, "pathways")


def cached():
    path = OUT / "cached"
    spec = json.loads((path / "spectra.json").read_text())
    stages = ["FPN0", "FPN1", "FPN2", C + "_seed17", P + "_seed17", "white_control"]
    labels = ["FPN0", "FPN1", "FPN2", "M2 · 17", "M3 · 17", "Whitened"]
    colors = ["#abadaf", "#da8d30", gray, blue, purple, teal]
    fig, (ax, b) = plt.subplots(1, 2, figsize=(10, 4))
    rank = []
    for s, l, c in zip(stages, labels, colors):
        z = spec[s + "_validation"]
        lam = np.array(z["eigenvalues"])
        ax.semilogy(np.arange(1, len(lam) + 1), lam / lam.sum(), label=l, color=c)
        rank.append(z["rank"])
    ax.set(
        xlabel="Component", ylabel="Fraction of variance", title="Validation spectrum"
    )
    ax.legend(fontsize=8)
    b.barh(labels, rank, color=colors)
    b.set_title("Entropy effective rank")
    b.invert_yaxis()
    save(fig, "geometry")
    df = pd.read_csv(path / "summary.csv", index_col=0)
    sel = ["FPN0", "FPN1", "FPN2", C, P, "white_control"]
    fig, (ax, b) = plt.subplots(1, 2, figsize=(10, 4))
    for k, lab, c in zip(sel, ["FPN0", "FPN1", "FPN2", "M2", "M3", "Whitened"], colors):
        r = df.loc[k]
        ax.scatter(r.sep, 100 * r.transfer, label=lab, color=c, s=55)
    ax.legend(ncol=2, fontsize=8)
    ax.set(
        xlabel="Within minus between cosine similarity",
        ylabel="ES foreground recall (%)",
        title="Separation and ED transfer",
    )
    data = df.loc[sel, ["linear", "knn", "edge_recall", "outer_fpr"]].values * 100
    b.imshow(data, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        b.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            color="white" if v > 60 else "black",
        )
    b.set_xticks(range(4), ["Linear", "5-NN", "Edge", "Outer FPR"])
    b.set_yticks(range(6), ["FPN0", "FPN1", "FPN2", "M2", "M3", "Whitened"])
    b.set_title("ES recall and exterior errors (%)")
    save(fig, "accessibility")
    d = pd.read_csv(path / "paired.csv")
    d = d[(d.reference == "FPN2") & d.metric.isin(["linear", "knn", "transfer"])]
    fig, (ax, b) = plt.subplots(1, 2, figsize=(11, 4))
    pts = pd.read_csv(path / "patients.csv").pivot(
        index="patient_id", columns="stage", values="transfer"
    )
    delta = ((pts[C] - pts.FPN2) * 100).sort_values()
    ax.bar(range(len(delta)), delta, color=np.where(delta >= 0, blue, gray))
    ax.set(
        xlabel="Patients by paired change",
        ylabel="Recall difference (pp)",
        title="M2 minus FPN2 · ED transfer",
    )
    for i, r in enumerate(d.itertuples()):
        b.plot(np.array([r.ci95_low, r.ci95_high]) * 100, [i, i], color=gray)
        b.scatter(100 * r.mean_difference, i, color=blue)
    b.set_yticks(
        range(len(d)),
        [r.target.split("_")[0] + " · " + r.metric for r in d.itertuples()],
    )
    b.axvline(0, ls=":", color="black")
    b.set_title("Change from FPN2 · 95% intervals")
    b.set_xlabel("Recall difference (pp)")
    save(fig, "paired")


def native():
    if not (OUT / "retrieval.csv").exists():
        return
    t = pd.read_csv(OUT / "retrieval.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for i, name in enumerate([N, C + "_seed17"]):
        d = t[t.run == name]
        z = (
            d[d.object_id == d.query_class]
            .groupby("query_class")[["ed0", "ed1", "ed2", "ed3"]]
            .mean()
        )
        ax = axes[0, i]
        im = ax.imshow(z, cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(4), ["BG", "LV", "Myo", "LA"])
        ax.set_yticks(range(3), ["LV", "Myo", "LA"])
        ax.set_title(name + " · ED mass")
        fig.colorbar(im, ax=ax)
        maps = np.load(OUT / "downloads/17/phase_iii3" / name / "ed_attention.npy")
        ax = axes[1, i]
        im = ax.imshow(maps[:, 1].mean(0), cmap="magma")
        fig.colorbar(im, ax=ax)
        ax.set_title("ED keys · myocardial object")
    save(fig, "attention")


if __name__ == "__main__":
    diagrams()
    cached()
    native()

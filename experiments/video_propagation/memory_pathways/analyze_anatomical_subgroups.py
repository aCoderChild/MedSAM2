"""Exploratory matched-seed, paired ES class and boundary comparisons."""

from pathway_dependencies import OUT, C, P, FG
from analyze_adapter_grid import estimate
import pandas as pd
from plot_pathway_results import plt, save, blue, purple


def compare():
    path = OUT / "cached"
    d = pd.read_csv(path / "class_view.csv")
    es = pd.read_csv(path / "token_metrics.csv").query("phase==1 and edge")
    records = []
    for part, frame in [("all", d), ("boundary", es)]:
        for c in range(4):
            metric = "knn" if c else "pred_fg"
            z = frame[frame.y == c].pivot(
                index=["patient_id", "view"], columns="stage", values=metric
            )
            for m in (C, P):
                delta = (z[m + "_seed17"] + z[m + "_seed29"]) / 2 - z.FPN2
                for view in ("both", "2CH", "4CH"):
                    if view == "both":
                        x = delta.unstack().mean(axis=1, skipna=False)
                    else:
                        x = delta.xs(view, level="view")
                    records.append(
                        dict(
                            region=part,
                            anatomy=(["background"] + FG)[c],
                            view=view,
                            mode=m,
                            **estimate(x, "background_fpr" if not c else metric),
                        )
                    )
    r = pd.DataFrame(records)
    r.to_csv(path / "subgroups.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, part in zip(axs, ["all", "boundary"]):
        ax.axvline(0, color="0.75", lw=1)
        for i, (m, color) in enumerate([(C, blue), (P, purple)]):
            for j, row in enumerate(
                r.query("region==@part and mode==@m and view=='both'").itertuples()
            ):
                y = 3 - j + 0.16 * (1 - 2 * i)
                ax.plot([100 * row.ci95_low, 100 * row.ci95_high], [y, y], color=color)
                ax.scatter(
                    100 * row.mean_difference,
                    y,
                    color=color,
                    label=m[:2] if j == 0 else None,
                )
        ax.set_yticks(
            range(4), ["LA recall", "Myo recall", "LV recall", "BG false positives"]
        )
        ax.set_title("All pure sites" if part == "all" else "Boundary sites")
        ax.set_xlabel("5-NN change from FPN2 (pp)")
    axs[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.1))
    save(fig, "class_boundary")


if __name__ == "__main__":
    compare()

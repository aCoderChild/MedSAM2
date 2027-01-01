"""Exploratory patient contrasts on validation only."""

import pandas as pd
import numpy as np
import json
from scipy.stats import spearmanr
from pathway_dependencies import OUT, ROOT, C, P, N, A, W, FG, DICE
from experiments.common.patient_statistics import estimate, average_seeds


def token_summary(d):
    es = d[d.phase == 1].copy()
    metrics = ["linear", "knn", "transfer", "within", "between", "norm", "pred_fg"]
    es["sep"] = es.within - es.between
    metrics.append("sep")
    for k in metrics:
        es[k] = es[k] * es["count"]

    def avg(df):
        agg = df.groupby(["stage", "patient_id", "view", "y"])[metrics + ["count"]].sum(
            min_count=1
        )
        return agg[metrics].div(agg["count"], axis=0)

    by = avg(es)
    fg = by[by.index.get_level_values("y") > 0].groupby(level=[0, 1, 2]).mean()
    fg["outer_fpr"] = (
        avg(es[es.edge & (es.y == 0)]).reset_index(level="y", drop=True).pred_fg
    )
    fg["edge_recall"] = (
        avg(es[es.edge & (es.y > 0)]).groupby(level=[0, 1, 2]).knn.mean()
    )
    return fg, by


def patient(x):
    g = x.groupby(level="patient_id")
    return g.mean().where(g.count() == 2)


def cached():
    path = OUT / "cached"
    d = pd.read_csv(path / "token_metrics.csv")
    fg, by = token_summary(d)
    by.to_csv(path / "class_view.csv")
    fg.groupby(level=[0, 2]).mean().to_csv(path / "view.csv")
    groups = {
        k: patient(fg.loc[k])
        for k in fg.index.levels[0]
        if k in fg.index.get_level_values(0)
    }
    for name in [C, P]:
        groups[name] = (groups[name + "_seed17"] + groups[name + "_seed29"]) / 2
    pd.concat(groups, names=["stage"]).to_csv(path / "patients.csv")
    pd.DataFrame({k: v.mean() for k, v in groups.items()}).T.to_csv(
        path / "summary.csv"
    )
    results = []
    for name, ref in [
        ("FPN2", "FPN1"),
        ("FPN2", "FPN0"),
        ("white_control", "FPN2"),
        ("projected", "FPN1"),
        ("repeated", "projected"),
        (C, "FPN2"),
        (P, "FPN2"),
        (C, P),
    ]:
        diff = groups[name] - groups[ref]
        diff["transfer_minus_linear"] = diff.transfer - diff.linear
        for k in diff:
            results.append(dict(target=name, reference=ref, **estimate(diff[k], k)))
    pd.DataFrame(results).to_csv(path / "paired.csv", index=False)


def factorial(d):
    idx = ["seed", "patient_id", "view", "scheme", "cell"]
    if (
        d.duplicated(idx).any()
        or len(d) != 3600
        or set(d.seed) != {17, 29, 41}
        or set(d.scheme) != {"free", "fixed", "anchor"}
        or set(d.cell) != {0, 1, 2, 3}
    ):
        raise ValueError("Incomplete factorial")
    cols = [
        "patient_id",
        "view",
        "frame_policy",
        "frame_ids",
        "frame_sha256",
        "n_frames",
    ]
    manifest = pd.read_csv(ROOT / "configurations/evaluation_frames.csv").query(
        "protocol=='sequential'"
    )
    if len(d.merge(manifest[cols], on=cols, validate="many_to_one")) != len(d):
        raise ValueError("Timeline mismatch")
    metrics = [
        DICE,
        *[f"{c}_dice" for c in FG + ["lv_epi"]],
        "hard_background_fpr",
        "foreground_macro_nsd",
        "foreground_macro_boundary_f1",
    ]
    for m in ("nsd", "boundary_f1"):
        d["foreground_macro_" + m] = d[[k + "_" + m for k in FG]].mean(
            axis=1, skipna=False
        )
    assert np.isfinite(d[metrics]).all().all()
    d.groupby(["scheme", "seed", "cell"])[metrics].mean().to_csv(
        OUT / "seed_pathways.csv"
    )
    rows = []
    assoc = []
    for view in ("both", "2CH", "4CH"):
        v = d if view == "both" else d[d.view == view]
        mat = v.groupby(["scheme", "cell", "patient_id"])[
            metrics + ["deformation"]
        ].mean()
        for mode in ["fixed", "free", "anchor"]:
            x = [mat.loc[mode, i] for i in range(4)]
            shifts = dict(
                query=x[1] - x[0],
                write=x[2] - x[0],
                joint=x[3] - x[0],
                interaction=x[3] - x[2] - x[1] + x[0],
                query_mean=(x[1] + x[3] - x[0] - x[2]) / 2,
                write_mean=(x[2] + x[3] - x[0] - x[1]) / 2,
            )
            if mode == "fixed":
                for i in range(4):
                    shifts["sequence_minus_anchor_P" + str(i)] = (
                        x[i] - mat.loc["anchor", i]
                    )
            for label, delta in shifts.items():
                for metric in metrics:
                    rows.append(
                        dict(
                            view=view,
                            mode=mode,
                            contrast=label,
                            **estimate(delta[metric], metric),
                        )
                    )
                for cov in ["deformation", DICE, "foreground_macro_boundary_f1"]:
                    rho, p = (
                        spearmanr(x[0][cov], delta[DICE])
                        if delta[DICE].nunique() > 1 and x[0][cov].nunique() > 1
                        else (np.nan, np.nan)
                    )
                    assoc.append(
                        dict(
                            view=view,
                            mode=mode,
                            contrast=label,
                            covariate=cov,
                            rho=rho,
                            p=p,
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(assoc)


def final():
    paths = OUT / "downloads"
    allpaths = []
    allatt = []
    allcontent = []
    for seed in (17, 29, 41):
        for mode in ([N] if seed == 17 else []) + [C, P, A, W]:
            name = mode if mode == N else f"{mode}_seed{seed}"
            folder = paths / str(seed) / "phase_iii3" / name
            assert json.loads((folder / "complete.json").read_text())["name"] == name
            if mode == C:
                allpaths.extend(pd.read_csv(f) for f in folder.glob("path_*.csv"))
            for location in (folder, folder / "es_reads"):
                fg, by = token_summary(pd.read_csv(location / "token_metrics.csv"))
                by.to_csv(location / "class_view.csv")
                allcontent.append(fg.reset_index().assign(run=name))
            t = pd.read_csv(folder / "attention.csv")
            assert t.max_err.max() < 0.005
            allatt.append(t.assign(run=name))
    d = pd.concat(allpaths, ignore_index=True)
    contrasts, assoc = factorial(d)
    contrasts.to_csv(OUT / "factorial.csv", index=False)
    assoc.to_csv(OUT / "associations.csv", index=False)
    att = pd.concat(allatt, ignore_index=True)
    att.groupby(["run", "layer", "lag"]).frame_mass.mean().to_csv(OUT / "lag.csv")
    ed = att.query("memory_frame==0").copy()
    ed.groupby(["run", "layer", "object_id", "query_class", "boundary"])[
        ["ed0", "ed1", "ed2", "ed3", "correct", "entropy", "pointer_mass", "coverage"]
    ].mean().to_csv(OUT / "retrieval.csv")
    for tab, metrics, keys, file in [
        (
            pd.concat(allcontent),
            ["linear", "knn", "transfer", "outer_fpr", "edge_recall", "sep"],
            ["stage"],
            "native_probe",
        ),
        (
            ed.query("query_class==object_id"),
            ["correct", "ed0", "entropy", "coverage", "pointer_mass"],
            ["layer", "object_id"],
            "attention",
        ),
    ]:
        table = (
            tab.groupby([*keys, "run", "patient_id", "view"])[metrics]
            .mean()
            .reset_index()
        )
        results = []
        for group, sub in table.groupby(keys):
            group = group if isinstance(group, tuple) else (group,)
            s = {
                k: patient(v.set_index(["patient_id", "view"])[metrics])
                for k, v in sub.groupby("run")
            }
            if N not in s:
                continue
            for mode in [C, P, A, W]:
                diff = (
                    average_seeds(s, [mode + "_seed" + str(i) for i in (17, 29, 41)])
                    - s[N]
                )
                for metric in metrics:
                    if diff[metric].count() > 1:
                        results.append(
                            dict(
                                **dict(zip(keys, group)),
                                mode=mode,
                                **estimate(diff[metric], metric),
                            )
                        )
        pd.DataFrame(results).to_csv(OUT / (file + "_paired.csv"), index=False)


if __name__ == "__main__":
    import sys

    if "--full" in sys.argv:
        final()
    else:
        cached()

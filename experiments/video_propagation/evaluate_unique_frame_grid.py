"""Kaggle GPU only. Re-evaluate every model on unique time points."""

import io
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from PIL import Image
import probe_feature_geometry as probe
from analyze_adapter_grid import N, C, P, A, W, FG, BLOCKS
from experiments.common.metrics import metrics, prepare_gt, decode_objects
from feature_adapters import build_adapter
from scipy import ndimage
from evaluate_sequential_propagation import load_rows


from select_propagation_frames import select


def ordered(rows, ed, es):
    return select(rows, ed, es, "sequential")[0]


def mask(r):
    return np.array(Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L"))


def score(pred, es):
    y = mask(es)
    spacing = es["spacing_y"], es["spacing_x"]
    result = metrics(pred, y, spacing, prepared=prepare_gt(y, spacing))
    for i, name in enumerate(FG + ["lv_epi"], 1):
        a, b = (np.isin(x, [1, 2]) if i == 4 else x == i for x in (pred, y))
        tp = (a & b).sum()
        result[name + "_precision"] = tp / a.sum() if a.any() else float(not b.any())
        result[name + "_recall"] = tp / b.sum() if b.any() else float(not a.any())
    return result


@torch.inference_mode()
def infer(model, images, conditioning, diagnostics=None):
    with tempfile.TemporaryDirectory() as td:
        for j, data in enumerate(images):
            Image.open(io.BytesIO(data)).convert("RGB").save(Path(td) / f"{j:05d}.jpg")
        torch.cuda.synchronize()
        start = time.perf_counter()
        state = model.init_state(
            td, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        for cls in (1, 2, 3):
            model.add_new_mask(state, 0, cls, conditioning == cls)
        previous = None
        seen = []
        for fi, ids, logits in model.propagate_in_video(
            state, start_frame_idx=0, max_frame_num_to_track=len(images)
        ):
            seen.append(fi)
            assert list(ids) == [1, 2, 3]
            if diagnostics is not None:
                binary = logits[:, 0] > 0
                if previous is not None:
                    diagnostics.append(
                        (
                            (previous ^ binary).sum((1, 2))
                            / (previous | binary).sum((1, 2)).clamp_min(1)
                        )
                    )
                previous = binary
        assert seen == list(range(len(images)))
        z = logits[:, 0].float()
        pred = decode_objects(z)
        torch.cuda.synchronize()
        return pred, time.perf_counter() - start, z


def diagnostic(model, seqs, name, out):
    # Only retain the last batched forward. Every object has the same token indices.
    cache = {}

    def att(module, args, kwargs, x):
        cache["query"] = kwargs["curr"][-1].transpose(0, 1)
        cache["conditioned"] = x.transpose(0, 1)

    def mem(module, args, x):
        cache["memory"] = x["vision_features"].flatten(2).transpose(1, 2)

    def raw(module, args, x):
        cache["raw"] = x["backbone_fpn"][-1].flatten(2).transpose(1, 2)

    hooks = [
        model.image_encoder.register_forward_hook(raw),
        model.memory_attention.register_forward_hook(att, with_kwargs=True),
        model.memory_encoder.register_forward_hook(mem),
    ]
    banks = defaultdict(list)
    summary = []
    try:
        for split, items in seqs.items():
            for key, rows, ed, es in items:
                cache.clear()
                changes = []
                pred, _, logits = infer(model, ordered(rows, ed, es), mask(ed), changes)
                y = mask(es)
                for j in range(3):
                    target = y == j + 1
                    obj = np.array(
                        Image.fromarray(target.astype("uint8")).resize(
                            (32, 32), Image.Resampling.NEAREST
                        )
                    ).astype(bool)
                    boundary = ndimage.binary_dilation(obj) ^ ndimage.binary_erosion(
                        obj
                    )
                    banks[split, j, "target"].append(torch.from_numpy(obj.flatten()))
                    banks[split, j, "boundary"].append(
                        torch.from_numpy(boundary.flatten())
                    )
                    for stage in ["raw", "query", "conditioned", "memory"]:
                        a = cache[stage]
                        assert a.shape[:2] == ((1 if stage == "raw" else 3), 1024)
                        banks[split, j, stage].append(
                            a[0 if stage == "raw" else j].float().cpu()
                        )
                    if split == "validation":
                        p = logits[j].sigmoid().cpu().numpy()
                        summary.append(
                            dict(
                                run=name,
                                patient_id=key[0],
                                view=key[1],
                                object=FG[j],
                                confidence=np.maximum(p, 1 - p).mean(),
                                brier=np.mean((p - target) ** 2),
                                mean_mask_change=float(
                                    torch.stack(changes)[:, j].mean()
                                ),
                            )
                        )
    finally:
        for h in hooks:
            h.remove()
    pd.DataFrame(summary).to_csv(out / (name + "_stability.csv"), index=False)
    banks = {k: torch.cat(v) for k, v in banks.items()}
    results = []
    for j in range(3):
        for stage in ["raw", "query", "conditioned", "memory"]:
            x, z = [banks[s, j, stage] for s in ("train", "validation")]
            y, t = [banks[s, j, "target"].long() for s in ("train", "validation")]
            boundary = banks["validation", j, "boundary"]
            a = torch.nn.functional.normalize(x).cuda()
            pred = torch.cat(
                [
                    y[(b @ a.T).topk(5).indices.cpu()].mode(1).values
                    for b in torch.nn.functional.normalize(z).cuda().split(256)
                ]
            )
            lam = probe.axes(z)[1]
            p = lam / lam.sum()
            results.append(
                dict(
                    run=name,
                    stage=stage,
                    object=FG[j],
                    effective_rank=float(torch.exp(-torch.special.xlogy(p, p).sum())),
                    boundary_accuracy=float(
                        (pred[boundary] == t[boundary]).float().mean()
                    ),
                    recall=float(pred[t == 1].float().mean()),
                    fpr=float(pred[t == 0].float().mean()),
                    similarity_raw=(
                        float(
                            torch.cosine_similarity(
                                z, banks["validation", j, "raw"]
                            ).mean()
                        )
                        if stage != "memory"
                        else None
                    ),
                )
            )
    pd.DataFrame(results).to_csv(out / (name + "_mechanism.csv"), index=False)


def main(out):
    from memory_pathways import evaluation_resume as recovery
    from experiments.common.run_state import signature as run_signature, training_inputs

    progress = out / "eval_progress"
    progress.mkdir(exist_ok=True)
    val = probe.t.load_sequences(probe.DATA, "validation")
    assert len(val) == 100
    ends = {
        (r["patient_id"], r["view"], r["phase"]): r
        for r in load_rows("data/CAMUS/ed_es")
        if r["gt_manual"]
    }
    assert len(ends) == 200
    train = probe.t.load_sequences(probe.DATA, "train")[:10]
    assert not {k[0] for k, *_ in train} & {k[0] for k, *_ in val}
    # Bind replay to cine pixels and the separately stored manual endpoint masks and spacing.
    endpoints = [
        (key, [ends[(*key, phase)] for phase in ("ED", "ES")], ed, es)
        for key, _, ed, es in val
    ]
    inputs = run_signature(
        training_inputs(probe.CONFIG, val),
        training_inputs(probe.CONFIG, endpoints),
        [
            (row["spacing_y"], row["spacing_x"])
            for _, rows, _, _ in endpoints
            for row in rows
        ],
    )
    model = probe.predictor("cuda")
    records = []
    resources = []
    runs = [N, "M1_identity"] + [
        f"{m}_seed{s}" for m in [C, P, A, W] for s in (17, 29, 41)
    ]
    for name in runs:
        mode, _, seed = name.partition("_seed")
        adapter = None if mode == N else build_adapter(mode)
        if seed:
            files = [
                f
                for base in [Path("verified"), Path("/kaggle/input")]
                for f in base.glob("**/checkpoints/" + name + "/last.pt")
            ]
            assert len(files) == 1, (name, files)
            state = torch.load(files[0], weights_only=True, map_location="cpu")
            assert (
                state["checkpoint_sha256"] == probe.SHA
                and state["mode"] == mode
                and state["seed"] == int(seed)
            )
            adapter.load_state_dict(state["adapter"])
            assert all(torch.isfinite(x).all() for x in adapter.state_dict().values())
        model.set_query_adapter(None if adapter is None else adapter.cuda().eval())
        signature = run_signature(recovery.fingerprint(model), inputs)
        for protocol in BLOCKS:
            block = progress / f"{name}_{protocol}.json"
            saved = recovery.load(
                block, signature, [tuple(x[0]) for x in val], name, protocol
            )
            if saved:
                records.extend(saved[0])
                resources.append(saved[1])
                continue
            torch.cuda.reset_peak_memory_stats()
            times = []
            frames = 0
            for idx, (key, rows, ed, es) in enumerate(val):
                ed, es = [ends[(*key, phase)] for phase in ["ED", "ES"]]
                images, identity = select(rows, ed, es, protocol)
                pred, elapsed, logits = infer(model, images, mask(ed))
                del logits
                times.append(elapsed)
                frames += len(images)
                records.append(
                    dict(
                        adapter_mode=name,
                        protocol=protocol,
                        patient_id=key[0],
                        view=key[1],
                        **identity,
                        **score(pred, es),
                    )
                )
                if (
                    protocol == "sequential"
                    and idx in (0, 25, 50, 75)
                    and seed in ("", "17")
                ):
                    dest = out / "qualitative"
                    dest.mkdir(exist_ok=True)
                    Image.fromarray((pred == 2).astype("uint8") * 255).save(
                        dest / f"{idx}_{name}.png"
                    )
            resources.append(
                dict(
                    run=name,
                    mode=mode,
                    protocol=protocol,
                    seconds=np.mean(times),
                    fps=frames / sum(times),
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    params=(
                        0
                        if adapter is None
                        else sum(p.numel() for p in adapter.parameters())
                    ),
                )
            )
            recovery.store(block, signature, records[-len(val) :], resources[-1])
            pd.DataFrame(records).to_csv(out / "evaluation.csv", index=False)
            pd.DataFrame(resources).to_csv(out / "resource_metrics.csv", index=False)
            print(resources[-1], flush=True)
        done = progress / f"{name}.done"
        if (name == N or seed == "17") and not done.exists():
            diagnostic(model, dict(train=train, validation=val[:10]), name, out)
            done.touch()
    pd.DataFrame(records).to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(resources).to_csv(out / "resource_metrics.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

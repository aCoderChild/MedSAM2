"""Private GPU worker. Output only reduced diagnostics and prediction scores."""

from pathway_dependencies import base, N, C, P, A, W, adapter
import torch
import json
import sys
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from select_propagation_frames import select
from experiments.common.run_state import signature, training_inputs
from experiments.common.feature_cache import digest
from experiments.common.metrics import foreground_macro_dice
from evaluate_unique_frame_grid import score, mask
from instrument_memory_pathways import Trace, propagate
from probe_anatomical_content import probes, grid


def attention(trace, tags):
    ed, pure, _ = tags[0]
    es, valid, edge = tags[1]
    idx = trace.indices[:32]
    for layer, w in enumerate(trace.weights):
        for j, weights in enumerate(w):
            spatial = weights[:, : 1024 * len(trace.times)].reshape(len(idx), -1, 1024)
            anchor = spatial[:, 0]
            mass = torch.stack(
                [anchor[:, pure & (ed == c)].sum(1) for c in range(4)], 1
            )
            entropy = -torch.special.xlogy(weights, weights).sum(1)
            for c in range(4):
                for boundary in [False, True]:
                    ok = valid[idx] & (es[idx] == c) & (edge[idx] == boundary)
                    if not ok.any():
                        continue
                    m = mass[ok].mean(0)
                    t = spatial[ok].sum(-1).mean(0)
                    q = anchor[ok].sum(0)
                    q = q / q.sum().clamp_min(1e-20)
                    for time, part in zip(trace.times, t):
                        yield dict(
                            layer=layer,
                            object_id=j + 1,
                            query_class=c,
                            boundary=boundary,
                            n=int(ok.sum()),
                            lag=trace.last - time,
                            memory_frame=time,
                            frame_mass=float(part),
                            pointer_tokens=trace.pointers,
                            pointer_mass=float(1 - t.sum()),
                            entropy=float(entropy[ok].mean()),
                            coverage=float(
                                (-torch.special.xlogy(q, q).sum()).exp() / 1024
                            ),
                            **{f"ed{k}": float(v) for k, v in enumerate(m)},
                            correct=float(m[c]),
                            unclassified=float(t[0] - m.sum()),
                            max_err=trace.errors[layer],
                        )


def summarize(trace, ed, es):
    tags = [grid(ed), grid(es)]
    pair = []
    for i, features in enumerate(trace.samples):
        flat = {}
        for key, x in features.items():
            if key in ("read_in", "read_out"):
                continue
            if key == "encoded":
                for j in range(3):
                    flat[key + str(j + 1)] = x[j]
            else:
                flat[key] = x[0]
        if "adapted" not in flat:
            flat["adapted"] = flat["fpn2"]
            flat["input"] = flat["fpn2"]
        pair.append((tuple(y[trace.indices] for y in tags[i]), flat))
    # No ED memory read. Keep ES-only banks separate.
    reads = {
        k + str(j + 1): trace.samples[1][k][j]
        for k in ("read_in", "read_out")
        for j in range(3)
    }
    return pair, reads, tags


def outcomes(model, images, ed, es, a):
    results = propagate(model, images, ed, a, False, replay=True)
    for q, w in [(1, 0), (0, 1), (1, 1)]:
        results.update(propagate(model, images, ed, a, q, w))
    y = mask(es)
    for (scheme, cell), pred in results.items():
        row = score(pred, es)
        row["foreground_macro_dice"] = foreground_macro_dice(row)
        row["deformation"] = 1 - 2 * ((ed == y) & (y > 0)).sum() / (
            (ed > 0).sum() + (y > 0).sum()
        )
        yield dict(scheme=scheme, cell=cell, **row)


def save(df, file):
    temp = file.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(file)


def main(out, seed):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = base.predictor("cuda")
    idx = torch.randperm(1024, generator=torch.Generator().manual_seed(33))[:128]
    sequences = {
        s: base.t.load_sequences(base.DATA, s)[:n]
        for s, n in [("train", 40), ("validation", 100)]
    }
    assert not {k[0] for k, *_ in sequences["train"]} & {
        k[0] for k, *_ in sequences["validation"]
    }
    out.mkdir(exist_ok=True, parents=True)
    (out / "environment.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
            )
        )
    )
    inputs = [training_inputs(base.CONFIG, rows) for rows in sequences.values()]
    for mode in ([N] if seed == 17 else []) + [C, P, A, W]:
        name = N if mode == N else f"{mode}_seed{seed}"
        target = out / name
        target.mkdir(exist_ok=True)
        a = adapter(name, "cuda")
        weights = hashlib.sha256()
        if a is not None:
            for tensor in a.state_dict().values():
                weights.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        key = signature(
            "unique_ed_es_v1",
            name,
            seed,
            idx.tolist(),
            inputs,
            base.SHA,
            weights.hexdigest(),
        )
        info = target / "inputs.json"
        marker = target / "complete.json"
        if info.exists():
            if json.loads(info.read_text())["signature"] != key:
                raise ValueError(f"Incompatible intervention inputs in {target}")
        elif any(target.iterdir()):
            raise ValueError(f"Use the original worker for legacy results in {target}")
        else:
            info.write_text(json.dumps(dict(signature=key)))
        if marker.exists():
            saved = json.loads(marker.read_text())
            if (
                saved["signature"] != key
                or not saved["files"]
                or any(digest(target / f) != sha for f, sha in saved["files"].items())
            ):
                raise ValueError(f"Invalid intervention outputs in {target}")
            continue
        bank = {}
        reads = {}
        att = []
        for split, seqs in sequences.items():
            for num, ((pid, v), rows, ed, es) in enumerate(seqs):
                images, meta = select(rows, ed, es, "sequential")
                tr = Trace(len(images) - 1, idx, split == "validation")
                cond = mask(ed)
                propagate(model, images, cond, a, trace=tr)
                pair, read, tags = summarize(tr, cond, mask(es))
                bank[split, pid, v] = pair
                reads[split, pid, v] = [(pair[1][0], read)]
                if split == "validation":
                    att.extend(
                        dict(patient_id=pid, view=v, **r) for r in attention(tr, tags)
                    )
                    if num == 0:
                        maps = torch.stack(
                            [
                                x[:, :, :1024].mean(1).reshape(3, 32, 32)
                                for x in tr.weights
                            ]
                        )
                        np.save(target / "ed_attention.npy", maps.numpy())
                    if mode == C:
                        path = target / f"path_{pid}_{v}.csv"
                        if not path.exists():
                            save(
                                pd.DataFrame(
                                    [
                                        dict(
                                            patient_id=pid,
                                            view=v,
                                            seed=seed,
                                            **meta,
                                            **r,
                                        )
                                        for r in outcomes(model, images, cond, es, a)
                                    ]
                                ),
                                path,
                            )
                if num % 10 == 0:
                    print(name, split, num, flush=True)
        probes(bank, target, "cuda")
        probes(reads, target / "es_reads", "cuda", reads_only=True)
        save(pd.DataFrame(att), target / "attention.csv")
        files = {
            str(f.relative_to(target)): digest(f)
            for f in target.rglob("*")
            if f.is_file() and f.suffix != ".tmp"
        }
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    name=name,
                    validation=100,
                    train=40,
                    indices=idx.tolist(),
                    signature=key,
                    files=files,
                )
            )
        )
        tmp.replace(marker)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))

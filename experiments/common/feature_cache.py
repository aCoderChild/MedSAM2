"""Frozen image maps and a small, versioned NPY manifest for endpoint studies."""

from pathlib import Path
import hashlib
import json
import numpy as np
import torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_digest(config):
    p = Path(config)
    if not p.exists():
        p = Path(__file__).resolve().parents[2] / "sam2" / p
    return digest(p)


@torch.inference_mode()
def frozen_pyramid(model, x):
    if model.image_encoder.training or any(
        p.requires_grad for p in model.image_encoder.parameters()
    ):
        raise ValueError("Expected a frozen evaluation encoder")
    encoder = model.image_encoder
    stages = encoder.trunk(x)
    maps, _ = encoder.neck(stages)
    return stages, maps[: -encoder.scalp] if encoder.scalp else maps


@torch.inference_mode()
def decoder_maps(model, fpn, adapter=None):
    decoder = model.sam_mask_decoder
    fine = decoder.conv_s1(fpn[1])
    maps = dict(
        high_res_s0=decoder.conv_s0(fpn[0]), high_res_s1=fine, image_embedding=fpn[-1]
    )
    if adapter is not None:
        source = fpn[1] if adapter.mode == "M3a_pre" else fine
        maps["adapted"] = adapter(source, fpn[-1])
    return maps


def input_digest(rows):
    h = hashlib.sha256()
    for row in rows:
        for key in ("image", "mask"):
            blob = (row.get(key) or {}).get("bytes") or b""
            h.update(len(blob).to_bytes(8, "big"))
            h.update(blob)
    return h.hexdigest()


def manifest(cfg, rows, shapes):
    return dict(
        schema=2,
        checkpoint=str(cfg["checkpoint"]),
        checkpoint_sha256=digest(cfg["checkpoint"]),
        dataset_revision=cfg.get("dataset_revision", "local-content-hash"),
        input_sha256=input_digest(rows),
        config=cfg["sam2_config"],
        config_sha256=config_digest(cfg["sam2_config"]),
        resolution=int(cfg.get("input_resolution", 512)),
        n=len(rows),
        rows=[
            [r[k] for k in ("split", "patient_id", "view", "phase", "frame_index")]
            for r in rows
        ],
        shapes={k: list(v) for k, v in shapes.items()},
        dtypes={k: "uint8" if k == "labels512" else "float16" for k in shapes},
    )


def array_valid(path, shape, dtype):
    try:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        return (
            list(data.shape) == list(shape)
            and data.dtype == np.dtype(dtype)
            and path.stat().st_size == data.offset + data.nbytes
        )
    except (ValueError, EOFError, OSError, OverflowError, TypeError, AttributeError):
        return False


def validate_cache(cache_dir, metadata, filename="cache_metadata.json"):
    try:
        old = json.loads((cache_dir / filename).read_text())
        if (
            not isinstance(old, dict)
            or old.get("complete") is not True
            or not metadata.get("shapes")
        ):
            return False
        if any(k not in old or old[k] != v for k, v in metadata.items()):
            return False
        if metadata.get("schema") == 2 and not old.get("encoder_sha256"):
            return False
        return all(
            array_valid(
                cache_dir / f"{name}.npy",
                shape,
                metadata.get("dtypes", {}).get(name, metadata.get("precision")),
            )
            for name, shape in metadata["shapes"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_metadata(cache_dir, metadata, filename="cache_metadata.json"):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(metadata, complete=True), indent=2))
    tmp.replace(path)


def pooled_manifest(cfg, rows):
    shapes = {k: (len(rows), 256, 32, 32) for k in ("fpn0", "fpn1", "fpn2")}
    shapes["labels512"] = (len(rows), 512, 512)
    expected = manifest(cfg, rows, shapes)
    if expected["resolution"] != 512:
        raise ValueError("Expected 512px inputs")
    expected.update(grid=32, dtype="float16", manual_only=True)
    return expected


def require_pooled_cache(cache, cfg, rows):
    if not validate_cache(cache, pooled_manifest(cfg, rows), "metadata.json"):
        raise ValueError(
            "Incomplete or incompatible pooled cache. Keep legacy caches separate."
        )

"""Instance-local instrumentation for the 512 predictor in evaluation mode."""

import math
import tempfile
import io
from pathlib import Path
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from PIL import Image
from pathway_dependencies import base as base  # Set up the repository import path.
from sam2.modeling.sam.transformer import apply_rotary_enc


def reconstruct(layer, kw, indices):
    assert not layer.training
    q, k, v = [
        layer._separate_heads(getattr(layer, c + "_proj")(kw[c]), layer.num_heads)
        for c in "qkv"
    ]
    n = k.size(2) - kw.get("num_k_exclude_rope", 0)
    q, key = apply_rotary_enc(
        q, k[:, :, :n], freqs_cis=layer.freqs_cis, repeat_freqs_k=layer.rope_k_repeat
    )
    k = torch.cat((key, k[:, :, n:]), 2)
    w = (
        (q[:, :, indices].float() @ k.float().transpose(-1, -2)) / math.sqrt(q.size(-1))
    ).softmax(-1)
    y = layer.out_proj(layer._recombine_heads((w @ v.float()).to(v.dtype)))
    return y, w


@contextmanager
def instrument(model, a, query, write, trace=None, alternate=None):
    # alternate builds a second memory bank during P0 using exactly its masks and scores.
    previous = model.query_adapter
    overrides = {
        k: vars(model)[k]
        for k in ("_apply_query_adapter", "_encode_new_memory")
        if k in vars(model)
    }
    apply = model._apply_query_adapter
    encode = model._encode_new_memory
    hooks = []

    def adapt(current_vision_feats, feat_sizes):
        return (
            apply(current_vision_feats, feat_sizes) if query else current_vision_feats
        )

    def memory(**kw):
        if write or alternate is not None:
            changed = apply(kw["current_vision_feats"], kw["feat_sizes"])
            alt = encode(**dict(kw, current_vision_feats=changed))
            if write:
                return alt
            alternate.append(alt[0].to(torch.bfloat16).cpu())
        return encode(**kw)

    model.set_query_adapter(a)
    model._apply_query_adapter = adapt
    model._encode_new_memory = memory
    try:
        if trace:
            trace.install(model, a, hooks)
        yield
    finally:
        for h in hooks:
            h.remove()
        del model._apply_query_adapter, model._encode_new_memory
        for key, value in overrides.items():
            setattr(model, key, value)
        model.set_query_adapter(previous)


from experiments.common.metrics import decode_objects as decode


def history(state, es, alternate=None, anchor=False):
    hist = {
        k: {i: dict(v) for i, v in bank.items() if i < es and (not anchor or i == 0)}
        for k, bank in state["output_dict"].items()
    }
    assert list(hist["cond_frame_outputs"]) == [0]
    if alternate is not None:
        assert len(alternate) == es + 1
        for bank in hist.values():
            for i, v in bank.items():
                v["maskmem_features"] = alternate[i]
    return hist


def read(model, state, hist, es):
    _, masks = model._run_single_frame_inference(
        inference_state=state,
        output_dict=hist,
        frame_idx=es,
        batch_size=3,
        is_init_cond_frame=False,
        point_inputs=None,
        mask_inputs=None,
        reverse=False,
        run_mem_encoder=False,
    )
    return model._get_orig_video_res_output(state, masks)[1]


@torch.inference_mode()
def propagate(
    model, images, ed, a=None, query=True, write=False, trace=None, replay=False
):
    # Only ED labels cross this interface.
    aux = [] if replay else None
    assert not replay or (not query and not write and a is not None)
    with tempfile.TemporaryDirectory() as td:
        for j, b in enumerate(images):
            Image.open(io.BytesIO(b)).convert("RGB").save(Path(td) / f"{j:05d}.jpg")
        es = len(images) - 1
        with instrument(model, a, query, write, trace, aux):
            state = model.init_state(
                td, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            for c in (1, 2, 3):
                model.add_new_mask(state, 0, c, ed == c)
            seen = []
            for i, ids, z in model.propagate_in_video(
                state, start_frame_idx=0, max_frame_num_to_track=es + 1
            ):
                assert list(ids) == [1, 2, 3]
                seen.append(i)
                if trace:
                    trace.frame(i, state)
            assert seen == list(range(es + 1))
            main = decode(z)
        results = {("free", int(query) + 2 * int(write)): main}
        if replay:
            for w in (0, 1):
                for anchor in (False, True):
                    hist = history(state, es, aux if w else None, anchor)
                    for q in (0, 1):
                        with instrument(model, a, q, False):
                            r = read(model, state, hist, es)
                            if not (w or q or anchor):
                                torch.testing.assert_close(r, z, rtol=1e-4, atol=1e-4)
                            results["anchor" if anchor else "fixed", q + 2 * w] = (
                                decode(r)
                            )
        return results


class Trace:
    def __init__(self, last, indices, attention=True):
        self.last = last
        self.indices = indices
        self.attention = attention
        self.samples = []
        self.maps = {}
        self.weights = []
        self.errors = []
        self.writes = 0

    def install(self, m, a, hooks):
        def raw(mod, args, out):
            for j, x in enumerate(out["backbone_fpn"]):
                self.maps["fpn" + str(j)] = F.adaptive_avg_pool2d(x, (32, 32))

        def norm(mod, args):
            self.maps["input"] = args[0]

        def branch(mod, args, out):
            self.maps["residual"] = out - args[1]
            self.maps["adapted"] = out

        def encode(mod, args, out):
            self.writes += 1
            self.maps["encoded"] = out["vision_features"].clone()

        def before(mod, args, kw):
            self.maps["read_in"] = (
                kw["curr"][-1].permute(1, 2, 0).reshape(3, 256, 32, 32)
            )
            if self.writes == self.last and self.attention:
                self.memory = kw["memory"].detach()
                self.pos = kw["memory_pos"].detach()
                self.pointers = kw["num_obj_ptr_tokens"]
                assert m.memory_temporal_stride_for_eval == 1
                self.times = [0] + list(
                    range(max(1, self.last - m.num_maskmem + 1), self.last)
                )
                assert len(self.memory) == len(self.times) * 1024 + self.pointers

        def after(mod, args, kw, out):
            self.maps["read_out"] = out.permute(1, 2, 0).reshape(3, 256, 32, 32)

        def cross(mod, args, kw, out):
            if self.writes != self.last or not self.attention:
                return
            assert kw.get("num_k_exclude_rope", 0) == self.pointers
            torch.testing.assert_close(kw["v"], self.memory.transpose(0, 1))
            torch.testing.assert_close(
                kw["k"], (self.memory + self.pos).transpose(0, 1)
            )
            idx = self.indices[:32]
            y, w = reconstruct(mod, kw, idx)
            self.errors.append(float((y - out[:, idx]).abs().max()))
            torch.testing.assert_close(y, out[:, idx], rtol=3e-4, atol=3e-4)
            self.weights.append(w.mean(1).cpu())

        # Record handles immediately so partial registration can unwind safely.
        hooks.append(m.image_encoder.register_forward_hook(raw))
        hooks.append(m.memory_encoder.register_forward_hook(encode))
        hooks.append(
            m.memory_attention.register_forward_pre_hook(before, with_kwargs=True)
        )
        hooks.append(m.memory_attention.register_forward_hook(after, with_kwargs=True))
        for layer in m.memory_attention.layers:
            hooks.append(
                layer.cross_attn_image.register_forward_hook(cross, with_kwargs=True)
            )
        if a is not None:
            hooks.append(a.norm.register_forward_pre_hook(norm))
            hooks.append(a.register_forward_hook(branch))

    def frame(self, i, state):
        assert self.writes == i + 1
        if i not in (0, self.last):
            return
        if i == self.last and self.attention:
            assert len(self.weights) == 4
            for j, t in enumerate(self.times):
                v = state["output_dict"][
                    "non_cond_frame_outputs" if t else "cond_frame_outputs"
                ][t]
                torch.testing.assert_close(
                    self.memory[j * 1024 : (j + 1) * 1024].float().cpu(),
                    v["maskmem_features"].flatten(2).permute(2, 0, 1).float().cpu(),
                )
        # The direct ED prompt bypasses attention. Never assign its features to a read stage.
        self.samples.append(
            {
                k: v.flatten(2).transpose(1, 2)[:, self.indices].float().cpu()
                for k, v in self.maps.items()
            }
        )

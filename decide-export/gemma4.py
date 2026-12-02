"""The gemma4 family of decide-export: a Gemma 4 mixture-of-experts backbone (groundhog-1) with
block-bidirectional full attention, causal sliding-window attention and a slot_lm readout.

Decide model format 3
=====================

Format 2 (decide_export.py) with the differences below. The call contract: a prefix call with
empty caches (B=1, P=0), whose present.* are the prefix's caches, then a suffix call at offset =
prefix length with those caches as past, untiled: one past serves all B rows.

fork.xml inputs that differ:
  position_ids [B,T]  RoPE positions, offset + chunk index: Gemma 4 positions are 1-D and an
                      image token takes one position like a text token
  past.L.key, past.L.value  [1,KV,P,D]  KV and D per layer (decide.json past), shared by
                                       every row: row 0 is read whatever the batch

Full-attention layers are as in format 2. A sliding-window layer (decide.json past entries
with "window": W) holds in past the P rows right before offset, P <= min(offset, W-1), so past
row j is P-j tokens before the chunk. Query i sees past row j iff P-j+i < W and P-j <= offset[b],
and chunk key i' iff i' < lengths[b], i-i' < W and (i' <= i or both are tokens of one image, a
run of image_token_id).

Outputs:
  slot_logits [B,K]  final_logit_softcapping applied, computed in f32 from the unquantised
                     slot rows of the tied embedding: slot_ids must be ids of decide.json slot_ids
  present.*          one per past.*, the chunk's own keys/values only, [B,KV,T,D], and of a
                     sliding layer only its last min(T, W-1) rows: after a P=0 call that is the
                     whole cache a later call needs, and a suffix call emits nothing past-sized
There is no lse output: it would need the full-vocabulary head on every call.

A model exported before the shared past (decide.json without "untiled_past": true) takes past
at [B,KV,P,D], tiled from the prefix's present, and its present.* hold past and chunk, a
sliding layer's trimmed to the last min(P+T, W-1) rows.

vision.xml. L = patches, I = images; both dynamic.
  pixel_values [L,Ps*Ps*3] f32  the patches of every image, image after image, each image's
                                patches row-major over its grid, a patch flattened as (y, x, c)
  image_grid   [I,2]       i64  (gh, gw) patch grid of each image, multiples of k
  image_embeds [L/k^2,H]   f32  one row per image token: each image's k x k patch blocks
                                row-major, image after image

Images (decide.json "vision", Gemma 4 preprocessing). Ps = patch_size, k =
pooling_kernel_size, n = max_soft_tokens. Resize an RGB image of h0 x w0 (resample filter,
antialiased) to h x w: f = sqrt(n*k^2*Ps^2 / (h0*w0)), h = floor(f*h0 / (k*Ps)) * k*Ps and w
likewise; if h is 0, h = k*Ps and w = min(floor(w0/h0) * k*Ps, n/k^2 * k*Ps) (and the same
with h and w swapped). Scale by rescale_factor; there is no mean/std normalization. The grid
is (h/Ps, w/Ps), at most n tokens.

Prompts. The chat template renders an image as image_token_id; replace it with
boi_token_id, image_token_id repeated gh*gw/k^2 times, eoi_token_id.

decide.json: {"format": 3, "family": "gemma4", "slot_ids": [...],
              "past": [{"name": "past.0.key", "shape": [1, KV, -1, D], "window": W}, ...],
              "hidden_size": H, "image_token_id": ..., "boi_token_id": ..., "eoi_token_id": ...,
              "weights": "bf16" or "int8",
              "untiled_past": true,
              "vision": {"processor": "gemma4", "patch_size": Ps, "pooling_kernel_size": k,
                         "max_soft_tokens": n, "resample": "bicubic", "rescale_factor": ...}}

MoE. Each layer's router (f32, unquantised) picks top_k of num_experts per token; the graph
sorts the (token, slot) pairs by expert and runs each projection of all experts as one
GroupedMatMul (opset17) over the sorted rows, then weights and sums each token's slots: a fixed
handful of nodes per layer, and only routed rows are multiplied.
"""
from __future__ import annotations

import gc
import json
import os
import tempfile
from pathlib import Path

import decide_export as de
from decide_export import fail, log, log_peak

FAMILY = "gemma4"
FORMAT = 3
FULL, SLIDING = "full_attention", "sliding_attention"
METADATA = de.METADATA + ("gemma_image.json",)
# The routers stay unquantised, as a rounding flip changes which experts run, and so do the
# slot rows the answer is read through.
UNQUANTISED = [r".*\.routers?[./].*", r".*slot_head/.*"]

TOKENIZER_PROBE = "<bos><|turn>user\nhi<turn|>"
TOKENIZER_PROBE_IDS = [2, 105, 2364, 107, 2202, 106]
# 14x20 blocks of 48 pixels: 280 tokens, the size the default budget resizes to, so no resize.
CHECK_IMAGE = {"height": 672, "width": 960, "seed": 0}


def validate(config: dict, src: Path) -> None:
    tc = config.get("text_config") or {}
    attention = config.get("baseten_modeling_overrides", {}).get("attention")
    if attention != {FULL: "block_bidirectional", SLIDING: "causal"}:
        fail(f"baseten_modeling_overrides.attention {attention!r} is not block_bidirectional/causal")
    if not tc.get("enable_moe_block"):
        fail("enable_moe_block is not set")
    if config.get("audio_config") is not None:
        fail("audio_config is not supported")
    if tc.get("hidden_size_per_layer_input") or tc.get("num_kv_shared_layers"):
        fail("per-layer inputs and shared KV layers are not supported")
    if tc.get("use_bidirectional_attention") != "vision":
        fail(f"use_bidirectional_attention {tc.get('use_bidirectional_attention')!r} is not vision")
    if set(tc.get("layer_types", [])) - {FULL, SLIDING} or tc.get("layer_types", [None])[-1] != FULL:
        fail(f"layer_types {tc.get('layer_types')!r}: want sliding and full attention, the last full")
    if config.get("vision_config", {}).get("use_clipped_linears"):
        fail("clipped vision linears are not supported")


def vision_params(processor: dict, src: Path) -> dict:
    ip = processor["image_processor"]
    if ip.get("image_processor_type") != "Gemma4ImageProcessor":
        fail(f"image processor {ip.get('image_processor_type')!r} is not Gemma4ImageProcessor")
    if not (ip["do_convert_rgb"] and ip["do_rescale"] and ip["do_resize"]) or ip["do_normalize"]:
        fail("image processor skips a convert/rescale/resize step or normalizes")
    n = ip["max_soft_tokens"]
    if (src / "gemma_image.json").exists():
        n = json.loads((src / "gemma_image.json").read_text()).get("max_soft_tokens", n)
    return {"processor": FAMILY, "patch_size": ip["patch_size"], "pooling_kernel_size": ip["pooling_kernel_size"],
            "max_soft_tokens": n, "resample": de.RESAMPLE[ip["resample"]], "rescale_factor": ip["rescale_factor"]}


# --- model -------------------------------------------------------------------------------


def config_from(src: Path):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config

    return Gemma4Config.from_pretrained(src)


def meta_model(src: Path):
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as mg

    with torch.device("meta"):
        model = mg.Gemma4ForConditionalGeneration(config_from(src))
    ckpt = Checkpoint(src, True)
    ckpt.check(tensor_names(model))
    return model, ckpt


def tensor_names(module) -> set[str]:
    return {n for n, _ in module.named_parameters(remove_duplicate=False)} | {n for n, _ in persistent_buffers(module)}


def persistent_buffers(module):
    for owner_name, owner in module.named_modules():
        for name, buf in owner._buffers.items():
            if buf is not None and name not in owner._non_persistent_buffers_set:
                yield (f"{owner_name}.{name}" if owner_name else name), buf


class Checkpoint(de.Checkpoint):
    """The checkpoint's tensors, read once each; with remove, a shard is deleted once all its
    tensors have been read. The tied LM head's copy in the checkpoint is ignored."""

    def __init__(self, src: Path, tied: bool):
        super().__init__(src, tied)
        self.remove = False
        self.unread = {}
        for key, (shard, *_) in self.index.items():
            self.unread.setdefault(shard, set()).add(key)

    def get(self, name: str):
        t = super().get(name)
        self.done(name)
        return t

    def done(self, name: str) -> None:
        shard = self.index[name][0]
        left = self.unread.get(shard)
        if left is not None:
            left.discard(name)
            if not left and self.remove:
                shard.unlink()
                log(f"removed {shard.name}: all its tensors are read")
                del self.unread[shard]


def set_tensors(module, prefix: str, load) -> None:
    """Replace every parameter and persistent buffer of module with load(prefix + name, old)."""
    import torch

    for name, p in list(module.named_parameters()):
        owner, _, attr = name.rpartition(".")
        setattr(module.get_submodule(owner), attr, torch.nn.Parameter(load(prefix + name, p), requires_grad=False))
    for name, b in list(persistent_buffers(module)):
        owner, _, attr = name.rpartition(".")
        module.get_submodule(owner)._buffers[attr] = load(prefix + name, b)


def load_tensors(model, ckpt, want, store=None) -> None:
    """Load the tensors want(name, tensor) selects, through store if given."""
    import torch

    for name, t in list(model.named_parameters()) + list(persistent_buffers(model)):
        if want(name, t):
            owner, _, attr = name.rpartition(".")
            sub = model.get_submodule(owner)
            t = ckpt.get(name)
            if store is not None:
                t = store(t)
            if attr in sub._buffers:
                sub._buffers[attr] = t
            else:
                setattr(sub, attr, torch.nn.Parameter(t, requires_grad=False))


def unload(module) -> None:
    import torch

    set_tensors(module, "", lambda _, t: torch.empty_like(t, device="meta"))


def finish_model(model):
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as mg

    tc = model.config.text_config
    text = model.model.language_model
    if isinstance(getattr(model.lm_head, "weight", None), torch.nn.Parameter):
        model.lm_head.weight = text.embed_tokens.weight
    # Non-persistent buffers are still on the meta device after a meta-device load.
    text.rotary_emb = mg.Gemma4TextRotaryEmbedding(tc)
    text.embed_tokens.embed_scale = torch.tensor(tc.hidden_size ** 0.5)
    vt = model.model.vision_tower
    vt.encoder.rotary_emb = mg.Gemma4VisionRotaryEmbedding(model.config.vision_config)
    for c in (model.config, tc, model.config.vision_config):
        c._attn_implementation = "sdpa"
    tc._experts_implementation = "eager"
    return model.eval()


def load_model(src: Path):
    model, ckpt = meta_model(src)
    load_tensors(model, ckpt, lambda name, _: name != "lm_head.weight")
    return finish_model(model)


def layered_model(src: Path):
    """The bf16 model with the token embedding, each decoder layer and the vision encoder read
    from the checkpoint as it runs and freed after it. Returns the model and the LM head loader."""
    model, ckpt = meta_model(src)
    text = model.model.language_model
    units = [text.embed_tokens, *text.layers, model.model.vision_tower]
    in_units = {id(t) for u in units for t in [*u.parameters(), *u.buffers()]}
    load_tensors(model, ckpt, lambda name, t: id(t) not in in_units and name != "lm_head.weight")
    prefixes = {id(m): n + "." for n, m in model.named_modules()}
    for unit in units:
        unit.register_forward_pre_hook(lambda m, args: set_tensors(m, prefixes[id(m)], lambda n, _: ckpt.get(n)))
        unit.register_forward_hook(lambda m, args, out: unload(m))
    model.lm_head.weight = None
    finish_model(model)
    return model, lambda: ckpt.get("model.language_model.embed_tokens.weight")


def embed_scale(tc) -> float:
    """The token embedding scale as Gemma4TextScaledWordEmbedding applies it to bf16 weights."""
    import torch

    return float(torch.tensor(tc.hidden_size ** 0.5).to(torch.bfloat16))


# --- graph -------------------------------------------------------------------------------


def past_specs(tc) -> list[tuple[str, list[int], int | None]]:
    specs = []
    for i, kind in enumerate(tc.layer_types):
        lc = tc.per_layer_config[i]
        window = tc.sliding_window if kind == SLIDING else None
        for part in ("key", "value"):
            specs.append((f"past.{i}.{part}", [1, lc.num_key_value_heads, -1, lc.head_dim], window))
    return specs


_grouped = None


def grouped_modules():
    """GroupedLinear, one projection of every expert as stacked [E,N,K] weights (u8 with per-row
    scale and zero point when quantized), and the extensions that trace it, without computing it,
    as one opset17 GroupedMatMul: x [R,K] holds rows sorted by expert, offsets [E] each expert's
    end row. The CPU plugin runs it as one GatherMatmul over the routed rows only."""
    global _grouped
    if _grouped is not None:
        return _grouped
    import openvino as ov
    import openvino.opset14 as ops
    import openvino.opset17 as ops17
    import torch
    from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

    class GroupedLinear(torch.nn.Module):
        def __init__(self, weight, scale=None, zero_point=None):
            super().__init__()
            self.register_buffer("w", weight)
            self.register_buffer("scale", scale)
            self.register_buffer("zp", zero_point)

        def forward(self, x, offsets):
            raise NotImplementedError("GroupedLinear is only traced")

    def evaluate(m, x, *_):
        return torch.zeros(x.shape[0], m.w.shape[1])

    def call(m, op, x, offsets):
        return op(x, m.w, offsets) if m.scale is None else op(x, m.w, offsets, m.scale, m.zp)

    def convert(ctx):
        x, w, offsets = (ctx.get_input(i) for i in range(3))
        if ctx.get_input_size() == 5:
            scale, zp = ctx.get_input(3), ctx.get_input(4)
            w = ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)),
                             ops.convert(scale, ov.Type.f16))
        return [ops17.grouped_matmul(x, ops.convert(w, ov.Type.f32), offsets).output(0)]

    _grouped = GroupedLinear, [ModuleExtension(GroupedLinear, "GroupedLinearOp", evaluate=evaluate, convert=call),
                               ConversionExtension("GroupedLinearOp", convert)]
    return _grouped


def grouped_experts(experts):
    GroupedLinear, _ = grouped_modules()
    # Detached: the 16-bit tracing patch replaces the data of the experts module's parameters
    # with f32 copies.
    return GroupedLinear(experts.gate_up_proj.detach()), GroupedLinear(experts.down_proj.detach())


class TextLM:
    """What the fork needs of the text model: modules that trace as constants."""

    def __init__(self, model, embed=None, experts=None, slot_rows=None):
        import torch

        self.config = model.config.text_config
        self.model = model.model.language_model
        if embed is None:
            w = self.model.embed_tokens.weight
            embed = torch.nn.Embedding(w.shape[0], w.shape[1], device="meta")
            embed.weight = w
        self.embed = embed
        self.experts = experts or [grouped_experts(layer.experts) for layer in self.model.layers]
        self.slot_rows = slot_rows


def make_fork(lm: TextLM, slot_ids: list[int], image_token_id: int):
    import torch
    import torch.nn.functional as F
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tc = lm.config
    m = lm.model
    window = tc.sliding_window
    n_layers = len(tc.layer_types)
    softcap = tc.final_logit_softcapping
    top_k = tc.top_k_experts
    n_experts = tc.num_experts
    scale = embed_scale(tc)
    neg = torch.finfo(torch.float32).min
    if lm.slot_rows is None:
        slot_rows = m.embed_tokens.weight.detach()[slot_ids].float()
    else:
        slot_rows = lm.slot_rows

    def attention(sa, x, cos, sin, past_k, past_v, bias, rows):
        """Attention over the past, shared by all rows, and the chunk. Each KV head's past meets
        the queries of all its heads in all rows in one matmul, so the past is never tiled to the
        batch or repeated to the query heads. Returns the chunk's k and v."""
        b, t, _ = x.shape
        hd = sa.head_dim
        k = sa.k_proj(x).view(b, t, -1, hd)
        v = sa.v_proj(x).view(b, t, -1, hd) if sa.v_proj is not None else k
        k = apply_rotary_pos_emb(sa.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = sa.v_norm(v).transpose(1, 2)
        if rows is not None:
            x, cos, sin, bias = (s.gather(1, rows[:, :, None].expand(b, 1, s.shape[-1])) for s in (x, cos, sin, bias))
        tq = x.shape[1]
        q = apply_rotary_pos_emb(sa.q_norm(sa.q_proj(x).view(b, tq, -1, hd)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        kv, g, p = k.shape[1], sa.num_key_value_groups, past_k.shape[2]
        # [B,KV,G*Tq,D]: query head h is KV head h // G's, as repeat_kv has it.
        q = q.reshape(b, kv, g * tq, hd)
        q_past = q.transpose(0, 1).reshape(kv, b * g * tq, hd)
        s_past = (q_past @ past_k[0].transpose(1, 2)).reshape(kv, b, g * tq, p).transpose(0, 1)
        s = torch.cat([s_past, q @ k.transpose(2, 3)], dim=3) * sa.scaling
        s = s.reshape(b, kv, g, tq, p + t) + bias[:, None, None]
        w = F.softmax(s, dim=-1).reshape(b, kv, g * tq, p + t)
        w_past = w[..., :p].transpose(0, 1).reshape(kv, b * g * tq, p)
        o = (w_past @ past_v[0]).reshape(kv, b, g * tq, hd).transpose(0, 1) + w[..., p:] @ v
        o = o.reshape(b, kv * g, tq, hd)
        return sa.o_proj(o.transpose(1, 2).reshape(b, tq, -1)), k, v

    class Router(torch.nn.Module):
        """Gemma4TextRouter in f32; its own module so its nodes are named for UNQUANTISED."""

        def __init__(self, router):
            super().__init__()
            self.router = router

        def forward(self, flat):
            r = self.router
            x = r.norm(flat) * r.scale.float() * r.scalar_root_size
            probs = F.softmax(r.proj(x).float(), dim=-1)
            weights, index = torch.topk(probs, k=top_k, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            return (weights * r.per_expert_scale.float()[index]).reshape(-1), index.reshape(-1)

    def moe(layer, router, gate_up, down, residual):
        shape = residual.shape
        flat = residual.reshape(-1, shape[-1])
        weights, index = router(flat)
        x = layer.pre_feedforward_layernorm_2(flat)
        # The (token, slot) pairs sorted by expert, so each projection is one grouped matmul.
        order = torch.argsort(index)
        offsets = (index[:, None] == torch.arange(n_experts)).sum(0).cumsum(0)
        g, u = gate_up(x.index_select(0, torch.div(order, top_k, rounding_mode="floor")), offsets).chunk(2, dim=-1)
        y = down(layer.experts.act_fn(g) * u, offsets) * weights.index_select(0, order)[:, None]
        y = torch.zeros(index.shape[0], shape[-1], dtype=x.dtype).index_copy(0, order, y)
        return layer.post_feedforward_layernorm_2(y.view(-1, top_k, shape[-1]).sum(1).reshape(shape))

    class SlotHead(torch.nn.Module):
        """Softcapped f32 logits of the slot rows at slot_ids."""

        def __init__(self):
            super().__init__()
            self.register_buffer("rows", slot_rows.float())
            self.register_buffer("vocab", torch.tensor(slot_ids, dtype=torch.int64))

        def forward(self, h, ids):
            rows = (ids[:, None] == self.vocab[None]).long().argmax(dim=1)
            logits = h.float() @ self.rows.index_select(0, rows).T
            return torch.tanh(logits / softcap) * softcap if softcap else logits

    class Fork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers, self.norm, self.rotary = m.layers, m.norm, m.rotary_emb
            self.embed = lm.embed
            self.experts = torch.nn.ModuleList(torch.nn.ModuleList(pair) for pair in lm.experts)
            self.slot_head = SlotHead()
            self.routers = torch.nn.ModuleList(Router(layer.router) for layer in m.layers)

        def forward(self, input_ids, lengths, offset, position_ids, image_embeds, image_index, read_index, slot_ids,
                    *past):
            for w in self.modules():
                if hasattr(w, "cache"):
                    w.cache = None
            b, t = input_ids.shape
            h = self.embed(input_ids) * scale
            h = h.reshape(b * t, -1).index_copy(0, image_index, image_embeds.to(h.dtype)).reshape(b, t, -1)
            chunk = torch.arange(t)
            valid = chunk[None] < lengths[:, None]
            bias = {}
            if FULL in tc.layer_types:
                pf = past[2 * tc.layer_types.index(FULL)].shape[2]
                visible = torch.cat([torch.arange(pf)[None] < offset[:, None], valid], dim=1)
                bias[FULL] = torch.where(visible, 0.0, neg)[:, None, :].expand(b, t, pf + t)
            if SLIDING in tc.layer_types:
                ps = past[2 * tc.layer_types.index(SLIDING)].shape[2]
                back = ps - torch.arange(ps)
                past_vis = ((back[None] + chunk[:, None]) < window)[None] & (back[None, None] <= offset[:, None, None])
                image = input_ids == image_token_id
                starts = image & ~F.pad(image[:, :-1], (1, 0))
                group = torch.where(image, starts.long().cumsum(1), -1)
                same = (group[:, :, None] == group[:, None, :]) & image[:, :, None]
                d = chunk[:, None] - chunk[None]
                chunk_vis = (((d >= 0)[None] | same) & (d < window)[None]) & valid[:, None, :]
                bias[SLIDING] = torch.where(torch.cat([past_vis.expand(b, t, ps), chunk_vis], dim=2), 0.0, neg)
            rope = {kind: self.rotary(h, position_ids, kind) for kind in set(tc.layer_types)}
            present = []
            for i, (layer, kind) in enumerate(zip(self.layers, tc.layer_types)):
                # The last layer computes keys and values for every row, the rest only at read_index.
                rows = read_index[:, None] if i == n_layers - 1 else None
                cos, sin = rope[kind]
                x, k, v = attention(layer.self_attn, layer.input_layernorm(h), cos, sin, past[2 * i], past[2 * i + 1],
                                    bias[kind], rows)
                if kind == SLIDING:
                    k, v = k[:, :, -(window - 1):], v[:, :, -(window - 1):]
                present += [k, v]
                if rows is not None:
                    h = h.gather(1, rows[:, :, None].expand(b, 1, h.shape[-1]))
                h = h + layer.post_attention_layernorm(x)
                x = layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(h)))
                x = x + moe(layer, self.routers[i], *self.experts[i], h)
                h = (h + layer.post_feedforward_layernorm(x)) * layer.layer_scalar
            return (self.slot_head(self.norm(h)[:, 0], slot_ids), *present)

    return Fork().eval()


def make_vision(model):
    """Gemma4VisionModel.forward and the vision embedder over unpadded patches, with the
    per-image attention as one masked attention, so image_grid stays a runtime input."""
    import torch
    import torch.nn.functional as F
    from transformers.models.gemma4.modeling_gemma4 import apply_multidimensional_rope, repeat_kv

    vt = model.model.vision_tower
    embedder = model.model.embed_vision
    vc = vt.config
    k = vc.pooling_kernel_size
    neg = torch.finfo(torch.float32).min

    def attention(at, x, cos, sin, pos, bias):
        n = x.shape[0]
        q = apply_multidimensional_rope(at.q_norm(at.q_proj(x).view(1, n, -1, at.head_dim)), cos, sin, pos)
        kk = apply_multidimensional_rope(at.k_norm(at.k_proj(x).view(1, n, -1, at.head_dim)), cos, sin, pos)
        v = at.v_norm(at.v_proj(x).view(1, n, -1, at.head_dim))
        g = at.num_key_value_groups
        o = F.scaled_dot_product_attention(q.transpose(1, 2), repeat_kv(kk.transpose(1, 2), g), repeat_kv(v.transpose(1, 2), g),
                                           attn_mask=bias, scale=at.scaling)
        return at.o_proj(o.transpose(1, 2).reshape(n, -1))

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vt = vt
            self.embedder = embedder

        def forward(self, pixel_values, image_grid):
            counts = image_grid[:, 0] * image_grid[:, 1]
            gw = torch.repeat_interleave(image_grid[:, 1], counts)
            starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
            within = torch.arange(pixel_values.shape[0]) - starts
            x, y = within % gw, torch.div(within, gw, rounding_mode="floor")
            pos = torch.stack([x, y], dim=-1)[None]
            bias = torch.where(starts[:, None] == starts[None], 0.0, neg)[None, None]

            pe = self.vt.patch_embedder
            h = pe.input_proj(2 * (pixel_values - 0.5))
            h = h + pe.position_embedding_table[0].float()[x] + pe.position_embedding_table[1].float()[y]
            cos, sin = self.vt.encoder.rotary_emb(h, pos)
            for layer in self.vt.encoder.layers:
                h = h + layer.post_attention_layernorm(
                    attention(layer.self_attn, layer.input_layernorm(h), cos, sin, pos, bias))
                h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))

            kernel_starts = torch.repeat_interleave(F.pad((counts // (k * k)).cumsum(0)[:-1], (1, 0)), counts)
            kernel = kernel_starts + torch.div(x, k, rounding_mode="floor") + \
                torch.div(gw, k, rounding_mode="floor") * torch.div(y, k, rounding_mode="floor")
            pooled = torch.zeros(pixel_values.shape[0] // (k * k), h.shape[-1]).index_add(0, kernel, h.float())
            pooled = pooled / (k * k) * vt.pooler.root_hidden_size
            if vc.standardize:
                pooled = (pooled - self.vt.std_bias.float()) * self.vt.std_scale.float()
            return self.embedder(pooled)

    return Vision().eval()


def convert(lm: TextLM, out: Path, slot_ids: list[int], image_token_id: int, weights: str = "bf16") -> None:
    import openvino as ov
    import torch
    from openvino.frontend.pytorch import patch_model

    tc = lm.config
    specs = past_specs(tc)
    fork = make_fork(lm, slot_ids, image_token_id)
    # The 16-bit tracing patch casts the 16-bit buffers of modules it does not know to f32 in
    # memory: the stacked experts are hidden from it.
    grouped = [mod for mod in fork.modules() if isinstance(mod, grouped_modules()[0])]
    held = [dict(mod._buffers) for mod in grouped]
    for mod in grouped:
        mod._buffers.clear()
    getattr(patch_model, "__make_16bit_traceable")(fork)
    for mod, buffers in zip(grouped, held):
        mod._buffers.update(buffers)
    for mod in fork.modules():
        if hasattr(mod, "_scale"):
            mod._scale.data = mod._scale.data.half()

    b, t, p = 2, 3, 2
    i64, f32 = torch.int64, torch.float32
    example = [torch.randint(0, tc.vocab_size, (b, t), dtype=i64), torch.tensor([3, 2], dtype=i64),
               torch.tensor([p, p], dtype=i64), torch.arange(p, p + t, dtype=i64).expand(b, t),
               torch.randn(2, tc.hidden_size, dtype=f32), torch.tensor([1, 4], dtype=i64),
               torch.tensor([2, 1], dtype=i64), torch.tensor(slot_ids[:3], dtype=i64)]
    shapes = [[-1, -1], [-1], [-1], [-1, -1], [-1, tc.hidden_size], [-1], [-1], [-1]]
    types = [ov.Type.i64] * 4 + [ov.Type.f32] + [ov.Type.i64] * 3
    names = ["input_ids", "lengths", "offset", "position_ids", "image_embeds", "image_index", "read_index", "slot_ids"]
    for name, shape, _ in specs:
        example.append(torch.zeros([b] + [p if d == -1 else d for d in shape[1:]], dtype=f32))
        shapes.append([-1] + shape[1:])
        types.append(ov.Type.f32)
        names.append(name)

    with torch.no_grad():
        model = ov.convert_model(fork, example_input=tuple(example),
                                 input=[(ov.PartialShape(s), ty) for s, ty in zip(shapes, types)],
                                 extension=grouped_modules()[1] + (de.int8_decompress_extensions() if weights == "int8" else []))
    log_peak("convert")
    de.name_ports(model, names, ["slot_logits"] + ["present" + n[len("past"):] for n, _, _ in specs])

    embed = [op for op in model.get_ops() if op.get_type_name() == "Constant"
             and list(op.get_output_shape(0)) == [tc.vocab_size, tc.hidden_size]]
    etype = ov.Type.bf16 if weights == "bf16" else ov.Type.u8
    if len(embed) != 1 or embed[0].get_element_type() != etype:
        fail(f"[vocab, hidden] constants {[op.get_element_type() for op in embed]}, want one {etype} embedding")
    if weights == "int8":
        model.set_rt_info(str(de.DQ_GROUP_SIZE), ["runtime_options", "DYNAMIC_QUANTIZATION_GROUP_SIZE"])
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, out / "fork.xml", compress_to_fp16=False)
    # The tracing patch leaves its per-module trampolines alive for the process: drop the weights
    # they reach, so the scratch store can go.
    unload(fork)
    del model, fork
    log(f"fork.bin: {de.size_digest(out / 'fork.bin')}")


def convert_vision(model, out: Path) -> None:
    import openvino as ov
    import torch
    from openvino.frontend.pytorch import patch_model

    vc = model.config.vision_config
    vision = make_vision(model)
    getattr(patch_model, "__make_16bit_traceable")(vision)
    k, ps = vc.pooling_kernel_size, vc.patch_size
    grid = torch.tensor([[2 * k, 3 * k], [k, k]], dtype=torch.int64)
    example = (torch.rand(int(grid.prod(-1).sum()), 3 * ps * ps), grid)
    with torch.no_grad():
        ir = ov.convert_model(vision, example_input=example,
                              input=[(ov.PartialShape([-1, 3 * ps * ps]), ov.Type.f32),
                                     (ov.PartialShape([-1, 2]), ov.Type.i64)])
    de.name_ports(ir, ["pixel_values", "image_grid"], ["image_embeds"])
    ov.save_model(ir, out / "vision.xml", compress_to_fp16=False)
    del ir, vision
    log(f"vision.bin: {(out / 'vision.bin').stat().st_size / 2**30:.2f} GiB")


def write_meta(config, out: Path, slot_ids: list[int], vp: dict, weights: str) -> None:
    tc = config.text_config
    past = []
    for name, shape, window in past_specs(tc):
        past.append({"name": name, "shape": shape, **({"window": window} if window else {})})
    meta = {"format": FORMAT, "family": FAMILY, "slot_ids": slot_ids, "past": past, "hidden_size": tc.hidden_size,
            "image_token_id": config.image_token_id, "boi_token_id": config.boi_token_id,
            "eoi_token_id": config.eoi_token_id, "vision": vp, "weights": weights,
            "untiled_past": True}
    (out / "decide.json").write_text(json.dumps(meta) + "\n")


def export(model, out: Path, slot_ids: list[int], vp: dict) -> None:
    convert(TextLM(model), out, slot_ids, model.config.image_token_id)
    convert_vision(model, out)
    write_meta(model.config, out, slot_ids, vp, "bf16")


class Store:
    """Tensors in files under dir, mapped copy-on-write: their pages are clean file pages,
    which the kernel can drop, so the model is never resident as a whole."""

    def __init__(self, dir: Path):
        self.dir, self.n = dir, 0

    def __call__(self, t):
        import numpy as np
        import torch

        path = self.dir / f"{self.n}.bin"
        self.n += 1
        t = t.contiguous()
        # numpy has no bfloat16: its bits go through as int16.
        a = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy()
        with open(path, "wb") as f:
            f.write(a.data)
            os.fsync(f.fileno())
        return torch.from_numpy(np.memmap(path, dtype=a.dtype, mode="c", shape=a.shape)).view(t.dtype)


def stored_lm(src: Path, store: Store, slot_ids: list[int], remove: bool, weights: str):
    """The text model with its embedding, dense projections and experts read tensor by tensor
    into store's files, in bf16 or quantized to NNCF INT8_ASYM. The router, norms and slot rows
    stay unquantised and in memory."""
    import torch

    model, ckpt = meta_model(src)
    ckpt.remove = remove
    text = model.model.language_model
    linears = [(n, mod) for n, mod in text.layers.named_modules()
               if isinstance(mod, torch.nn.Linear) and ".router." not in f".{n}."]
    heavy = {id(mod.weight) for _, mod in linears} | {id(text.embed_tokens.weight)} | \
        {id(t) for layer in text.layers for t in layer.experts.parameters()}
    vision = {id(t) for t in [*model.model.vision_tower.parameters(), *model.model.vision_tower.buffers(),
                              *model.model.embed_vision.parameters()]}
    load_tensors(model, ckpt, lambda name, t: id(t) not in heavy and id(t) not in vision and name != "lm_head.weight")
    for name in list(ckpt.index):
        if name.startswith(("model.vision_tower.", "model.embed_vision.")):
            ckpt.done(name)
    if weights == "bf16":
        load_tensors(model, ckpt, lambda _, t: id(t) in heavy, store)
        experts = [grouped_experts(layer.experts) for layer in text.layers]
        # Dropped, or the 16-bit tracing patch would cast them to f32 in memory.
        for layer in text.layers:
            layer.experts.gate_up_proj = layer.experts.down_proj = None
        return TextLM(finish_model(model), experts=experts)

    Int8Weight, Int8Linear, Int8Embedding, _ = de.int8_modules()

    def int8(w, shared=False):
        q = Int8Weight(w, shared=shared)
        q._buffers["weight"] = store(q.weight)
        return q

    w = ckpt.get("model.language_model.embed_tokens.weight")
    slot_rows = w[slot_ids].float()
    embed = Int8Embedding(int8(w))
    del w
    for name, mod in linears:
        owner, _, attr = name.rpartition(".")
        w = ckpt.get(f"model.language_model.layers.{name}.weight")
        setattr(text.layers.get_submodule(owner), attr, Int8Linear(int8(w), mod.bias))
        del w
    GroupedLinear, _ = grouped_modules()
    experts = []
    for i, layer in enumerate(text.layers):
        pair = []
        for part in ("gate_up_proj", "down_proj"):
            # One pass over all experts' rows: rows quantize independently, so this is each
            # expert's own quantization at a fraction of the calls.
            w = ckpt.get(f"model.language_model.layers.{i}.experts.{part}")
            n, rows, cols = w.shape
            q, scale, zp = de.quantize_int8(w.reshape(n * rows, cols))
            del w
            pair.append(GroupedLinear(store(q).view(n, rows, cols), scale.view(n, rows, 1), zp.view(n, rows, 1)))
            gc.collect()
        experts.append(pair)
        layer.experts.gate_up_proj = layer.experts.down_proj = None
        log_peak(f"quantize layer {i}")
    return TextLM(finish_model(model), embed=embed, experts=experts, slot_rows=slot_rows)


def export_stored(src: Path, out: Path, slot_ids: list[int], vp: dict, weights: str, remove: bool) -> None:
    """A model directory straight from the checkpoint: the fork's weights read (int8: and
    quantized) into a scratch store next to out, the small vision encoder exported in bf16
    (int8: and compressed)."""
    model, ckpt = meta_model(src)
    load_tensors(model, ckpt, lambda name, _: name.startswith(("model.vision_tower.", "model.embed_vision.")))
    model = finish_model(model)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        convert_vision(model, Path(tmp) if weights == "int8" else out)
        config = model.config
        del model, ckpt
        gc.collect()
        if weights == "int8":
            de.compress_graph(Path(tmp) / "vision.xml", out / "vision.xml")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".decide-export-store.") as tmp:
        lm = stored_lm(src, Store(Path(tmp)), slot_ids, remove, weights)
        log_peak("store")
        convert(lm, out, slot_ids, config.image_token_id, weights)
        del lm
        gc.collect()
    write_meta(config, out, slot_ids, vp, weights)


def export_int8(src: Path, out: Path, slot_ids: list[int], vp: dict, remove: bool = False) -> None:
    export_stored(src, out, slot_ids, vp, "int8", remove)


def export_bf16(src: Path, out: Path, slot_ids: list[int], vp: dict, remove: bool = False) -> None:
    export_stored(src, out, slot_ids, vp, "bf16", remove)


# --- images and prompts --------------------------------------------------------------------


def check_image(spec: dict, vp: dict):
    """A deterministic synthetic RGB image, preprocessed as the module docstring describes. Its
    size must already be a resize target, so there is no resize."""
    import numpy as np

    h, w = spec["height"], spec["width"]
    ps, k = vp["patch_size"], vp["pooling_kernel_size"]
    if h % (ps * k) or w % (ps * k) or (h // ps) * (w // ps) // (k * k) > vp["max_soft_tokens"]:
        fail(f"check image {h}x{w} needs a resize")
    y, x = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(spec["seed"])
    rgb = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x // 8 + y // 8) % 2) * 255], axis=-1)
    rgb = np.clip(rgb + rng.integers(-20, 21, rgb.shape), 0, 255).astype(np.uint8)
    frame = rgb.astype(np.float32) * np.float32(vp["rescale_factor"])
    gh, gw = h // ps, w // ps
    patches = frame.reshape(gh, ps, gw, ps, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, ps * ps * 3)
    return np.ascontiguousarray(patches, dtype=np.float32), [gh, gw]


def image_tokens(grid: list[int], vp: dict) -> int:
    return grid[0] * grid[1] // vp["pooling_kernel_size"] ** 2


def expand_images(ids: list[int], config: dict, n_tokens: list[int]) -> list[int]:
    counts, out = iter(n_tokens), []
    for i in ids:
        out += [config["boi_token_id"]] + [i] * next(counts) + [config["eoi_token_id"]] \
            if i == config["image_token_id"] else [i]
    if next(counts, None) is not None:
        fail("more images than image tokens")
    return out


def check_cases(tok, config: dict, vp: dict) -> tuple[list[int], list[dict]]:
    slot_ids = de.slot_token_ids(tok)
    n_image = image_tokens(check_image(CHECK_IMAGE, vp)[1], vp)
    cases = []
    for name, image in (("text", False), ("image", True)):
        prompts, prefix_len = de.render_check_prompts(tok, image)
        if image:
            prompts = [expand_images(ids, config, [n_image]) for ids in prompts]
            prefix_len += n_image + 1
        cases.append({"name": name, "prompts": prompts, "prefix_len": prefix_len, "slot_ids": slot_ids,
                      "n_options": 2, "images": [[CHECK_IMAGE] if image else [] for _ in prompts]})
        log(f"{name} check prompts: prefix {prefix_len} tokens, suffixes {[len(p) - prefix_len for p in prompts]}")
    return slot_ids, cases


def vision_inputs(specs: list[dict], vp: dict) -> dict:
    import numpy as np

    images = [check_image(s, vp) for s in specs]
    return {"pixel_values": np.concatenate([px for px, _ in images]),
            "image_grid": np.array([g for _, g in images], np.int64)}


def positions(ids: list[int], specs: list[dict], vp: dict, image_token_id: int):
    import numpy as np

    return np.arange(len(ids), dtype=np.int64)


def check_compiled(ops, meta: dict, precision: str) -> None:
    want = len(meta["past"])
    grouped = [op for op in ops if op.get_rt_info()["layerType"].astype(str) == "GatherMatmul"]
    if len(grouped) != want:
        fail(f"{len(grouped)} GatherMatmul nodes in the compiled model, want {want} (gate_up and down per layer)")
    # A bf16 runtime that folded the weights' decompression would hold the experts in f32 instead.
    weights = [op.input_value(1).get_node().get_rt_info() for op in grouped]
    kinds = sorted({f"{w['layerType'].astype(str)} {w['outputPrecisions'].astype(str)}" for w in weights})
    log(f"grouped experts: {len(grouped)}/{want} GatherMatmul at {precision}, weights from {', '.join(kinds)}")
    if precision == "bf16" and meta["weights"] == "bf16" and any(not k.endswith(" bf16") for k in kinds):
        fail(f"GatherMatmul weights are {', '.join(kinds)} at bf16 inference precision, want bf16")


# --- reference ---------------------------------------------------------------------------


def reference(model, case: dict, vp: dict, head=None) -> list[dict]:
    """transformers' single forward of each whole prompt, prefix and suffix as blocks 0 and 1 in
    the full-attention layers (serve.patch qev/readout.py install_noncausal), head in f32."""
    import numpy as np
    import torch
    from transformers import masking_utils as mu
    from transformers.models.gemma4 import modeling_gemma4 as mg

    blocks = {}
    original_causal, original_generate = mg.create_causal_mask, mg.create_masks_for_generate

    def create_causal_mask(*args, **kwargs):
        if kwargs.get("or_mask_function") is None and kwargs.get("and_mask_function") is None:
            kwargs["block_sequence_ids"] = blocks["ids"]
        return original_causal(*args, **kwargs)

    def create_masks_for_generate(config, inputs_embeds, attention_mask, past_key_values, position_ids=None, **kwargs):
        masks = original_generate(config, inputs_embeds, attention_mask, past_key_values, position_ids, **kwargs)
        masks["full_attention"] = mu.create_causal_mask(
            config=config.get_text_config(), inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            past_key_values=past_key_values, position_ids=position_ids, block_sequence_ids=blocks["ids"])
        return masks

    text = model.model.language_model
    captured = {}
    hook = text.norm.register_forward_hook(lambda mod, args, out: captured.__setitem__("h", out))
    mg.create_causal_mask, mg.create_masks_for_generate = create_causal_mask, create_masks_for_generate
    head = text.embed_tokens.weight if head is None else head
    softcap = model.config.text_config.final_logit_softcapping
    image_token_id = model.config.image_token_id
    prefix_len, slot_ids = case["prefix_len"], case["slot_ids"]
    rows = []
    try:
        with torch.no_grad():
            for ids, specs in zip(case["prompts"], case["images"]):
                x = torch.tensor([ids])
                blocks["ids"] = torch.tensor([[0] * prefix_len + [1] * (len(ids) - prefix_len)])
                kwargs = {}
                if specs:
                    images = [check_image(s, vp) for s in specs]
                    n = max(len(px) for px, _ in images)
                    pixels = np.zeros((len(images), n, images[0][0].shape[1]), np.float32)
                    positions = np.full((len(images), n, 2), -1, np.int64)
                    for i, (px, (gh, gw)) in enumerate(images):
                        pixels[i, :len(px)] = px
                        positions[i, :len(px)] = np.stack(np.meshgrid(np.arange(gw), np.arange(gh)), -1).reshape(-1, 2)
                    kwargs = {"pixel_values": torch.from_numpy(pixels), "image_position_ids": torch.from_numpy(positions),
                              "mm_token_type_ids": (x == image_token_id).int()}
                model.model(input_ids=x, use_cache=False, **kwargs)
                h = captured["h"][0, -1].float()
                slot = head[slot_ids].float() @ h
                if softcap:
                    slot = torch.tanh(slot / softcap) * softcap
                rows.append({"slot_logits": slot.tolist()})
    finally:
        mg.create_causal_mask, mg.create_masks_for_generate = original_causal, original_generate
        hook.remove()
    return rows


def layered_reference(src: Path, cases: list[dict], vp: dict) -> None:
    model, head = layered_model(src)
    head = head()
    for case in cases:
        case["rows"] = reference(model, case, vp, head)
    del model, head
    gc.collect()


# --- selftest ----------------------------------------------------------------------------


def tiny_model():
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as mg
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config

    # Two layer groups, so the first full-attention layer is not the last; a window shorter
    # than the prefixes; more experts than top_k.
    torch.manual_seed(0)
    layers = [SLIDING, SLIDING, FULL, SLIDING, SLIDING, FULL]
    config = Gemma4Config(
        text_config={
            "vocab_size": 512, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": len(layers),
            "layer_types": layers, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "global_head_dim": 32, "num_global_key_value_heads": 1, "attention_k_eq_v": True,
            "sliding_window": 8, "enable_moe_block": True, "num_experts": 8, "top_k_experts": 2,
            "moe_intermediate_size": 24, "final_logit_softcapping": 4.0, "hidden_size_per_layer_input": 0,
            "use_bidirectional_attention": "vision", "tie_word_embeddings": True, "initializer_range": 0.1,
            "rope_parameters": {FULL: {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1e6},
                                SLIDING: {"rope_type": "default", "rope_theta": 1e4}}},
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 16, "patch_size": 4, "pooling_kernel_size": 3,
            "position_embedding_size": 32, "standardize": True, "initializer_range": 0.2},
        audio_config=None, image_token_id=500, boi_token_id=501, eoi_token_id=502, video_token_id=503,
        audio_token_id=504, boa_token_id=505, eoa_token_id=506, eoa_token_index=506, tie_word_embeddings=True)
    model = mg.Gemma4ForConditionalGeneration(config)
    with torch.no_grad():
        for name, t in [*model.named_parameters(), *persistent_buffers(model)]:
            if name.endswith(("norm.weight", "layer_scalar", "scale", "std_scale")):
                t.copy_(1 + 0.2 * torch.randn_like(t))
            elif name.endswith("std_bias") or "position_embedding_table" in name:
                t.normal_(0, 0.3)
            elif "router.proj" in name:
                # Decisive routing: near ties would flip under int8 rounding, which a random model
                # amplifies far beyond what the int8 check of a tiny model can tolerate.
                t.normal_(0, 3.0)
            elif "experts" in name:
                t.normal_(0, 0.1)
    return finish_model(model.to(torch.bfloat16))


def save_checkpoint(model, src: Path) -> None:
    from safetensors.torch import save_file

    src.mkdir(parents=True)
    model.config.save_pretrained(src)
    state = {k: v.contiguous().clone() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    # The real checkpoint carries a copy of the tied head, which must be ignored.
    state["lm_head.weight"] = state["model.language_model.embed_tokens.weight"].clone()
    names = sorted(state)
    save_file({k: state[k] for k in names[:len(names) // 2]}, src / "model-00001-of-00002.safetensors")
    save_file({k: state[k] for k in names[len(names) // 2:]}, src / "model-00002-of-00002.safetensors")


def selftest() -> None:
    import copy

    import torch

    vp = {"processor": FAMILY, "patch_size": 4, "pooling_kernel_size": 3, "max_soft_tokens": 70,
          "resample": "bicubic", "rescale_factor": 1 / 255}
    config = {"image_token_id": 500, "boi_token_id": 501, "eoi_token_id": 502}
    slot_ids = list(range(32, 32 + 26))
    gen = torch.Generator().manual_seed(1)

    def text(n):
        return torch.randint(0, 480, (n,), generator=gen).tolist()

    def image(spec):
        return expand_images([500], config, [image_tokens(check_image(spec, vp)[1], vp)])

    wide, tall, small = {"height": 24, "width": 36, "seed": 1}, {"height": 36, "width": 24, "seed": 2}, \
        {"height": 12, "width": 12, "seed": 3}
    text_prefix = text(21)
    prefix = text(9) + image(wide) + text(5) + image(tall) + text(4)
    prompts = [
        {"name": "text", "prompts": [text_prefix + text(n) for n in (11, 5)], "prefix_len": len(text_prefix),
         "images": [[], []], "slot_ids": slot_ids, "n_options": 4},
        {"name": "image", "prompts": [prefix + text(4) + image(small) + text(3), prefix + text(10)],
         "prefix_len": len(prefix), "images": [[wide, tall, small], [wide, tall]], "slot_ids": slot_ids,
         "n_options": 4},
    ]

    log(f"selftest: {FAMILY}")
    model = tiny_model()
    cases = copy.deepcopy(prompts)
    reference_model = finish_model(copy.deepcopy(model).float())
    # The f32 reference scales embeddings as the bf16 model does.
    reference_model.model.language_model.embed_tokens.embed_scale = torch.tensor(embed_scale(model.config.text_config))
    for case in cases:
        case["rows"] = reference(reference_model, case, vp)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        save_checkpoint(model, out / "src")
        full = [reference(model, case, vp) for case in cases]
        layered = copy.deepcopy(prompts)
        layered_reference(out / "src", layered, vp)
        if full != [case["rows"] for case in layered]:
            fail("the layer-by-layer reference differs from the whole model's")
        log("layer-by-layer reference: identical to the whole model's")

        export(model, out / "bf16", slot_ids, vp)
        del model, reference_model
        gc.collect()
        de.spawn_check(out / "bf16", cases, de.SELFTEST_TOLERANCE, tokenizer=False)
        export_bf16(out / "src", out / "bf16-load", slot_ids, vp)
        if (out / "bf16" / "fork.bin").read_bytes() != (out / "bf16-load" / "fork.bin").read_bytes():
            fail("the file-backed bf16 fork.bin differs from the in-memory export's")
        log("file-backed bf16 export: fork.bin identical to the in-memory export's")
        export_int8(out / "src", out / "int8-load", slot_ids, vp, remove=True)
        if list((out / "src").glob("*.safetensors")):
            fail("export_int8 left a shard it had read in full")
        de.spawn_check(out / "int8-load", cases, de.SELFTEST_INT8_TOLERANCE, tokenizer=False)

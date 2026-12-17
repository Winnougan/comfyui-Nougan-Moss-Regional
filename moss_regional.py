"""Single-pass regional prompting and LoRAs for native MOSS and Ideogram 4.6.

MOSS-Image packs ``[target image | text | optional inline references]`` and can
append cached reference K/V columns. Ideogram 4.6 packs
``[text | references | target image]`` and drops three assistant-template text
tokens when references are active. Both models use one single-stream DiT pass;
only their token offsets differ. Prompts are encoded separately, concatenated,
and routed with attention allow-masks. Regional LoRA deltas are applied per
token on top of ComfyUI's normal weight patching.
"""


from __future__ import annotations

import copy
import itertools
import logging
import re

import torch
import torch.nn.functional as F

import comfy.patcher_extension
import comfy.utils
from comfy.patcher_extension import WrappersMP

BUNDLE_KEY = "nougan_moss_regional"
CONSUMED_KEY = "nougan_moss_regional_consumed"

# ---------------------------------------------------------------------------
# Runtime context: token masks for the *current* diffusion-model call.
# Adapters only contribute when their uid is present, so any call where the
# wrapper didn't populate this (negative prompt, other models) runs clean.
# ---------------------------------------------------------------------------


class _Ctx:
    def __init__(self):
        self.token_masks: dict[str, torch.Tensor] = {}
        self.txtlen = 0
        self.imglen = 0                 # live target tokens
        self.reflen = 0                 # inline reference tokens
        self.layout = "moss"           # or "ideogram46"

    def clear(self):
        self.token_masks = {}
        self.txtlen = 0
        self.imglen = 0
        self.reflen = 0
        self.layout = "moss"


CTX = _Ctx()
_UID = itertools.count()


# ---------------------------------------------------------------------------
# LoRA checkpoint parsing (kohya / peft / diffusers key styles)
# ---------------------------------------------------------------------------

_PREFIXES = (
    "diffusion_model.",
    "transformer.",
    "model.",
    "lora_unet_",
    "lora_transformer_",
)


def _normalize_lora_sd(sd: dict) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for k, v in sd.items():
        m = re.match(r"^(.*?)\.(lora_A|lora_down)\.weight$", k)
        if m:
            groups.setdefault(m.group(1), {})["down"] = v
            continue
        m = re.match(r"^(.*?)\.(lora_B|lora_up)\.weight$", k)
        if m:
            groups.setdefault(m.group(1), {})["up"] = v
            continue
        m = re.match(r"^(.*?)\.(lokr_w1|lokr_w1_a|lokr_w1_b|lokr_w2"
                     r"|lokr_w2_a|lokr_w2_b|lokr_t2)$", k)
        if m:
            groups.setdefault(m.group(1), {})[m.group(2)] = v
            continue
        m = re.match(r"^(.*?)\.alpha$", k)
        if m:
            groups.setdefault(m.group(1), {})["alpha"] = float(v)
            continue
    out = {}
    for key, g in groups.items():
        orig_key = key
        entry = None
        if "down" in g and "up" in g:
            entry = {"type": "lora", "down": g["down"], "up": g["up"]}
            if "alpha" in g:
                entry["alpha"] = g["alpha"]
        elif ("lokr_w1" in g or "lokr_w1_a" in g) and \
                ("lokr_w2" in g or "lokr_w2_a" in g):
            if "lokr_t2" in g:
                logging.warning("[NouganMossRegional] '%s': tucker LoKr is not "
                                "supported for these linear layers — skipped.",
                                key)
                continue
            dim = None
            if "lokr_w1" in g:
                w1 = g["lokr_w1"].float()
            else:
                dim = g["lokr_w1_b"].shape[0]
                w1 = (g["lokr_w1_a"].float() @ g["lokr_w1_b"].float())
            if "lokr_w2" in g:
                w2 = g["lokr_w2"].float()
            else:
                dim = g["lokr_w2_b"].shape[0]
                w2 = (g["lokr_w2_a"].float() @ g["lokr_w2_b"].float())
            if w1.ndim != 2 or w2.ndim != 2:
                logging.warning("[NouganMossRegional] '%s': non-2D LoKr factors "
                                "(conv?) — skipped.", key)
                continue
            alpha_scale = (g["alpha"] / dim
                           if ("alpha" in g and dim) else 1.0)
            entry = {"type": "lokr", "w1": w1, "w2": w2,
                     "alpha_scale": alpha_scale}
        if entry is None:
            continue
        entry["orig"] = orig_key
        for p in _PREFIXES:
            if key.startswith(p):
                key = key[len(p):]
                break
        out[key] = entry
    return out


# ---------------------------------------------------------------------------
# Token-masked LoRA via class swap (paths / params / state_dict unchanged)
# ---------------------------------------------------------------------------


def _joint_uses_fused_qkv(model_patcher):
    try:
        dm = model_patcher.get_model_object("diffusion_model")
        block = dm.layers[0]
        # Ideogram 4.6 always has one fused attention.qkv projection. MOSS
        # checkpoints can use either proj.q/k/v or a repackaged proj.qkv.
        if hasattr(block, "attention") and hasattr(block.attention, "qkv"):
            return True
        return bool(getattr(block, "fused_qkv", False))
    except Exception:
        return False


def _adapt_lora_sd_for_model(sd: dict, model_patcher) -> dict:
    """Convert standard joint-layer QKV LoRAs to the checkpoint's layout.

    Original MOSS weights use separate q/k/v projections; ComfyUI repackages
    may fuse them. ai-toolkit commonly trains one fused qkv adapter. The A/down
    matrix is shared, while B/up is split or concatenated along output dim 0.
    Text-embedder QKV modules are always fused and are deliberately untouched.
    """
    fused_target = _joint_uses_fused_qkv(model_patcher)
    out = dict(sd)
    styles = (("lora_A", "lora_B"), ("lora_down", "lora_up"))

    def parts(key):
        # Returns (prefix, projection, suffix) for joint-layer q/k/v/qkv keys.
        if ".text_embedder." in key or "_text_embedder_" in key:
            return None
        if ".layers." not in key and "_layers_" not in key:
            return None
        m = re.match(r"^(.*(?:\.proj|_proj|\.attention|_attention))[._](qkv|q|k|v)\."
                     r"(lora_A|lora_B|lora_down|lora_up)\.weight$", key)
        if not m:
            return None
        return m.group(1), m.group(2), m.group(3)

    if not fused_target:
        groups = {}
        for key in sd:
            parsed = parts(key)
            if parsed and parsed[1] == "qkv":
                prefix, _, kind = parsed
                groups.setdefault((prefix, kind), {})[key] = sd[key]
        for (prefix, _), _ in list(groups.items()):
            for down_name, up_name in styles:
                down_key = next((k for (pr, kind), vals in groups.items()
                                 if pr == prefix and kind == down_name
                                 for k in vals), None)
                up_key = next((k for (pr, kind), vals in groups.items()
                               if pr == prefix and kind == up_name
                               for k in vals), None)
                if down_key is None or up_key is None:
                    continue
                down, up = sd[down_key], sd[up_key]
                if up.shape[0] % 3:
                    logging.warning("[NouganMossRegional] fused QKV LoRA '%s' "
                                    "cannot be split into three equal outputs; "
                                    "left unchanged.", prefix)
                    continue
                sep = ("." if re.search(r"\.(?:proj|attention)\.qkv\.", down_key)
                       else "_")
                alpha_key = prefix + sep + "qkv.alpha"
                alpha = sd.get(alpha_key)
                for i, name in enumerate(("q", "k", "v")):
                    stem = prefix + sep + name
                    out[stem + "." + down_name + ".weight"] = down
                    out[stem + "." + up_name + ".weight"] = up.chunk(3, dim=0)[i].contiguous()
                    if alpha is not None:
                        out[stem + ".alpha"] = alpha
                out.pop(down_key, None); out.pop(up_key, None); out.pop(alpha_key, None)
        return out

    # Separate q/k/v checkpoint -> fused qkv model.
    for down_name, up_name in styles:
        grouped = {}
        for key, value in sd.items():
            parsed = parts(key)
            if parsed and parsed[1] in ("q", "k", "v"):
                prefix, projection, kind = parsed
                grouped.setdefault((prefix, kind), {})[projection] = (key, value)
        prefixes = {prefix for prefix, _ in grouped}
        for prefix in prefixes:
            downs = grouped.get((prefix, down_name), {})
            ups = grouped.get((prefix, up_name), {})
            if not all(n in downs and n in ups for n in ("q", "k", "v")):
                continue
            down = downs["q"][1]
            if not all(torch.equal(down, downs[n][1]) for n in ("k", "v")):
                logging.warning("[NouganMossRegional] separate QKV LoRA '%s' "
                                "has different down matrices; cannot fuse it.",
                                prefix)
                continue
            try:
                up = torch.cat([ups[n][1] for n in ("q", "k", "v")], dim=0)
            except RuntimeError:
                continue
            sep = ("." if re.search(r"\.(?:proj|attention)\.q\.", downs["q"][0])
                   else "_")
            fused = prefix + sep + "qkv"
            out[fused + "." + down_name + ".weight"] = down
            out[fused + "." + up_name + ".weight"] = up.contiguous()
            alphas = [sd.get(downs[n][0].replace("." + down_name + ".weight", ".alpha"))
                      for n in ("q", "k", "v")]
            if all(a is not None for a in alphas) and all(float(a) == float(alphas[0]) for a in alphas):
                out[fused + ".alpha"] = alphas[0]
            for n in ("q", "k", "v"):
                out.pop(downs[n][0], None); out.pop(ups[n][0], None)
                out.pop(downs[n][0].replace("." + down_name + ".weight", ".alpha"), None)
    return out


def _adapt_mask(m, x, kind):
    """Fit a full joint mask to one backend-specific linear input."""
    if x.ndim != 3:
        return None
    seq = x.shape[1]
    if kind == "joint":
        mm = m if seq == m.shape[1] else None
    elif kind == "text":
        if seq != CTX.txtlen:
            mm = None
        elif CTX.layout == "ideogram46":
            mm = m[:, :CTX.txtlen]
        else:
            mm = m[:, CTX.imglen:CTX.imglen + CTX.txtlen]
    elif kind == "image":
        if seq != CTX.imglen:
            mm = None
        elif CTX.layout == "ideogram46":
            mm = m[:, -CTX.imglen:]
        else:
            mm = m[:, :CTX.imglen]
    else:
        mm = None
    if mm is None or mm.shape[0] not in (1, x.shape[0]):
        return None
    return mm


def _kron_apply(x, w1, w2):
    """x @ kron(w1, w2).T without materializing the Kronecker product.

    w1: (a1, b1), w2: (a2, b2); x last dim must be b1*b2; result a1*a2.
    Identity: for X = x reshaped (…, b1, b2), Y = w1 @ X @ w2.T reshaped back —
    the same math ComfyUI's own LoKr adapter computes on weights, applied to
    activations.
    """
    a1, b1 = w1.shape
    a2, b2 = w2.shape
    lead = x.shape[:-1]
    xr = x.reshape(*lead, b1, b2)
    t = torch.einsum("...ij,pj->...ip", xr, w2)   # (…, b1, a2)
    yr = torch.einsum("...ip,qi->...qp", t, w1)   # (…, a1, a2)
    return yr.reshape(*lead, a1 * a2)


class _RegionalLoRAMixin:
    """Mixin prepended onto the layer's own class; adds masked LoRA deltas
    (standard low-rank and LoKr / Kronecker adapters)."""

    def forward(self, x, *args, **kwargs):
        y = super().forward(x, *args, **kwargs)
        adapters = getattr(self, "regional_adapters", None)
        tm = CTX.token_masks
        if not adapters or not tm or not torch.is_tensor(x) \
                or x.ndim not in (3, 4):
            return y
        cast = self.__dict__.setdefault("_nmr_cast", {})
        for uid, adapter in adapters.items():
            m = tm.get(uid)
            if m is None:
                continue
            mm = _adapt_mask(m, x, getattr(self, "_regional_token_kind", "joint"))
            if mm is None:
                continue
            kind, wa, wb, scale = adapter
            ck = (uid, x.device, x.dtype)
            if ck not in cast:
                cast[ck] = (wa.to(device=x.device, dtype=x.dtype),
                            wb.to(device=x.device, dtype=x.dtype))
            a, b = cast[ck]
            if kind == "lokr":
                if a.shape[1] * b.shape[1] != x.shape[-1]:
                    continue  # factorization doesn't fit this layer
                delta = _kron_apply(x, a, b)
            else:
                delta = F.linear(F.linear(x, a), b)
            y = y + delta * (scale * mm.to(device=y.device, dtype=y.dtype))
        return y


_CLS_CACHE: dict[type, type] = {}


def _regional_class(base_cls: type) -> type:
    if base_cls not in _CLS_CACHE:
        _CLS_CACHE[base_cls] = type(
            "Regional" + base_cls.__name__, (_RegionalLoRAMixin, base_cls), {}
        )
    return _CLS_CACHE[base_cls]


def _patched_linear(base: torch.nn.Module, token_kind="joint") -> torch.nn.Module:
    """Shallow-copy `base` and swap in the regional subclass.

    Parameters/buffers dicts are shared with the original, so weight keys,
    ModelPatcher weight patching, and lowvram casting all behave exactly as
    before. Each ApplyRegional execution gets its own copy with its own
    `regional_adapters`, so model clones never interfere.
    """
    patched = copy.copy(base)
    if isinstance(base, _RegionalLoRAMixin):
        patched.regional_adapters = dict(getattr(base, "regional_adapters", {}))
        patched._regional_token_kind = getattr(base, "_regional_token_kind", token_kind)
    else:
        patched.__class__ = _regional_class(base.__class__)
        patched.regional_adapters = {}
    patched._regional_token_kind = token_kind
    # ComfyUI's fused paths (MOSS calls linear_input_act on ffn_down) read the
    # weight directly and skip forward(), which would silently drop the delta.
    patched.comfy_force_forward = True
    return patched


def _inject_lora(model_patcher, lora_sd: dict, uid: str, strength: float,
                 unmaskable: str = "skip") -> int:
    """Attach one LoRA to supported joint, text, or image-output linears."""
    lora_sd = _adapt_lora_sd_for_model(lora_sd, model_patcher)
    groups = _normalize_lora_sd(lora_sd)
    diffusion_model = model_patcher.get_model_object("diffusion_model")
    lookup, full_lookup, kinds = {}, {}, {}
    for name, mod in diffusion_model.named_modules():
        if (hasattr(mod, "weight") and callable(mod)
                and getattr(mod, "weight", None) is not None
                and mod.weight.ndim == 2):
            full_lookup[name] = name
            full_lookup[name.replace(".", "_")] = name
            if name.startswith(("layers.", "text_embedder.", "final_linear_video",
                                "final_layer.linear")):
                lookup[name] = name
                lookup[name.replace(".", "_")] = name
                kinds[name] = ("joint" if name.startswith("layers.")
                               else "text" if name.startswith("text_embedder.")
                               else "image")

    patched, skipped = 0, []
    global_keys = {}
    for key, g in groups.items():
        path = lookup.get(key) or lookup.get(key.replace(".", "_"))
        if path is None:
            gpath = full_lookup.get(key) or full_lookup.get(key.replace(".", "_"))
            if gpath is not None:
                global_keys[g["orig"]] = "diffusion_model." + gpath + ".weight"
            else:
                skipped.append(key)
            continue
        full = "diffusion_model." + path
        target = _patched_linear(model_patcher.get_model_object(full), kinds[path])
        if g["type"] == "lokr":
            target.regional_adapters[uid] = (
                "lokr", g["w1"], g["w2"],
                float(strength) * float(g["alpha_scale"]))
        else:
            rank = g["down"].shape[0]
            alpha = g.get("alpha", rank)
            target.regional_adapters[uid] = (
                "lora", g["down"], g["up"],
                float(strength) * float(alpha) / float(rank))
        model_patcher.add_object_patch(full, target)
        patched += 1

    if global_keys:
        if unmaskable == "apply globally":
            import comfy.lora
            patches = comfy.lora.load_lora(lora_sd, global_keys, log_missing=False)
            if patches:
                model_patcher.add_patches(patches, float(strength))
            logging.info("[NouganMossRegional] lora '%s': %d non-regional "
                         "layers applied GLOBALLY.", uid, len(global_keys))
        else:
            logging.info("[NouganMossRegional] lora '%s': %d non-regional "
                         "layers skipped (e.g. %s).", uid, len(global_keys),
                         list(global_keys)[:3])
    if skipped:
        logging.warning("[NouganMossRegional] lora '%s': %d keys didn't match "
                        "a supported regional layer (e.g. %s).", uid, len(skipped),
                        skipped[:3])
    return patched


# ---------------------------------------------------------------------------
# Mask construction
# ---------------------------------------------------------------------------


def _latent_mask(mask: torch.Tensor, h: int, w: int, device) -> torch.Tensor:
    """(B?, H, W) MASK in [0,1] -> flattened soft mask on the patch grid."""
    if mask.ndim == 2:
        mask = mask[None]
    m = mask[:1].float()[None]  # (1, 1, H, W)
    m = F.interpolate(m, size=(h, w), mode="area")[0, 0]
    return m.clamp(0, 1).reshape(-1).to(device)


def _exclusive_soft(soft):
    """Winner-take-all where region masks overlap on the token grid: each
    image token keeps only its strongest region. Stops two grown/feathered
    boxes from double-applying LoRAs (and sharing attention) in the gap
    between them.

    Depth priority: where strengths are (near-)equal — the common case of
    two hard masks overlapping at 1.0 — the EARLIER region in the list wins
    (top of the Builder's region list = front). Ties are resolved by EQUALITY (first region at the exact
    maximum wins); any genuine strength difference, however small, wins
    outright — no epsilon bias distorting real comparisons."""
    if soft.shape[0] < 2:
        return soft
    mx = soft.max(dim=0, keepdim=True).values
    winner = torch.zeros_like(soft, dtype=torch.bool)
    winner.scatter_(0, (soft == mx).float().argmax(dim=0, keepdim=True),
                    True)
    return soft * winner


def _grow_tokens(soft, h, w, grow=2):
    """Dilate token-grid soft masks by `grow` cells (max-pool)."""
    if grow <= 0 or soft.shape[0] == 0:
        return soft
    k = 2 * int(grow) + 1
    m = soft.view(-1, 1, h, w)
    m = torch.nn.functional.max_pool2d(m, k, stride=1, padding=k // 2)
    return m.view(soft.shape[0], -1)


def _finalize_adaptive(aff, base_soft, mode, threshold, h, w, grow=2):
    """Turn accumulated text->image affinity into refined region masks.

    aff:       (R, imglen) raw accumulated affinity per region
    base_soft: (R, imglen) the user's box masks on the token grid
    mode:      "refine" (discovery constrained to grown boxes) or
               "free"   (pure competition, boxes only as empty-fallback)
    Returns (R, imglen) soft masks in [0, 1].

    This is the FreeFuse idea (arXiv:2510.23515) adapted to NouganMoss's
    single-stream layout: early-step attention between a subject's prompt
    tokens and the image tokens reveals where the model actually placed the
    subject; snapping the LoRA/attention masks to that silhouette beats a
    static rectangle.
    """
    R = aff.shape[0]
    if R == 0:
        return base_soft
    m = aff.float().view(R, 1, h, w)
    for _ in range(2):  # despeckle
        m = torch.nn.functional.avg_pool2d(m, 3, stride=1, padding=1)
    m = m.view(R, -1)
    mn = m.min(dim=1, keepdim=True).values
    mx = m.max(dim=1, keepdim=True).values
    m = (m - mn) / (mx - mn + 1e-8)

    if mode == "refine":
        prior = _grow_tokens(base_soft, h, w, grow=grow)
        m = m * (prior > 0.05).float()
        # renormalize within the prior so threshold means the same thing
        mx2 = m.max(dim=1, keepdim=True).values
        m = m / (mx2 + 1e-8)

    soft = torch.where(m >= threshold, m, torch.zeros_like(m))

    # a region that discovered nothing falls back to its drawn box
    empty = (soft > 0).sum(dim=1) == 0
    if empty.any():
        soft = soft.clone()
        soft[empty] = base_soft[empty]
    return soft


def _build_allow(segments, region_img_hard, imglen, restrict_img_attn, device,
                 reflen=0, kv_reflen=0):
    """MOSS mask for Q=[target|text|inline refs], K=...+cached ref K/Vs."""
    txtlen = segments[-1][1]
    base_len = imglen + txtlen + reflen
    qlen, klen = base_len, base_len + kv_reflen
    t0, t1 = 0, imglen
    x0 = imglen                         # text offset in the joint sequence
    r0, r1 = base_len - reflen, base_len
    kr0, kr1 = base_len, klen
    allow = torch.zeros(qlen, klen, dtype=torch.bool, device=device)

    for s, e in segments:               # prompts are mutually isolated
        allow[x0 + s:x0 + e, x0 + s:x0 + e] = True

    b0, b1 = segments[0]                # base prompt is global scene context
    allow[x0 + b0:x0 + b1, t0:t1] = True
    allow[t0:t1, x0 + b0:x0 + b1] = True

    for r, (s, e) in enumerate(segments[1:]):
        allow[x0 + s:x0 + e, t0:t1] |= region_img_hard[r][None, :]
        allow[t0:t1, x0 + s:x0 + e] |= region_img_hard[r][:, None]

    if restrict_img_attn and region_img_hard.shape[0] > 0:
        shared = (region_img_hard.T.float() @ region_img_hard.float()) > 0
        bg = ~region_img_hard.any(dim=0)
        img_allow = shared | bg[None, :] | bg[:, None]
        img_allow |= torch.eye(imglen, dtype=torch.bool, device=device)
        allow[t0:t1, t0:t1] = img_allow
    else:
        allow[t0:t1, t0:t1] = True

    # References are global context, never region-assigned. Cached references
    # contribute keys/values only, so they add columns but no query rows.
    if reflen:
        allow[:, r0:r1] = True
        allow[r0:r1, :base_len] = True
    if kv_reflen:
        allow[:, kr0:kr1] = True

    txt_allow = torch.zeros(txtlen, txtlen, dtype=torch.bool, device=device)
    for s, e in segments:
        txt_allow[s:e, s:e] = True
    return allow, txt_allow


def _build_allow_ideogram(segments, region_img_hard, imglen, restrict_img_attn,
                          device, reflen=0):
    """Ideogram 4.6 mask for Q=K=[text | inline references | target]."""
    txtlen = segments[-1][1]
    length = txtlen + reflen + imglen
    t0, t1 = 0, txtlen
    r0, r1 = txtlen, txtlen + reflen
    i0, i1 = txtlen + reflen, length
    allow = torch.zeros(length, length, dtype=torch.bool, device=device)

    for s, e in segments:               # prompts are mutually isolated
        allow[s:e, s:e] = True

    b0, b1 = segments[0]                # base prompt is global scene context
    allow[b0:b1, i0:i1] = True
    allow[i0:i1, b0:b1] = True

    for r, (s, e) in enumerate(segments[1:]):
        allow[s:e, i0:i1] |= region_img_hard[r][None, :]
        allow[i0:i1, s:e] |= region_img_hard[r][:, None]

    if restrict_img_attn and region_img_hard.shape[0] > 0:
        shared = (region_img_hard.T.float() @ region_img_hard.float()) > 0
        bg = ~region_img_hard.any(dim=0)
        img_allow = shared | bg[None, :] | bg[:, None]
        img_allow |= torch.eye(imglen, dtype=torch.bool, device=device)
        allow[i0:i1, i0:i1] = img_allow
    else:
        allow[i0:i1, i0:i1] = True

    # Ideogram references are packed into both the query and key/value sides.
    # They remain global and never receive regional LoRA gates.
    if reflen:
        allow[:, r0:r1] = True
        allow[r0:r1, :] = True
    return allow, None


def _build_token_masks(bundle, segments, soft_masks, imglen, batch_rows, device,
                       reflen=0, layout="moss"):
    """Per-adapter gates for MOSS or Ideogram 4.6 token order."""
    txtlen = segments[-1][1]
    if layout == "ideogram46":
        length = txtlen + reflen + imglen
        text0, ref0, img0 = 0, txtlen, txtlen + reflen
    else:
        length = imglen + txtlen + reflen
        text0, ref0, img0 = imglen, imglen + txtlen, 0
    row = {}

    def bump(uid, vec):
        row[uid] = torch.maximum(row[uid], vec) if uid in row else vec

    for spec in bundle["loras"]:
        uid, weight = spec["uid"], spec["weight"]
        seg_idx, mask_idx = spec["seg"], spec["mask_idx"]
        vec = torch.zeros(length, device=device)
        if seg_idx is None:
            vec[img0:img0 + imglen] = weight
            vec[text0:text0 + txtlen] = weight
            if reflen:
                vec[ref0:ref0 + reflen] = weight
            if bundle.get("base_loras_exclude_regions") and len(soft_masks):
                union = soft_masks.max(dim=0).values
                vec[img0:img0 + imglen] = weight * (1.0 - union)
        else:
            vec[img0:img0 + imglen] = soft_masks[mask_idx] * weight
            s, e = segments[seg_idx]
            vec[text0 + s:text0 + e] = weight
            # Inline reference tokens intentionally remain zero.
        bump(uid, vec)

    out = {}
    if all(batch_rows):
        for uid, vec in row.items():
            out[uid] = vec[None, :, None]
    else:
        rows = torch.tensor(batch_rows, device=device, dtype=torch.float32)
        for uid, vec in row.items():
            out[uid] = (rows[:, None] * vec[None, :])[:, :, None]
    return out


# ---------------------------------------------------------------------------
# The diffusion-model wrapper (WrappersMP.DIFFUSION_MODEL)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------#
# Masked-attention strategy ladder (ported from sd-forge-krea2-regional).
#
# The one thing we NEVER do is let sdpa's silent math-backend fallback run:
# it materializes B*H*L*L fp32 attention (~15 GB/block at 1744x1248) and
# turns steps into half-minutes.  We probe each strategy once per sequence
# length and cache the winner:
#   1. fused sdpa + fp16 additive bias (what the efficient kernel wants)
#   2. fused sdpa + bool mask (half the memory of an additive float mask
#      and keeps sdpa's fused kernels eligible at large sequence lengths)
#   3. hand-tiled attention: exact, bounded memory, eligibility-proof
# ---------------------------------------------------------------------------#

_MASK_MODE: dict = {}       # (L, device, dtype) -> "add" | "bool" | "tiled"
_ADD_CACHE: dict = {}       # (id(mask), dtype) -> (mask, additive fp bias)
_ADD_CACHE_MAX = 4


def _additive_mask(mask: torch.Tensor, dtype) -> torch.Tensor:
    """Convert a bool mask to an additive fp bias (finfo.min at masked spots)."""
    key = (id(mask), dtype)
    got = _ADD_CACHE.get(key)
    # The entry keeps its source mask alive and checks identity: id() values are
    # reused after garbage collection and could return another run's mask.
    if got is None or got[0] is not mask or got[1].device != mask.device:
        while len(_ADD_CACHE) >= _ADD_CACHE_MAX:
            _ADD_CACHE.pop(next(iter(_ADD_CACHE)))
        neg = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
        got = torch.zeros(
            mask.shape, dtype=dtype, device=mask.device
        ).masked_fill_(~mask, neg)
        _ADD_CACHE[key] = (mask, got)
        return got
    return got[1]


def _tiled_attention(q, k, v, mask, tile=1024):
    """Exact masked attention in query tiles: bounded transient memory
    (~B*H*tile*L scores), low-precision matmuls, fp32 softmax via the
    fused dtype arg (no separate fp32 materialization). Immune to sdpa
    kernel-eligibility heuristics."""
    B, H, L, D = q.shape
    scale = D ** -0.5
    kt = k.transpose(-1, -2).contiguous()
    out = torch.empty_like(q)
    neg = torch.finfo(q.dtype).min
    for s in range(0, L, tile):
        e = min(s + tile, L)
        scores = torch.matmul(q[:, :, s:e], kt)
        scores.mul_(scale)
        mt = mask[:, :, s:e] if mask.shape[2] == L else mask
        scores.masked_fill_(~mt, neg)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        out[:, :, s:e] = torch.matmul(probs.to(v.dtype), v)
    return out


def _fused_sdpa(q, k, v, heads, mask):
    """Run fused sdpa with explicit kernel selection (exclude cudnn: several
    torch builds accept attn_mask on the cudnn backend and silently IGNORE it
    — regional isolation vanishes while everything looks fast and healthy)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    try:
        from comfy.sd import attention_function as _apt
    except Exception:
        from comfy.sd import attention_pytorch as _apt
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION,
                      SDPBackend.FLASH_ATTENTION]):
        return _apt(q, k, v, heads, mask=mask, skip_reshape=True)


def _mask_efficacy_ok(fn_name, dtype, device):
    """Prove the candidate path actually APPLIES masks: a mask that blocks
    everything except self-attention must change the output vs unmasked,
    and must match the exact tiled reference. Run once per mode probe."""
    try:
        torch.manual_seed(0)
        q = torch.randn(1, 2, 16, 8, dtype=dtype, device=device)
        k = torch.randn(1, 2, 16, 8, dtype=dtype, device=device)
        v = torch.randn(1, 2, 16, 8, dtype=dtype, device=device)
        eye = torch.eye(16, dtype=torch.bool, device=device)[None, None]
        m = eye if fn_name == "bool" else _additive_mask(eye, dtype)
        out_m = _fused_sdpa(q, k, v, 2, m)
        out_u = _fused_sdpa(q, k, v, 2, None)
        if (out_m - out_u).abs().max().item() < 1e-3:
            logging.warning(
                "[NouganMossRegional] %s-mask path IGNORES masks on this "
                "backend — rejected", fn_name)
            return False
        ref = _tiled_attention(q, k, v, eye)
        b, h, l, d = ref.shape
        ref = ref.transpose(1, 2).reshape(b, l, h * d)
        if (out_m - ref).abs().max().item() > (
                0.05 if dtype != torch.float32 else 1e-3):
            logging.warning(
                "[NouganMossRegional] %s-mask path DIVERGES from reference — "
                "rejected", fn_name)
            return False
        return True
    except Exception:
        return False


def _select_masked_sdpa(q, k, v, heads, bool_mask):
    """Probe mask strategies once per (L, device, dtype), then use the cached
    winner for every subsequent call at that sequence length."""
    L = q.shape[2]
    key = (L, str(q.device), str(q.dtype))
    mode = _MASK_MODE.get(key)
    if mode == "add":
        return _fused_sdpa(q, k, v, heads, _additive_mask(bool_mask, q.dtype))
    if mode == "bool":
        return _fused_sdpa(q, k, v, heads, bool_mask)
    if mode == "tiled":
        out = _tiled_attention(q, k, v, bool_mask)
        b, h, l, d = out.shape
        return out.transpose(1, 2).reshape(b, l, h * d)
    # probe once for this sequence length
    for name, fn in (
        ("add", lambda: _fused_sdpa(q, k, v, heads,
                                    _additive_mask(bool_mask, q.dtype))),
        ("bool", lambda: _fused_sdpa(q, k, v, heads, bool_mask)),
    ):
        try:
            if not _mask_efficacy_ok(name, q.dtype, q.device):
                continue
            out = fn()
            _MASK_MODE[key] = name
            logging.info(
                "[NouganMossRegional] masked attention @L=%d: fused sdpa "
                "(%s mask, efficacy verified)", L, name)
            return out
        except (RuntimeError, ImportError) as e:
            logging.info(
                "[NouganMossRegional] fused sdpa (%s mask) @L=%d rejected: "
                "%s", name, L, str(e)[:300])
            continue
    _MASK_MODE[key] = "tiled"
    logging.info(
        "[NouganMossRegional] masked attention @L=%d: fused kernels "
        "unavailable -> tiled attention (exact, bounded memory)", L)
    out = _tiled_attention(q, k, v, bool_mask)
    b, h, l, d = out.shape
    return out.transpose(1, 2).reshape(b, l, h * d)


def _native_reference_lengths(rest, kwargs):
    """Return (inline reference tokens, cached reference K/V tokens)."""
    refs = kwargs.get("ref_latents")
    if refs is None:
        for value in rest:
            if (isinstance(value, (list, tuple)) and len(value) > 0
                    and all(torch.is_tensor(v) for v in value)):
                refs = value
                break
    inline = 0
    for ref in refs or []:
        if torch.is_tensor(ref) and ref.ndim >= 4:
            inline += int(ref.shape[-2]) * int(ref.shape[-1])
    ref_kv = kwargs.get("ref_kv")
    cached = 0
    if torch.is_tensor(ref_kv) and ref_kv.ndim >= 5:
        cached = int(ref_kv.shape[3])
    # Except for the "index" methods, native MOSS turns ref_latents into cached
    # K/V inside forward (hooks, no inference mode), replacing any ref_kv.
    if inline and kwargs.get("ref_latents_method") not in (
            "index", "index_timestep_zero"):
        return 0, inline
    return inline, cached


def _ideogram_reference_info(model, kwargs):
    """Return (reference tokens, trimmed text tokens) for native Ideogram 4.6."""
    refs = kwargs.get("ref_latents")
    if not refs or getattr(model, "ref_latent_proj", None) is None:
        return 0, 0
    inline = 0
    for ref in refs:
        if torch.is_tensor(ref) and ref.ndim >= 4:
            # Native 4.6 packs each 2x2 latent-cell group into one ref token.
            inline += ((int(ref.shape[-2]) + 1) // 2) * \
                      ((int(ref.shape[-1]) + 1) // 2)
    # The causal encoder's final '<|im_start|>assistant\n' span is removed by
    # the native model whenever references are active.
    return inline, 3


def _merge_attention_mask(existing, regional):
    """Compose native padding/context bias with regional routing."""
    if existing is None:
        return regional
    if existing.dtype == torch.bool:
        existing = torch.zeros(existing.shape, dtype=regional.dtype,
                               device=existing.device).masked_fill_(
                                   ~existing, torch.finfo(regional.dtype).min)
    return regional + existing.to(device=regional.device, dtype=regional.dtype)


def _diffusion_wrapper(executor, x, timesteps, context, *args, **kwargs):
    transformer_options = kwargs.pop("transformer_options", None)
    rest = list(args)
    if transformer_options is None and rest and isinstance(rest[-1], dict):
        transformer_options = rest.pop()
    if transformer_options is None:
        transformer_options = {}
    bundle = transformer_options.get(BUNDLE_KEY)
    model = executor.class_obj
    backend = bundle.get("backend", "moss") if bundle is not None else "moss"
    text_trim = 0
    if backend == "ideogram46":
        reflen, text_trim = _ideogram_reference_info(model, kwargs)
        kv_reflen = 0
    else:
        reflen, kv_reflen = _native_reference_lengths(rest, kwargs)

    if (bundle is None or context is None
            or transformer_options.get(CONSUMED_KEY)
            or context.shape[1] != bundle["txt_total"] or x.ndim != 4):
        return executor(x, timesteps, context, *rest,
                        transformer_options=transformer_options, **kwargs)

    bs = x.shape[0]
    # Both native models receive an already packed VAE grid here: one target
    # token per latent cell (Ideogram's 2x2 VAE patches are packed beforehand).
    h_, w_ = int(x.shape[-2]), int(x.shape[-1])
    imglen = h_ * w_
    device = x.device
    cond_or_uncond = transformer_options.get("cond_or_uncond", [0])
    chunks = max(len(cond_or_uncond), 1)
    per = max(bs // chunks, 1)
    batch_rows = []
    for c in cond_or_uncond:
        batch_rows.extend([c == 0] * per)
    batch_rows = (batch_rows + [True] * bs)[:bs]
    if not any(batch_rows):
        # A separate uncond call must not reset the adaptive-mask state.
        return executor(x, timesteps, context, *rest,
                        transformer_options=transformer_options, **kwargs)

    segments = list(bundle["segments"])
    txtlen = bundle["txt_total"]
    if text_trim:
        # Native Ideogram drops this suffix only from the end of the combined
        # user prompt, so earlier segment offsets remain unchanged.
        s, e = segments[-1]
        segments[-1] = (s, max(s, e - text_trim))
        txtlen = max(0, txtlen - text_trim)
    ck = (h_, w_, bs, tuple(batch_rows), str(device), txtlen,
          reflen, kv_reflen, backend)
    rt = bundle.get("_rt")
    if rt is None or rt.get("key") != ck:
        rt = {"key": ck, "token_masks": None, "masks_built": False,
              "call": 0, "blk": 0, "aff": None, "refined": None,
              "last_t": None}
        bundle["_rt"] = rt
        if reflen or kv_reflen:
            logging.info("[NouganMossRegional] references active: %d inline + "
                         "%d cached tokens", reflen, kv_reflen)

    ad = bundle.get("adaptive") or {}
    ad_mode = ad.get("mode", "off")
    ad_steps = max(int(ad.get("steps", 2)), 1)
    t0 = float(timesteps.reshape(-1)[0])
    if rt["last_t"] is not None and t0 > rt["last_t"] + 1e-6:
        rt.update(call=0, aff=None, refined=None)
        if ad_mode != "off":
            rt.update(masks_built=False, token_masks=None)
        _ADD_CACHE.clear()
    rt["last_t"] = t0
    rt["call"] += 1
    rt["blk"] = 0

    restrict_now = bool(bundle["restrict_img_attn"]) and (
        t0 >= bundle.get("restrict_end_sigma", -1.0) - 1e-9)
    if rt.get("restrict_now") != restrict_now:
        rt["restrict_now"] = restrict_now
        rt["masks_built"] = False
        _ADD_CACHE.clear()

    capturing = (ad_mode != "off" and rt["refined"] is None
                 and rt["call"] <= ad_steps)
    if (ad_mode != "off" and rt["refined"] is None
            and rt["aff"] is not None and rt["call"] > ad_steps):
        base_soft = (torch.stack([_latent_mask(m, h_, w_, device)
                                  for m in bundle["masks"]])
                     if bundle["masks"] else torch.zeros(0, imglen, device=device))
        rt["refined"] = _finalize_adaptive(
            rt["aff"], base_soft, ad_mode,
            float(ad.get("threshold", 0.45)), h_, w_)
        rt.update(masks_built=False, token_masks=None)
        _ADD_CACHE.clear()

    if not rt["masks_built"]:
        soft = rt["refined"]
        if soft is None:
            soft = (torch.stack([_latent_mask(m, h_, w_, device)
                                 for m in bundle["masks"]])
                    if bundle["masks"] else torch.zeros(0, imglen, device=device))
        if bundle.get("exclusive_masks", True):
            soft = _exclusive_soft(soft)
        hard = soft > 0.5
        if backend == "ideogram46":
            allow, txt_allow = _build_allow_ideogram(
                segments, hard, imglen, rt.get("restrict_now", False), device,
                reflen=reflen)
        else:
            allow, txt_allow = _build_allow(
                segments, hard, imglen, rt.get("restrict_now", False), device,
                reflen=reflen, kv_reflen=kv_reflen)
        if all(batch_rows):
            joint = allow[None, None]
            txtm = txt_allow[None, None] if txt_allow is not None else None
        else:
            joint = allow[None].repeat(bs, 1, 1)
            txtm = (txt_allow[None].repeat(bs, 1, 1)
                    if txt_allow is not None else None)
            for i, regional in enumerate(batch_rows):
                if not regional:
                    joint[i] = True
                    if txtm is not None:
                        txtm[i] = True
            joint = joint[:, None]
            txtm = txtm[:, None] if txtm is not None else None
        rt.update(soft=soft, joint=joint, txtm=txtm, masks_built=True, hard=hard)
    soft, joint, txtm = rt["soft"], rt["joint"], rt["txtm"]

    if capturing:
        nblocks = len(model.layers)
        step_ = max(nblocks // 4, 1)
        capture_set = {nblocks // 3, nblocks // 3 + step_}
        rows_t = torch.tensor(batch_rows, device=device)

    prev_override = transformer_options.get("optimized_attention_override")

    def override(func, q, k, v, heads, mask=None, **kw):
        qlen = q.shape[2] if q.ndim == 4 else q.shape[1]
        klen = k.shape[2] if k.ndim == 4 else k.shape[1]
        qb = q.shape[0]
        sel = None
        if qlen == joint.shape[2] and klen == joint.shape[3]:
            sel = joint
            if capturing and qb == bs:
                blk = rt["blk"]
                rt["blk"] = blk + 1
                if blk in capture_set and len(segments) > 1:
                    with torch.no_grad():
                        if rt["aff"] is None:
                            rt["aff"] = torch.zeros(
                                len(segments) - 1, imglen,
                                dtype=torch.float32, device=q.device)
                        # MOSS calls before head reshape (3D); Ideogram 4.6
                        # supplies already reshaped 4D attention tensors.
                        if q.ndim == 3:
                            head_dim = q.shape[-1] // heads
                            qh = q.view(qb, qlen, heads, head_dim).transpose(1, 2)
                            kh = k.view(qb, klen, heads, head_dim).transpose(1, 2)
                        else:
                            qh, kh = q, k
                        if backend == "ideogram46":
                            q_img = qh[:, :, -imglen:]
                            text0 = 0
                        else:
                            q_img = qh[:, :, :imglen]
                            text0 = imglen
                        scale_ = q_img.shape[-1] ** -0.5
                        region_spans = list(segments[1:])
                        for chunk_start in range(0, len(region_spans), 4):
                            chunk = region_spans[chunk_start:chunk_start + 4]
                            k_chunks = [kh[:, :, text0 + s:text0 + e]
                                        for s, e in chunk]
                            k_cat = torch.cat(k_chunks, dim=2)
                            att = torch.einsum("bhid,bhjd->bhij", q_img, k_cat) * scale_
                            offset = 0
                            for ci, (s, e) in enumerate(chunk):
                                if e <= s:
                                    continue
                                ridx = chunk_start + ci
                                kl = e - s
                                att_r = att[:, :, :, offset:offset + kl]
                                offset += kl
                                a = att_r.amax(dim=3).float().mean(dim=1)
                                a = a[rows_t[:a.shape[0]]].sum(dim=0)
                                rt["aff"][ridx] += a
        elif txtm is not None and qlen == txtlen and klen == txtlen:
            sel = txtm
        if sel is not None and sel.shape[0] not in (1, qb):
            sel = None
        if sel is not None:
            mask = _merge_attention_mask(mask, _additive_mask(sel, q.dtype))
        if prev_override is not None:
            return prev_override(func, q, k, v, heads, mask=mask, **kw)
        return func(q, k, v, heads, mask=mask, **kw)

    if rt["token_masks"] is None:
        rt["token_masks"] = _build_token_masks(
            bundle, segments, soft, imglen, batch_rows, device, reflen=reflen,
            layout=backend)
    transformer_options[CONSUMED_KEY] = True
    transformer_options["optimized_attention_override"] = override
    CTX.token_masks = rt["token_masks"]
    CTX.txtlen = txtlen
    CTX.imglen = imglen
    CTX.reflen = reflen
    CTX.layout = backend
    try:
        return executor(x, timesteps, context, *rest,
                        transformer_options=transformer_options, **kwargs)
    finally:
        CTX.clear()
        transformer_options.pop(CONSUMED_KEY, None)
        if prev_override is None:
            transformer_options.pop("optimized_attention_override", None)
        else:
            transformer_options["optimized_attention_override"] = prev_override




# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Region Lock: latent-only structure/identity anchoring (no reference image)
# ---------------------------------------------------------------------------


def _make_region_lock(bundle, strength, start_percent, end_percent):
    """Post-CFG sampler hook that freezes each region's content once formed.

    At `start_percent` through the noise schedule the model has committed to
    each subject's identity/structure; we snapshot its predicted-clean latent
    (x0) and, until `end_percent`, pull the region back toward that snapshot:

        denoised += strength * mask * (snapshot - denoised)

    The mold is the model's OWN early prediction — no reference image, no VAE
    round-trip, no latent-space conversion (the snapshot already lives in
    sampler space). Late-step drift/mutation inside a region is suppressed;
    the background keeps refining freely. Masks follow adaptive refinement
    automatically when it's active. Sampler-level and weight-free, so it
    composes with the LoRA masking and stays fp8-safe.
    """
    state = {"snap": None, "last_sigma": None, "sig_start": None,
             "sig_end": None, "mask": None, "mask_key": None}

    def _lock_mask(denoised):
        h8, w8 = int(denoised.shape[-2]), int(denoised.shape[-1])
        rt = bundle.get("_rt") or {}
        soft = rt.get("soft", None)
        key = (h8, w8, id(soft) if soft is not None else None)
        if state["mask_key"] == key and state["mask"] is not None:
            return state["mask"]
        union = None
        if soft is not None and soft.numel() and len(rt.get("key", ())) >= 2:
            th, tw = rt["key"][0], rt["key"][1]
            u = soft.max(dim=0).values.view(1, 1, th, tw).float()
            union = torch.nn.functional.interpolate(
                u, size=(h8, w8), mode="bilinear", align_corners=False)
        elif bundle.get("masks"):
            ms = []
            for m in bundle["masks"]:
                mm = m
                if mm.ndim == 2:
                    mm = mm[None]
                ms.append(torch.nn.functional.interpolate(
                    mm[:1].float()[None], size=(h8, w8), mode="area")[0, 0])
            union = torch.stack(ms).max(dim=0).values[None, None]
        if union is None:
            union = torch.zeros(1, 1, h8, w8)
        # soft 3x3 edge so the freeze doesn't leave a hard seam
        union = torch.nn.functional.avg_pool2d(
            union, 3, stride=1, padding=1, count_include_pad=False)
        state["mask"] = union.clamp(0, 1)
        state["mask_key"] = key
        return state["mask"]

    def hook(args):
        denoised = args["denoised"]
        sigma = args["sigma"]
        sig = float(sigma.reshape(-1).max())
        if state["sig_start"] is None:
            try:
                ms = args["model"].model_sampling
                state["sig_start"] = float(ms.percent_to_sigma(start_percent))
                state["sig_end"] = float(ms.percent_to_sigma(end_percent))
            except Exception:
                return denoised  # exotic wrapper: fail open
        if state["last_sigma"] is not None and sig > state["last_sigma"] + 1e-6:
            state["snap"] = None  # new sampling run
        state["last_sigma"] = sig

        if sig > state["sig_start"]:
            return denoised  # too early: identity still forming
        if state["snap"] is None:
            state["snap"] = denoised.detach().clone()
            return denoised
        if sig < state["sig_end"]:
            return denoised  # released: let the model integrate seams
        mask = _lock_mask(denoised).to(device=denoised.device,
                                       dtype=denoised.dtype)
        while mask.ndim < denoised.ndim:
            mask = mask.unsqueeze(0)
        snap = state["snap"]
        if snap.shape != denoised.shape:  # batch changed mid-run: recapture
            state["snap"] = denoised.detach().clone()
            return denoised
        return denoised + float(strength) * mask * (snap - denoised)

    return hook


class NouganMossLoRA:
    """Chainable list of LoRA files to be applied regionally."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0,
                                       "step": 0.01}),
            },
            "optional": {"prev_loras": ("NOUGAN_MOSS_LORAS",)},
        }

    RETURN_TYPES = ("NOUGAN_MOSS_LORAS",)
    FUNCTION = "build"
    CATEGORY = "conditioning/nougan_moss_regional"

    def build(self, lora_name, strength, prev_loras=None):
        import folder_paths

        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        entry = {"sd": sd, "strength": strength, "label": lora_name}
        return (list(prev_loras or []) + [entry],)


class NouganMossRegionalPrompt:
    """One region: a prompt (CONDITIONING), a MASK, and optional LoRAs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "mask": ("MASK",),
            },
            "optional": {
                "loras": ("NOUGAN_MOSS_LORAS",),
                "prev_regions": ("NOUGAN_MOSS_REGIONS",),
            },
        }

    RETURN_TYPES = ("NOUGAN_MOSS_REGIONS",)
    FUNCTION = "build"
    CATEGORY = "conditioning/nougan_moss_regional"

    def build(self, conditioning, mask, loras=None, prev_regions=None):
        region = {
            "cond": conditioning[0][0],
            "cond_extra": dict(conditioning[0][1]),
            "mask": mask,
            "loras": list(loras or []),
        }
        return (list(prev_regions or []) + [region],)


def _clone_for_regional(model):
    return model.clone()


def _require_supported_model(model):
    """Return the native backend name, rejecting lookalike forward paths."""
    try:
        dm = model.get_model_object("diffusion_model")
    except Exception as exc:
        raise ValueError(
            "Nougan Moss Regional requires a native MOSS-Image or Ideogram "
            "4.6 Dev MODEL.") from exc
    name = type(dm).__name__
    if (name == "MOSSImage" and hasattr(dm, "layers")
            and hasattr(dm, "text_embedder")):
        return "moss"
    if name == "Ideogram4Transformer2DModel" and hasattr(dm, "layers"):
        if (getattr(dm, "ref_latent_proj", None) is not None
                and getattr(dm, "reference_latent_indicator", None) is not None):
            return "ideogram46"
        raise ValueError(
            "This node supports native Ideogram 4.6 Dev, identified by its "
            "reference-latent modules. Older Ideogram 4 checkpoints use a "
            "different release path and are not enabled.")
    raise ValueError(
        "Nougan Moss Regional requires ComfyUI's native MOSS-Image model "
        "(comfy.ldm.moss_image.model.MOSSImage) or native Ideogram 4.6 Dev "
        "(comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel with reference "
        "support). Legacy HF-directory plugins are not supported.")


class NouganMossApplyRegional:
    """Patch native MOSS-Image or Ideogram 4.6 for single-pass regions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "regions": ("NOUGAN_MOSS_REGIONS",),
                "restrict_img_attn": ("BOOLEAN", {"default": False,
                    "tooltip": "Block image<->image attention across regions. "
                               "Strongest anti-bleed lever; can look collaged."}),
                "exclusive_masks": ("BOOLEAN", {"default": False,
                    "tooltip": "Where grown/feathered region masks overlap, "
                               "each token keeps only its strongest region "
                               "(no double LoRA in the gap)."}),
                "adaptive_masks": (["off", "refine boxes",
                                    "free (ignore boxes)"],
                    {"default": "refine boxes",
                     "tooltip": "FreeFuse-style adaptive routing: watch where "
                                "the model actually places each subject during "
                                "the first steps (prompt-token/image-token "
                                "attention), then snap the region masks to "
                                "those silhouettes. 'refine boxes' keeps "
                                "discovery inside your (slightly grown) "
                                "boxes; 'free' lets regions land anywhere."}),
                "adaptive_steps": ("INT", {"default": 2, "min": 1, "max": 8,
                    "tooltip": "How many model calls to observe before "
                               "snapping the masks."}),
                "adaptive_threshold": ("FLOAT", {"default": 0.85, "min": 0.05,
                    "max": 0.95, "step": 0.05,
                    "tooltip": "Affinity cutoff (fraction of each region's "
                               "peak). Lower = larger discovered regions."}),
                "base_loras_exclude_regions": ("BOOLEAN", {"default": False,
                    "tooltip": "Style/base LoRAs apply everywhere EXCEPT "
                               "inside the subject regions — keeps a style "
                               "LoRA from contaminating character LoRAs."}),
                "region_lock_strength": ("FLOAT", {"default": 0.0, "min": 0.0,
                    "max": 1.0, "step": 0.05,
                    "tooltip": "Latent-only Region Lock: snapshot each "
                               "region's predicted-clean latent once identity "
                               "has formed and pull it back toward that "
                               "snapshot each step. Suppresses late-step "
                               "drift/mutation inside regions. 0 = off; "
                               "0.2-0.4 anchors, 0.7+ freezes hard."}),
                "region_lock_start": ("FLOAT", {"default": 0.25, "min": 0.0,
                    "max": 0.95, "step": 0.05,
                    "tooltip": "When (as a fraction of the schedule) to take "
                               "the snapshot."}),
                "region_lock_end": ("FLOAT", {"default": 0.70, "min": 0.05,
                    "max": 1.0, "step": 0.05,
                    "tooltip": "When to release the lock so the model can "
                               "integrate seams and lighting."}),
                "restrict_end_percent": ("FLOAT", {"default": 1.0,
                    "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "When restrict_img_attn is on: release the "
                               "image<->image isolation at this fraction of "
                               "the schedule. Identity locks in during the "
                               "restricted window; the open steps afterwards "
                               "integrate seams and lighting. 1.0 = "
                               "restricted for the whole run (classic). "
                               "0.4-0.6 is a good cohesion sweet spot."}),
            },
            "optional": {
                "base_loras": ("NOUGAN_MOSS_LORAS",),
                "unmaskable_layers": (["skip", "apply globally"],
                    {"default": "apply globally",
                     "tooltip": "Some LoRA layers (timestep/modulation "
                                "embedders from newer trainers) have no "
                                "spatial token axis and can't be region-"
                                "masked. 'skip' drops them from REGION "
                                "LoRAs (safest for isolation); 'apply "
                                "globally' keeps their full effect but it "
                                "touches the whole image."}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    FUNCTION = "apply"
    CATEGORY = "conditioning/nougan_moss_regional"

    def apply(self, model, conditioning, regions, restrict_img_attn,
              exclusive_masks=False, adaptive_masks="refine boxes", adaptive_steps=2,
              adaptive_threshold=0.85, base_loras_exclude_regions=False,
              region_lock_strength=0.0, region_lock_start=0.25,
              region_lock_end=0.70, restrict_end_percent=1.0,
              unmaskable_layers="apply globally", base_loras=None):
        if len(conditioning) != 1:
            logging.warning("[NouganMossRegional] base conditioning has %d entries; "
                            "using the first.", len(conditioning))
        base_cond, base_extra = conditioning[0][0], dict(conditioning[0][1])

        backend = _require_supported_model(model)
        m = _clone_for_regional(model)

        # ---- concatenate prompts, record segments ----
        chunks = [base_cond] + [r["cond"].to(base_cond) for r in regions]
        segments, off = [], 0
        for c in chunks:
            segments.append((off, off + c.shape[1]))
            off += c.shape[1]
        combined = torch.cat(chunks, dim=1)

        if backend == "ideogram46":
            # Ideogram's native model uses this mask to isolate padded text.
            # Every prompt was encoded separately, so concatenate its mask too
            # instead of accidentally applying only the base prompt's length.
            extras = [base_extra] + [r.get("cond_extra", {}) for r in regions]
            masks = [extra.get("attention_mask") for extra in extras]
            if any(mask is not None for mask in masks):
                first = next(mask for mask in masks if mask is not None)
                aligned = []
                for mask, chunk in zip(masks, chunks):
                    if mask is None:
                        mask = torch.ones(
                            chunk.shape[:2], dtype=first.dtype, device=first.device)
                    aligned.append(mask.to(device=first.device, dtype=first.dtype))
                base_extra["attention_mask"] = torch.cat(aligned, dim=1)

        # MOSS prompt/image weighting: one bias value per text token, so it has
        # to grow with the combined prompt or the native model crashes.
        if backend == "moss":
            extras = [base_extra] + [r.get("cond_extra", {}) for r in regions]
            biases = [extra.get("context_attention_bias") for extra in extras]
            first = next((b for b in biases if b is not None), None)
            if first is not None:
                base_extra["context_attention_bias"] = torch.cat([
                    first.new_zeros((first.shape[0], chunk.shape[1]))
                    if bias is None else
                    bias.to(first).expand(first.shape[0], -1)
                    for bias, chunk in zip(biases, chunks)], dim=1)

        # ---- attach LoRAs ----
        lora_specs = []
        for entry in (base_loras or []):
            uid = f"nmr{next(_UID)}"
            # Base LoRAs are whole-image adapters: non-spatial layers must not
            # inherit the regional default and silently disappear.
            n = _inject_lora(m, entry["sd"], uid, entry["strength"],
                             unmaskable="apply globally")
            logging.info("[NouganMossRegional] base lora '%s': %d layers",
                         entry["label"], n)
            lora_specs.append({"uid": uid, "weight": 1.0, "seg": None,
                               "mask_idx": None})
        for ridx, region in enumerate(regions):
            for entry in region["loras"]:
                uid = f"nmr{next(_UID)}"
                n = _inject_lora(m, entry["sd"], uid, entry["strength"],
                                 unmaskable=unmaskable_layers)
                logging.info("[NouganMossRegional] region %d lora '%s': %d layers",
                             ridx, entry["label"], n)
                lora_specs.append({"uid": uid, "weight": 1.0, "seg": ridx + 1,
                                   "mask_idx": ridx})

        # scheduled restrict: convert the percent to sigma space so it
        # tracks the real noise schedule at any step count. >=0.999 means
        # restricted for the whole run (sentinel -1: never release).
        restrict_end_sigma = -1.0
        if restrict_img_attn and restrict_end_percent < 0.999:
            try:
                ms = model.model.model_sampling
                restrict_end_sigma = float(
                    ms.percent_to_sigma(restrict_end_percent))
            except Exception:
                restrict_end_sigma = -1.0  # unknown sampling: never release

        bundle = {
            "backend": backend,
            "segments": segments,
            "txt_total": off,
            "masks": [r["mask"] for r in regions],
            "restrict_img_attn": restrict_img_attn,
            "restrict_end_sigma": restrict_end_sigma,
            "exclusive_masks": exclusive_masks,
            "base_loras_exclude_regions": base_loras_exclude_regions,
            "adaptive": {
                "mode": {"off": "off", "refine boxes": "refine",
                         "free (ignore boxes)": "free"}.get(
                             adaptive_masks, "off"),
                "steps": adaptive_steps,
                "threshold": adaptive_threshold,
            },
            "loras": lora_specs,
        }
        if region_lock_strength > 0:
            m.set_model_sampler_post_cfg_function(
                _make_region_lock(bundle, region_lock_strength,
                                  region_lock_start, region_lock_end))
        to = m.model_options.setdefault("transformer_options", {})
        to[BUNDLE_KEY] = bundle
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BUNDLE_KEY,
                               _diffusion_wrapper)

        return (m, [[combined, base_extra]])


NODE_CLASS_MAPPINGS = {
    "NouganMossLoRA": NouganMossLoRA,
    "NouganMossRegionalPrompt": NouganMossRegionalPrompt,
    "NouganMossApplyRegional": NouganMossApplyRegional,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NouganMossLoRA": "Nougan Moss Regional LoRA",
    "NouganMossRegionalPrompt": "Nougan Moss Regional Prompt",
    "NouganMossApplyRegional": "Nougan Moss Apply Regional",
}

"""NouganMoss Regional Detailer — subject-aware per-region refinement pass.

Supports native MOSS-Image and Ideogram 4.6. MOSS uses the exposed CFG and
scheduler settings. Ideogram automatically uses its native CFG-free schedule.

Run AFTER the first sampler + VAE decode. Two operating modes:

DETECTION MODE (recommended — connect `detection_masks` or `segs`):
  Feed it subject silhouettes from any detector (SAM3, Impact Pack
  UltralyticsDetector person/face models, etc). The node then:
    1. matches each detected subject to a Builder region by mask overlap
       (with a nearest-center fallback so subjects that DRIFTED out of
       their box still find their region),
    2. crops around the DETECTED subject — not the drawn box,
    3. resamples the crop with that region's prompt conditioning and its
       LoRAs applied plainly (single-subject crop, no token gating),
    4. composites back through the detected silhouette (grown/feathered),
       so only that subject's own pixels are repainted — never the
       background, never a neighbour that strayed into the box.
  Regions with no matching detection are left untouched.

BOX MODE (fallback — nothing connected to `detection_masks`/`segs`):
  Crops and composites by the Builder region masks themselves. Simple, but
  if subjects overlap each other's boxes this repaints whatever sits inside
  the box with that region's identity — which can CREATE bleed. Prefer
  detection mode for multi-character images.

Regions are processed back-to-front (Builder list order = depth), so the
front region wins where feathered composites meet.
"""

import logging

import torch
import torch.nn.functional as F

import comfy.sample
import comfy.samplers
import comfy.sd
import nodes

try:
    from .caption_utils import _grow_feather
    from .moss_regional import (_adapt_lora_sd_for_model,
                                _require_supported_model)
except ImportError:  # direct script execution / tests
    from caption_utils import _grow_feather
    from moss_regional import (_adapt_lora_sd_for_model,
                               _require_supported_model)


def _sample_detail_crop(model, seed, steps, cfg, sampler_name, scheduler,
                        positive, negative, latent, denoise, backend):
    """Sample a crop, selecting native Ideogram 4.6 settings automatically."""
    if backend != "ideogram46":
        return nodes.common_ksampler(
            model, seed, steps, cfg, sampler_name, scheduler, positive,
            negative, latent, denoise=denoise)[0]

    # Ideogram 4.6 is CFG-free and uses its own logit-normal schedule. Keep the
    # existing step count and sampler choice; CFG, scheduler, and negative
    # conditioning are intentionally irrelevant for this backend.
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    latent_image = comfy.sample.fix_empty_latent_channels(
        model, latent["samples"], latent.get("downscale_ratio_spacial"),
        latent.get("downscale_ratio_temporal"))
    noise = comfy.sample.prepare_noise(
        latent_image, seed, latent.get("batch_index"))
    schedule_steps = steps if denoise > 0.9999 else int(steps / denoise)
    sigmas = ideogram4_sigmas(
        schedule_steps, int(latent_image.shape[-1]) * 16,
        int(latent_image.shape[-2]) * 16, mu=1.25, std=2.25, alpha=0.25)
    if denoise <= 0.9999:
        # Match KSampler's img2img convention: generate the longer schedule,
        # then run only its final `steps` transitions at the requested denoise.
        sigmas = sigmas[-(steps + 1):]
    sampler = comfy.samplers.sampler_object(sampler_name)
    callback = nodes.latent_preview.prepare_callback(model, len(sigmas) - 1)
    samples = comfy.sample.sample_custom(
        model, noise, 1.0, sampler, sigmas, positive, [], latent_image,
        noise_mask=latent.get("noise_mask"), callback=callback,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _mask_bbox(mask, thresh=0.5):
    """(H, W) mask -> (x0, y0, x1, y1) pixel bounds of mask > thresh."""
    ys, xs = torch.where(mask > thresh)
    if xs.numel() == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _round16(v, lo=64):
    """Both supported models use 16 px target patches; keep crops aligned."""
    return max(lo, int(round(float(v) / 16.0)) * 16)


def _nhwc_resize(img, h, w):
    """(B, H, W, C) bicubic resize with antialias, clamped to [0, 1]."""
    x = img.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(h, w), mode="bicubic", antialias=True)
    return x.permute(0, 2, 3, 1).clamp(0, 1)


def _to_hw(m, H, W):
    """Any mask-ish tensor -> (H, W) float on cpu."""
    m = torch.as_tensor(m, dtype=torch.float32).cpu()
    while m.dim() > 2:
        m = m[0]
    if tuple(m.shape) != (H, W):
        m = F.interpolate(m[None, None], size=(H, W), mode="bilinear",
                          align_corners=False)[0, 0]
    return m.clamp(0, 1)


def _segs_to_masks(segs, H, W):
    """Duck-typed Impact-Pack SEGS -> list of (H, W) float masks.

    SEGS = (shape, [SEG, ...]); each SEG carries cropped_mask + crop_region.
    Parsed via getattr so we don't import (or depend on) Impact Pack."""
    out = []
    try:
        seg_list = segs[1]
    except (TypeError, IndexError):
        return out
    for s in seg_list or []:
        try:
            cm = getattr(s, "cropped_mask", None)
            cr = getattr(s, "crop_region", None)
            if cm is None or cr is None:
                continue
            m = torch.as_tensor(cm, dtype=torch.float32).cpu()
            while m.dim() > 2:
                m = m[0]
            x1, y1, x2, y2 = [int(v) for v in cr]
            x1 = max(0, min(x1, W)); x2 = max(x1 + 1, min(x2, W))
            y1 = max(0, min(y1, H)); y2 = max(y1 + 1, min(y2, H))
            if m.shape != (y2 - y1, x2 - x1):
                m = F.interpolate(m[None, None], size=(y2 - y1, x2 - x1),
                                  mode="bilinear", align_corners=False)[0, 0]
            full = torch.zeros(H, W)
            full[y1:y2, x1:x2] = m.clamp(0, 1)
            out.append(full)
        except Exception as e:
            logging.warning("[NouganMossDetailer] skipped a SEG: %s", e)
    return out


def _center(mask):
    ys, xs = torch.where(mask > 0.5)
    if xs.numel() == 0:
        return None
    return float(xs.float().mean()), float(ys.float().mean())


def _mask_area(mask, thresh=0.5):
    return int((mask > thresh).sum().item())


def _bbox_area(bbox):
    if bbox is None:
        return 0
    return max(0, int(bbox[2] - bbox[0])) * max(0, int(bbox[3] - bbox[1]))


def _head_focus_mask(mask, head_height_frac=0.38, top_margin_frac=0.02,
                     min_height_px=64):
    """Heuristic head/upper-face focus mask from a subject mask.

    Intended for large full-body detections where a whole-subject resample is
    too destructive. The output keeps only the upper head/face area, then the
    normal grow/feather path expands it slightly for hair and edges.
    """
    bbox = _mask_bbox(mask)
    if bbox is None:
        return mask
    x0, y0, x1, y1 = bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    head_h = max(int(round(bh * head_height_frac)),
                 min(min_height_px, bh), 1)
    head_y0 = max(y0, min(y1 - 1, int(round(y0 + bh * top_margin_frac))))
    head_y1 = min(y1, head_y0 + head_h)
    if head_y1 <= head_y0:
        return mask

    sub = (mask[head_y0:head_y1, x0:x1] > 0.5)
    ys, xs = torch.where(sub)
    if xs.numel() == 0:
        focus = torch.zeros_like(mask)
        focus[head_y0:head_y1, x0:x1] = mask[head_y0:head_y1, x0:x1]
        return focus.clamp(0, 1)

    # Centre horizontally on the actual upper-subject pixels, but keep some
    # shoulder/hair width instead of collapsing to a tiny face-only strip.
    left = int(xs.min()) + x0
    right = int(xs.max()) + x0 + 1
    upper_w = max(1, right - left)
    cx = float(xs.float().mean()) + x0
    target_w = max(upper_w, int(round(bw * 0.58)), 64)
    hx0 = max(x0, int(round(cx - target_w / 2.0)))
    hx1 = min(x1, hx0 + target_w)
    hx0 = max(x0, hx1 - target_w)

    focus = torch.zeros_like(mask)
    box = torch.zeros_like(mask)
    box[head_y0:head_y1, hx0:hx1] = 1.0
    focus = (mask.clamp(0, 1) * box).clamp(0, 1)
    if _mask_area(focus) < 64:
        # If the subject mask is sparse in the head area (e.g. imperfect
        # detector), fall back to the box itself rather than skipping.
        focus = box
    return focus.clamp(0, 1)


def _resolve_detail_mask(mask, mode, image_area,
                         auto_face_bbox_frac=0.18,
                         auto_skip_bbox_frac=0.60,
                         head_height_frac=0.38):
    """Return (resolved_mask, strategy_label) for detailing."""
    bbox = _mask_bbox(mask)
    if bbox is None:
        return None, "empty"
    bbox_frac = _bbox_area(bbox) / float(max(image_area, 1))

    if mode == "full region":
        return mask.clamp(0, 1), "full"
    if mode == "face/head only":
        return _head_focus_mask(mask, head_height_frac=head_height_frac), "head"

    # auto
    if bbox_frac >= auto_skip_bbox_frac:
        return None, "skip"
    if bbox_frac >= auto_face_bbox_frac:
        return _head_focus_mask(mask, head_height_frac=head_height_frac), "head"
    return mask.clamp(0, 1), "full"


def _match_detections(dets, region_masks):
    """Greedy 1:1 assignment: region index -> detection mask (or None).

    Pass 1 scores every (region, detection) pair by containment x coverage
    (how much of the subject sits in the box x how much of the box it
    fills) and assigns best-first. Pass 2 rescues DRIFTED subjects: any
    still-unmatched detection goes to the nearest still-unmatched region
    by center distance."""
    n_r, n_d = len(region_masks), len(dets)
    assign = {i: None for i in range(n_r)}
    if n_d == 0:
        return assign
    rbins = [rm > 0.5 for rm in region_masks]
    dbins = [d > 0.5 for d in dets]
    dareas = [max(int(d.sum().item()), 1) for d in dbins]
    rareas = [max(int(r.sum().item()), 1) for r in rbins]
    scored = []
    for i in range(n_r):
        for j in range(n_d):
            if dareas[j] < 64:
                continue
            inter = int((rbins[i] & dbins[j]).sum().item())
            if inter == 0:
                continue
            scored.append((inter / dareas[j] * (inter / rareas[i]), i, j))
    used_r, used_d = set(), set()
    for score, i, j in sorted(scored, reverse=True):
        if i in used_r or j in used_d:
            continue
        assign[i] = dets[j]
        used_r.add(i); used_d.add(j)
    # drift rescue: only pair a leftover subject with a *nearby* region.
    # An unbounded nearest-centre pass can assign the wrong prompt/LoRA to a
    # completely different person when one detection is missing.
    left_d = [j for j in range(n_d) if j not in used_d and dareas[j] >= 64]
    left_r = [i for i in range(n_r) if i not in used_r]
    if left_d and left_r:
        pairs = []
        for i in left_r:
            rc = _center(region_masks[i])
            rb = _mask_bbox(region_masks[i])
            if rc is None or rb is None:
                continue
            rw, rh = rb[2] - rb[0], rb[3] - rb[1]
            max_dist = max(32.0, 0.75 * (rw * rw + rh * rh) ** 0.5)
            for j in left_d:
                dc = _center(dets[j])
                if dc is None:
                    continue
                dist = ((rc[0] - dc[0]) ** 2 + (rc[1] - dc[1]) ** 2) ** 0.5
                if dist <= max_dist:
                    pairs.append((dist, i, j))
        for dist, i, j in sorted(pairs):
            if i in used_r or j in used_d:
                continue
            assign[i] = dets[j]
            used_r.add(i); used_d.add(j)
            logging.info("[NouganMossDetailer] region %d matched a drifted "
                         "subject %.0f px from its box", i + 1, dist)
    return assign


class NouganMossRegionalDetailer:
    """Detect -> match -> per-subject resample -> composite."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL", {
                    "tooltip": "The BASE model (NOT the output of Apply "
                               "Regional). Each region's LoRAs are applied "
                               "plainly to a clone per crop."}),
                "vae": ("VAE",),
                "regions": ("NOUGAN_MOSS_REGIONS", {
                    "tooltip": "From the Builder — carries each region's "
                               "conditioning, mask, and LoRAs."}),
                "seed": ("INT", {"default": 0, "min": 0,
                                 "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 30.0,
                                  "step": 0.1,
                                  "tooltip": "MOSS CFG. Ideogram 4.6 is always "
                                             "sampled CFG-free, so this value "
                                             "is ignored for that model."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {
                    "tooltip": "MOSS scheduler. Ideogram 4.6 automatically "
                               "uses its native resolution-aware schedule."}),
                "denoise": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0,
                    "step": 0.01,
                    "tooltip": "How much to redraw per subject. Lower "
                               "values are safer for the new auto mode: "
                               "0.12-0.18 is a conservative clean-up pass; "
                               "0.2-0.25 pushes harder on likeness; 0.35+ "
                               "starts recomposing inside the mask."}),
            },
            "optional": {
                "detection_masks": ("MASK", {
                    "tooltip": "One mask per detected subject (SAM3, "
                               "SEGS-to-Mask-Batch...). Connecting this "
                               "switches the node to detection mode: crops "
                               "follow the detected subjects and only their "
                               "silhouettes are repainted."}),
                "segs": ("SEGS", {
                    "tooltip": "Impact Pack detections (person/face). Used "
                               "when detection_masks is not connected."}),
                "base_conditioning": ("CONDITIONING", {
                    "tooltip": "Optional: the Builder's base_conditioning, "
                               "used as the conditioning-extras template "
                               "and zeroed-negative fallback."}),
                "negative": ("CONDITIONING",),
                "crop_padding": ("FLOAT", {"default": 0.25, "min": 0.0,
                    "max": 1.0, "step": 0.05,
                    "tooltip": "Context around the subject, as a fraction "
                               "of its bbox's longer side."}),
                "detail_size": ("INT", {"default": 1024, "min": 256,
                    "max": 4096, "step": 16,
                    "tooltip": "The crop is resampled with its longer side "
                               "at this resolution."}),
                "feather_px": ("INT", {"default": 24, "min": 0, "max": 256,
                    "tooltip": "Composite feather at image resolution."}),
                "mask_grow_px": ("INT", {"default": 8, "min": 0, "max": 128,
                    "tooltip": "Detection mode: grow the detected "
                               "silhouette before feathering so hair/edges "
                               "get repainted too."}),
                "detail_target": (["auto", "full region", "face/head only"], {
                    "default": "auto",
                    "tooltip": "Auto is the new safe default: small regions "
                               "detail normally, large character/full-body "
                               "regions detail only the face/head area, and "
                               "huge regions are skipped to avoid a second "
                               "full regeneration pass."}),
                "auto_face_bbox_frac": ("FLOAT", {"default": 0.18, "min": 0.02,
                    "max": 1.0, "step": 0.01,
                    "tooltip": "Auto mode: if a region bbox covers at least "
                               "this fraction of the full image, switch from "
                               "full-region detailing to face/head-only."}),
                "auto_skip_bbox_frac": ("FLOAT", {"default": 0.60, "min": 0.05,
                    "max": 1.0, "step": 0.01,
                    "tooltip": "Auto mode: if a region bbox covers at least "
                               "this fraction of the full image, skip it "
                               "entirely unless you force full region."}),
                "head_height_frac": ("FLOAT", {"default": 0.38, "min": 0.10,
                    "max": 0.80, "step": 0.01,
                    "tooltip": "When face/head-only is used, keep roughly "
                               "this top fraction of the subject bbox."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "applied_masks")
    FUNCTION = "detail"
    CATEGORY = "conditioning/nougan_moss_regional"

    def detail(self, image, model, vae, regions, seed, steps, cfg,
               sampler_name, scheduler, denoise, detection_masks=None,
               segs=None, base_conditioning=None, negative=None,
               crop_padding=0.25, detail_size=1024, feather_px=24,
               mask_grow_px=8, detail_target="auto",
               auto_face_bbox_frac=0.18, auto_skip_bbox_frac=0.60,
               head_height_frac=0.38):

        B, H, W, _ = image.shape
        union = torch.zeros(B, H, W)
        if not regions or denoise <= 0.0:
            return (image, union)
        out = image.clone()
        backend = _require_supported_model(model)

        base_dict = {}
        try:
            if base_conditioning and len(base_conditioning[0]) > 1:
                base_dict = dict(base_conditioning[0][1])
        except (TypeError, IndexError):
            pass
        # these are sized to the base prompt's tokens, not to a region's
        base_dict.pop("attention_mask", None)
        base_dict.pop("context_attention_bias", None)

        # ---- detections (subject silhouettes), if provided ----
        dets = []
        if detection_masks is not None:
            dm = detection_masks
            if dm.dim() == 2:
                dm = dm[None]
            dets = [_to_hw(dm[j], H, W) for j in range(dm.shape[0])]
        elif segs is not None:
            dets = _segs_to_masks(segs, H, W)
        detection_mode = len(dets) > 0
        if (detection_masks is not None or segs is not None) \
                and not detection_mode:
            logging.warning("[NouganMossDetailer] detector input connected but "
                            "yielded no usable masks — nothing detailed. "
                            "(Box mode would risk cross-region bleed, so it "
                            "is not used as a silent fallback.)")
            return (out, union)

        valid_regions = [(idx, r, _to_hw(r["mask"], H, W))
                         for idx, r in enumerate(regions)
                         if r and r.get("mask") is not None]
        region_masks = [item[2] for item in valid_regions]
        if detection_mode:
            assign = _match_detections(dets, region_masks)
            matched = sum(1 for v in assign.values() if v is not None)
            logging.info("[NouganMossDetailer] matched %d/%d detections to %d "
                         "regions", matched, len(dets), len(region_masks))

        # back-to-front: the front region (index 0, top of the Builder
        # list) composites LAST and wins where feathered edges meet.
        order = list(range(len(region_masks)))[::-1]

        for b in range(B):
            for local_ridx in order:
                ridx, reg, region_mask = valid_regions[local_ridx]
                reg = reg or {}
                cond = reg.get("cond")
                if cond is None:
                    continue
                if detection_mode:
                    m = assign.get(local_ridx)
                    if m is None:
                        continue  # subject not found: leave pixels alone
                else:
                    m = region_mask
                resolved_mask, strategy = _resolve_detail_mask(
                    m, detail_target, H * W,
                    auto_face_bbox_frac=auto_face_bbox_frac,
                    auto_skip_bbox_frac=auto_skip_bbox_frac,
                    head_height_frac=head_height_frac)
                if resolved_mask is None:
                    logging.info("[NouganMossDetailer] region %d skipped by %s "
                                 "target policy", ridx + 1, detail_target)
                    continue
                bbox = _mask_bbox(resolved_mask)
                if bbox is None:
                    continue
                x0, y0, x1, y1 = bbox
                pad = int(round(crop_padding * max(x1 - x0, y1 - y0)))
                x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
                x1 = min(W, x1 + pad); y1 = min(H, y1 + pad)
                cw, ch = x1 - x0, y1 - y0
                if cw < 16 or ch < 16:
                    continue

                # Resolution cap: when the crop's longer side exceeds
                # detail_size, sample at detail_size and bicubic-upscale the
                # result back to crop size. At low denoise (<=0.30) the base
                # pixels dominate, so the quality seam from sub-native
                # sampling is negligible. This is the single biggest
                # speedup for large subjects (e.g. 1440x2160 -> 1024).
                longer = max(cw, ch)
                if longer > detail_size:
                    scale = detail_size / float(longer)  # < 1.0: downscale
                else:
                    scale = max(1.0, detail_size / float(longer))
                tw = _round16(cw * scale)
                th = _round16(tw * ch / cw)
                # Always take context from the immutable first-pass image.
                # Otherwise overlapping subjects recursively consume prior
                # detail passes and amplify texture/identity drift.
                crop = image[b:b + 1, y0:y1, x0:x1, :3]
                crop_up = _nhwc_resize(crop, th, tw)

                # Anchor the context during sampling, not just at the final
                # pixel composite. Without a latent noise mask the entire
                # padded crop is re-noised, so the model can reinterpret pose
                # and surroundings even though those pixels are discarded.
                sample_mm = resolved_mask[y0:y1, x0:x1]
                grow = mask_grow_px if detection_mode else 0
                if grow > 0 or feather_px > 0:
                    sample_mm = _grow_feather(sample_mm, grow, feather_px)
                noise_mask = F.interpolate(
                    sample_mm[None, None], size=(th, tw), mode="bilinear",
                    align_corners=False).clamp(0, 1)
                latent = {"samples": vae.encode(crop_up),
                          "noise_mask": noise_mask}

                # Inherit the model's existing sampling/shift unchanged.
                m_model = model
                # Region LoRAs apply plainly to this single-subject crop.
                for e in reg.get("loras") or []:
                    try:
                        lora_sd = _adapt_lora_sd_for_model(e["sd"], m_model)
                        m_model = comfy.sd.load_lora_for_models(
                            m_model, None, lora_sd,
                            float(e.get("strength", 1.0)), 0.0)[0]
                    except Exception as err:
                        logging.warning(
                            "[NouganMossDetailer] lora '%s' failed to apply: %s",
                            e.get("label", "?"), err)

                # Base extras can carry global references; region extras must
                # win for token-length-specific values such as attention_mask.
                cond_extra = dict(base_dict)
                cond_extra.update(reg.get("cond_extra") or {})
                pos = [[cond, cond_extra]]
                neg = negative
                if backend == "ideogram46":
                    neg = []  # native CFG-free path never evaluates a negative
                elif neg is None:
                    nd = dict(cond_extra)
                    if isinstance(nd.get("pooled_output"), torch.Tensor):
                        nd["pooled_output"] = torch.zeros_like(
                            nd["pooled_output"])
                    neg = [[torch.zeros_like(cond), nd]]

                import time as _time
                _t0 = _time.time()
                samples = _sample_detail_crop(
                    m_model, (seed + ridx) % (1 << 64), steps, cfg, sampler_name,
                    scheduler, pos, neg, latent, denoise, backend)
                det = vae.decode(samples["samples"])
                # video VAEs (e.g. Wan) decode to (B, T, H, W, C); flatten
                # the frame dim like core VAEDecode does and keep frame 0
                if det.dim() == 5:
                    det = det.reshape(-1, det.shape[-3], det.shape[-2],
                                      det.shape[-1])[:1]
                if det.shape[1] != th or det.shape[2] != tw:
                    det = det[:, :th, :tw, :]
                det = _nhwc_resize(det[:, :, :, :3], ch, cw).to(out)

                mm = sample_mm
                mm4 = mm.clamp(0, 1).to(out)[None, :, :, None]
                out[b:b + 1, y0:y1, x0:x1, :3] = \
                    det * mm4 + out[b:b + 1, y0:y1, x0:x1, :3] * (1 - mm4)
                union[b, y0:y1, x0:x1] = torch.maximum(
                    union[b, y0:y1, x0:x1], mm.clamp(0, 1).cpu())
                logging.info("[NouganMossDetailer] region %d (%s): %dx%d crop "
                             "sampled at %dx%d in %.1fs", ridx + 1,
                             strategy, cw, ch, tw, th, _time.time() - _t0)

        return (out, union)


DETAILER_NODE_CLASS_MAPPINGS = {
    "NouganMossRegionalDetailer": NouganMossRegionalDetailer,
}
DETAILER_NODE_DISPLAY_NAME_MAPPINGS = {
    "NouganMossRegionalDetailer": "Nougan Moss Regional Detailer",
}

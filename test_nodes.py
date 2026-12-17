"""CPU integration tests against ComfyUI's real native MOSS-Image module.

Run with: COMFYUI_PATH=/path/to/ComfyUI python test_nodes.py
"""
import os
import sys

sys.path.insert(0, os.environ.get("COMFYUI_PATH", os.path.expanduser("~/ComfyUI")))
from comfy.cli_args import args
args.cpu = True

import torch
import comfy.ops
import comfy.patcher_extension
import comfy.model_patcher
from comfy.patcher_extension import WrappersMP
from comfy.ldm.moss_image.model import MOSSImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_regional as mr

torch.manual_seed(0)
CFG = dict(dim=64, ffn_dim=96, num_heads=4, num_layers=2,
           text_dim=24, latent_channels=8, fused_qkv=False)
model = MOSSImage(**CFG, dtype=torch.float32, device="cpu",
                  operations=comfy.ops.disable_weight_init)
for p in model.parameters():
    torch.nn.init.normal_(p, std=0.08)
model.eval()

B, H, W = 2, 4, 4
imglen = H * W
segments = [(0, 3), (3, 5), (5, 7)]
txtlen = 7
x = torch.randn(B, 8, H, W)
timesteps = torch.full((B,), 0.5)
context = torch.randn(B, txtlen, 24)
m1 = torch.zeros(64, 64); m1[:, :32] = 1.0
m2 = torch.zeros(64, 64); m2[:, 32:] = 1.0


def run(dm, latent, ts, ctx, options=None, **kwargs):
    with torch.no_grad():
        return dm.forward(latent, ts, ctx,
                          transformer_options=options or {}, **kwargs)


def opts(bundle, cond_or_uncond=(0,)):
    to = {mr.BUNDLE_KEY: bundle, "cond_or_uncond": list(cond_or_uncond)}
    comfy.patcher_extension.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL, mr.BUNDLE_KEY, mr._diffusion_wrapper, to)
    return to


def bundle(loras=(), restrict=False, masks=(m1, m2)):
    return {"segments": segments, "txt_total": txtlen,
            "masks": list(masks), "restrict_img_attn": restrict,
            "loras": list(loras)}


baseline = run(model, x, timesteps, context)

# 1. Negative/other conditioning must pass through byte-for-byte.
neg = torch.randn(B, 5, 24)
neg_ref = run(model, x, timesteps, neg)
neg_out = run(model, x, timesteps, neg, opts(bundle()))
assert torch.equal(neg_ref, neg_out)
print("1) non-matching conditioning passthrough: ok")

# 2. One base segment and no regions is an all-allow mask.
trivial = {"segments": [(0, txtlen)], "txt_total": txtlen, "masks": [],
           "restrict_img_attn": False, "loras": []}
out_trivial = run(model, x, timesteps, context, opts(trivial))
assert (out_trivial - baseline).abs().max() < 1e-5
print("2) trivial regional mask equals baseline: ok")

# 3. Regional attention engages; restricted image attention localizes prompts.
out_regional = run(model, x, timesteps, context, opts(bundle()))
assert (out_regional - baseline).abs().max() > 1e-5
ctx_changed = context.clone()
ctx_changed[:, 5:7] = torch.randn_like(ctx_changed[:, 5:7])
out_changed = run(model, x, timesteps, ctx_changed,
                  opts(bundle(restrict=True)))
out_reference = run(model, x, timesteps, context,
                    opts(bundle(restrict=True)))
diff = (out_changed - out_reference).abs().sum(dim=1)
assert diff[:, :, :W // 2].max() < 1e-5
assert diff[:, :, W // 2:].max() > 1e-5
print("3) regional engagement + prompt/image isolation: ok")

# 4. Fused-QKV LoRA on a separate-QKV model, plus an FFN adapter.
class Container(torch.nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm

container = Container(model)
patcher = comfy.model_patcher.ModelPatcher(
    container, load_device="cpu", offload_device="cpu")
keys_before = set(container.state_dict())
rank = 2
sd = {
    "diffusion_model.layers.0.proj.qkv.lora_A.weight": torch.randn(rank, 64) * 0.2,
    "diffusion_model.layers.0.proj.qkv.lora_B.weight": torch.randn(192, rank) * 0.2,
    "diffusion_model.layers.0.proj.qkv.alpha": torch.tensor(2.0),
    "lora_unet_layers_0_proj_ffn_down.lora_down.weight": torch.randn(rank, 96) * 0.2,
    "lora_unet_layers_0_proj_ffn_down.lora_up.weight": torch.randn(64, rank) * 0.2,
}
n = mr._inject_lora(patcher, sd, "char", 1.0)
assert n == 4, n                         # q, k, v + ffn_down
patcher.patch_model(device_to="cpu")
assert isinstance(model.layers[0].proj["q"], mr._RegionalLoRAMixin)
assert set(container.state_dict()) == keys_before
inert = run(model, x, timesteps, context)
assert (inert - baseline).abs().max() < 1e-6
print("4) fused QKV -> separate QKV + inert-without-context: ok")

# 5. Regional LoRA stays in its own image region.
specs = [{"uid": "char", "weight": 1.0, "seg": 1, "mask_idx": 0}]
out_lora = run(model, x, timesteps, context,
               opts(bundle(loras=specs, restrict=True)))
out_plain = run(model, x, timesteps, context,
                opts(bundle(restrict=True)))
diff = (out_lora - out_plain).abs().sum(dim=1)
assert diff[:, :, :W // 2].max() > 1e-5
assert diff[:, :, W // 2:].max() < 5e-5
print("5) regional LoRA locality: ok")

# 6. Mixed cond/uncond batches leave uncond rows clean; unpatch restores modules.
mixed = run(model, x, timesteps, context,
            opts(bundle(loras=specs), cond_or_uncond=(0, 1)))
row_ref = run(model, x, timesteps, context)
assert (mixed[1] - row_ref[1]).abs().max() < 1e-6
assert (mixed[0] - row_ref[0]).abs().max() > 1e-5
patcher.unpatch_model()
assert not isinstance(model.layers[0].proj["q"], mr._RegionalLoRAMixin)
print("6) mixed batch + clean unpatch: ok")

# 7. Adaptive capture works with MOSS's pre-head-reshape 3D hook tensors.
adaptive = bundle(restrict=True)
adaptive["adaptive"] = {"mode": "refine", "steps": 1, "threshold": 0.3}
to_adaptive = opts(adaptive)
for value in (0.9, 0.6, 0.3):
    run(model, x, torch.full((B,), value), context, to_adaptive)
rt = adaptive["_rt"]
assert rt["aff"] is not None and rt["aff"].abs().sum() > 0
assert rt["refined"] is not None and rt["refined"].shape == (2, imglen)
run(model, x, torch.full((B,), 0.95), context, to_adaptive)
assert rt["call"] == 1 and rt["refined"] is None
print("7) adaptive capture/refine/reset on real MOSS: ok")

# 8. Exclusive masks and base-LoRA exclusion use image-first token offsets.
soft = torch.zeros(2, imglen)
soft[0, :10] = 0.9
soft[1, 8:14] = 0.6
exclusive = mr._exclusive_soft(soft)
assert (exclusive[0, 8:10] == 0.9).all()
assert (exclusive[1, 8:10] == 0).all()
base_bundle = {"loras": [{"uid": "base", "weight": 1.0,
                          "seg": None, "mask_idx": None}],
               "base_loras_exclude_regions": True}
base_soft = soft.clone()
base_soft[0, :10] = 1.0
token_masks = mr._build_token_masks(base_bundle, segments, base_soft, imglen,
                                    [True], "cpu", reflen=4)
vec = token_masks["base"][0, :, 0]
assert vec[0] == 0 and vec[15] == 1       # target tokens
assert torch.all(vec[imglen:imglen + txtlen] == 1)
assert torch.all(vec[-4:] == 1)           # base LoRA covers inline refs
print("8) exclusivity + image-first base-LoRA masks: ok")

# 9. Text refiner adapters use the text subsequence, not image tokens.
patcher_text = comfy.model_patcher.ModelPatcher(
    container, load_device="cpu", offload_device="cpu")
sd_text = {
    "diffusion_model.text_embedder.blocks.0.qkv.lora_A.weight": torch.randn(2, 64) * 0.2,
    "diffusion_model.text_embedder.blocks.0.qkv.lora_B.weight": torch.randn(192, 2) * 0.2,
}
assert mr._inject_lora(patcher_text, sd_text, "text", 1.0) == 1
patcher_text.patch_model(device_to="cpu")
text_specs = [{"uid": "text", "weight": 1.0, "seg": 1, "mask_idx": 0}]
out_text = run(model, x, timesteps, context,
               opts(bundle(loras=text_specs, restrict=True)))
out_no_text = run(model, x, timesteps, context,
                  opts(bundle(restrict=True)))
diff = (out_text - out_no_text).abs().sum(dim=1)
assert diff[:, :, :W // 2].max() > 1e-5
assert diff[:, :, W // 2:].max() < 5e-5
patcher_text.unpatch_model()
print("9) text-embedder LoRA subsequence routing: ok")

# 10. Separate q/k/v adapters fuse for repackaged fused-QKV checkpoints.
fused_model = MOSSImage(**dict(CFG, fused_qkv=True), dtype=torch.float32,
                        device="cpu", operations=comfy.ops.disable_weight_init)
fused_container = Container(fused_model)
fused_patcher = comfy.model_patcher.ModelPatcher(
    fused_container, load_device="cpu", offload_device="cpu")
separate_sd = {}
shared_down = torch.randn(2, 64) * 0.1
for name in ("q", "k", "v"):
    separate_sd[f"transformer.layers.0.proj.{name}.lora_A.weight"] = shared_down
    separate_sd[f"transformer.layers.0.proj.{name}.lora_B.weight"] = torch.randn(64, 2) * 0.1
assert mr._inject_lora(fused_patcher, separate_sd, "fused", 1.0) == 1
pending = fused_patcher.object_patches["diffusion_model.layers.0.proj.qkv"]
wa, wb = pending.regional_adapters["fused"][1:3]
assert torch.equal(wa, shared_down) and wb.shape == (192, 2)
print("10) separate QKV -> fused QKV: ok")

# 11. Native inline references and cached reference K/Vs both fit the mask.
ref = torch.randn(B, 8, 2, 2)
inline_bundle = bundle(restrict=True)
inline_out = run(model, x, timesteps, context, opts(inline_bundle),
                 ref_latents=[ref], ref_latents_method="index")
assert inline_out.shape == x.shape
assert inline_bundle["_rt"]["joint"].shape[-2:] == (27, 27)
ref_kv = model.preprocess_refs([ref], {})
cached_bundle = bundle(restrict=True)
cached_out = run(model, x, timesteps, context, opts(cached_bundle),
                 ref_kv=ref_kv, ref_latents=[],
                 ref_latents_method="index_timestep_zero")
assert cached_out.shape == x.shape
assert cached_bundle["_rt"]["joint"].shape[-2:] == (23, 27)
regional_tm = mr._build_token_masks(
    {"loras": [{"uid": "r", "weight": 1.0, "seg": 1, "mask_idx": 0}]},
    segments, torch.stack([mr._latent_mask(m1, H, W, "cpu"),
                           mr._latent_mask(m2, H, W, "cpu")]),
    imglen, [True], "cpu", reflen=4)
assert torch.all(regional_tm["r"][0, -4:, 0] == 0)
print("11) inline + cached reference routing: ok")

# 12. Existing MOSS context-attention bias is combined, not overwritten.
bias = torch.zeros(B, txtlen)
bias[:, 1] = 0.2
bias_bundle = bundle(restrict=True)
biased = run(model, x, timesteps, context, opts(bias_bundle),
             context_attention_bias=bias)
assert biased.shape == x.shape
assert torch.isfinite(biased).all()
print("12) context-attention bias composition: ok")

# 13. LoKr math and region-lock behavior remain model-independent.
for a1, b1, a2, b2 in ((2, 4, 4, 2), (3, 5, 7, 2)):
    w1, w2 = torch.randn(a1, b1), torch.randn(a2, b2)
    sample = torch.randn(2, 5, b1 * b2)
    expected = sample @ torch.kron(w1, w2).T
    assert (mr._kron_apply(sample, w1, w2) - expected).abs().max() < 1e-4
print("13) LoKr activation math: ok")

# 14. Public Apply Regional node: concatenate conditionings, register the
# wrapper, execute the returned model patcher, and restore the base model.
node_patcher = comfy.model_patcher.ModelPatcher(
    container, load_device="cpu", offload_device="cpu")
node_regions = [
    {"cond": context[:, 3:5].clone(), "mask": m1, "loras": []},
    {"cond": context[:, 5:7].clone(), "mask": m2, "loras": []},
]
node_model, node_conditioning = mr.NouganMossApplyRegional().apply(
    model=node_patcher,
    conditioning=[[context[:, :3].clone(), {"source": "base"}]],
    regions=node_regions,
    restrict_img_attn=True,
    exclusive_masks=True,
    adaptive_masks="off",
    adaptive_steps=2,
    adaptive_threshold=0.85,
    base_loras_exclude_regions=False,
    region_lock_strength=0.0,
    region_lock_start=0.25,
    region_lock_end=0.70,
    restrict_end_percent=1.0,
    unmaskable_layers="skip",
    base_loras=None,
)
node_combined = node_conditioning[0][0]
assert node_combined.shape == (B, txtlen, 24)
assert torch.equal(node_combined, context)
assert node_conditioning[0][1]["source"] == "base"
node_bundle = node_model.model_options["transformer_options"][mr.BUNDLE_KEY]
assert node_bundle["segments"] == [(0, 3), (3, 5), (5, 7)]
assert node_bundle["adaptive"]["mode"] == "off"
assert node_model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)

node_model.patch_model(device_to="cpu")
try:
    # This is the same ModelPatcher-to-transformer-options merge used by
    # ComfyUI's sampler preparation before the real diffusion-model call.
    from comfy.sampler_helpers import prepare_model_patcher
    prepare_model_patcher(node_model, [], node_model.model_options)
    node_options = node_model.model_options["transformer_options"]
    node_options["cond_or_uncond"] = [0]
    node_reference = run(model, x, timesteps, node_combined, node_options)
    node_changed_context = node_combined.clone()
    node_changed_context[:, 5:7] = torch.randn_like(node_changed_context[:, 5:7])
    node_changed = run(model, x, timesteps, node_changed_context, node_options)
    node_diff = (node_changed - node_reference).abs().sum(dim=1)
    assert node_diff[:, :, :W // 2].max() < 1e-5
    assert node_diff[:, :, W // 2:].max() > 1e-5
finally:
    node_model.unpatch_model()
restored = run(model, x, timesteps, context)
assert (restored - baseline).abs().max() < 1e-6
print("14) Apply Regional node end-to-end + clean restoration: ok")

print("\nAll native MOSS regional tests passed.")


# Regression: base LoRAs are whole-image, so non-maskable layers must be patched.
_orig_require = mr._require_native_moss
mr._require_native_moss = lambda m: model
try:
    _p = comfy.model_patcher.ModelPatcher(
        Container(model), load_device="cpu", offload_device="cpu")
    _o, _i = model.video_embedder.weight.shape
    _e = {"sd": {"diffusion_model.video_embedder.lora_A.weight": torch.randn(2, _i),
                 "diffusion_model.video_embedder.lora_B.weight": torch.randn(_o, 2)},
          "strength": 1.0, "label": "base-global"}
    _out, _ = mr.NouganMossApplyRegional().apply(
        _p, [[torch.randn(1, 3, 24), {}]], [], False,
        region_lock_strength=0.0, base_loras=[_e])
    assert "diffusion_model.video_embedder.weight" in _out.patches, _out.patches.keys()
finally:
    mr._require_native_moss = _orig_require
print("15) base LoRA non-maskable layers applied globally: ok")

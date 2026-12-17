# Nougan Moss Regional

Regional prompting and **per-region LoRAs** for **MOSS-Image** in ComfyUI, using a single model pass per sampling step.

Adapted from [ComfyUI-Krea2-Regional](https://github.com/januspluto/ComfyUI-Krea2-Regional), with a MOSS-native backend and layout prompts.

## What it does

- Draw rectangular or freehand-lasso regions on a canvas.
- Give each region its own prompt, exact rendered text, and LoRAs.
- Keep a shared base prompt for scene coherence.
- Concatenate all prompt tokens and route them with a joint attention mask.
- Gate LoRA deltas per token instead of applying every character LoRA globally.
- Optionally refine boxes into subject-shaped masks during the early steps.
- Optionally run a detector-guided second-pass detailer.

MOSS-Image's native sequence is `[target image | text | optional inline references]`. The implementation also handles cached reference key/value tensors, whose attention keys are appended without adding query tokens.

## Requirements

- A current ComfyUI with **native MOSS-Image support** (ComfyUI 0.42.0 or later).
- Native MOSS-Image model, Qwen3.5 text encoder, and FLUX.2 VAE.
- No additional Python package installed by this node pack.

The MODEL must use ComfyUI's native `comfy.ldm.moss_image.model.MOSSImage` implementation. GGUF/quantized checkpoints work when their loader returns that native implementation. The legacy OpenMOSS HF-directory plugin has a different forward path and is rejected with a clear error rather than silently producing an unregional image.

## Install

1. Extract the ZIP into `ComfyUI/custom_nodes/`.
2. The resulting folder should be `ComfyUI/custom_nodes/NouganMossRegional/`.
3. Restart ComfyUI and hard-refresh the browser with Ctrl+F5.

## Quick start

1. Add **Nougan Moss Empty Latent Image**. Choose dimensions and megapixels.
2. Add **Nougan Moss Regional Builder (canvas)**.
3. Connect your native MOSS `CLIP` to the builder. Connect the latent node's WIDTH and HEIGHT to the builder.
4. Fill in the base scene fields, draw regions, and enter a prompt for every region.
5. Add **Nougan Moss Apply Regional**. Connect:
   - native MOSS `MODEL` → `model`
   - Builder `base_conditioning` → `conditioning`
   - Builder `regions` → `regions`
   - Builder `base_loras` → `base_loras` (optional)
6. Connect Apply Regional's `MODEL` to KSampler and its `CONDITIONING` to KSampler positive.
7. Use a normal empty or custom negative conditioning and your usual native MOSS sampling setup.

A reasonable first test is 50 steps, CFG 3, Euler / sgm_uniform, and the native model's default shift of 5. The node does not replace MOSS's sampling or SLG nodes.

A drawn region with an empty prompt is skipped and reported in the log. A box alone has nothing to condition on.

## Builder controls

- **Rect / lasso:** draw boxes or editable polygons. The region list is front-to-back depth; the top region wins exact overlap ties.
- **Object / text:** text regions carry the exact visible characters as well as a typography/description prompt.
- **Region LoRAs:** searchable dropdowns, multiple rows per region, and inline `<lora:name:strength>` tags.
- **Base LoRAs:** apply across the image. `base_loras_exclude_regions` can carve subject regions out of a global style LoRA.
- **Grow / feather:** expand or soften masks. Feather values modulate LoRA strength; hard attention routing thresholds at 0.5.
- **layout_in_base:**
  - `full JSON` (default): emits native MOSS `summary` + `items` JSON with centered absolute `yxyx` boxes.
  - `position hints`: adds natural-language placement clauses instead.
  - `off`: keeps region subjects out of the base text.
- **Import / Paste:** accepts native MOSS layout JSON and the original Ideogram-style caption JSON. Native `abs_centralized/yxyx` and draft `abs/xyxy` coordinates are converted to editable canvas regions.
- **Caption:** runs only the connected captioner branch, without sampling an image.
- **Image / Grab BG:** drawing aids only; the canvas background is not sent to the diffusion model.

## Apply Regional settings

Defaults are intended as a starting point, not a requirement to expose more controls:

- `restrict_img_attn = false`
- `exclusive_masks = false`
- `adaptive_masks = refine boxes`
- `adaptive_steps = 2`
- `adaptive_threshold = 0.85`
- `base_loras_exclude_regions = false`
- `region_lock_strength = 0.0` (off)
- `region_lock_start = 0.25`
- `region_lock_end = 0.70`
- `restrict_end_percent = 1.00`
- `unmaskable_layers = apply globally`

### Reducing bleed

1. Keep `full JSON` enabled so MOSS receives native layout guidance as well as attention routing.
2. Use `adaptive_masks = refine boxes` to snap routing toward the subjects MOSS actually forms.
3. Enable `exclusive_masks` when grown or feathered masks overlap.
4. Enable `restrict_img_attn` for stronger isolation. Set `restrict_end_percent` around 0.4–0.6 if hard separation looks collaged; later steps then integrate lighting and seams.
5. Use `base_loras_exclude_regions` when a global style LoRA contaminates regional characters.
6. For stronger late-step identity stability, try `region_lock_strength` around 0.2–0.4. Zero disables it.

`unmaskable_layers = skip` is the strictest region-LoRA isolation. `apply globally` preserves timestep/modulation and other non-regional LoRA layers, but those layers affect the whole image by definition.

## LoRA compatibility

- PEFT/diffusers `lora_A` / `lora_B`
- kohya `lora_down` / `lora_up` with alpha
- LoKr linear adapters
- Native joint `layers.*`, text-refiner `text_embedder.*`, and image-output token projections
- Fused `proj.qkv` and separate `proj.q/k/v` joint LoRAs

Standard fused-QKV adapters are split for original separate-QKV checkpoints. Separate q/k/v adapters with a shared down matrix are concatenated for fused-QKV checkpoints. This conversion is also used by the detailer.

Regular ComfyUI LoRA weight patches can remain in the MODEL chain. Non-regional layers follow the `unmaskable_layers` policy.

## Native MOSS references

Inline and cached native reference latents are supported as **global context**. Every region may read them. Regional LoRAs are zero on inline reference tokens; references are not assigned to individual regions.

Existing `context_attention_bias` values are combined with the regional mask rather than discarded.

## Optional detailer

**Nougan Moss Regional Detailer** runs after KSampler → VAE Decode. Connect detection masks from SAM or another subject detector for best results. It matches detections to regions, resamples each subject with its own prompt and LoRAs, and composites through the detected silhouette.

Use the **base MODEL**, not Apply Regional's patched output. The detailer inherits the model's existing sampling/shift configuration. Its default CFG is 3.0; partial-denoise values around 0.12–0.18 are conservative.

Without detections it falls back to region boxes. Box mode can repaint a neighbour that overlaps the box, so detection mode is preferable for multi-character images.

## Lower-level nodes

- **Nougan Moss Regional LoRA:** builds a chainable LoRA list manually.
- **Nougan Moss Regional Prompt:** combines conditioning, mask, and optional LoRAs into a region chain.
- **Nougan Moss Regions from Layout JSON:** headless native-MOSS/Ideogram layout import without the canvas.

## Tests

From this folder, with a current ComfyUI checkout:

```bash
COMFYUI_PATH=/path/to/ComfyUI python test_nodes.py
python test_builder.py
python test_bridge.py
python test_latent.py
python test_server_routes.py
COMFYUI_PATH=/path/to/ComfyUI python test_detailer_auto.py
COMFYUI_PATH=/path/to/ComfyUI python test_caption_payload.py
node test_builder_prompt_sync.mjs
```

`test_nodes.py` runs 14 checks against ComfyUI's real native MOSS module on CPU, including an end-to-end call through the public Apply Regional node. It covers regional isolation, local LoRA gating, mixed conditional/unconditional batches, adaptive capture, both QKV layouts, text refiners, inline and cached references, attention-bias composition, and clean model restoration. The frontend test also covers native MOSS layout paste/import.

## Credits and license

MIT. Original implementation: [januspluto/ComfyUI-Krea2-Regional](https://github.com/januspluto/ComfyUI-Krea2-Regional). MOSS-Image architecture and model: [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image). Not affiliated with OpenMOSS or Krea.

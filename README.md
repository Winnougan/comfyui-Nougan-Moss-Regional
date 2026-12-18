# Nougan Moss Regional

Regional prompting and per-region LoRAs for **native MOSS-Image and Ideogram 4.6 Dev in ComfyUI**, using **one diffusion-model pass per sampling step**.

Draw rectangles or freehand lasso shapes, give each area its own prompt and LoRAs, and keep a shared base prompt for the overall scene. The node emits model-native MOSS or Ideogram layout JSON, supports native reference latents, and includes an optional detector-guided detailer. The model and text encoder are detected automatically; there is no backend selector to configure.

Adapted from [ComfyUI-Krea2-Regional](https://github.com/januspluto/ComfyUI-Krea2-Regional), with native MOSS and Ideogram backends rather than a rename of the Krea implementation. The package keeps its original **Nougan Moss Regional** name.

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Node overview](#node-overview)
- [Quick start](#quick-start)
- [Using the canvas builder](#using-the-canvas-builder)
- [Apply Regional settings](#apply-regional-settings)
- [LoRAs](#loras)
- [Native references](#native-references)
- [Optional regional detailer](#optional-regional-detailer)
- [Native layout JSON](#native-layout-json)
- [Lower-level and headless nodes](#lower-level-and-headless-nodes)
- [Troubleshooting](#troubleshooting)
- [Performance and validation](#performance-and-validation)
- [Tests](#tests)

## What it does

- Draw rectangular or freehand-lasso regions on a canvas.
- Give every region an independent prompt.
- Assign one or more LoRAs to an individual region, or to the whole image as base LoRAs.
- Mark a region as **text** and supply the exact characters to render, plus a separate lettering/style description.
- Keep global scene, background, lighting, aesthetic, and medium descriptions in a shared base prompt.
- Supply MOSS or Ideogram with native structured layout guidance as well as attention routing.
- Optionally refine drawn boxes toward subject-shaped masks during the early sampling steps.
- Optionally restrict cross-region image attention, resolve mask overlaps, and anchor already-formed regions.
- Use native MOSS or Ideogram 4.6 references as global context.
- Optionally run a second-pass, detector-guided regional detailer after the main image is generated.

A drawn box with no prompt is skipped. The box alone does not tell the model what to create.

## How it works

### The short version

The Builder turns your canvas into three things:

1. A **base conditioning** describing the whole scene and its layout.
2. One **conditioning and mask** for each regional subject.
3. Separate **regional and base LoRA lists**.

Apply Regional combines the prompt tokens, patches a clone of the native model, and routes attention and LoRA effects using the region masks. The normal MOSS or Ideogram sampler then runs on that patched clone.

### Single-pass regional attention
<img width="2360" height="1060" alt="03-attention-routing" src="https://github.com/user-attachments/assets/43fd4ba7-32cf-4efc-b7d8-8868f136735c" />

The two native models use different token orders:

```text
MOSS-Image:   [target image | text | optional inline references]
Ideogram 4.6: [text | optional references | target image]
```

Apply Regional detects the native model and handles those offsets automatically. MOSS can also add cached reference key/value columns. For both backends, Apply Regional concatenates the encoded prompts in this order:

```text
[base prompt | region 1 prompt | region 2 prompt | ...]
```

It records each prompt's token span and builds an attention allow-mask:

- The base prompt can attend to the whole target image.
- A region prompt attends to its own region rather than every other region.
- Prompt segments are isolated from one another.
- Inline and cached references remain global context.
- Existing MOSS `context_attention_bias` values and native Ideogram padding masks are combined with the regional mask rather than discarded.
- When Ideogram references are active, the backend mirrors the native model's three-token assistant-suffix removal and 2×2 latent-cell reference packing.

This happens inside each normal diffusion-model call. It does **not** generate every region in a separate full-image sampling pass and stitch the results together.

### Region-masked LoRAs
<img width="2400" height="1380" alt="04-lora-masking" src="https://github.com/user-attachments/assets/659b198e-f6eb-4924-b266-630aedc9394e" />

A normal LoRA changes model weights everywhere. Nougan Moss Regional instead computes supported LoRA deltas on activations and multiplies each delta by a token mask:

```text
output += region_mask × strength × LoRA_delta(input)
```

A character LoRA can therefore affect its own image and prompt tokens without applying the same character delta to every other subject. Base LoRAs receive a global mask; they can optionally be excluded from drawn subject regions.

The implementation handles native joint layers, MOSS's text refiner, both models' image-output projections, PEFT/diffusers and kohya LoRA formats, linear LoKr adapters, and both fused and separate joint QKV layouts. Ideogram's fused `attention.qkv` and MOSS's `proj` naming are both recognized.

### Native layout guidance

With `layout_in_base = full JSON`, the Builder also puts native layout JSON into the base prompt. A MOSS text encoder produces MOSS's `summary` / `items` schema; an Ideogram text encoder produces `high_level_description`, `style_description`, and `compositional_deconstruction`. This tells the loaded model what should be placed where before attention routing is applied.

The two mechanisms are complementary:

- **Layout JSON** gives the loaded model semantic placement guidance.
- **Attention masks and LoRA gates** enforce regional prompt and adapter routing.

### Adaptive masks

With `adaptive_masks = refine boxes`, the node observes prompt-to-image attention during the first model calls. It then refines the routing masks toward the subjects the model is actually forming, while keeping discovery near the drawn boxes.

`free (ignore boxes)` removes that spatial prior and lets the discovered regions compete more freely. Use `off` when you want the original masks to remain fixed.

### Region Lock

Region Lock is optional and off by default. After a region's identity has formed, it snapshots the model's own predicted-clean latent and pulls that region toward the snapshot until the configured release point. It does not use a reference image or a VAE round-trip.

### Optional detailer

The detailer is separate from the single-pass regional sampler. It runs after the main image has been decoded, resamples selected subject crops, and composites them back. Detection masks let it follow the actual subject silhouette instead of repainting everything inside the original box.

## Requirements

- A current ComfyUI containing the native model implementation you intend to use. ComfyUI 0.42.0 is the MOSS baseline; Ideogram 4.6 additionally requires ComfyUI's native 4.6 reference-latent implementation and scheduler nodes.
- **For MOSS:** a native MOSS-Image model, its Qwen3.5 text encoder, and the FLUX.2 VAE.
- **For Ideogram:** a native Ideogram 4.6 Dev model, its matching text encoder, and its native VAE.
- LoRAs trained for the exact model architecture you are using.

For MOSS, the loaded `MODEL` must expose `comfy.ldm.moss_image.model.MOSSImage`. GGUF and other quantized checkpoints are supported when their loader still returns that native implementation.

For Ideogram, the model must expose `comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel` **with** `ref_latent_proj` and `reference_latent_indicator`. Those native modules distinguish the supported 4.6 path. Older Ideogram 4 checkpoints are rejected explicitly rather than run through an untested path.

The legacy OpenMOSS HF-directory plugin uses a different forward path and is intentionally rejected with a clear error. File-format support does not make a LoRA trained for an unrelated model architecture compatible.

This package does not install additional Python dependencies.

## Installation

1. Extract `NouganMossRegional.zip` into `ComfyUI/custom_nodes/`.
2. Confirm that the result is:

   ```text
   ComfyUI/custom_nodes/NouganMossRegional/__init__.py
   ```

   Avoid a nested path such as `NouganMossRegional/NouganMossRegional/__init__.py`.
3. Restart ComfyUI.
4. Hard-refresh the browser with **Ctrl+F5** so the canvas JavaScript is reloaded.
5. Search the node menu for **Nougan Moss**.

## Node overview

| Node | Purpose | Typical use |
|---|---|---|
| **Nougan Moss Regional Builder (canvas)** | Draw regions, edit prompts, assign LoRAs, import layouts | Main setup node |
| **Nougan Moss Apply Regional** | Combine conditioning and patch a cloned native model | Between the loaders and sampler |
| **Nougan Moss Empty Latent Image** | Create correctly shaped 128-channel MOSS or Ideogram latents | Main generation |
| **Nougan Moss Regional Detailer** | Refine individual subjects after generation | Optional second pass |
| **Nougan Moss Regional LoRA** | Build a LoRA chain manually | Advanced/headless workflows |
| **Nougan Moss Regional Prompt** | Build a region chain from conditioning and a mask | Advanced/headless workflows |
| **Nougan Moss Regions from Layout JSON** | Convert native MOSS or Ideogram-style JSON without the canvas | Headless workflows |

## Quick start

### MOSS-Image workflow

#### 1. Load MOSS normally

Use your usual native MOSS model, CLIP, and VAE loaders. Apply Regional belongs after any ordinary model patches you want to keep and before KSampler.

#### 2. Add the latent and Builder

Add **Nougan Moss Empty Latent Image** and **Nougan Moss Regional Builder (canvas)**.

Choose an aspect ratio and megapixel area in the latent node. Dimensions snap to multiples of 16, and the FLUX.2 latent grid is **width ÷ 16 by height ÷ 16** with 128 channels. Start at 1.0 MP and batch size 1 while testing.

#### 3. Wire the graph
<img width="4960" height="1640" alt="01-basic-wiring" src="https://github.com/user-attachments/assets/14fb4df9-2725-48a0-94b0-e01cd92ebf8f" />

```text
Native MOSS CLIP ───────────────────────────────> Builder.clip

Empty Latent.WIDTH ─────────────────────────────> Builder.width
Empty Latent.HEIGHT ────────────────────────────> Builder.height
Empty Latent.LATENT ────────────────────────────> KSampler.latent_image

Builder.base_conditioning ──────────────────────> Apply Regional.conditioning
Builder.regions ────────────────────────────────> Apply Regional.regions
Builder.base_loras ─────────────────────────────> Apply Regional.base_loras (optional)

Native MOSS MODEL ──────────────────────────────> Apply Regional.model
Apply Regional.MODEL ───────────────────────────> KSampler.model
Apply Regional.CONDITIONING ────────────────────> KSampler.positive

Normal empty/text-encoded negative conditioning ─> KSampler.negative
Native FLUX.2 VAE ──────────────────────────────> VAE Decode.vae
KSampler.LATENT ────────────────────────────────> VAE Decode.samples
VAE Decode.IMAGE ───────────────────────────────> Save or Preview Image
```

Do not connect the Builder's base conditioning directly to KSampler when using regions. Use the **combined conditioning returned by Apply Regional**.

#### 4. Fill in the global prompt

Use the Builder fields as follows:

- **base_prompt:** the overall image and composition.
- **background:** environment and backdrop.
- **aesthetics:** broad visual treatment.
- **lighting:** scene lighting.
- **medium:** photograph, painting, lens/medium, or similar.
- **region_append:** optional text appended to every region prompt, such as a shared level of detail.

Keep subject-specific identity and actions in the regional prompts, not only in the base prompt.

#### 5. Draw and edit regions

1. Select **rect** or **lasso**.
2. Draw on the canvas.
3. Click the new region in the canvas or region list.
4. Enter its prompt in **region prompt…**.
5. Add region LoRAs if needed.
6. Repeat for the other subjects.

For rendered lettering, switch the region to **text**, enter the exact characters in **the exact text to render…**, and describe the typography in the prompt area below it.

#### 6. Generate

Leave Apply Regional at its defaults for the first run:

- `layout_in_base = full JSON` on the Builder.
- `adaptive_masks = refine boxes`.
- `restrict_img_attn = false`.
- `exclusive_masks = false`.
- `region_lock_strength = 0.0`.

A reasonable initial sampling recipe is 50 steps, CFG 3, Euler / sgm_uniform, and the native MOSS default shift of 5. These are starting points, not mandatory settings; existing MOSS sampling and SLG nodes remain usable.

### Ideogram 4.6 Dev workflow

Use your usual native Ideogram 4.6 Dev model, text encoder, and VAE loaders. The Builder detects the connected Ideogram text encoder automatically, and Apply Regional separately verifies the native 4.6 model. No model-type option needs to be set.

For the latent, either use **Nougan Moss Empty Latent Image** for aspect-ratio and megapixel presets, or ComfyUI's native **Empty Flux 2 Latent** for explicit width, height, and batch size. Both produce the 128-channel latents used by this model. Connect the latent's width and height to both the Builder and **Ideogram 4 Scheduler**.

Use the native CFG-free custom-sampler graph:

```text
Native Ideogram CLIP ────────────────────────────> Builder.clip
Empty Latent.WIDTH / HEIGHT ─────────────────────> Builder.width / height
Empty Latent.WIDTH / HEIGHT ─────────────────────> Ideogram 4 Scheduler.width / height

Builder.base_conditioning ───────────────────────> Apply Regional.conditioning
Builder.regions ─────────────────────────────────> Apply Regional.regions
Builder.base_loras ──────────────────────────────> Apply Regional.base_loras (optional)
Native Ideogram MODEL ───────────────────────────> Apply Regional.model

Apply Regional.MODEL ────────────────────────────> Basic Guider.model
Apply Regional.CONDITIONING ─────────────────────> Basic Guider.conditioning
Basic Guider.GUIDER ─────────────────────────────> SamplerCustomAdvanced.guider
Random Noise.NOISE ──────────────────────────────> SamplerCustomAdvanced.noise
KSampler Select.SAMPLER ─────────────────────────> SamplerCustomAdvanced.sampler
Ideogram 4 Scheduler.SIGMAS ─────────────────────> SamplerCustomAdvanced.sigmas
Empty Latent.LATENT ─────────────────────────────> SamplerCustomAdvanced.latent_image

SamplerCustomAdvanced.output ────────────────────> VAE Decode.samples
Native Ideogram VAE ─────────────────────────────> VAE Decode.vae
VAE Decode.IMAGE ────────────────────────────────> Save or Preview Image
```

Start with **12 steps**, **Euler**, and the native 4.6 scheduler values **mu 1.25**, **std 2.25**, and **alpha 0.25**. This path uses no CFG scale and no negative-conditioning pass. The Builder fields, canvas regions, exact-text regions, LoRAs, and Apply Regional defaults work the same way as in the MOSS workflow.

To add references, place one or more native **Set Reference Latent** nodes after Apply Regional's `CONDITIONING` output and before Basic Guider. See [Native references](#native-references).

## Using the canvas builder

### Example: two characters and a sign

Suppose you want a knight on the left, a wizard on the right, and a sign between them.

**Base prompt**

```text
A cinematic fantasy scene in a ruined courtyard, two characters facing each other with a small stone sign between them.
```

**Background**

```text
Ancient stone arches, distant mountains, mist in the courtyard.
```

**Region 1: object, left side**

```text
An armored knight holding a silver sword, determined expression, detailed steel armor.
```

Assign the knight character LoRA only to this region.

**Region 2: object, right side**

```text
A wizard in dark blue robes casting a small violet spell, long white beard.
```

Assign the wizard character LoRA only to this region.

**Region 3: text, lower center**

Exact text:

```text
THE DUEL
```

Lettering description:

```text
Weathered carved capital letters on the stone sign.
```

The base prompt maintains the shared scene. Each regional prompt supplies local identity, and the text region receives both the exact characters and their visual description.

### Canvas tools

- **rect:** drag to create a rectangular region.
- **lasso:** draw a freehand polygonal region.
- **guide:** show no guide, thirds, or a grid.
- **grid size and snap:** align rectangles to a selectable grid.
- **Pop-out button (`⧉`):** use the editor in a floating window; dock it back onto the node when finished.
- **BG checkbox and brightness slider:** control only the canvas preview.

For a selected region:

- **obj / text:** switch between an ordinary subject and rendered text.
- **rect / lasso:** convert between a rectangle and its editable polygon representation.
- **list:** return to the region list.
- **delete:** remove the selected region.
- Drag a rectangle's lower-right handle to resize it.
- For a lasso, drag vertices, double-click an edge to add a vertex, or Alt-click a vertex to remove it.

### Region order and removal

The region list is ordered by depth: **the top region is in front** and wins exact overlap ties. Use the up/down arrows to change the order. Use the visible **×** on a row to remove that region without deleting the node.

### Grow and feather

- **grow_px:** expand each mask beyond its drawn boundary. Useful when the subject extends slightly outside the box.
- **feather_px:** soften the mask edge. Soft values modulate regional LoRA strength; hard attention routing uses a 0.5 threshold.

Start both at zero. Add a small grow only when a subject is being clipped by its mask. Feathering can help transitions, but large overlapping feathered areas are not a substitute for sensible region placement.

### Base and region LoRA rows

Use **+ LoRA** under either **Region LoRAs** or **Base LoRAs (whole image)**. Choose a file from the searchable dropdown and set its strength. Each row has a visible **×** removal button.

The LoRA information button can inspect available safetensors metadata and trigger tags. Trigger tags are inserted into the prompt; selecting a LoRA file alone does not guarantee that its activation words are present.

### Copy, Paste, Clear, Caption, and Grab BG

- **Copy:** copies the editable Builder state, including prompts, regions, polygons, and LoRAs, in the Builder's Ideogram-style interchange format.
- **Paste:** accepts that editable state, native MOSS layout JSON, or Ideogram-style caption JSON. With a prompt textarea focused, plain text is pasted into that field instead.
- **Clear:** clears all global prompts, regions, and base LoRAs. It is intentionally destructive and immediate.
- **Caption:** requires a captioner's string output to be wired to `import_json`. It executes only the captioner branch and imports valid JSON without running the sampler.
- **Grab BG:** uses a recent generated image as a drawing aid.

The canvas background is cosmetic. Neither `image` nor **Grab BG** turns the workflow into image-to-image generation, and the background pixels are not sent to the diffusion model.

### Importing JSON

Native MOSS layout JSON and Ideogram-style captions become editable regions. Inline tags such as `<lora:character.safetensors:0.8>` become LoRA rows.

The shared parser tolerates common LLM shape variations: string-valued `summary`, `style_description`, or `compositional_deconstruction` fields are normalized, dimensions such as `"1024px"` are accepted, and unusable dimensions fall back to the node's canvas size. Non-list `elements` values are ignored safely. These rules apply to both the Builder and Regions from Layout.

`import_mode` controls wired `import_json` input:

- **when empty:** imports once when there are no regions; subsequent manual edits win. Empty global fields may be populated from the import.
- **always:** treats the wired JSON as authoritative and repopulates the state on execution. Manual edits can be overwritten.

For a one-off import, **Paste** is usually simpler.

## Apply Regional settings

The defaults are a usable starting point. You do not need to enable every option.

| Setting | Default | What it does |
|---|---:|---|
| `restrict_img_attn` | `false` | Blocks image-to-image attention across separate regions. Stronger isolation, but excessive use can look collaged. |
| `exclusive_masks` | `false` | Where grown or feathered regions overlap, keeps only the strongest region at each token. Prevents double LoRA application in overlaps. |
| `adaptive_masks` | `refine boxes` | `off` keeps fixed masks; `refine boxes` adapts near the drawn regions; `free (ignore boxes)` allows discovered regions to move beyond them. |
| `adaptive_steps` | `2` | Number of early model calls observed before adaptive masks are finalized. |
| `adaptive_threshold` | `0.85` | Affinity cutoff relative to a region's peak. Lower values generally produce larger discovered masks; higher values are tighter. |
| `base_loras_exclude_regions` | `false` | Applies base LoRAs outside the regional mask union instead of inside subject regions. |
| `region_lock_strength` | `0.0` | Strength of the latent-only region anchor. Zero disables it. Try 0.2–0.4 before using stronger values. |
| `region_lock_start` | `0.25` | Approximate schedule fraction at which the region snapshot is taken. |
| `region_lock_end` | `0.70` | Approximate schedule fraction at which the lock is released for later integration. |
| `restrict_end_percent` | `1.0` | When image-attention restriction is released. `1.0` keeps it for the whole run; roughly 0.4–0.6 releases it during the run for better cohesion. |
| `unmaskable_layers` | `apply globally` | Chooses whether region-LoRA layers without a spatial token axis are skipped or applied globally. |

### A practical anti-bleed sequence

Change one thing at a time so you can tell what helped:

1. Keep `layout_in_base = full JSON` and make each region prompt specific.
2. Keep `adaptive_masks = refine boxes`.
3. Separate overlapping boxes, or reduce grow/feather values.
4. Enable `exclusive_masks` if overlaps are intentionally grown or feathered.
5. Enable `restrict_img_attn` for stronger isolation.
6. If the result looks too separated, set `restrict_end_percent` around 0.4–0.6 so later steps can integrate light and seams.
7. If a base style LoRA contaminates a character, enable `base_loras_exclude_regions`.
8. If identities drift late in sampling, try `region_lock_strength = 0.2–0.4`.

`unmaskable_layers = skip` gives the strictest regional LoRA isolation. `apply globally` preserves timestep/modulation and other non-regional layers, but those layers necessarily affect the whole image.

## LoRAs

### Regional versus base LoRAs

- Use **Region LoRAs** for a character, object, or local style belonging to one mask.
- Use **Base LoRAs** for global style, lighting, or composition effects.
- Use `base_loras_exclude_regions` when a global adapter should leave the drawn subject regions alone.

Base LoRAs always apply non-spatial layers globally, so time embedding, modulation, and similar layers are not silently dropped. `unmaskable_layers` controls **region LoRAs only**. Likewise, `base_loras_exclude_regions` masks token-spatial base-LoRA effects; layers with no token axis necessarily remain global.

You can still keep ordinary ComfyUI LoRA weight patches in the MODEL chain before Apply Regional.

### Supported adapter forms

- PEFT/diffusers `lora_A` / `lora_B`.
- kohya `lora_down` / `lora_up`, including alpha scaling.
- Linear LoKr adapters.
- Native joint `layers.*`, MOSS text-refiner `text_embedder.*`, and image-output token projections, including Ideogram's `final_layer.linear`.
- MOSS `proj` and Ideogram `attention` naming, with fused `qkv` or separate `q/k/v` joint layouts.

Fused-QKV adapters are split for separate-QKV checkpoints. Separate q/k/v adapters with a shared down matrix are concatenated for fused-QKV checkpoints, including native Ideogram `attention.qkv`. The detailer uses the same conversion.

Inline prompt tags are also accepted:

```text
myTrigger, a detailed portrait <lora:characters/my_character.safetensors:0.8>
```

Use LoRAs trained for the loaded model architecture. A MOSS LoRA is not an Ideogram LoRA, or vice versa. If the log reports that zero layers matched, check that the LoRA targets this model rather than merely having a supported filename format.

## Native references

References are treated as **global context** on both backends:

- Every region may read them.
- References are not assigned to an individual region.
- Regional LoRA gates are zero on reference tokens.
- Base LoRAs can cover reference tokens.

### MOSS references

MOSS supports inline reference latents and cached reference K/V tensors. Cached reference keys/values add key/value columns without adding target query rows. Existing MOSS context-attention bias is preserved and combined with the regional mask.

### Ideogram 4.6 references

Add native **Set Reference Latent** nodes after Apply Regional and before the guider:

```text
Apply Regional.CONDITIONING ─> Set Reference Latent.conditioning
VAE Encode.LATENT ───────────> Set Reference Latent.latent
Set Reference Latent.CONDITIONING ─> another Set Reference Latent, or Basic Guider.conditioning
```

Chain multiple nodes in the desired reference order. Native 4.6 packs each 2×2 group of latent cells into one reference token, including correct handling of odd-sized reference grids. The regional backend mirrors the native model's removal of the three-token assistant suffix when references are present. References participate in both the query and key/value sides of attention, but remain global rather than becoming regional LoRA targets.

## Optional regional detailer

Use **Nougan Moss Regional Detailer** only when the main result needs local cleanup or stronger subject identity. It adds extra sampling work per processed crop.

### Wiring
<img width="2960" height="1860" alt="02-detailer-wiring" src="https://github.com/user-attachments/assets/d866cdce-5b52-426f-811c-e81061d05292" />

```text
KSampler.LATENT ────────────────────────────────> VAE Decode.samples
VAE Decode.IMAGE ───────────────────────────────> Regional Detailer.image
Builder.regions ────────────────────────────────> Regional Detailer.regions
Builder.base_conditioning ──────────────────────> Regional Detailer.base_conditioning (optional)
Normal negative conditioning ───────────────────> Regional Detailer.negative (MOSS; optional)
Detector MASK or Impact Pack SEGS ──────────────> Regional Detailer.detection_masks / segs
Native BASE MOSS or Ideogram 4.6 MODEL ─────────> Regional Detailer.model
Matching native VAE ────────────────────────────> Regional Detailer.vae
Regional Detailer.image ────────────────────────> Save or Preview Image
```

Use the **base MODEL**, not Apply Regional's patched output. The detailer applies each region's LoRAs plainly to a clone while resampling that individual crop. Region-specific conditioning metadata, including native Ideogram attention masks, is preserved. If `base_conditioning` carries native references, they remain available as global crop context.

### Detection mode versus box mode

- **Detection mode:** connect `detection_masks` or `segs`. The detailer matches detected subjects to regions by mask overlap, with a nearest-center fallback for subjects that drifted outside their drawn boxes. It crops around the detected subject and composites through its silhouette.
- **Box mode:** used only when neither detector input is connected. It follows the original Builder masks. This is simpler but can repaint a neighboring subject that overlaps the same box.

If a detector input is connected but produces no usable masks, the node returns the image unchanged rather than silently falling back to risky box mode.

### Detailer starting settings

For **MOSS**, start with:

- `steps = 8`
- `cfg = 3.0`
- your usual MOSS sampler and scheduler

For **Ideogram 4.6**, start with `steps = 12` and Euler. The node automatically uses CFG-free sampling and the native resolution-aware 4.6 schedule (`mu = 1.25`, `std = 2.25`, `alpha = 0.25`). The visible `cfg`, `scheduler`, and `negative` settings are not used for 4.6; `steps`, `sampler_name`, and `denoise` still apply. Partial denoise uses the final portion of the native schedule, matching KSampler's image-to-image convention.

For either backend:

- `denoise = 0.12–0.18` for conservative cleanup
- `crop_padding = 0.25`
- `detail_size = 1024`
- `mask_grow_px = 8`
- `feather_px = 24`
- `detail_target = auto`

Higher denoise values push harder on likeness but recompose more content. Values around 0.35 and above can substantially redraw the masked area.

In `auto`, small regions are detailed normally, sufficiently large character/full-body regions switch to face/head-only detailing, and very large regions are skipped. `full region` and `face/head only` override that policy. The `applied_masks` output shows which areas were composited.

## Native layout JSON
<img width="2380" height="1360" alt="05-layout-json" src="https://github.com/user-attachments/assets/85abe490-84b7-45a9-8903-f1d37b5cf274" />

You normally do not need to write JSON yourself. With `layout_in_base = full JSON`, the Builder generates the schema from the canvas and selects it automatically from the connected text encoder.

### MOSS schema

A simplified MOSS example for a 1024×1024 image is:

```json
{
  "summary": {
    "caption": "A knight on the left and a wizard on the right in a courtyard."
  },
  "items": [
    {
      "label": "object",
      "caption": "An armored knight holding a sword",
      "bbox": [-256, -512, 256, 0]
    },
    {
      "label": "text",
      "caption": "Carved capital letters on a stone sign",
      "text": "THE DUEL",
      "bbox": [256, -128, 384, 128]
    }
  ],
  "bbox_coord_space": "abs_centralized",
  "bbox_format": "yxyx"
}
```

Coordinates are absolute pixels relative to the image center. Box order is:

```text
[top, left, bottom, right] = [y0, x0, y1, x1]
```

For a 1024×1024 canvas, the upper-left pixel coordinate is `(-512, -512)` in centered space. The Builder handles floor/ceiling conversion and center shifting automatically.

### Ideogram 4.6 schema

The same kind of canvas produces native Ideogram JSON instead:

```json
{
  "high_level_description": "A knight on the left and a wizard on the right in a courtyard.",
  "style_description": {
    "aesthetics": "Cinematic fantasy",
    "lighting": "Soft volumetric light"
  },
  "compositional_deconstruction": {
    "background": "Ancient stone arches and mist",
    "elements": [
      {
        "type": "obj",
        "desc": "An armored knight holding a sword",
        "bbox": [0, 0, 500, 500]
      },
      {
        "type": "text",
        "text": "THE DUEL",
        "desc": "Carved capital letters on a stone sign",
        "bbox": [625, 250, 750, 750]
      }
    ]
  }
}
```

Ideogram boxes are normalized to **0–1000**, use a **top-left origin**, and retain `[y_min, x_min, y_max, x_max]` order. Object regions use `type: obj`; exact-text regions use `type: text` and preserve the entered characters in `text`. The Builder converts canvas coordinates automatically.

The three `layout_in_base` modes are:

- **full JSON:** recommended default; emits the connected model's native MOSS or Ideogram layout guidance.
- **position hints:** adds natural-language placement clauses instead.
- **off:** keeps placed region subjects out of the base text; attention routing still operates.

The Builder's `base_prompt` string output lets you inspect the exact text sent for base conditioning. The **Copy** button's editable interchange format is separate from this model-facing native JSON.

## Lower-level and headless nodes

Most workflows only need the Builder and Apply Regional. The remaining nodes support manual or automated graphs.

### Nougan Moss Regional LoRA

Loads one LoRA into a chainable `NOUGAN_MOSS_LORAS` list. Connect `prev_loras` to append another adapter, then connect the result to a Regional Prompt node's `loras` input or Apply Regional's `base_loras` input.

### Nougan Moss Regional Prompt

Combines:

- a normal `CONDITIONING`,
- a `MASK`,
- optional LoRAs,
- and an optional `prev_regions` chain.

Its output can feed Apply Regional directly or the Builder's `prev_regions` input.

### Nougan Moss Regions from Layout JSON

Converts native MOSS or Ideogram-style JSON into regions, base conditioning, base LoRAs, masks, and prompt strings without requiring the canvas. Its coordinate and bounding-box options are for Ideogram-style inputs; native MOSS `abs_centralized/yxyx` and draft `abs/xyxy` inputs are detected and converted.

## Troubleshooting

### Nothing appears in a drawn region

Check that the selected region has a prompt. Empty regions are skipped and reported in the ComfyUI log. For text regions, either the exact text or lettering description must provide usable content.

### The output looks completely unregional

- Confirm that Apply Regional's `CONDITIONING`, not the Builder's base conditioning alone, goes to KSampler positive.
- Confirm that the Builder's `regions` output goes to Apply Regional.
- Confirm that the model is native MOSS-Image or native Ideogram 4.6 Dev with reference-latent modules.
- Hard-refresh the browser after installation or updates.
- Check the ComfyUI log for skipped regions or model-compatibility errors.

### I get a native-model compatibility error

The loaded MODEL must expose either ComfyUI's native `MOSSImage` implementation or its native `Ideogram4Transformer2DModel` with 4.6 reference modules. Use the corresponding native loader path. The legacy OpenMOSS HF-directory plugin is not compatible with this attention wrapper, and older Ideogram 4 checkpoints are intentionally rejected.

### Two subjects share the same identity or LoRA

- Put each character LoRA under its own **Region LoRAs**, not **Base LoRAs**.
- Check that each region has a distinct prompt and mask.
- Enable `base_loras_exclude_regions` if a base adapter is causing the contamination.
- Try `exclusive_masks` for overlaps, then `restrict_img_attn` for stronger isolation.
- Check the log to ensure each LoRA matched model layers.

### The result looks collaged or lighting differs sharply between regions

- Release `restrict_img_attn` earlier with `restrict_end_percent` around 0.4–0.6.
- Reduce unnecessary grow and feather values.
- Keep shared lighting, aesthetics, and environment descriptions in the global fields.
- Do not enable Region Lock at a high strength unless you intentionally want a hard anchor.

### Adaptive masks move or tighten a subject unexpectedly

Use `refine boxes` rather than `free (ignore boxes)`, raise the threshold for a tighter mask, or set `adaptive_masks = off` to compare against fixed boxes.

### A LoRA appears to do nothing

- Verify that the LoRA was trained for the loaded MOSS or Ideogram architecture.
- Include its trigger words in the appropriate prompt.
- Check its strength and the ComfyUI log for unmatched or skipped layers.
- Remember that `unmaskable_layers = skip` intentionally drops region-LoRA layers that cannot be spatially masked.

### Text is misspelled or poorly placed

Use a **text** region, put only the exact desired characters in the exact-text field, and give the text enough canvas area. Keep the typography description separate. Regional control improves placement guidance but cannot guarantee perfect spelling in every sample.

### The detailer returns an unchanged image

- `denoise` must be greater than zero.
- A connected detector must produce usable masks.
- `detail_target = auto` can intentionally skip very large regions.
- In detection mode, regions without a matching detection are left untouched.

### The canvas or new controls do not appear

Restart ComfyUI and use Ctrl+F5. Check that `web/js/nougan_moss_builder.js` exists inside the installed package and that the browser console does not report a blocked extension load.

### Memory use is high

Start at 1 MP, batch size 1, and fewer/shorter regional prompts. Single-pass regional generation avoids separate full regional sampling runs, but concatenated prompts and larger images still increase attention cost. The backend probes masked attention paths and can fall back to exact tiled attention with bounded transient memory. The optional detailer adds separate crop-sampling passes.

## Performance and validation

Regional prompting changes information routing; it is not an absolute guarantee that every generated subject will remain inside its drawn boundary. Base layout guidance, adaptive masks, optional image-attention restriction, and Region Lock provide progressively stronger control.

The package has CPU/integration coverage against ComfyUI's real native MOSS and Ideogram 4.6 modules, including end-to-end calls through Apply Regional, reference routing, regional LoRA gating, adaptive attention capture, and model restoration. The detailer tests cover both the existing MOSS KSampler path and automatic native Ideogram CFG-free scheduling.

Full-resolution GPU image generation and visual-quality behavior have **not** been performed here. Validate those in your own installation with your checkpoints, references, and LoRAs. Regional routing is strong control, not an absolute mathematical guarantee of isolation: the global base prompt and any globally applied unmaskable LoRA layers remain intentional cross-region pathways.

## Tests

From the package folder, with a current ComfyUI checkout:

```bash
COMFYUI_PATH=/path/to/ComfyUI python test_nodes.py
COMFYUI_PATH=/path/to/ComfyUI python test_ideogram46.py
python test_builder.py
python test_bridge.py
python test_latent.py
python test_server_routes.py
COMFYUI_PATH=/path/to/ComfyUI python test_detailer_auto.py
COMFYUI_PATH=/path/to/ComfyUI python test_caption_payload.py
node test_builder_prompt_sync.mjs
```

`test_nodes.py` runs 15 checks against ComfyUI's real native MOSS module on CPU, including an end-to-end call through the public Apply Regional node. Coverage includes regional isolation, local LoRA gating, global handling of non-spatial base-LoRA layers, mixed conditional/unconditional batches, adaptive capture, both QKV layouts, text refiners, inline and cached references, attention-bias composition, and clean model restoration.

`test_ideogram46.py` runs 8 checks against the real native Ideogram module, covering text-first routing, odd-sized reference packing, assistant-suffix trimming, native padding-mask composition, fused `attention.qkv` and image-output LoRA gates, adaptive 4D attention capture, public Apply Regional execution, and rejection of older checkpoints. `test_builder.py` contains 16 checks, including automatic native Ideogram JSON generation. `test_bridge.py` contains 14 checks, including loosely typed JSON normalization shared by both importer nodes. `test_detailer_auto.py` covers detail-target selection plus both backends' sampling paths. The frontend test also covers native MOSS layout paste/import.

## Credits and license

MIT. Original implementation: [januspluto/ComfyUI-Krea2-Regional](https://github.com/januspluto/ComfyUI-Krea2-Regional). MOSS-Image architecture and model: [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image).

Nougan Moss Regional is not affiliated with OpenMOSS, Ideogram, or Krea.

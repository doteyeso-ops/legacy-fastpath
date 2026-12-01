# Video on the P100 — pipeline, models, and what each finding cost

Everything here is measured on one Tesla P100-PCIE-16GB (sm_60), ComfyUI 0.44 on :8188, torch 2.14.1+cu126.
Nothing is estimated unless the line says so. The section at the end covers the Wan 2.2 TI2V-5B experiment,
which is kept because its failure is instructive: it ignores image conditioning.

## The scripts as they now stand

| script | what it does | measured |
|---|---|---|
| `make_clip.py` | prompt → Qwen-Image still → one Wan I2V clip | 398 s for 33f/832×480 (fast profile) |
| `chain_clip.py` | N segments chained on the previous last frame, 2-frame crossfade | 194.6 s per video-second (3×33f = 6.19 s in 1203.8 s) |
| `directed_chain.py` | beats → Qwen keyframes → FLF2V between each pair → crossfade | ~17 min for ~4 s (2 keyframes + 2 segments) |
| `flf2v.py` | one first-last-frame segment | 408.4 s at 4 steps + distill; 792.5 s at 8 steps |

| finding | evidence | effect |
|---|---|---|
| Base Wan at cfg 1.0 is the static trap | needed cfg 5.5 / 20 steps; the 4-step recipe belongs to distilled weights | motion exists at all |
| Lightx2v distill LoRA restores 4-step motion | 398 s, real jet/cascade/splash | ~10× cheaper than correct-cfg base |
| Wan 2.2 TI2V-5B ignores image conditioning | different scene at 33 *and* 121 frames, clip vision wired correctly | use a true I2V model |
| Tiled VAE decode | 1320.9 s → 898.6 s, 13.2 GB → ~6 GB | 32 % and headroom |
| Long renders are quadratic in frames | 33f 398 s vs 81f ~1320 s for 2.3× the tokens | chain instead of lengthen |
| Chaining is cheaper per second | 194.6 vs 261 s/video-second | +25 % |
| The hard seam is a real artifact | frame delta 7.22 at the cut vs 3.77 in-segment | — |
| 2-frame crossfade fixes it | max delta 6.56, no longer at a seam | seams below the motion floor |
| 480p distill LoRA transfers to 720p FLF2V | anchors 6.00/5.49 vs 5.96/5.30; 408 s vs 792 s | FLF2V control at I2V speed |

## 720p at 4 steps is a net loss — measured, not assumed

FLF2V at native 1280×720, same seed, same anchors, same 4 steps + distill LoRA:

| | 832×480 | **1280×720** |
|---|---:|---:|
| wall, 33 frames | 408.4 s | **1316.9 s (3.2×)** |
| sharpness, normalised to 480p | 4.42 | **4.08 (−7.7 %)** |
| frame-to-frame motion | 3.96 | 3.26 |

Raw sharpness cannot be compared across resolutions (the same detail spans more pixels), so the 720p
frames were downscaled to 832×480 before measuring — and they are still **7.7 % softer than native 480p**.
The cause is the fixed 4-step budget: the same denoising spread over 2.25× the pixels resolves each pixel
less. A frame review agreed independently — *"it looks high-resolution, but it does not contain
high-resolution detail"*: chains melt into a squiggle, bolts are smooth blobs, the jet is a gradient.

**The efficient operating point is 480p, and quality has to come from steps, not pixels.** 720p needs 6–8
steps to pay off, which at 3.2× the pixels puts a 2-second segment at 30–40 minutes.

## What the card cannot do, and why that is final

- **No tensor cores** (Pascal sm_60): no flash-attention (sm_80+), no SageAttention (sm_80+), no FP8 GEMM
  (sm_89+), no NVFP4 (sm_120).
- **Mem-efficient SDPA exists but rejects bf16** on Pascal and silently falls back to math, so anything
  bf16 pays O(T²) in software.
- **xformers is a dead end**: 0.0.30 is the last sm_60 build but ABI-locked to torch 2.7; 0.0.36 needs
  `mslk`, which targets sm_80+.
- **Radial/sparse attention** ships only as SageAttention/FlashInfer kernels; `WanVideoSetRadialAttention`
  raises on import here.
- Left available: distillation (done), caching (MagCache/TeaCache — untested), segment chaining (done),
  and the resolution/frames dial.

---

# The Wan 2.2 TI2V-5B experiment (kept for the failure)

Built because there was no Wan workflow anywhere in `~/ComfyUI/user/default/workflows/` — only
SDXL/Qwen stills and the TRELLIS mesh lane. This is the graph that actually ran on sm_60.

## The model's native operating point

From the upstream repo (`quanhaol/Wan2.2-TI2V-5B-Turbo`): **121 frames at 24 fps, 1280×704, 4 steps,
no CFG**. That is 5 seconds, and it is what the distilled weights were trained for. Anything shorter is
under-using the model; anything with cfg > 1.0 is off-manifold.

## The resolution knob is 2× what you think

`WanImageToVideo` builds its latent at `height//8, width//8` (`comfy_extras/nodes_wan.py:46`), but the
Wan 2.2 VAE ends with `nn.Upsample(scale_factor=(2.0, 2.0))` (`comfy/ldm/wan/vae2_2.py:34`), so the
decoder runs at **16×**, not 8×. Verified with `ffprobe` on every clip produced here:

| requested | actual output |
|---|---|
| 640×448 | 1280×896 |
| 640×352 | 1280×704 ← the model's native 720p |

So the "640×448" rows in older notes are 1280×896 renders. Budget VRAM against the **output** size.


## What it produces

640×448, 33 frames (~2 s at 16 fps), 4 steps, cfg 1.0 — a coherent if soft clip. 176 s warm.
Sharpness improves 33 % going to 8 steps for 82 s more.

## Files

- `wan_ti2v_5b_turbo.json` — the graph in **ComfyUI API format** (what `/prompt` accepts). The saved
  files under `workflows/` are UI format and cannot be POSTed directly; this one can.
- `wan_clip.py` — CLI runner: prompt in, `.webm` out, prints wall seconds as JSON.

## Models it needs (all already on the box)

| role | file |
|---|---|
| UNet | `models/diffusion_models/Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf` (3.3 GB) |
| text encoder | `models/text_encoders/umt5-xxl-encoder-Q4_K_M.gguf` (3.5 GB), `type=wan` |
| VAE | `models/vae/wan2.2_vae.safetensors` |

## Measured (P100, sm_60, ComfyUI 0.44.0 on :8188)

| steps | wall | s/frame | peak VRAM |
|---:|---:|---:|---:|
| 4 | 176 s | 5.3 | 14.3 GB |
| 8 | 258 s | 7.8 | 14.3 GB |
| 4 (cold, loads 6.8 GB of weights) | 545 s | — | — |

Cost model: `t ≈ 94 s + 20.5 s × steps`. The 94 s is text encode plus a 33-frame VAE decode, so asking
for more frames hurts twice — once in sampling, once in that fixed decode.

## Traps found the hard way

- **ComfyUI caches by exact prompt.** Re-POSTing an identical graph returns in 2.0 s with no GPU work.
  Always vary the seed before timing.
- **`length` must be 4n+1** for Wan's temporal VAE (33, 49, 65…) or the decode fails or stutters.
- **`WanImageToVideo` returns (positive, negative, latent)** — the sampler takes slots 0, 1 and 2 of the
  same node, not separate latent node.
- **cfg must be 1.0** for the Turbo weights; anything higher drags the distilled model off-manifold and
  produces burnt contrast.
- **VRAM is the binding constraint, not time.** 640×448/33 costs 14.3 GB of 16. The Q3_K_M (2.4 GB)
  model is the only way to buy headroom for 768×512 or 49 frames.

# Wan 2.2 TI2V-5B Turbo on the P100 — working graph and runner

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

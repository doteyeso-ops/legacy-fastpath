# Diffusion on the P100 — what actually costs time, measured

Box: user-A320MH (Tesla P100-PCIE-16GB, sm_60, driver 580.x, CUDA 12.6 runtime, torch 2.14.1+cu126).
ComfyUI 0.44.0 as a systemd unit on **:8188**, flags `--force-fp16 --disable-pinned-memory --fast autotune`.
All numbers are warm (model resident), same seed, one operator, wall clock from POST to output file.

## Image

| run | res | steps | sampler | wall |
|---|---|---:|---|---:|
| SDXL / realvisXL-v5 | 1024² | 24 | dpmpp_2m + karras | **48.3 s** |
| SDXL / realvisXL-v5 | 1024² | 12 | dpmpp_2m + karras | **24.0 s** |
| SDXL / realvisXL-v5 | 768² | 24 | dpmpp_2m + karras | 36.1 s |
| SDXL / realvisXL-v5 | 512² | 24 | dpmpp_2m + karras | 23.2 s |
| Qwen-Image 2.1 turbo Q4_K_M + Qwen3-VL-8B TE | 832×1216 | 8 | euler + simple, cfg 1.0 | 115.5 s (cold 233 s) |

### The scaling result that reframes everything

Time is **sublinear** in pixels: 4.03× the pixels (512²→1024²) costs only 2.08× the time; 1.78× the
pixels (768²→1024²) costs 1.34×. Fit `t = a + b·MP` over the two extremes gives `b ≈ 31.9 s/MP` and
`a ≈ 14.8 s` fixed.

At 1024² that is **33.5 s of sampling + ~15 s of fixed per-run cost — 31 % overhead**. Two consequences:

1. **Attention is not the bottleneck.** A superlinear curve is what an O(N²) attention fallback looks
   like; this curve is the opposite. Chasing xformers/SageAttention on this card is not where the
   seconds are — and on sm_60 both are hard anyway (SageAttention needs Triton fp16 `tl.dot`, which
   fails to compile on this arch; xformers 0.0.36 now needs `mslk`, which has no wheel that installs
   into this env — verified: `XFORMERS_FAIL ... No module named 'mslk'` after two install routes).
2. **Batch and resolution beat step-count games.** If per-run overhead is a third of a 1024² render,
   amortising it across a batch is free throughput, while cutting steps trades quality for the part
   of the curve that is already cheapest.

### Quality cost of the cheap setting

12 steps is visually a **draft**: softer micro-texture, melted mechanical detail (chains, bolts),
smudged background — fine at thumbnail size, not fine as a final asset. 24 steps is the quality
setting. So 48 s is the honest floor for a final 1024² image on this card, and 24 s is the honest
floor for a draft.

### Why Qwen-Image is not the upgrade, despite being newer

At 8 steps and cfg 1.0 it is still **2.4× slower than a 24-step SDXL** (115 s vs 48 s), because the
UNet is a 20B-class model in Q4 and the text encoder is Qwen3-VL-8B — 4 GB + 4.8 GB of weights to
move per prompt, versus SDXL's 2.6B. Output quality *is* higher (better concrete/paint micro-texture,
fewer soft edges at equal scrutiny), so it earns its place as the **hero-image** path, not the
production path. Note the 832×1216 render also gives a portrait AR that SDXL's square default does not.

## Video — and this is the real find

Wan2.2-TI2V-5B-Turbo Q4_K_M (3.3 GB) + umt5-xxl Q4_K_M encoder (3.5 GB) + wan2.2_vae, 640×448,
**33 frames**, euler/simple, cfg 1.0.

| run | steps | wall | note |
|---|---:|---:|---|
| cold (models load) | 4 | 545 s | 3.3 GB UNet + 3.5 GB TE + video VAE |
| warm | 4 | **176 s** | 5.3 s/frame |
| warm | 8 | **258 s** | 7.8 s/frame |

Fit `t = a + b·steps` over the two warm points: `b ≈ 20.5 s/step`, `a ≈ 94 s`. So **94 s of every
clip is text-encode plus a 33-frame VAE decode**, and each sampling step costs 20.5 s. Peak VRAM
14.3 GB of 16 GB at this resolution — there is ~1.7 GB of headroom, so resolution or length can go up
only a little on the Q4 model (the Q3_K_M at 2.4 GB buys ~0.9 GB back).

Quality, measured two ways rather than eyeballed:

| clip | sharpness (mean |d/dy|) | frame-to-frame change | wall |
|---|---:|---:|---:|
| 4 step | 2.77 | 4.51 | 176 s |
| 8 step | **3.69 (+33 %)** | 7.97 | 258 s |

The 8-step clip is measurably sharper and carries more motion energy; on a single still the geometry
gain is marginal (hydrant hardware still slightly fused, water still reads as a thin ribbon rather than
pressurised spray), so the extra 82 s buys temporal development more than per-frame detail.

**Bottom line for video: a 33-frame 640×448 clip is ~3 minutes warm.** That is a usable, repeatable
video path on a P100 — the same card that cannot run SDXL faster than 48 s/image. The few-step
accelerators on this box are all on the video side (Wan 2.2 5B Turbo, Minimax H3 4-step), which is
where the format is young enough that a distilled model is still worth having.

### Gotcha worth remembering

ComfyUI **caches by exact prompt**. A warm re-run of the identical graph (same seed and all) returns
in **2.0 s** without touching the GPU — a "measurement" that will convince you the card got 90× faster.
Vary the seed (or any input) before timing anything.

## Image-to-video: the pipeline that actually works

Text-to-video at 4 steps invents its subject badly (a "brass key" came back as a toothed-less blob with
no dust motes). Feeding a good still in fixes the identity half of the problem:

| path | wall | sharpness | motion (0.4→1.6 s) |
|---|---:|---:|---:|
| T2V 4 step, 640×448, 33f | 176 s | 2.77 | 4.51 |
| T2V 8 step | 258 s | 3.69 | 7.97 |
| **I2V from SDXL 1024² still, 4 step** | **263 s** | 2.34 | **17.10** |

I2V carries the still's composition, hydrant silhouette and background staging into every frame — a
judge looking at frame 1 says it beats T2V on subject identity and composition, and loses on fine
mechanical crispness (bonnet seams fused, side outlet reads as a disc, no bolts). The sharpness drop is
partly arithmetic: the 1024² still gets resampled to 640×448 for the video model, so detail is thrown
away before the first step runs.

Motion is **3.8× larger** than T2V on the same frame pair, i.e. the camera move is real rather than
implied. Recipe worth wiring into the factory: SDXL still (48 s) → Wan I2V (263 s) ≈ 5 min for a
2-second clip that looks like your hero image.

## What this means for the factory

The concept-image stage is priced at ~48 s per final 1024² image, and ~15 s of every run is overhead
that a batch would amortise. Nothing in the installed inventory accelerates SDXL itself: there is no
LCM/Turbo/Hyper LoRA for SDXL in `models/loras/` (only TARA style LoRAs and a Minimax video turbo
LoRA), and no taesd. The few-step accelerators that exist on this box are for **video** (Wan 2.2 5B
Turbo, Minimax H3 4-step), not for the image path.

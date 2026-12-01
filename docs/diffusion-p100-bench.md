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

## Video (in progress)

Wan2.2-TI2V-5B-Turbo Q4_K_M (3.3 GB) + umt5-xxl Q4_K_M encoder + wan2.2_vae, 640×448, 33 frames,
4 steps, euler/simple, cfg 1.0. First run exceeded 9 minutes wall (including model load of 3.3 GB UNet
+ 3.5 GB text encoder + video VAE); GPU held at 100 % / 178 W / 14.3 GB throughout, so it is sampling,
not hung. Peak VRAM 14.3 GB of 16 GB — a 5B video model at 640×448 is inside the card with ~1.7 GB to
spare, which means resolution or length can go up only a little.

## What this means for the factory

The concept-image stage is priced at ~48 s per final 1024² image, and ~15 s of every run is overhead
that a batch would amortise. Nothing in the installed inventory accelerates SDXL itself: there is no
LCM/Turbo/Hyper LoRA for SDXL in `models/loras/` (only TARA style LoRAs and a Minimax video turbo
LoRA), and no taesd. The few-step accelerators that exist on this box are for **video** (Wan 2.2 5B
Turbo, Minimax H3 4-step), not for the image path.

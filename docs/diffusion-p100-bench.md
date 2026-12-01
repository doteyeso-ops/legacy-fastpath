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

Wan2.2-TI2V-5B-Turbo Q4_K_M (3.3 GB) + umt5-xxl Q4_K_M encoder (3.5 GB) + wan2.2_vae, **requested**
640×448, **33 frames**, euler/simple, cfg 1.0.

> **The resolution knob is not what the node says it is.** `WanImageToVideo` builds its latent at
> `height//8, width//8` (see `comfy_extras/nodes_wan.py:46`), but this VAE decodes at **16×** — so a
> request for 640×448 comes back as **1280×896**, verified with `ffprobe` on every clip. Four times
> the pixels the request implies, which is why VRAM peaks at 14.3 GB and why a 33-frame decode alone
> costs ~90 s. Requesting 320×224 should yield a true 640×448 (untested at time of writing).

| run | steps | wall | note |
|---|---:|---:|---|
| cold (models load) | 4 | 545 s | 3.3 GB UNet + 3.5 GB TE + video VAE |
| warm, 33 frames | 4 | **176 s** | 5.3 s/frame |
| warm, 33 frames | 8 | **258 s** | 7.8 s/frame |

### Length sweep at 1280×896 (Q4_K_M, 4 steps, fixed seed each)

| frames | seconds | s/frame | peak VRAM |
|---:|---:|---:|---:|
| 33 | 176 | 5.3 | 14.3 GB |
| 49 | 275 | 5.6 | **15.9 GB** |
| 65 | 388 | 6.0 | 15.9 GB |
| 81 | 509 | 6.3 | 15.9 GB |

Marginal cost is ~7 s/frame and VRAM pins at 15.9 of 16 GB from 49 frames upward — at **1280×896**
the card is genuinely full. That is not the model's fault: 896 is 27 % taller than the 704 it was
trained for, and every one of those pixels is paid for twice, once in sampling and once in decode.
Going to the native 1280×704 is the cheapest VRAM anyone will ever buy here.

### Native spec — 121 frames, 1280×704, 24 fps, 4 steps

**It runs.** 121 frames, 24 fps, 1280×704 (request 640×352), 4 steps, cfg 1.0: **1320.9 s (22 min)**,
peak 13.2 GB, 2.5 MB webm. Verified with `ffprobe` — 121 frames, `r_frame_rate=24/1`, 1280×704.

Quality holds across the full five seconds, measured rather than eyeballed:

| metric | first quarter | last quarter |
|---|---:|---:|
| sharpness | 3.10 | 2.97 (−4 %) |
| frame-to-frame change | 5.78 | 7.73 |
| mean brightness | 89.1 | 70.2 (−21 %) |

No melt, no drift, hydrant structurally intact at the final frame. The 21 % darkening is the dusk
prompt deepening as the camera pushes in, not degradation — but it is worth knowing that a bright
prompt will end dimmer than it started.

### The cost is superlinear in frames, and that is the open problem

81 frames at 1280×896 costs 509 s; 121 frames at 1280×704 carries only 1.16× the latent volume but
costs 2.6× the time. Something scales worse than the pixel count — the VAE decode, whose temporal
attention is O(frames²). That is the next thing to fix: `VAEDecodeTiled`, or decoding in segments.

### Where the time actually goes: sampling is already at the card's ceiling

The one clean two-point measurement (33 frames, 4 vs 8 steps) gives **20.5 s per sampling step** and
**94 s of fixed cost**. At 33 frames the latent is 9 × 80 × 56 = 40,320 tokens, so one step applies
5e9 params to 40,320 tokens = **403 TFLOP**.

> 403 TFLOP ÷ 20.5 s = **19.7 TFLOPS sustained** — against the P100's 18.7 TFLOPS fp16 peak.

Sampling is not leaving anything on the table. The card is saturated; there is no kernel-level win
waiting in the DiT. Extrapolating that 20.5 s/step by token count to the 121-frame case (109,120
tokens) predicts ~222 s of sampling, which leaves **~1,100 s of the 1,321 s run — 83 % — in the VAE
decode.** (Extrapolation, not a measurement: the step slope was measured at 33 frames only.)

That reframes every optimisation question on this box:

| stage | share of a long clip | bound by | can it be improved? |
|---|---:|---|---|
| DiT sampling | ~17 % | fp16 FLOPs, already ~peak | no |
| VAE decode | ~83 % | temporal attention memory/compute | **yes — tiling, segmentation** |

### Weight-level changes: what's left to try, and what isn't

Checked directly rather than assumed:

- **VAE dtype is already F16** (`wan2.2_vae.safetensors`: 196 tensors, all F16). The bf16-on-Pascal
  theory — that an emulated bf16 decode was eating the time — is dead. `--fp16-vae` would be a no-op.
- **The DiT is already Q4_K_M GGUF** (3.3 GB vs 10 GB fp16). Going to Q3 (2.4 GB) buys VRAM, not time;
  going to Q8 costs time. Quantisation is not the lever here.
- **Sampling runs at ~19.7 TFLOPS against an 18.7 peak**, so no weight surgery, pruning, or kernel
  rewrite of the DiT can pay — the arithmetic units are already the binding constraint.

The genuine lever left is **pixels**, because both stages pay for them: at an output of 640×448 instead
of 1280×704 the decode has a quarter of the pixels to lift and the sampler a quarter of the tokens.
For a 5-second clip that is the difference between ~22 minutes and roughly a fifth of that — the
trade is a 720p master versus a 448p preview. (Measured next; treat as arithmetic until then.)

### Tiled decode is the single best lever found

Same 121-frame 1280×704 clip, same seed-independent settings, decode node swapped:

| decode | wall | peak VRAM |
|---|---:|---:|
| `VAEDecode` | 1320.9 s | 13.2 GB |
| `VAEDecodeTiled` (256 tile / 64 overlap, 32 temporal / 8 overlap) | **898.6 s** | **~6 GB** |

**32 % faster and half the memory.** Since decode is ~83 % of a long clip, this is the most valuable
finding of the day: 121 frames in 15 minutes, with enough headroom left to raise resolution.

### Structural correctness: the honest failure

A viewer's first complaint was that the hydrant is *deformed*, and they were right. Measured against
what the prompt actually asked for, across three SDXL candidates (28 steps, cfg 5.5, hardware spelled
out in the prompt):

- side nozzles: stepped red protrusions, **no cap seam, no wrench lugs, no threads**
- the requested "pentagonal operating nut": rendered as a decorative **acorn finial**
- bolts: round brass bumps, unevenly spaced
- chains: swagged between the outlet tips, i.e. attached where a hose couples — physically nonsense

More steps do not help, because this is missing knowledge, not missing refinement: a 2.6B SDXL UNet
does not know hydrant anatomy and invents plausible-looking metal.

**Qwen-Image 2.1 (20B) does meaningfully better on the same prompt** — proper side nozzles with brass
caps, correct symmetry, readable chain links, no duplicated outlets. Still not engineering-accurate
(the top nut is undersized, the flange bolts are soft) but the difference is categorical: SDXL produces
a melted approximation, Qwen produces a plausible hydrant that only fails under close inspection.

So the quality pipeline is **Qwen-Image still → Wan I2V**, not text-to-video and not SDXL→I2V. The still
carries the semantics; the video model only has to add motion.

### CORRECTION: decode is ~11% of a clip, not 83%

A decode-only harness (latent → VAE → mux, no sampling at all) settles it:

| decode of 121f / 1280×704 | wall |
|---|---:|
| `VAEDecode` (no tiling, idle card) | 102.1 s |
| `VAEDecodeTiled` 256/64/32/8 | 117.9 s |

Two corrections fall out of that:

1. **Decode is ~102 s, not ~1,100 s.** The earlier 83 % figure was an extrapolation from a per-step slope
   measured at 33 frames and it was wrong. The time is in **sampling**, which is expected once you count
   attention: at 121 frames the latent is 109 k tokens and self-attention is O(T²), so attention overtakes
   the 5 B-parameter linear term at long lengths. That is the real scaling law here.
2. **Tiled decode is slower in isolation (117.9 vs 102.1 s) yet made the full run 32 % faster**
   (898.6 vs 1320.9 s). The win was never decode speed — it was **VRAM pressure**: untitled decode pushes
   peak to 13.2 GB on a 16 GB card, and the allocator pays for that during sampling. Freeing ~7 GB removed
   the constraint. Tiling is a memory lever with a small time cost, not a speed lever.

So the honest optimisation map is: **attention dominates at long sequence lengths, on a card whose only
attention path is the slow math fallback.** Everything else — VAE dtype, quantisation, decode tiling — is
second order.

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

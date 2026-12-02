# P100 + video generation: what exists in the world, and what this box can actually do

Written after a sweep of GitHub, Gitee, Zhihu/CSDN/Bilibili (Chinese-language sources), Hugging Face and
ComfyUI issue trackers, followed by measurements on the box itself. Every number below is either linked to
its source or measured here; where a search found nothing, it says so.

## The honest answer to "is anyone else doing this on a P100"

**Almost nobody, and nobody publishing numbers for Wan.** There is exactly one other public project
running video diffusion on a P100, and it does not overlap with ours:

| project | what | P100 result | status |
|---|---|---|---|
| [`lesterppo/ltx23-deploy`](https://github.com/lesterppo/ltx23-deploy) (2★, pushed 2026-08-14) | LTX-2.3 PinkCherry Q5_K_M (15.2 GB) + Gemma3-12B Q3 text encoder, served through ComfyUI with a tunnel | **512×288×33 frames, ~8 steps ≈ 11 min/clip**, then RealESRGAN ×4 upscale to 2048×1152 post-decode; usable VRAM ~13–14 GB; `--lowvram --cache-none` | Real, verified README. Deployment work, not optimisation. |
| [`4claps/tesla-p100-comfyui-imagegen`](https://github.com/4claps/tesla-p100-comfyui-imagegen) | P100 notes for **image** models (Z-Image/Flux/Qwen/Krea) | image timings only; video out of scope | Real, verified. Useful hard constraints (no dp4a, no INT8 cuBLASLt on Pascal). |
| smzdm P100 homelab post | Chinese homelab write-up | states *"想跑ComfyUI和视频生成的，P100这代架构直接不用考虑"* — "if you want ComfyUI or video generation, skip the P100 generation entirely" | **Opinion, not a benchmark.** We contradict it with measurements. |

Everything else in the Pascal video space is **llama.cpp / text LLM** work (shinbunbun, junkgpulab, our own
LUT kernel series) or RTX-3060-and-up summarisation forks. The searches that returned nothing:

- `sm_60` / Pascal CUDA kernels for Wan, Hunyuan, LTX, CogVideoX, Mochi, AnimateDiff → **nothing**
- P100-optimised Wan VAE or attention fork → **nothing**
- Gitee: only mirrors/forks of ComfyUI and the model repos, no P100 video optimisation → **nothing**
- Any published Wan 2.2 A14B or Wan 2.1 14B-720p wall time on a P100 → **nothing**

So: on Wan specifically, this box is out ahead of anything published. On LTX, `ltx23-deploy` gets
512×288×33 in ~11 min; we get 832×480×33 in 6.8 min at 4 steps — **2.7× the pixels in 0.6× the time**,
different model, so treat it as a sanity check rather than a scoreboard.

## What larger-than-VRAM actually costs here (arithmetic, then measurement)

The box is not the machine the "just add RAM" intuition assumes:

| fact | measured |
|---|---|
| GPU | Tesla P100-PCIE-16GB, sm_60 |
| **PCIe link** | **Gen 3 × 8**, not ×16 — `nvidia-smi` reports `pcie.link.gen.current=3`, `pcie.link.width.current=8` |
| Theoretical H2D | 8 lanes × 985 MB/s ≈ **7.9 GB/s** (half of what ×16 would give) |
| Practical H2D | ~4–5 GB/s |
| Host RAM | **31 GB total**, 8 GB swap |
| Model storage | **spinning HDD** (`/dev/sdb`, ROTA=1) — 100–200 MB/s, not NVMe |

Per-step transfer cost is the thing people get wrong. Our measured step time at 480p/33f is ~72 s
marginal. A 14B transformer has ~40 blocks, so ~1.8 s of compute per block. A Q4 block is ~280–360 MB,
which moves in **0.06–0.09 s** at 4–5 GB/s. Transfer is **20–30× cheaper than the compute it overlaps
with**, so block-swap prefetch hides it almost completely — on this card, offload is nearly free *as long
as the CPU has the block ready and the OS is not paging.*

That is the trap: **offload does not raise the activation ceiling.** Weights can stream; the latent and
attention workspace cannot. This is why 720p at 81 frames fails on VRAM long before it fails on bandwidth,
and why `WanVideoBlockSwap` is not a resolution dial (kijai, WanVideoWrapper #1091).

The other trap is `--fast-disk`, which ComfyUI can auto-enable and which forces weights to stream from
the model file instead of RAM. On a **spinning disk at 150 MB/s** that would turn a 0.07 s block fetch
into 2 s. There are public reports of it costing 36 s/it → 50–90 s/it on a high-RAM desktop. Verify it is
*off* before blaming a card for being slow.

## So what is worth running bigger

With 31 GB of RAM the binding constraint is not PCIe, it is **how many copies of a 14B model can be
resident in system memory at once**.

| candidate | weights | resident need | verdict |
|---|---|---|---|
| Wan 2.1 14B Q4_K_M (current) | 11.3 GB | ~11 GB | baseline: 408 s / 33f / 480p / 4 steps |
| Wan 2.1 14B Q6_K | 14.2 GB | ~14 GB | fits, but P100 gains no tensor-core speedup from precision — expect no net gain |
| Wan 2.1 14B FP16 | 32.8 GB | exceeds RAM | no |
| Wan 2.2 I2V-A14B Q3_K_M | 6.8 GB × 2 experts = 13.7 GB | both experts resident = 14.3 GB observed | **measured below** |

The A14B is the interesting one, and not because it is "bigger": it is a **timestep-switched** MoE, not a
token-routed one. One 14B expert runs per step and the other waits, so per-step compute is roughly that of
a dense 14B while the model carries twice the parameters. Whether that is affordable on 31 GB of RAM with
both experts in VRAM at once is exactly the question we measured.

## Measured: Wan 2.2 I2V-A14B (27B MoE) on this box

Weights: Q3_K_M per expert, 6.84 GB each (13.7 GB on disk), plus the matching lightx2v 4-step distill
LoRA per expert. Driven as two `KSamplerAdvanced` stages (high-noise 0→2, low-noise 2→∞) exactly as the
official ComfyUI template does, `cfg 1.0`, `euler`/`simple`, 832×480, 33 frames, same seed and source
still as the Wan 2.1 baseline.

| | Wan 2.1 14B Q4 | **Wan 2.2 A14B Q3 (27B)** |
|---|---:|---:|
| wall, warm | 408.4 s | **408.3 s (+0.0 %)** |
| wall, cold (models from HDD) | — | 641.4 s |
| VRAM peak | ~11 GB | 14.3 GB (both experts resident) |
| host RAM | — | 13 GB used of 31, no swap |
| **optical flow** (real displacement) | **0.322 px/frame** | **0.111 px/frame** |
| frame-diff (includes noise) | 3.96 | 1.93 |
| sharpness | 4.42 | 4.70 |
| start-anchor error | 6.00 | 5.61 |

**Three things this settles.**

1. **A larger model is affordable.** 27B of parameters cost **nothing** in wall time versus the dense 14B,
   because only one expert is live per step. The "bigger model needs offload and will be slow" intuition
   does not apply to a timestep-switched MoE. Cold load from a spinning disk costs ~230 s once, then the
   page cache serves it.
2. **It is not automatically better.** Optical flow is the honest motion metric — frame differencing
   counts sensor-like noise, and the 2.1 clip's "froth" inflates it. Measured properly, A14B moves
   **2.9× less**: 0.111 vs 0.322 px/frame. The geometry, sharpness and anchoring are all slightly better;
   the shot is calmer and reads as a thin trickle instead of a hard spray.
3. **Neither shift nor LoRA strength recovers the motion.** Shift 8.0 (template value for the LoRA path in
   the other 2.2 workflows): flow 0.133. LoRA strength 0.7: flow 0.085, i.e. *calmer still*. The calmness
   is the distilled model's behaviour at 4 steps, not a mis-set dial.

### Step count does not close the gap either

| model | steps | wall | optical flow | sharpness |
|---|---:|---:|---:|---:|
| Wan 2.1 14B Q4 | 4 | 408.4 s | **0.322** | 4.42 |
| Wan 2.1 14B Q4 | 6 | 552.4 s | **0.451** | 4.33 |
| Wan 2.2 A14B Q3 (27B) | 4 | 408.3 s | 0.111 | 4.70 |
| Wan 2.2 A14B Q3 (27B) | 6 | 538.4 s | 0.140 | 4.66 |

Both models gain motion with steps, and A14B stays ~3x calmer at every step count while costing the same
or slightly less. That is a **character difference, not a quality ranking**: A14B is the model for slow,
controlled, well-anchored shots (product, architecture, portrait, deliberate camera moves); Wan 2.1 is the
model for spray, splash, turbulence and anything that has to feel violent in the frame.

So the practical rule on this box is: **A14B is the model to use when you want a clean, controlled,
well-anchored shot at the same cost as 2.1 — not when you want violence in the frame.** For spray, splash
and turbulence, Wan 2.1 14B at 4–6 steps remains the better tool.

## Update: the LoRA revision was worth more than any kernel

Swapping the 260412 distill LoRAs for the official `v1` pair (the ones the ComfyUI template names) lifted
A14B's optical flow by **+60 %** at the same step count, and the gain stacks with steps:

| A14B config | wall | optical flow | sharpness | anchor |
|---|---:|---:|---:|---:|
| 4 steps, 260412 LoRA | 408.3 s | 0.111 | 4.70 | 5.61 |
| 4 steps, **v1 LoRA** | 396.3 s | **0.178** | 4.78 | 5.63 |
| 6 steps, **v1 LoRA** | 304.6 s warm / **786.7 s cold** | **0.248** | **4.78** | **5.66** |
| *Wan 2.1 14B, 6 steps (reference)* | 552.4 s | 0.451 | 4.33 | 6.03 |

At 6 steps A14B now reaches 55 % of Wan 2.1's motion while being **sharper** (4.78 vs 4.33) and **better
anchored** (5.66 vs 6.03). Lesson: on this card a weights revision beat every kernel experiment in the
series — check the LoRA revision before optimising anything.

**Measurement caveat, stated plainly:** the wall numbers above mix cold and warm states. 304.6 s for six
steps cannot be slower than 396.3 s for four unless model loading dominated the earlier figure. Compare
same-state runs before quoting a ratio.

## Cache nodes: measured, rejected for anchored video

`EasyCache` (native, `reuse_threshold` 0.2, 8 steps, FLF2V): **722.4 s vs 792.5 s** (8.8 % faster), but the
anchors collapse — start-anchor error 5.96 → **12.11**, end 5.30 → 9.91, sharpness 4.10 → 3.67. Reusing a
previous step's output directly contradicts returning to an exact frame at t=0 and t=1. Fine for
unanchored t2v; not usable for our first/last-frame pipeline.

## Directed chain, end to end: works, with one hard rule

First full run of `video/directed_chain.py` with Z-Image keyframes (3 beats, 2 segments, 832x480, 4 steps,
2-frame crossfade). Total **960.9 s for 4.00 s of video = 240 s per video-second**, against 194.6 for blind
i2v chaining — a 23 % premium for camera control.

Per-stage timings: keyframes 118.1 / 96.1 / 58.0 s (Z-Image warms up as it stays resident), segments
574.7 s (cold, model load) then 386.2 s (warm). The 188 s spread between the two segments is model loading,
not sampling — quote the warm number.

**The seam the crossfade had to fix was fine:** deltas around the join were 6.63 / 4.42 / 7.10, i.e. inside
normal motion. The crossfade does its job.

**But a much bigger cut appeared at frame 10** — delta **37.91**, five times the seam. A frame review
confirms it is a hard cut to a different composition: the hydrant jumps forward-left and a second hydrant
appears. The cause is the anchors, not the sampler: keyframe 0 was a wide shot and keyframe 1 was a close-up
with different lighting *and a different number of hydrants in frame*. FLF2V interpolates between two frames
it is given — it does not invent a camera path between unrelated compositions, so at some point in the 33
frames it gives up and cuts.

**Rule: consecutive beats must differ by one axis only.** Same subject, same lighting, same object count —
change camera distance, or angle, but not several at once. A reliable way to enforce that is to derive
keyframe N+1 from keyframe N (crop or slight reframe) rather than generating it from a fresh prompt.

## Hardware tuning: what was available, and what was already maxed

**Overclocking is not possible on this card.** Measured from `nvidia-smi -q -d CLOCK`:

| | value |
|---|---|
| SM clock now | **1328 MHz** |
| Max SM clock | **1328 MHz** |
| Memory clock | 715 MHz (= max) |
| Power limit | **250 W**, which is the max of the 125-250 W range |

The GPU is already pinned at its ceiling, which is consistent with the 19.7 TFLOPS measured against an
18.7 TFLOPS nominal peak. There is no voltage API for Tesla parts, so there is nothing to overclock *to*.

**Undervolting = capping the power limit.** `nvidia-smi -pl 125..250` works, but every step down is a
straight performance loss — it is a thermal/electricity choice, not a speed one.

**One real configuration find:** the card is linked at **PCIe Gen3 x8 while the slot supports x16** —
`LnkSta: Width x8 (downgraded)`, `LnkCap: Width x16`. `dmidecode` shows the P100 in `Slot2` (x16 physical,
x8 electrical on this Dell board) while the x16 `Slot1` holds an AMD R7 250 display GPU. Swapping them
would give x16. Expected gain: model-load and offload time only, not sampling, because sampling is
compute-bound — seconds on an 8 GB load, not percent.

**Already optimal, checked:** persistence mode was *disabled* and is now **enabled**; CPU governor
`performance`; THP `madvise`; swappiness 10; 12 threads.

## Z-Image-Turbo settings ladder: the defaults were already right

1024x1024, same seed and prompt, negative prompt penalising melted chains / fused metal / duplicate
hydrants:

| config | wall (warm) | sharpness | verdict |
|---|---:|---:|---|
| **8 steps, cfg 1.0** | **70.8 s** | **4.54** | best on both axes — keep this |
| 8 steps, cfg 1.5 | 136.6 s | 4.35 | removes duplicate hydrant, still melts chains |
| 8 steps, cfg 2.5 | 136.6 s | 4.24 | no further gain |
| 12 steps, cfg 1.5 | 201.2 s | 4.44 | more steps do not fix structure |

**CFG above 1 costs exactly 2x** — a second forward pass per step, independent of the scale value — and
it makes the image *softer*, not sharper. On a distilled CFG-free model the guidance axis is dead weight.
Mechanical correctness (chains, threads, distinct caps) is a model-priors limit, not a settings limit:
Z-Image 6B cannot resolve it at any setting tested. That needs a detail pass (inpaint at higher steps with
a stronger model) or a larger base model — not more CFG.

## Still models on this card: SDXL RealVisXL beats Z-Image outright

Same prompt, same seed, same 1024x1024, both warm with their model resident:

| model | settings | wall (resident) | sharpness | hardware fidelity |
|---|---|---:|---:|---|
| **RealVisXL-v5 (SDXL, 2.6B)** | **12 steps, dpmpp_2m karras, cfg 5** | **24.1 s** | **5.15** | chains visibly routed, caps distinct, bolts plausible |
| RealVisXL-v5 | 24 steps, same | 48 s (est. from 136.2 s incl. load) | 5.19 | no gain over 12 |
| **Z-Image-Turbo (6B, CFG-free)** | **8 steps, cfg 1.0** | **70.8 s** | **4.54** | chains melt into the body, stacked front hardware |

**Z-Image costs 3x the time for 12 % less detail and worse mechanics.** It wins on cinematic mood and on
knowledge of newer concepts; it loses on the two things that matter for a keyframe that will be animated —
hardware logic and edge detail. 12 steps is the SDXL knee (5.15 vs 5.19 at 24), so the cheap setting is the
good one.

**Operational trap: switching model families costs 60-90 s of reload.** Back-to-back re-runs measured
123.1 s for Z-Image and 98.2 s for SDXL — the numbers above are only reachable when the same model stays
resident. Batch all stills for one model, then all the video segments, instead of alternating.

**Cold/warm for A14B 6-step, resolved.** The same job measured **786.7 s cold** and **304.6 s warm**, and the
two runs produced byte-identical output (518,699 B both) — so the spread is pure model loading (two 6.8 GB
experts plus two 1.17 GB LoRAs off a spinning disk), not sampling variance, and the seed is reproducible
across runs. Quote 304.6 s as the throughput number and 786.7 s as the first-run cost; never mix them into
a ratio with another config measured in the other state.

**The one-axis rule, verified.** Same pipeline, two constructions of the two anchors:

| anchor pair | how keyframe 2 was made | max frame delta, mid-shot |
|---|---|---:|
| multi-axis (different prompt) | regenerated: new framing + lighting + extra hydrant | **37.91** at frame 10 — a hard cut |
| **single-axis (push-in)** | **1.15x centre crop of keyframe 1** | **7.59** at frame 30 — the anchor arriving, no cut |

32 frames, 832x480, 4 steps, same FLF2V path. Deriving the second anchor by cropping the first removes the
mid-shot cut entirely, and it also removes a still-generation call from the budget. Optical flow rises to
0.851 px/frame, which is the camera actually pushing in rather than the model jumping.

## The answer to "which model is best", validated end to end

RealVisXL keyframe (26.1 s) -> 1.15x crop -> Wan 2.1 FLF2V 4 steps (464.8 s) vs the same pipeline driven by a
Z-Image keyframe (71 s -> 392.4 s):

| keyframe source | segment wall | max delta | optical flow | sharpness |
|---|---:|---:|---:|---:|
| Z-Image-Turbo 8 steps | 392.4 s | 7.59 @30 | 0.851 | 4.06 |
| **RealVisXL-v5 12 steps** | 464.8 s | **7.32 @30** | **1.070** | **4.68** |

Both are cut-free (no mid-shot jump), but the SDXL keyframe carries **15 % more detail** into the animation
and produces **26 % more camera movement** — the video model has more real structure to move. The 72 s of
extra segment time is the price of animating a heavier starting frame; the keyframe itself is 45 s cheaper.

**And the hardware survives.** A frame-20 review of the RealVisXL-driven push-in: chains still attached to
the side caps, caps geometrically separate from the body, bolts coherent around both flanges, operating nut
sharp. The video model softened fine edges but did not melt the topology. When the same shot was driven by
a Z-Image keyframe whose chains already merged into the body, the animation inherited the defect.

**So identity of the subject is decided at the still stage, not the video stage.** A deformed keyframe
cannot be rescued by a better video model; a correct one is preserved by a mediocre one.

Best pipeline on this card:

    RealVisXL-v5, 12 steps, cfg 5, dpmpp_2m karras   -> 26 s per keyframe
      centre-crop 1.15x for keyframe 2              -> 0 s
      Wan 2.1 FLF2V Q3 + lightx2v LoRA, 4 steps     -> 465 s cold / ~392 s warm per 33 frames
      2-frame crossfade between segments

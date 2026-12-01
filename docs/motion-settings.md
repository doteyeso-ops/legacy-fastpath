# Why the clips were static — settings, not models

Three independent research passes (Wan repo source, ComfyUI templates, Tencent's HunyuanVideo 1.5 README)
all reach the same conclusion: we ran **base checkpoints with distilled-model settings**.

## Measured: the distill path is the one that works

Downloaded `Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` (704 MB) from
`Kijai/WanVideo_comfy`, wired through `LoraLoaderModelOnly` → `ModelSamplingSD3(shift 5.0)` → `KSampler`.

| profile | steps × passes | cfg | 33 frames @832×480 | motion |
|---|---|---:|---:|---|
| base, correct settings | 10 × 2 = 20 | 5.5 | ~40 min (est) | — |
| **base + Lightx2v distill** | **4 × 1 = 4** | **1.0** | **398 s** | **real: pressure jet, cascade, splash** |

The distilled run has a high-pressure jet leaving the right nozzle, water cascading down the barrel and
over the base, and splash where it lands. Visible defects at 4 steps: the removed cap's chain still hangs
from nothing, water pours through the screwed-on front cap, and the jet reads slightly smoke-like near the
nozzle — the classic few-step distillation softness. Six steps or a second pass would clean that up at cost.

**6.6 minutes for 2 seconds of 480p.** The gap to a 5-minute expectation is the 14B model versus the 5B
turbo: 2.8× the parameters. There is no free lunch hiding in the settings.

## The rule that was being broken

| weights | steps | cfg | what happens if you use the other recipe |
|---|---:|---:|---|
| **base** (wan2.1-i2v-14b-480p) | 20–40 | **5.0–6.0** | cfg 1.0 = guidance off = the sampler mostly reproduces the conditioning frame → near-static |
| **step-distilled / Lightning / self-forcing** | 4–8 | 1.0 | — |
| **HunyuanVideo 1.5 CFG-distilled** | **50** | 1.0 | 6 steps leaves the latent under-denoised → frozen first frame + one hallucinated artifact |
| **HunyuanVideo 1.5 step-distilled** | 8–12 | 1.0 | (the variant we do not have) |

`cfg ≤ 1` disables the negative branch entirely, which is why the negative prompt "static, frozen,
motionless" was doing nothing at all.

## Official numbers, for the record

Wan 2.1 repo (`generate.py`) for `i2v-14B` at `832*480`: `sample_guide_scale 5.0`, `sample_steps 40`,
`sample_shift 3.0`, solver `unipc`, 81 frames @ 16 fps.
ComfyUI's own I2V template: cfg 6.0, 20 steps, shift 8.0, `uni_pc` + `simple`.
ComfyUI's Wan21 model class already defaults to `shift = 8.0`; `KSampler` has no shift input, so an explicit
`ModelSamplingSD3` is the only way to set it.

HunyuanVideo 1.5: CFG-distilled **must use 50 steps**; flow shift 5 at 480p / 7 at 720p; native 480p is
**848×480**, native frames **121 @ 24 fps**; every variant's length must be `4n+1`.

## Attention on Pascal — closed with evidence

- PyTorch's mem-efficient SDPA (CUTLASS) *is* compiled for sm_60: hardware gate is `[sm50, sm121]`.
  But the dtype gate below sm80 is `{half, float}` — **bf16 is rejected and silently falls back to math**.
  Anything running bf16 on this card pays O(T²) in software.
- xformers: `0.0.30` is the last release with sm_60 CUTLASS but the binary is ABI-locked to torch 2.7;
  `0.0.31` dropped sm_60; `0.0.36` re-exports `mslk`, whose arch list starts at sm80. Dead end.
- SageAttention / radial attention / FlexAttention / FlashAttention: all sm80+. `WanVideoSetRadialAttention`
  will raise `ImportError` on this box before it ever samples.
- kijai's `WanVideoBlockSwap` **does** work with GGUF and is the practical VRAM lever; `WanVideoContextOptions`
  is the practical O(T²) mitigation once sequences get long.

## What this predicts

If cfg was the whole problem, the corrected run (cfg 5.5, 10 steps, shift 8, uni_pc) should move
noticeably while still holding the source still. If it moves but drifts, the next dial is `noise_aug_strength`
in the wrapper's `WanVideoImageToVideoEncode` (0.05–0.10), not the prompt.

Sources: Wan `generate.py`, `fm_solvers.py`; `comfy/supported_models.py` and `model_sampling.py`;
ComfyUI Wan 2.1 I2V template; Tencent-Hunyuan/HunyuanVideo-1.5 README + ComfyUI README; PyTorch `sdp_utils.cpp`.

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

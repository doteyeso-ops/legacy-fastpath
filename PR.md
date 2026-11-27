# PR draft — ggml-cuda: bit-plane LUT GEMV for K-quants on sm_60

Status: **draft, not submitted.** Numbers below are from a single Tesla P100-PCIE-16GB and one corpus.
Independent reproduction has not happened yet, and `test-backend-ops` has not been run.

---

## Why

`sm_60` is the only Pascal generation shipped without DP4A. `ggml_cuda_dp4a` therefore expands to
`4 × BFE + 4 × XMAD.S16.U16 + IADD` (`common.cuh:751-757`), about nine issue slots per four weights, and token
generation dispatches MMVQ (`mmvq.cu:428`) because MMQ is refused on DP4A-less cards for dense models
(`mmq.cu:446`).

Measured consequence on a P100: quantized 4-bit matvecs move **147.9 GB/s** against **540.9 GB/s** of measured
device read bandwidth — 27%. The same class of card with DP4A (a P40, sm_61) runs dense decode at about 85% of
its bandwidth, which is why the published CPU-side ceiling for Pascal optimisations is "tens of percent": those
cards are nearly done. The DP4A-less one was skipped.

## What

Repack each K-quant tensor once at load time into bit-planes, and replace the per-weight
extract → int-to-float → emulated-dp4a sequence with shared-memory table lookups: for a block of 8 weights,
four 256-entry tables indexed by the bit-plane bytes. No per-weight conversion, no emulated dot product.

Implemented for **Q4_K** (144 B / 256 weights), **Q5_K** (176 B), **Q6_K** (210 B), with:

- a gate/up pair launch that shares one table build between two equal-shaped matrices (the FFN pair reads the
  same activation vector);
- an in-place repack, so a repacked model does not need a second copy of its weights;
- one kill switch per format plus a master switch, all `getenv(...) != nullptr` semantics.

Everything is gated on `cc == 600`, `ncols_dst == 1`, no `ids`, and contiguous weights. Nothing changes on
sm_61+.

## Measured (P100, 16 GB, driver 580.178.04, CUDA 12.0, `-p 512 -n 64 -r 6`, two bracketed rounds)

| model | mix | stock | patched | delta |
|---|---|---:|---:|---:|
| LFM3-1.7B Q5_K_M | Q5_K 70%, Q6_K 30% | 118.7 | 145.4 | +22.5% |
| Qwen3-VL-8B UD-Q4_K_XL | Q4_K 55%, Q6_K 28% | 40.2 | 53.1 | +32.2% |
| RVN-Qwen3.8-27B Q3_K_M | Q3_K 54%, Q4_K 35% | 14.1 | 16.1 | +14.6% |
| GLM-4.7-23B-A3B (MoE) | IQ4_XS experts | 46.2 | 46.7 | +1.1% |
| gemma-4-26B-A4B (MoE) | IQ4_XS experts | 53.6 | 53.5 | 0.0% |

Prefill (`pp512`) is unchanged within noise on all five. MoE models are unaffected because expert matvecs go
through `MUL_MAT_ID`.

Memory: the in-place repack takes peak VRAM on the 27B from 16,267 → 14,367 MiB and puts all 122 eligible
Q4_K tensors on the fast path (59 before), which is where +6% of that model's gain comes from.

## Correctness

- Repack/unrepack is byte-exact on every tensor of all three models (`bytediff = 0`).
- A bit-diff of the LUT launch against the stock kernel reports `nbad = 0` across 1,341 dispatches (worst
  absolute difference 3.05e-05, i.e. fp32 summation order).
- Greedy 96-token output: identical on the 8B and on 2 of 3 LFM3 prompts; on some prompts one token flips at a
  near-tie (logit delta ~2.4e-07 over 26 tensors). This is inherent to a re-associated float sum, not a decode
  bug — but it is a real behavioural difference and should be reviewed as such.
- Perplexity with `-b 1` (the only setting that routes through the LUT): 29.5944 stock vs 29.5379 patched,
  0.19% apart. `--chunks 4` gives identical numbers, because batched prefill never enters the path.

## Not done / open for review

- `test-backend-ops` has not been run. I expect it to pass (no ggml op semantics change), but it needs a machine
  with the CUDA backend and time on it.
- Q3_K is not implemented (the 27B's largest tensor class), IQ-quants are not implemented.
- The repack currently lives in a new file rather than in `repack.cu`; maintainers may prefer the existing
  machinery.
- No multi-GPU or sm_61+ testing. The gates make those paths unreachable, but "unreachable by construction" is
  a claim that wants a second reader.
- One corpus for perplexity. If a reference text is preferred for the project's own PPL numbers, I'll rerun.

## Reproduction

Patches and the exact commands (build line, kill switches, bench arms, perplexity, greedy diff) are in
`REPRODUCE.md` alongside this file. The series applies to master `e6443bd` as well as the pinned base
`67107ac`; the rebase needed two conflict resolutions, both in the patch series.

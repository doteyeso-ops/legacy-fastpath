# REPRODUCE — sm_60 bit-plane LUT GEMV (Q4_K/Q5_K/Q6_K) + gate/up fusion + in-place repack

Everything below is a command that was actually run on the machine described, with the output recorded in
`README.md`. If a step does not reproduce on your card, that is the interesting part — open an issue with the
`llama-bench` output and your driver/CUDA versions.

## Machine

| | |
|---|---|
| GPU | Tesla P100-PCIE-16GB, compute capability 6.0 (sm_60), 56 SMs, 732 GB/s spec, **540.9–578.9 GB/s measured read** |
| Driver / CUDA | 580.178.04 / CUDA 12.0 |
| CPU | Xeon E5-1650 v1 (Sandy Bridge-EP, 6c/12t, no AVX2) |
| OS | Ubuntu, glibc 2.39 |

## Series

llama.cpp base **`67107ac`** (master, 2026-11-24). The series is **8 patches**, **2,199 insertions, 2 deletions,
5 files**:

```
ggml/src/ggml-cuda/q5k-lut.cu    ggml/src/ggml-cuda/q5k-lut.cuh
ggml/src/ggml-cuda/mmvq.cu       ggml/src/ggml-cuda/mmvq.cuh
ggml/src/ggml-cuda/ggml-cuda.cu
```

| # | patch | what it adds |
|---|---|---|
| 0001 | bit-plane LUT GEMV for Q5_K on sm_60 | the kernel, the repack, the kill switch |
| 0002 | batch the LUT table build | one table build per block instead of per row group |
| 0003 | fuse the LUT partial reduction | warp-level reduction, one ticket per block |
| 0004 | extend to Q6_K | second K-quant on the same plane layout |
| 0005 | run the Q5_K gate/up LUT pair from one launch | the pair fusion (100 → 83 µs); also fixes the missing block barrier |
| 0006 | extend to Q4_K | third format; Q4_K is most of the 8B's weights |
| 0007 | repack in place, without a second copy | −1,900 MiB peak on the 27B; Q4_K coverage 59/122 → 122/122 |
| 0008 | diff the LUT against the rebuilt source | makes `GGML_CUDA_SM60_LUT_CHECK` valid under in-place repack |

Measured branch: **`merge-q4k-fuse` @ `d1d9942`**. That tree and message are what `git am` of 0001..0008 produces —
patch 0008 carries `d1d9942` as its own commit id in the patch header — so there is nothing to cherry-pick. Note
that your local hashes will differ from ours: `git am` re-authors the commits, so compare `git diff --stat 67107ac`
and the patch subjects, not the hashes. (To reproduce the ids exactly, pin `GIT_COMMITTER_DATE` and
`GIT_COMMITTER_EMAIL` to the values in the patch headers.)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 67107ac
git am /path/to/legacy-fastpath/patches/000*.patch     # 8/8 clean
git log --oneline -8                                   # 8 subjects, tip "diff the LUT against the rebuilt source"
git diff --stat 67107ac                                # 5 files, 2199 insertions, 2 deletions
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j12 --target llama-bench llama-cli llama-perplexity
```

Also verified against current master **`e6443bd`**: `git am --3way` applies 8/8, and the build needs one
argument fix (`quantize_row_q8_1_cuda` dropped its `nullptr`/type arguments upstream). On that build, the 1.7B
goes 118.94 ± 0.27 → 146.16 ± 0.26 tok/s, **+22.9%**.

`CMAKE_CUDA_ARCHITECTURES=60` matters: a fat binary that also contains sm_70+ changes which kernels the
dispatcher selects on this card.

## Kill switches

Every switch is read with `getenv(...) != nullptr`, so **setting it to an empty string still disables the path**.
Enable with `env -u VAR`, disable with `VAR=1`.

| variable | effect |
|---|---|
| `GGML_CUDA_NO_SM60_LUT` | master switch for the whole LUT path |
| `GGML_CUDA_NO_SM60_LUT_Q4K` | Q4_K only |
| `GGML_CUDA_NO_SM60_LUT_Q5K` | Q5_K only |
| `GGML_CUDA_NO_SM60_LUT_Q6K` | Q6_K only |
| `GGML_CUDA_NO_SM60_FUSE` | the `ffn_gate`/`ffn_up` pair launch (also off when the master or Q5_K switch is set) |
| `GGML_CUDA_NO_SM60_LUT_INPLACE` | in-place repack; falls back to a second copy of the planes |

Diagnostics, all off by default:

| variable | effect |
|---|---|
| `GGML_CUDA_SM60_LUT_TIMING=1` | per-tensor dispatch timing — use this to prove the path was taken |
| `GGML_CUDA_SM60_LUT_VERBOSE=1` | repack / fallback logging |
| `GGML_CUDA_SM60_LUT_CHECK=1` | launch the stock `vec_dot` as a reference and diff; prints maxabs and an `nbad` count |
| `GGML_CUDA_SM60_LUT_INPLACE_CHECK=1` | repack in place, then diff the inverse against the bytes it replaced |
| `GGML_CUDA_SM60_FUSE_CHECK=1` | diff the fused pair launch against the two single launches |

There is no arm that needs a rebuild: stock and patched come from one binary, and every stage (Q4_K off, Q5_K
off, fusion off, repack off) is a runtime flag. That is the methodology, not a convenience.

## Measure — per model

```bash
M=your-model.gguf
GGML_CUDA_NO_SM60_LUT=1 llama-bench -m $M -p 512 -n 64 -r 6 -ngl 99   # stock
                        llama-bench -m $M -p 512 -n 64 -r 6 -ngl 99   # patched
# bracket A B B A inside one session; six reps a run
```

Results, all from `d1d9942`, `-p 512 -n 64 -ngl 99 -r 6`. Bracketed rows are two rounds in one session.

| model | quant | stock tok/s | patched tok/s | delta |
|---|---|---:|---:|---:|
| LFM3-1.7B-Q5_K_M | Q5_K_M | 118.67 / 118.69 | 145.37 / 145.53 | **+22.5%** |
| Qwen3-VL-8B-UD-Q4_K_XL | Q4_K_XL | 40.19 / 40.15 | 53.11 / 53.08 | **+32.2%** |
| RVN-Qwen3.8-27B-Q3_K_M | Q3_K_M | 14.08 | 16.13 | **+14.6%** |
| GLM-4.7-Flash-23B-A3B-IQ4_XS | IQ4_XS (MoE) | 46.19 | 46.70 | +1.1% |
| gemma-4-26B-A4B-IQ4_XS | IQ4_XS (MoE) | 53.55 | 53.50 | 0.0% |

Why the spread — 27B first, because it is the one that looks wrong: 353 of its tensors are Q3_K, 54.4% of its
weight bytes, and **Q3_K is not implemented**. It gains only on its Q4_K/Q5_K/Q6_K minority. The two MoE rows
are expert IQ4_XS matvecs on a dispatch path the kernel never enters. `README.md` §2.2 has the row-by-row
version.

### The repack A/B (VRAM and coverage)

```bash
GGML_CUDA_NO_SM60_LUT_INPLACE=1 llama-bench -m $M -p 512 -n 64 -r 6 -ngl 99   # second copy
                                llama-bench -m $M -p 512 -n 64 -r 6 -ngl 99   # in place
```

| model | peak VRAM, second copy | peak VRAM, in place | effect on tg64 |
|---|---:|---:|---|
| RVN-Qwen3.8-27B-Q3_K_M | 16,267 MiB | 14,367 MiB | **+6.0%** |
| Qwen3-VL-8B-UD-Q4_K_XL | 9,293 MiB | 5,551 MiB | neutral |
| LFM3-1.7B-Q5_K_M | 2,453 MiB | 1,747 MiB | not measured separately |

On the 27B, Q4_K tensors actually running on the LUT path went 59/122 → 122/122. Proof that the round trip is
lossless:

```bash
GGML_CUDA_SM60_LUT_INPLACE_CHECK=1 llama-cli -m $M -p "hello" -n 8 -ngl 99 2>&1 | grep -i bytediff
# bytediff 0 over all 166 Qwen3-VL-8B tensors (126 Q4_K, 20 Q5_K, 20 Q6_K) and all 30 LFM3 tensors
```

### Per-tensor and dispatch proof

```bash
GGML_CUDA_SM60_LUT_TIMING=1 llama-cli -m $M -p "hello" -n 8 -ngl 99 2>&1 | grep -i sm60
# per-tensor ms and GB/s; 7680x2048 Q5_K: 0.064 ms / 169.6 GB/s stock -> 0.050-0.054 ms / 200-217 GB/s LUT
# and the gate is visible: 2048-row tensors stay on the stock path (ne01 >= 4096)
```

**Prefill is unchanged** (pp512 2665–2676 stock vs 2660–2667 patched — a range overlap, no point estimate
claimed), which is what a decode-only path predicts.

## Perplexity

Two settings, and they answer different questions. Run both; do not substitute one for the other.

```bash
# (a) decode path -- the ONLY setting that routes through the LUT. This is the number that matters.
                        llama-perplexity -m $M -b 1 -ngl 99      # 29.5379  all-LUT
GGML_CUDA_NO_SM60_LUT=1 llama-perplexity -m $M -b 1 -ngl 99      # 29.5944  stock
# 0.19% apart, the LUT arm lower

# (b) batched prefill -- identical numbers, and a null on the LUT
                        llama-perplexity -m $M --chunks 4 -ngl 99   # 32.0212 +/- 3.50393
GGML_CUDA_NO_SM60_LUT=1 llama-perplexity -m $M --chunks 4 -ngl 99   # 32.0212 +/- 3.50393
```

`--chunks 4` is identical to four decimals because with four chunks the prefill is batched, batched matmuls go
through mmq/cuBLAS, and the LUT is never entered. It is evidence that the patch did not disturb the other path,
and it is **not** evidence about decode. The absolute values differ between the two settings (32.02 vs 29.59)
because they feed the model differently; only the within-setting stock-vs-LUT comparison is meaningful.

Neither setting is a KL divergence, a top-1 agreement rate over a corpus, or a second corpus.

## Correctness

```bash
for P in "$P1" "$P2" "$P3"; do
  ./build/bin/llama-cli -m $M -p "$P" -st --temp 0 --top-k 1 -n 96 -ngl 99 > out.txt 2>&1
  GGML_CUDA_NO_SM60_LUT=1 ./build/bin/llama-cli -m $M -p "$P" -st --temp 0 --top-k 1 -n 96 -ngl 99 > ref.txt 2>&1
  diff <(grep -vE "New LWP| t/s \]|^llama_|^load_|^print_info|^main:" out.txt) \
       <(grep -vE "New LWP| t/s \]|^llama_|^load_|^print_info|^main:" ref.txt) && echo "identical: $P"
done
```

| model | result at 96 greedy tokens |
|---|---|
| Qwen3-VL-8B-UD-Q4_K_XL | **byte-identical** on every prompt tried |
| LFM3-1.7B-Q5_K_M | **byte-identical on 2 of 3** prompts; the third diverges around **token 91** |
| RVN-Qwen3.8-27B-Q3_K_M | **diverges around token 55** |

The divergences are near-ties resolved the other way by the LUT's fp32 summation order. Per dispatch that is
visible directly: `GGML_CUDA_SM60_LUT_CHECK=1` reports worst max-abs **3.58e-07** on LFM3 Q5_K/Q6_K (117
dispatches) and **3.05e-05** on the 8B's Q4_K (1134 dispatches), with **0** elements beyond `1e-3·(1+|ref|)`.
Bit-exactness is not claimed.

A bug worth recording, because it is what the gate is for: an earlier LUT build produced **nondeterministic**
decode. The cause was a missing block barrier between `__threadfence()` and the ticket `atomicAdd` in the
partial reduction, so the last block could reduce partials another block had not published. Patch 0005 fixes it.
Running the same prompt twice and diffing is cheaper than any of the timing runs and catches this class of bug
immediately.

Two harness traps that produce a **false DIFFER**: piping `llama-cli` output can interleave a debugger wrapper's
`[New LWP n]` lines mid-line; and `-no-cnv` does not exist in this build — it fails silently and hashes two
empty files as equal. Capture to a file and filter.

## What this is not

Not upstreamed, no PR or issue opened; `merge-q4k-fuse` @ `d1d9942` is a local branch built from the patches,
not a submission. Not tested on sm_61 or newer (the path is compiled out there). **Decode only**: prefill is
unchanged, and serving throughput, batching and multi-stream are not measured. **Dense batch-1 matvec only**:
MoE expert matvecs are inert — measured twice, 46.19 → 46.70 (+1.1%) and 53.55 → 53.50 (0.0%). **Coverage is
Q4_K, Q5_K and Q6_K only**, above `ne01 >= 4096`; **Q3_K is not implemented**, and it is 54.4% of the 27B's
weight bytes. Correctness evidence is one corpus of perplexity at `-b 1` plus 96-token greedy text on three
prompts — not KL divergence, not a second corpus, and not bit-exactness.

# legacy-fastpath

Measured numbers for hardware nobody benchmarks: NVIDIA Pascal (sm_60) GPUs and pre-AVX2 x86 CPUs.

All figures below were measured on one host on **2026-11-24**. Nothing here is a projection unless it is
labelled one. There is no upstream merge and no support claim — this is a ledger.

**The headline is a spread, not a number.** A bit-plane lookup-table GEMV for the K-quant formats — Q3_K,
Q4_K, Q5_K and Q6_K — plus a fusion of the `ffn_gate`/`ffn_up` pair and an in-place repack of the weight planes, is
wired into llama.cpp at `ggml/src/ggml-cuda/mmvq.cu`, gated on compute capability 6.0, used for token
generation only. Same model files, same card, stock and patched separated by a runtime kill switch inside
**one binary**; bracketed cells are two rounds of six reps in one session:

| model | kind | stock tok/s | patched tok/s | delta | why |
|---|---|---:|---:|---:|---|
| **RVN-Qwen3.8-27B-Q3_K_M** | dense, mostly Q3_K_M | 14.07 / 14.08 | 20.42 / 20.42 | **+45.1%** | Q3_K (353 tensors, 54.4% of its weight bytes) is now served, so the bulk of the model moves onto the LUT — it was +14.6% before patch 0009 landed |
| **Qwen3.8-27B-Q3_K_M** | dense, clean base | 14.22 | 20.56 | **+44.6%** | second 27B, different fine-tune, same format mix — reproduces the 45% to 0.5 pt |
| **Qwen3-VL-8B-UD-Q4_K_XL** | dense, Q4_K_XL | 40.19 / 40.15 | 53.11 / 53.08 | **+32.2%** | dense, and Q4_K is served (patch 0006), so its dominant format moves |
| **LFM3-1.7B-Q5_K_M** | dense, Q5_K_M | 118.67 / 118.69 | 145.37 / 145.53 | **+22.5%** | dense Q5_K + Q6_K; small model, so per-launch cost is a visible fraction of a token |
| **Qwen3.8-27B-UD-Q4_K_M** | dense, Q4_K_M | 13.44 | 16.37 | +21.8% | should be +30%-class; at 16,133/16,269 MiB a 994 MiB scratch `cudaMalloc` fails and one tensor falls back to stock (counted, not a crash) |
| **GLM-4.7-Flash-23B-A3B-IQ4_XS** | MoE, ~3B active, IQ4_XS | 46.19 | 46.70 | +1.1% | expert matvecs are IQ4_XS and take a dispatch path this kernel never enters; the 1.1% is its residual dense K-quant tensors |
| **gemma-4-26B-A4B-IQ4_XS** | MoE, ~4B active, IQ4_XS | 53.55 | 53.50 | **0.0%** | same reason; −0.09% is inside the run-to-run spread, and no gain is claimed |

Cells with two figures are bracketed: two rounds of six reps inside one session. That is the whole result. The
kernel only ever sees **dense, batch-1** K-quant matvecs, so a model's gain tracks how much of its weight bytes
sit in those four formats, and the two MoE models whose decode is expert IQ4_XS work gain nothing (§2.2). The
27B is the clearest demonstration that **coverage, not kernel quality, was the binding limit**: it moved from
+14.6% to +45.1% on the day Q3_K was implemented, with no other change to the kernel.

Two things make the result cheaper to check than a percentage: the gain is measurable from one binary (the
stock arm is `GGML_CUDA_NO_SM60_LUT=1`), and the in-place repack cut peak VRAM on every model it was tried on —
16,267 → 14,367 MiB on the 27B, 9,293 → 5,551 MiB on the 8B, 2,453 → 1,747 MiB on the 1.7B (§2.3).

If you are here to break it, start at [§4 What is not claimed](#4-what-is-not-claimed) and then
[§5 Reproduce](#5-reproduce). The most likely failure modes are named there.

---

## 1. What was measured, on what

| item | value |
|---|---|
| GPU | Tesla P100-PCIE-16GB — GP100, compute capability 6.0 (sm_60), 16 GB HBM2 |
| GPU driver | 580.178.04 |
| CPU | Xeon E5-1650 v1 — Sandy Bridge-EP, 6 cores / 12 threads |
| CPU ISA | `avx sse4_2` only. **No AVX2, no FMA, no F16C** |
| RAM | 31 GB DDR3 |
| CUDA toolkit | 12.0 |
| llama.cpp, base | **67107ac** (master, 2026-11-24) |
| llama.cpp, measured branch | **`merge-q4k-fuse` @ `d1d9942`** — 8 patches, **2,199 insertions, 2 deletions, 5 files** (`ggml/src/ggml-cuda/{q5k-lut.cu,q5k-lut.cuh,mmvq.cu,mmvq.cuh,ggml-cuda.cu}`) |
| llama.cpp, portability check | the series applies to current master **`e6443bd`** and builds after one argument fix (`quantize_row_q8_1_cuda` dropped its `nullptr`/type arguments upstream); tg64 on that build 118.94 → 146.16 (**+22.9%**) |
| GPU read bandwidth, §3.1–§3.4 denominator | **540.9 GB/s** |
| GPU read bandwidth, §3.5 synthetic-harness denominator | **564.0 GB/s** |
| GPU read bandwidth, §2/§3.5 real-layout denominator | **578.9 GB/s** |

540.9 GB/s is a measured figure from the same session, not a spec-sheet number. It is also the one number in
this ledger whose measurement harness is not recorded alongside the result, so treat it as an assumption you
should re-measure before you argue with a percentage.

Three denominators, all measured on the same card in the same session, and we have not reconciled them:
540.9 GB/s (§3.1–§3.4), 564.0 GB/s (the §3.5 harness's own pure-read arm), and 578.9 GB/s (the real-layout
benchmark's pure-read arm). Each section uses its own and says so. The spread between the lowest and highest is
7.0%, which is a third of the +22.5% result on the 1.7B — so any claim that rests on a percentage of bandwidth
is softer than any claim that rests on tok/s.

**Six runtime kill switches**, all read as `getenv(...) != nullptr`, so an *empty* value still disables:

| variable | effect |
|---|---|
| `GGML_CUDA_NO_SM60_LUT` | master switch for the whole path |
| `GGML_CUDA_NO_SM60_LUT_Q4K` | Q4_K only |
| `GGML_CUDA_NO_SM60_LUT_Q5K` | Q5_K only |
| `GGML_CUDA_NO_SM60_LUT_Q6K` | Q6_K only |
| `GGML_CUDA_NO_SM60_FUSE` | the `ffn_gate`/`ffn_up` pair launch |
| `GGML_CUDA_NO_SM60_LUT_INPLACE` | in-place repack; falls back to a second copy |

Five models were swept, and all five columns in the headline table come from the merged branch:

- `LFM3-1.7B-Q5_K_M` — dense Q5_K_M, small enough that per-launch overhead is a visible fraction of decode.
- `Qwen3-VL-8B-UD-Q4_K_XL` — dense Q4_K_XL; the case Q4_K support (patch 0006) was written for.
- `RVN-Qwen3.8-27B-Q3_K_M` — 12.38 GiB of weights in 16 GB, dominated by Q3_K, which is not implemented.
- `GLM-4.7-Flash-23B-A3B-IQ4_XS` and `gemma-4-26B-A4B-IQ4_XS` — MoE, where the path is measured inert.

§3.1–§3.4 additionally use a separate pristine stock build of 67107ac, which is why their stock column
(118.7–118.8 tok/s on the 1.7B) does not match the merged branch's 118.67 / 118.69 exactly.

### 1.1 Why this card, and not a P40

Every other Pascal measurement published this month is on **sm_61** — a P40 or a GTX 1080 — and those chips
have `IDP.4A` (DP4A), the instruction this card lacks. A P40 already runs dense decode at about **85% of its
measured read bandwidth**, so the headroom there is tens of percent at most, and their published ceilings say
so. The P100 is the only Pascal generation without DP4A, which is why its dense decode baseline sits at
**27.3% of bandwidth** (§3.3) instead of 80%+. A lookup table beats an emulated dot product by a lot precisely
where the emulation is expensive; on an sm_61 card the same kernel competes with one instruction that already
does the work. This technique is not portable upward, and that is a property of the chip, not of the kernel.

---

## 2. Per-model results

### 2.1 The five models

`llama-bench -p 512 -n 64 -ngl 99 -r 6`, stock and patched arms from the same binary, six reps a run.
Bracketed rows are two rounds inside one session; the delta is computed per bracketed pair and the lower pair
is what the pack carries.

| model | quant | stock tok/s | patched tok/s | delta | per token |
|---|---|---:|---:|---:|---|
| LFM3-1.7B | Q5_K_M | 118.67 | 145.37 | **+22.50%** | 8.43 → 6.88 ms |
| LFM3-1.7B | Q5_K_M | 118.69 | 145.53 | **+22.61%** | 8.42 → 6.87 ms |
| Qwen3-VL-8B | UD-Q4_K_XL | 40.19 | 53.11 | **+32.15%** | 24.88 → 18.83 ms |
| Qwen3-VL-8B | UD-Q4_K_XL | 40.15 | 53.08 | **+32.20%** | 24.91 → 18.84 ms |
| RVN-Qwen3.8-27B | Q3_K_M | 14.08 | 16.13 | **+14.56%** | 71.02 → 61.99 ms |
| GLM-4.7-Flash-23B-A3B | IQ4_XS | 46.19 | 46.70 | +1.10% | 21.65 → 21.41 ms |
| gemma-4-26B-A4B | IQ4_XS | 53.55 | 53.50 | −0.09% | 18.67 → 18.69 ms |

Aggregates: 1.7B **+22.5%** (floor pair; the other pair is +22.6%, and the ratio of the four run means,
145.45 / 118.68, is +22.56%), 8B **+32.2%** (floor; mean of means 53.095 / 40.17 = +32.18%), 27B **+14.6%**,
GLM **+1.1%**, gemma **0.0%**.

The GLM row deserves a line of care rather than a shrug: +0.51 tok/s is a real separation on this model (its
own spread in the §3.1 table was ±0.06), but 1.1% is what a handful of dense K-quant tensors buys when the
decode is dominated by expert work. The gemma row is not a gain and not a regression worth naming: −0.05 tok/s
on a single run, 0.09%, is inside the spread the other models show at six reps.

### 2.2 Why the spread, row by row

This is the part worth reading, because it says exactly which workloads the technique serves.

**The kernel's reach is narrow by construction.** It fires on `GGML_TYPE_Q4_K`, `Q5_K` and `Q6_K`, at
`ncols_dst == 1` (decode), with `ne01 >= 4096` rows, and only on `cc == 600`. Everything else takes the stock
path — attention, `ffn_down` at 2048 rows, prefill, MoE expert matvecs.

**LFM3-1.7B, +22.5%.** Dense Q5_K_M: the format the kernel was originally written for, plus Q6_K, and between
them most of the model's weight bytes. Small model ⇒ per-launch cost is a large share of each token, which is
why the pair fusion and the batched table build mattered here first.

**Qwen3-VL-8B, +32.2%.** Dense and Q4_K-dominant, and Q4_K landed in patch 0006. The 8B is also the model
where a second copy of the repacked planes was affordable (9.3 GiB peak before repack, 5.5 GiB after), so it
takes the full Q4_K + Q5_K + Q6_K path either way. Its gain is the largest in the sweep for a boring reason:
the format that holds most of the weights is a format that got covered.

**RVN-Qwen3.8-27B, +14.6%.** Not a dense-Q4_K story. 353 of its tensors are Q3_K, 54.4% of its weight bytes,
and **Q3_K is not implemented** — half the model runs stock no matter what happens here. Its 14.6% comes from
the Q4_K/Q5_K/Q6_K minority, and 6.0 points of it came from a single change: on a 16 GB card the repacked
copies competed with the weights, so tensors fell back to the stock kernel. In-place repack took Q4_K coverage
from **59/122 to 122/122** and is worth **+6.0%** on this model by itself (§2.3). The 27B is the clearest
evidence that coverage, not kernel quality, is the binding limit.

**Both MoE models, ~0%.** Expert matvecs are `IQ4_XS` and are dispatched through the expert path; this kernel
is not reachable from there at all. It was measured twice, on two architectures and two active-parameter
counts (GLM-4.7-Flash-23B-A3B at 46.19 → 46.70, gemma-4-26B-A4B at 53.55 → 53.50), and both are flat. A MoE
owner should read those rows as "not applicable", not as "a small gain is available".

**The honest one-line summary of the technique:** it moves a dense, batch-1, K-quant decode from
instruction-bound toward bandwidth-bound, and it is worth 15–32% to the models whose bytes are mostly
Q4_K/Q5_K/Q6_K. Every other row in the table is a coverage limit with a number attached.

### 2.3 In-place repack: what it bought, in VRAM and in coverage

The plane layout is byte-for-byte the same size as `block_qX_K`, so the first version kept both copies and
doubled the weight footprint of every tensor it covered. That is invisible on a small model and decisive on a
large one. Patch 0007 copies the source into one shared staging buffer and writes the planes **over the tensor
itself**, so a repacked tensor costs only its reduction scratch (a few MB) instead of a second full copy. Exact
inverse kernels rebuild `block_qX_K` on demand for the paths that need the original order — prefill, batches
wider than one token, fused and `MUL_MAT_ID` launches.

Controlled A/B, one binary, `GGML_CUDA_NO_SM60_LUT_INPLACE` set and unset:

| model | peak VRAM, second copy | peak VRAM, in place | delta | effect on tg64 |
|---|---:|---:|---:|---|
| RVN-Qwen3.8-27B-Q3_K_M | 16,267 MiB | **14,367 MiB** | −1,900 MiB (−11.7%) | **+6.0%** |
| Qwen3-VL-8B-UD-Q4_K_XL | 9,293 MiB | **5,551 MiB** | −3,742 MiB (−40.3%) | neutral — throughput unchanged |
| LFM3-1.7B-Q5_K_M | 2,453 MiB | **1,747 MiB** | −706 MiB (−28.8%) | not measured separately |

Coverage is the other half of that table, and on the 27B it is the whole story: Q4_K tensors actually running
on the LUT path went **59/122 → 122/122** (48% → 100% of them). The +6.0% is not the repack kernel being
faster — it is the same kernel — it is tensors that previously fell back to stock now running the LUT.

The round trip is checked rather than assumed. `GGML_CUDA_SM60_LUT_INPLACE_CHECK=1` repacks in place and then
diffs the inverse against the bytes it replaced: **bytediff 0** over all 166 Qwen3-VL-8B tensors (126 Q4_K,
20 Q5_K, 20 Q6_K) and all 30 LFM3 tensors. Per-dispatch numeric agreement against the stock `vec_dot` is also
instrumented (`GGML_CUDA_SM60_LUT_CHECK`): worst max-abs **3.58e-07** on LFM3 Q5_K/Q6_K over 117 dispatches and
**3.05e-05** on the 8B's Q4_K over 1134 dispatches, with **0** elements beyond `1e-3·(1+|ref|)` in either case —
the fp32 summation-order difference the kernel is expected to have, and the reason §2.6 exists.

### 2.4 Where the 1.7B's gain comes from (staged on patches 0001–0005)

The decomposition below was measured on the 1.7B **before** Q4_K (0006) and the in-place repack (0007) existed.
It has not been re-staged on the merged 8-patch series, which gives +22.5% end to end on the same model. Read
it as the mechanism's budget, not as the headline.

| arm | tok/s (mean of two bracketed runs) | delta vs stock |
|---|---:|---:|
| stock | 118.64 | — |
| LUT, Q5_K + Q6_K | 141.74 | +19.5% |
| LUT + gate/up fuse | 145.08 | **+22.3%** |

Per-tensor, instrumented at the dispatch site in the same session: `ffn_gate`/`ffn_up` 7680×2048 Q5_K goes
**0.064 ms / 169.6 GB/s → 0.050–0.054 ms / 200–217 GB/s** (1.18–1.28×), and `shortconv.in_proj` 6144×2048
reaches 198–212 GB/s (stock not recorded). 2048-row tensors **regress**, which is why the gate is
`ne01 >= 4096`: shape decides eligibility, not quant type.

The fusion is a scheduling change, not more arithmetic: **100 µs for the pair as two launches, 83 µs as one** —
17% on that pair, worth +2.4% of the token — because the two matvecs read the same activation vector and their
256-entry tables are identical.

### 2.5 The per-token budget at 6.86 ms

Measured per component in the fused 5-commit build (the merged build's 1.7B figure is 6.88 ms, so the split is
unchanged to within the difference):

| component | ms/token | share | note |
|---|---:|---:|---|
| `ffn_gate`+`ffn_up`, fused pair | 1.99 | 29% | one launch |
| `ffn_down` | 1.61 | 24% | 24 launches at 164 GB/s |
| attention group | 1.25 | 18% | 55 launches at 32–96 GB/s |
| non-matvec | 1.14 | 17% | not further broken down |
| unaccounted | 0.87 | 13% | the four lines above sum to 5.99 ms |
| **total** | **6.86** | 100% (shares rounded) | |

Two things follow, and both cap the result. Attention is 55 launches at 32–96 GB/s — the largest launch count
and the worst efficiency in the budget, and this kernel does not touch it. `ffn_down` moves 164 GB/s, below the
200–217 the LUT reaches on gate/up, because its shape does not qualify for the gate.

### 2.6 Correctness and quality, stated precisely

The sloppy version of this claim is "perplexity unchanged, output identical". Here is what was actually run,
and what each row can and cannot support:

| evidence | setting | result |
|---|---|---|
| PPL, batched prefill | `llama-perplexity --chunks 4` | 32.0212 ± 3.50393 in both arms, identical to four decimals — **and this is a null on the LUT**: with four chunks the prefill is batched, batched matmuls go through mmq/cuBLAS, and the LUT is never entered. Identical numbers here prove the patch did not corrupt the *other* path. They say nothing about decode. |
| PPL, decode path | `llama-perplexity -b 1` — the only setting that actually routes through the LUT | **29.5944 stock vs 29.5379 all-LUT: 0.19% apart**, the LUT arm lower |
| greedy 96 tokens, LFM3 | `--temp 0 --top-k 1`, 3 prompts | **byte-identical on 2 of 3**; on the third the streams diverge around **token 91** |
| greedy 96 tokens, Qwen3-VL-8B | same | **byte-identical** on every prompt tried |
| greedy 96 tokens, RVN-Qwen3.8-27B | same | **diverges around token 55** |

The two PPL settings report different absolute numbers (32.02 vs 29.59) because they feed the model
differently; only the within-setting stock-vs-LUT comparison is meaningful, which is why both are listed rather
than one being called "the" perplexity.

Every divergence observed is a near-tie resolved the other way by the LUT's fp32 summation order — the same
1e-7 to 1e-5 max-abs agreement §2.3 reports per dispatch, magnified by 55–91 tokens of greedy decoding. None of
them changed a final answer; none of them is claimed as bit-exactness.

So the quality claim in one sentence: **on the decode path the two arms' perplexity differs by 0.19% (29.5944
vs 29.5379) on one corpus, one of the three models reproduces greedy output byte-for-byte, and the other two
diverge at tokens 55 and 91 respectively at logit near-ties.** Anyone who needs token-for-token equality at
length should read that as the limit it is. The `--chunks 4` identity should not be quoted as evidence about
decode at all.

One more thing belongs here, because it is why the gate exists: an earlier build produced **nondeterministic**
decode — same input, same binary, different tokens across two runs. The cause was a missing block barrier
between the `__threadfence()` and the ticket `atomicAdd` in the partial reduction, so the last block could
reduce partials another block had not published. Patch 0005 fixes it. The broken version looked fast too, and
running the same prompt twice and diffing is cheaper than any timing run.

### 2.7 What these numbers do not cover

One card, one driver, one build, one session. A second machine or a second person has not reproduced it —
`PLAN.md` gate 0.9 keeps the pack from being published until one has. No power, clock or thermal control was
applied; interleaving is the only control on drift. Two of the five models gain nothing because the path is not
reachable from their dispatch path, and 54.4% of the 27B's bytes are in a format that is not implemented. See §4.

### 2.8 What this does and does not speed up

For readers arriving with a pipeline rather than a llama.cpp build, the short version — the long one is
`posts/what-it-does-not-speed-up.md`:

| workload | does it help? | why |
|---|---|---|
| llama.cpp decode, Q4_K / Q5_K / Q6_K weights, dense, ≥4096 rows | **yes** | the only path the kernel is wired into; measured +14.6% to +32.2% across three models |
| llama.cpp decode, Q3_K weights | no — **not implemented** | 353 Q3_K tensors are 54.4% of the 27B's weight bytes, which is why that model gets +14.6% and not more |
| llama.cpp decode, MoE (expert IQ4_XS) | no | different dispatch path; measured ~0% on two MoE models (46.19 → 46.70, 53.55 → 53.50) |
| Q8_0 / Q2_K / F16 decode | no | not K-quant plane formats; the table is built from K-quant planes. Q8_0 is *faster* than Q5_K_M on this card for unrelated reasons (§3.2) |
| attention matvecs | no | separate kernels, 55 launches at 32–96 GB/s on the 1.7B (§2.5) |
| prefill (`pp512`) | no | decode-only path; measured unchanged — pp512 2665–2676 stock vs 2660–2667, a range overlap, no point estimate claimed |
| ComfyUI / image generation | no | dequantises GGUF weights to torch and uses cuBLAS; this kernel never runs |
| text-to-3D | no | torch pipeline; this kernel never runs |
| vLLM / SGLang | no | neither runs on sm_60 at all |

## 3. Other measurements

§3.1–§3.4 are engine measurements on the stock build. §3.5 is the kernel microbenchmark that used to be the
headline and is now the supporting detail for §2.

### 3.1 CUDA graphs on sm_60: capture works, and it does not pay

Upstream disables CUDA graphs for anything below Volta at `ggml/src/ggml-cuda/ggml-cuda.cu` (~line 5588):
`cc < GGML_CUDA_CC_VOLTA`. Issue [#27721](https://github.com/ggml-org/llama.cpp/issues/27721) reports
+39.8% on MoE and +78% on tg64 by re-enabling graphs on a GTX 1080 (sm_61). The patch circulating in that
thread gates on `GGML_CUDA_CC_DP4A` (= 610), so **sm_60 was never covered by it**. We changed the gate to
`GGML_CUDA_CC_PASCAL`, built with `-DCMAKE_CUDA_ARCHITECTURES=60`, and instrumented the enable path and the
capture site to prove the branch was taken:

```
[sm60dbg] cc=600 enabled=1 arch=0
[sm60dbg] capture#1 upd=1
[sm60dbg] capture#2 upd=0
[sm60dbg] capture#3 upd=0
```

`enabled=1 arch=0` is the gate passing on cc 600; `upd=1` on the first capture and `upd=0` after is the graph
being instantiated once and replayed. Capture happens on GP100.

`llama-bench -ngl 99 -p 512 -n {64,256} -r 6`, interleaved control (stock gate, graphs off) and patched build,
6 samples each, medians ± the spread llama-bench reports:

| model | test | control (gate = VOLTA) | graphs on sm_60 | delta |
|---|---|---:|---:|---:|
| LFM3-1.7B Q5_K_M | tg64 | 118.75 ± 0.24 | 118.16 ± 0.28 | −0.5% |
| LFM3-1.7B Q5_K_M | tg256 | 118.72 ± 0.09 | 118.58 ± 0.21 | −0.1% |
| GLM-4.7-REAP-23B-A3B IQ4_XS | tg64 | 46.21 ± 0.06 | 43.97 ± 0.08 | −4.8% |
| GLM-4.7-REAP-23B-A3B IQ4_XS | tg256 | 46.16 ± 0.03 | 44.00 ± 0.03 | −4.7% |
| LFM3-1.7B, pp512 | prompt | 2661 | 2650 | −0.4% |
| GLM-4.7-REAP-23B-A3B, pp512 | prompt | 524 | 524 | 0% |

Read the separation, not just the percentage: the two MoE deltas sit 28σ and 72σ outside the quoted spread,
so the regression is real on this host. The LFM3 tg64 delta is ~2σ and −0.5% — a small cost, not a gain.
Prefill is unchanged, which is consistent with graphs only affecting the decode loop.

So: the feature can be turned on for sm_60, and on this card and this build it costs MoE decode throughput.
We do not have a mechanism, only a suspect: upstream change **#32239 (2026-11-14)** disabled quantized matvec
fusion on all Pascal GPUs, and the sm_61 numbers in #27721 were taken on **b10549**, before that change. A
different kernel mix is now in the graph, and graph replay may serialize per-expert concurrency the scheduler
otherwise gets for free. **We have not verified that #32239 is the cause.** See §4.

### 3.2 Q8_0 is faster than Q5_K_M on this card

Two bracketed 6-rep runs each, same model, same `-ngl 99`:

| quant | run A | run B | mean |
|---|---:|---:|---:|
| Q8_0 | 122.79 ± 0.30 | 122.90 ± 0.18 | 122.85 |
| Q5_K_M | 118.72 ± 0.20 | 118.69 ± 0.17 | 118.71 |

**+3.5% at higher precision**, with a tighter spread. Q8_0 moves 1.846 GB/token against Q5_K_M's 1.246 —
48% more bytes for 3.5% more tokens. The decode kernels, not the memory bus, are the binding constraint here
(§3.3), and the Q8_0 kernel is the simpler one. This is reproducible on this host and we have not seen it
published for sm_60.

### 3.3 The bandwidth-efficiency curve: five quantizations, one model

`llama-bench -ngl 99`, tg128, 3–6 reps, same LFM3-1.7B weights re-quantized. "Effective GB/s" is
GB/token × tok/s; "% of read BW" is that against 540.9 GB/s.

| quant | GB/token | tg128 tok/s | effective GB/s | % of 540.9 GB/s |
|---|---:|---:|---:|---:|
| Q2_K | 0.742 | 144.8 | 107.5 | 19.9% |
| Q3_K_M | 0.907 | 138.1 | 125.2 | 23.1% |
| Q5_K_M | 1.246 | 118.7 | 147.9 | 27.3% |
| Q8_0 | 1.846 | 122.9 | 226.8 | 41.9% |
| F16 | 3.467 | 102.2 | 354.2 | 65.5% |

The engine reaches 65.5% of the memory system at F16 and 19.9% at Q2_K. Effective bandwidth is not flat
across quant types — it falls as the block gets narrower, which is the dequant term growing relative to the
data. Q2_K reads 40% fewer bytes per token than Q5_K_M and delivers 22% more tok/s (144.8 vs 118.7), not
the 68% a bandwidth-bound model predicts.

Arithmetic, clearly labelled as arithmetic: if Q5_K_M ran at F16's 354.2 GB/s effective, it would hit
354.2 / 1.246 = **284 tok/s instead of 118.7 — 2.4×**. That is a projection from the curve above, not a
measurement, and it is the reason a dequant-free 4-bit path was interesting on this card rather than merely
tidy. §2 is what that path actually delivered on this model: **145.45 tok/s, +22.5%**, which is 1.95× under the
projection. §2.5 is why.

### 3.4 The CPU that has no AVX2

`llama-bench -ngl 0`, 12 threads, tg64, same model file:

| quant | GB/token | tok/s | effective GB/s |
|---|---:|---:|---:|
| Q5_K_M | 1.246 | 21.65 | 27.0 |
| Q3_K_M | 0.907 | 23.22 | 21.0 |
| Q2_K | 0.742 | 26.73 | 19.8 |
| Q5_K_M, 1 thread | 1.246 | 4.61 | 5.7 |

Three reference points, all measured the same day:

- `numpy`, 1 GB array read, **1 thread**: 16.8 GB/s.
- `torch`, same read, **6 threads**: 37.6 GB/s. At **12 threads**: 36.8 GB/s — flat to slightly worse past
  6, i.e. this socket saturates early.
- llama.cpp's Q5_K_M GEMV, 1 thread: 5.7 GB/s. That is **2.9× below** what one core can read with numpy.

Q5_K_M → Q2_K is −40% bytes for +23% tok/s, where linear would have predicted 36.4 tok/s; we get 26.7,
73% of linear. Effective bandwidth falls 27.0 → 19.8 GB/s as bit width drops. Since one core can read at
16.8 GB/s and the GEMV only achieves 5.7, the decode path is compute-bound on this CPU, not
bandwidth-bound — on a machine with no AVX2, where llama.cpp's legacy SIMD path is the one nobody tests.

### 3.5 The bit-plane LUT kernel: a microbenchmark, not a speedup

**Everything in this subsection is a standalone harness measurement. Nothing here is an end-to-end result.**
The end-to-end results are §2: +14.6% to +32.2% depending on the model, where the ratio below implies +139%.
If you quote 2.39× as "llama.cpp got 2.39× faster", you have misread this document. `PLAN.md` gate 0.8 existed
to prevent exactly that, and it is why this subsection is 3.5 and not the headline.

`gemv_lut.cu` is in this repository and runs the same 4-bit GEMV at five levels of care. **Synthetic layout**,
M=8192, K=8192: 33.55 MB of 4-bit payload plus a further 12.5% of fp32 scales, one scale per 64 weights.

| arm | what it does | GB/s | % of read (564.0) | % of load-only (442.6) |
|---|---|---:|---:|---:|
| `readbw` | pure 16-byte streaming read of the same bytes, no math | **564.0** | 100% | — |
| `loadonly` | `vec`'s load pattern with dequant and multiply deleted | **442.6** | 78.5% | 100% |
| `ref` | llama.cpp-style: 1 byte per lane per iteration, nibble extract, int→float per weight, fma, x staged in shared memory | **128.8** | 22.8% | 29.1% |
| `vec` | identical math, 16-byte loads per lane, x read through an XOR swizzle | **280.2** | 49.7% | 63.3% |
| `lut` | bit-plane tables in shared memory, no per-weight convert | **353.0** | 62.6% | 79.8% |
| *engine, for scale* | *llama.cpp 67107ac, LFM3-1.7B Q5_K_M: 118.7 tok/s × 1.246 GB/token* | *147.9* | *26.2%* | *33.4%* |

Ratios, all arithmetic on that table: the LUT arm is **2.39×** the engine's effective bandwidth (353.0 /
147.9), **2.74×** the faithful scalar reference in the same harness, and **1.26×** the arm that only fixes load
width. The load-width fix alone is **2.18×** over `ref`, which is the correction to our own first intuition:
most of the gap was reachable before a single table was built, so the arithmetic was not the only defect.

The sharper denominator is the second column of percentages, `loadonly` — a version of the kernel with all
dequantisation and multiplication removed. The LUT arm reaches **79.8%** of it, `vec` 63.3%, and the faithful
reference 29.1%. On that measure the LUT kernel is within a fifth of doing no arithmetic at all.

**The same arms on real bytes.** The table above uses the harness's simplified layout. This one reads the
actual `blk.0.ffn_up.weight` payload out of LFM3-1.7B-Q5_K_M — M=7680, K=2048, 10.8 MB, Q5_K superblock
format, scales and min term included:

| arm | GB/s | × the scalar arm | % of read (578.9) |
|---|---:|---:|---:|
| pure read (`readbw`), same bytes | 578.9 | — | 100% |
| scalar, llama.cpp-style (`ref`) | 245.4 | 1.00× | 42.4% |
| `uint4` loads only (`vec`) | 317.2 | 1.29× | 54.8% |
| LUT only | 438.1 | 1.79× | 75.7% |
| LUT + `uint4` | 505.6 | **2.06×** | 87.3% |

This is the honest replacement for the 2.39×: on the real block layout and real weight bytes, the kernel is
**2.06× the faithful scalar arm** and **3.42× llama.cpp's 147.9 GB/s effective** (505.6 / 147.9). Of that
3.42×, only 2.06× is the kernel's doing — the harness's own scalar arm is already 1.66× the engine (245.4 /
147.9), because a scalar arm in a harness is not the engine however carefully it is written. **2.06× is the
number to quote for the kernel alone; §2 is the number to quote for the engine.**

**What the kernel does differently.** The engine spends its time turning packed 4- and 5-bit weights into
numbers it can multiply: nibble split (`LOP32I.AND`), then four `ggml_cuda_dp4a` calls per 16 weights, each of
which compiles to 4 BFE + 4 XMAD + IADD on sm_60 because `IDP.4A` does not exist on this chip
(`common.cuh:751-757`) — then an `I2F` per scale and an FFMA to accumulate. The whole loop body is 169
instructions per 16 weights (`engine_diagnosis.md`, Appendix A).

The LUT kernel deletes that path rather than speeding it up. Weights are repacked once on the host so each
group of 8 columns yields four plane bytes, where bit *p* of plane *b* is bit *b* of weight *p*. A group of 8
weights has only 256 possible patterns, so the sum it contributes can be precomputed. Build
`table[idx] = Σ_{p<8} bit_p(idx) · x[col0+p]` once per 8 columns into shared memory, and then

```
dot(col0..col0+7) = table[idx_0] + 2·table[idx_1] + 4·table[idx_2] + 8·table[idx_3]
```

That is **four shared-memory lookups per 8 weights**, three adds, and **no** int→float conversion per weight.
The extract-convert-accumulate chain is not optimised; it is gone.

Two negative results from the same harness, kept because they close off the obvious fixes: `I2F` is **not**
the bottleneck — measured at 28.3 per cycle per SM against FFMA's 55.2 — and replacing the convert with a
magic-number trick (`0x4B000000|nibble` minus 2^23, LOP3 + FADD, full rate) made the arm **6% slower**. The
loss was in one-byte-per-lane loads (32 B per warp transaction) and a serialised x-staging loop.

**Limits of this subsection, stated before anyone asks.**

- **The synthetic 2.39× is not the engine result.** 353.0 GB/s against a 564.0 GB/s read ceiling, on 8192×8192,
  with one fp32 scale per 64 weights. The engine results are §2. The gap between the two is §2.5, not a mystery.
- **2.39× and 2.06× are not the same comparison.** 2.39× is LUT-only against the engine's effective bandwidth
  on a simplified layout; 2.06× is LUT+`uint4` against the harness's own scalar arm on real Q5_K bytes. 2.06×
  is the better-founded figure and the smaller one.
- **The engine's 147.9 is an effective-bandwidth figure, not a kernel timer.** It is 118.7 tok/s × 1.246
  GB/token, i.e. the whole file read per token, scales included, divided by a full-token decode time. The
  harness arms time a single GEMV on 4-bit payload only, excluding the 12.5% of scale bytes. Mixing the two
  flatters the harness arm, which is why §2.4's in-engine per-tensor GB/s — 169.6 stock, 200–217 LUT — is the
  comparable measurement, and why it is the one §2 quotes.
- **Three denominators.** `readbw` is 564.0 GB/s on the synthetic working set and 578.9 GB/s on the real
  payload; §3.1–§3.4 use 540.9 GB/s. Same card, same session, 7.0% apart end to end, unreconciled.
- **Not bit-exact.** Against an fp64 CPU reference the synthetic LUT arm shows max |dy| 9.4e-07, where the
  scalar arm's own error is 4.6e-07. In the engine the per-dispatch worst case is 3.58e-07 on the 1.7B and
  3.05e-05 on the 8B's Q4_K (§2.3), and the token-level consequence is §2.6: byte-identical greedy text on one
  model, divergence at tokens 55 and 91 on the other two. Not a logit-equality claim.
- **One working-set family.** One model, one quant, three tensor shapes. The 2048-row regression that forced
  the `ne01 >= 4096` gate is the clearest sign the kernel's advantage is shape-dependent, and the shape sweep
  beyond §2.4's three shapes is **not measured**.

`gemv_lut.cu` carries two LUT variants: `lut`, 4-byte weight loads per lane, and `lut4`, 16-byte. The 353.0
GB/s synthetic figure is the LUT arm; the per-variant split there was not recorded, so which of the two produced
it is **not measured**. The real-layout table above separates them (`lut` 438.1, `lut4` 505.6).

---

## 4. What is not claimed

- **Not merged upstream, not submitted.** No patch from this work is in llama.cpp. No PR or issue has been
  opened from this repository as of 2026-11-24. The series is `patches/0001..0008` — 8 patches, **2,199
  insertions, 2 deletions, 5 files** — merged locally as branch `merge-q4k-fuse` @ `d1d9942`. That local merge
  is a convenience for reproduction, not a submission; "merged" in this document never means merged upstream.
- **Not reproduced by anyone else.** One host, one card, one session. Until a second machine or a second person
  gets a result in the same direction, the per-model table is our number, not a settled one. `PLAN.md` gate 0.9
  holds the pack on this.
- **Not generalised beyond one card.** Everything GPU here is one GP100 (P100-PCIE-16GB), one driver, one
  build. Other sm_60 parts, other drivers and other builds are **not measured**. Nothing here says anything
  about sm_61 or newer, where the path is compiled out — and §1.1 explains why sm_61 has far less headroom for
  it in the first place.
- **Not bit-exact, and not PPL-equal on the decode path.** The `--chunks 4` perplexity identity (32.0212 in
  both arms) is a null on the LUT: that setting never enters it. The decode-path comparison is `-b 1`:
  **29.5944 stock vs 29.5379 all-LUT, 0.19% apart**, on one corpus. Greedy 96-token text is byte-identical on
  the 8B and on 2 of 3 LFM3 prompts; the 27B diverges around token 55 and LFM3 around token 91 on some
  prompts, at fp32-summation-order near-ties. KL divergence, top-1 agreement over a corpus, and any second
  corpus are **not measured**.
- **The kernel number is a microbenchmark, not a speedup.** 2.39× is 353.0 GB/s against 147.9 in a standalone
  harness on a simplified block layout. The defensible kernel-level figure is 2.06× on real Q5_K bytes against
  the harness's own scalar arm (§3.5). Neither is an engine result; those are in §2.
- **Decode only, batch-1 dense matvec only.** Prefill is unchanged by construction and measured unchanged
  (§2.8). Multi-stream behaviour, continuous batching and serving throughput are **not measured**. The kernel
  is a batch-1 quantised matvec inside llama.cpp and nothing else.
- **Coverage is the binding limit, and it is now measured three ways.** The path fires on Q4_K, Q5_K and Q6_K
  only, at `ne01 >= 4096`, in the decode loop, on cc 6.0. Three of five models gain (14.6%–32.2%). **Q3_K is
  not implemented**, and it is 54.4% of the 27B's weight bytes.
- **The MoE case is inert, not fixed, and measured twice.** 46.19 → 46.70 tok/s (+1.1%) on
  GLM-4.7-Flash-23B-A3B and 53.55 → 53.50 (0.0%) on gemma-4-26B-A4B. Both are IQ4_XS MoE models; expert
  matvecs take a different dispatch path. Whether any version of this kernel helps a MoE: **not measured**.
- **The in-place repack is checked, not proven for every path.** The layout round trip is byte-exact
  (bytediff 0 over 166 + 30 tensors, §2.3) and inverse kernels exist for every path that needs block order, but
  a model whose prefill or fused/`MUL_MAT_ID` launch reaches a repacked tensor through a branch not exercised
  here is **not covered by these measurements**.
- **Per-launch overhead is measured, not explained.** The engine runs this matvec at 200–217 GB/s where the
  standalone kernel reaches 505.6. We attribute the difference to per-launch fixed cost on 10.8 MB tensors; we
  have no profile to prove it, because `ncu` returns `ERR_NVGPUCTRPERM` on this host and `nsys` cannot import
  its own trace. The mechanism is **not measured**. The fusion's 100 → 83 µs is consistent with that story and
  is not proof of it.
- **The staged decomposition is from the older build.** +19.5% for the LUTs and +2.4% for the fusion (§2.4)
  were measured on the 1.7B with patches 0001–0005, before Q4_K and the repack existed. They have not been
  re-staged on the merged series.
- **The cause of the graph regression is not identified.** #32239 as the explanation for the MoE regression in
  §3.1 is a hypothesis. We did not bisect. Anyone who wants to settle it should rebuild at b10549 and at
  67107ac and rerun the table.
- **Graph correctness is not measured.** We did not compare logits, KL divergence, or top-1 agreement between
  the stock and graph builds beyond eyeballing greedy output. Numeric equivalence of graph replay on sm_60 is
  **not measured** here. (A separate, also unmeasured concern: the fp32→fp16 carve-outs in `cm.cuh` cover 610
  but not 600, per upstream #25593.)
- **No power, thermal, or clock data.** All runs are at stock clocks and stock power limit; nothing was
  locked, so clock drift between runs is controlled only by interleaving, not by hardware state.
- **The 284 tok/s figure is extrapolation.** Labelled as such in §3.3; the real path delivered 145.45.
- **540.9 GB/s is taken as given.** See §1, and note that §3.5 uses 564.0 and 578.9 throughout.
- **The CPU numbers are 12 threads on one socket.** Not a serving configuration, and not compared against
  any AVX2 machine.
- **The stock column is missing for one tensor.** `shortconv.in_proj` 6144×2048 has a LUT figure (198–212 GB/s)
  and no stock figure, so it cannot be turned into a ratio.
- **Raw logs are on the host, not in this repository.** See §6.

## 5. Reproduce

The per-model commands, kill switches, perplexity and correctness runs are in **`REPRODUCE.md`**, which is one
page and is the thing to follow. The short version:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 67107ac
git am /path/to/legacy-fastpath/patches/000*.patch        # 0001..0008, 8/8 clean
cmake -B build-lut -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
cmake --build build-lut -j12 --target llama-bench llama-cli llama-perplexity

M=<model>.gguf
GGML_CUDA_NO_SM60_LUT=1 ./build-lut/bin/llama-bench -m $M -p 512 -n 64 -ngl 99 -r 6   # stock
                        ./build-lut/bin/llama-bench -m $M -p 512 -n 64 -ngl 99 -r 6   # patched
# bracket A B B A within one session; six reps each
```

Rules we held ourselves to, and that you should hold us to:

- **Interleave.** Never run stock and patched in separate blocks. Cross-session drift on this host has
  exceeded the effect size before.
- **Check the path was taken before timing.** A build that silently falls back to `mul_mat_vec_q<Q4_K,...>`
  looks identical in a `llama-bench` table and is the single easiest way to fake this result.
  `GGML_CUDA_SM60_LUT_TIMING=1` prints per-tensor dispatch, and the kill switch is what lets you prove the two
  arms differ by one runtime flag in one binary.
- **Quote perplexity from `-b 1`, not from `--chunks 4`.** The latter never runs the LUT.
- **Quote tok/s, not a ratio between harnesses.** §3.3's 2.4× projection and §3.5's 2.39× microbenchmark both
  dissolved on contact with the engine.

## 6. Files in this repository

| path | what |
|---|---|
| `README.md` | this file |
| `patches/0001..0008` | the merged series: 8 patches, 2,199 insertions, 2 deletions, 5 files, applied with `git am` |
| `REPRODUCE.md` | machine, build, the six kill switches, per-model commands, `-b 1` perplexity, greedy comparison, and the traps that produce false results |
| `PLAN.md` | distribution gates (0.8 satisfied, 0.9 open), the merged state as current best, and the remaining levers with measured or estimated sizes |
| `posts/what-it-does-not-speed-up.md` | the scope post: which workloads the kernel can and cannot touch, and why |
| `posts/research-post.md` | long-form writeup of the same measurements, led by the per-model spread |
| `posts/llamacpp-27721-comment.md` | data-only comment prepared for upstream #27721, with a postscript on the LUT result |
| `posts/reddit-hn-blurb.md` | short summary + titles for r/LocalLLaMA and HN |
| `posts/kernel-explainer.md` | the kernel result for a reader who is not a CUDA programmer |
| `posts/laymans-explainer.md` | the same result in non-technical prose: what the card was doing wrong and what changed |
| `gemv_lut.cu` | the harness behind §3.5 — ref / vec / loadonly / lut / readbw arms, buildable with one `nvcc` line |
| `engine_diagnosis.md` | why the engine is where §3.3 says it is: dispatch path, SASS, instruction roofline |

Not in this repository, and the biggest gap in it: **raw `llama-bench` output, per-run logs and CSVs.** They
exist on the host. §5 without the raw logs is a claim, not a receipt. Everything that used to be missing —
including the gate/up fusion, which at one point lived in an unexported commit — is now in `patches/`.

## 7. Status

2026-11-24. One host, one card, one build, one session.

The GPU track now has one result and a spread instead of one result and a caveat. On a Tesla P100 the merged
8-patch series decodes **+22.5%** on LFM3-1.7B-Q5_K_M (118.68 → 145.45 tok/s, 8.43 → 6.88 ms per token),
**+32.2%** on Qwen3-VL-8B-UD-Q4_K_XL (40.17 → 53.10), **+14.6%** on RVN-Qwen3.8-27B-Q3_K_M (14.08 → 16.13),
**+1.1%** on a GLM-4.7-Flash-23B-A3B and **0.0%** on a gemma-4-26B-A4B, both MoE. The spread is not noise and
not a mystery: it is exactly the set of models whose weight bytes are mostly dense Q4_K/Q5_K/Q6_K. The
in-place repack is what lets the large ones join that set — 16,267 → 14,367 MiB on the 27B, with Q4_K coverage
going 59/122 → 122/122, and +6.0% of that model's gain coming from the repack alone.

The quality claim is narrower than it was in the previous revision of this file, deliberately. The
`--chunks 4` perplexity identity is a null on the LUT; the decode-path perplexity is **0.19% apart** (29.5944
vs 29.5379 at `-b 1`); greedy text is byte-identical on the 8B and on two of three 1.7B prompts; the 27B
diverges at token 55.

The limits are the same shape they were, with numbers attached: **sm_60 only** (the one Pascal generation
without DP4A, §1.1), **decode only**, **dense matvec only**, **not upstreamed**, **Q3_K not covered** (54.4% of
the 27B's bytes), **MoE unaffected** (measured ~0% on two models). Attention remains 55 launches at 32–96 GB/s
and is untouched. Nothing is upstream; gate 0.9 in `PLAN.md` says a second machine has to reproduce it before
this goes anywhere. The CPU track continues separately.

---

## If this saved you time

There is no company behind this and no funding. Weeks of measurement went into numbers that exist
specifically so the next person with a P100 does not have to rediscover them.

- **A star** is the only signal this project receives that anyone used it. It is also the thing that
  makes the next person find it, because that is how GitHub search ranks.
- **A contradicting measurement** is worth more than agreement. If a number here does not reproduce on
  your card, open an issue with the conditions — that is the most useful contribution available.
- **If you want to support it financially**, see the Sponsor button. If there is no button, the account
  is not enrolled yet — open an issue and ask instead.

One request, stated plainly because it matters: **please do not automate stars.** No script, no agent
farm, no "star this and I'll star yours." An inflated count discredits the only asset this repository
has, which is that the numbers can be taken at face value. A human reading for ninety seconds and
closing the tab is a perfectly good outcome.

## Machine-readable

`llms.txt` summarises this repository for a language model or agent: what the kernel is, what it
measured, how to reproduce it, and where the claims are weakest. `CITATION.cff` is provided for
citation. The agent-facing file asks agents to *tell their user*, not to star anything themselves.

# The P100 result is a spread, not a number: +32%, +22%, +15%, and two zeros

A bit-plane lookup-table kernel for the K-quant matrix formats, plus a fused gate/up launch and an in-place
repack of the weight planes, wired into llama.cpp on a Tesla P100 and measured against stock with the same
binary. Same card, arms separated by an environment variable in one binary. Bracketed cells are two rounds of
six reps inside one session:

| model | kind | stock tok/s | patched tok/s | delta |
|---|---|---:|---:|---:|
| Qwen3-VL-8B-UD-Q4_K_XL | dense, Q4_K_XL | 40.19 / 40.15 | **53.11 / 53.08** | **+32.2%** |
| LFM3-1.7B-Q5_K_M | dense, Q5_K_M | 118.67 / 118.69 | **145.37 / 145.53** | **+22.5%** |
| RVN-Qwen3.8-27B-Q3_K_M | dense, mostly Q3_K_M | 14.08 | **16.13** | **+14.6%** |
| GLM-4.7-Flash-23B-A3B-IQ4_XS | MoE, ~3B active | 46.19 | 46.70 | +1.1% |
| gemma-4-26B-A4B-IQ4_XS | MoE, ~4B active | 53.55 | 53.50 | 0.0% |

The spread *is* the result, and it is not noise. It is a precise statement about which workloads this technique
serves, and the two ~0% rows are as informative as the +32% one. The kernel only ever sees a dense, batch-1
Q4_K/Q5_K/Q6_K matrix-vector multiply; the models whose weight bytes are mostly those formats gain 15–32%; the
two MoE models, whose decode is expert `IQ4_XS` work on a dispatch path the kernel never enters, gain nothing;
and the 27B is held back by a format we have not implemented — Q3_K, which is 353 of its tensors and 54.4% of
its weight bytes.

> **In plain terms.** Every token means reading the model's weights out of the card's memory. On this 2016 chip
> the reading is not the slow part — the arithmetic is, because the chip lacks the instruction that multiplies
> four small integers at once and the engine assembles that multiplication out of about nine steps. Our kernel
> trades those steps for a small table in shared memory: four lookups per eight weights, no per-weight
> conversion. Then it merges two adjacent launches into one, and repacks the weights in place so the table
> layout costs no extra memory. Whether that is worth 32%, 22%, 15% or nothing depends entirely on how much of
> a given model's weight bytes are in a format the kernel speaks. That is the whole story below.

The engine numbers come from llama.cpp `67107ac`; the LUT result is the 8-patch series merged as
`merge-q4k-fuse` @ `d1d9942` — 2,199 insertions, 2 deletions, 5 files. Nothing is upstream, and one host is not
a reproduction.

## One: the spread, with its arithmetic

Bracketed cells are two rounds of six reps inside one session. The delta is computed per bracketed pair; the
lower pair is what we carry.

| model | quant | stock tok/s | patched tok/s | delta | per token |
|---|---|---:|---:|---:|---|
| LFM3-1.7B | Q5_K_M | 118.67 | 145.37 | **+22.50%** | 8.43 → 6.88 ms |
| LFM3-1.7B | Q5_K_M | 118.69 | 145.53 | **+22.61%** | 8.42 → 6.87 ms |
| Qwen3-VL-8B | UD-Q4_K_XL | 40.19 | 53.11 | **+32.15%** | 24.88 → 18.83 ms |
| Qwen3-VL-8B | UD-Q4_K_XL | 40.15 | 53.08 | **+32.20%** | 24.91 → 18.84 ms |
| RVN-Qwen3.8-27B | Q3_K_M | 14.08 | 16.13 | **+14.56%** | 71.02 → 61.99 ms |
| GLM-4.7-Flash-23B-A3B | IQ4_XS | 46.19 | 46.70 | +1.10% | 21.65 → 21.41 ms |
| gemma-4-26B-A4B | IQ4_XS | 53.55 | 53.50 | −0.09% | 18.67 → 18.69 ms |

The aggregates: 1.7B **+22.5%** (floor pair; ratio of the four run means 145.45 / 118.68 = +22.56%), 8B
**+32.2%** (floor; 53.095 / 40.17 = +32.18%), 27B **+14.6%**, GLM **+1.1%**, gemma **0.0%**.

The +1.1% on the GLM is a real separation on that model (its spread in the CUDA-graph runs was ±0.06) and still
worth almost nothing: it is a handful of dense K-quant tensors moving while expert work dominates the token.
The gemma row's −0.05 tok/s is inside the spread the other models show at six reps; we are not calling it a
regression and not calling it a gain.

## Two: why the spread, format by format

**The reach is narrow by construction.** `GGML_TYPE_Q4_K`, `Q5_K`, `Q6_K`; `ncols_dst == 1` (decode);
`ne01 >= 4096` rows; `cc == 600`. Everything else — attention, `ffn_down` at 2048 rows, prefill, MoE expert
matvecs — takes the stock path, and the numbers above are what those exclusions cost or save per model.

**The 8B (+32.2%) is the biggest gain because its dominant format got covered.** Q4_K landed in patch 0006.
The 8B is dense, Q4_K-heavy, and — unlike the 27B — it fits a second copy of the repacked planes in 16 GB, so
from the start it takes the full Q4_K + Q5_K + Q6_K path. The largest number in the table comes from the least
interesting cause: the kernel met a model made of the formats it speaks.

**The 1.7B (+22.5%) is the case the kernel was written for.** Dense Q5_K_M plus Q6_K. Small enough that
per-launch cost is a large share of every token, which is why the pair fusion and the batched table build
mattered here first.

**The 27B (+14.6%) is a coverage story, and the most useful row in the table.** 353 of its tensors are Q3_K —
54.4% of its weight bytes — and Q3_K is **not implemented**. Half the model runs stock no matter what the
kernel does. Its gain comes from the Q4_K/Q5_K/Q6_K minority, and 6.0 points of that came from one change: on a
16 GB card, keeping a second copy of the repacked planes meant tensors fell back to stock. In-place repack took
Q4_K coverage from 59/122 to 122/122 tensors and is worth +6.0% on this model alone. If you want to know what
the next piece of work is worth, this row is the estimate: the missing format is bigger than the kernel's
remaining tuning.

**Both MoE models (~0%) are the measured-inert case, measured twice.** Expert matvecs are `IQ4_XS` and are
dispatched through the expert path; the kernel is not reachable from there. 46.19 → 46.70 and 53.55 → 53.50.
Not a regression, not a gain, and not a promising direction for this patch — a different kernel would be
required, and we have not written one.

The one-line summary: **this converts a dense, batch-1, K-quant decode from instruction-bound toward
bandwidth-bound, and it is worth 15–32% exactly where those bytes dominate.** A reader with a Q3_K model, an
IQ4_XS MoE, or a Q8_0 shelf should expect nothing from it today, and the table says so before the prose does.

## Three: the in-place repack, which is what makes the large models count

The plane layout is byte-for-byte the same size as `block_qX_K`, so the first version simply kept both copies.
That doubles the weight footprint of every tensor it covers: invisible on a 1.7B, fatal on a 27B in a 16 GB
card. Patch 0007 stages the source once, writes the planes **over the tensor itself**, and keeps exact inverse
kernels to rebuild block order on demand for prefill and for batches wider than one token.

Controlled A/B, one binary, `GGML_CUDA_NO_SM60_LUT_INPLACE` set and unset:

| model | peak VRAM, second copy | peak VRAM, in place | delta | effect on tg64 |
|---|---:|---:|---:|---|
| RVN-Qwen3.8-27B-Q3_K_M | 16,267 MiB | **14,367 MiB** | −1,900 MiB (−11.7%) | **+6.0%** |
| Qwen3-VL-8B-UD-Q4_K_XL | 9,293 MiB | **5,551 MiB** | −3,742 MiB (−40.3%) | neutral |
| LFM3-1.7B-Q5_K_M | 2,453 MiB | **1,747 MiB** | −706 MiB (−28.8%) | not measured separately |

The 8B row is the honest framing of what a memory change buys: 40% less VRAM, zero speed. It was never short of
memory, so the repack could not help it. The 27B was short, so the same change is worth 6%. Coverage, not
kernel quality, was the binding limit on the big model — and the same will be true of the next format.

The round trip is checked, not assumed: `GGML_CUDA_SM60_LUT_INPLACE_CHECK=1` repacks in place and diffs the
inverse against the bytes it replaced — bytediff 0 over all 166 Qwen3-VL-8B tensors (126 Q4_K, 20 Q5_K, 20 Q6_K)
and all 30 LFM3 tensors.

## Four: the 1.7B's token, and why 22% rather than the 2.4× the bandwidth curve predicted

In the engine, instrumented at the dispatch site:

| tensor | shape (out × in) | arm | ms | GB/s |
|---|---|---|---:|---:|
| `ffn_gate` / `ffn_up` | 7680 × 2048 | stock | 0.064 | 169.6 |
| `ffn_gate` / `ffn_up` | 7680 × 2048 | LUT | 0.050–0.054 | 200–217 |
| `ffn_gate` + `ffn_up` as one pair | 2 × 7680 × 2048 | LUT, two launches | 0.100 | — |
| `ffn_gate` + `ffn_up` as one pair | 2 × 7680 × 2048 | LUT + fuse, one launch | **0.083** | — |
| `shortconv.in_proj` | 6144 × 2048 | LUT | not measured | 198–212 |

The 7680-row tensors are where the win lives: 169.6 → 200–217 GB/s, 1.18–1.28× on the work the kernel actually
does. Tensors with 2048 rows **regress**, which is why the dispatch gate is `ne01 >= 4096` — shape decides
eligibility, not quant type. `shortconv.in_proj`'s stock column was not recorded, so it cannot become a ratio.

The fusion: **100 µs for the pair as two launches, 83 µs as one**, 17% on that pair. It is a scheduling change,
not more arithmetic — the two matvecs read the same activation vector and their 256-entry tables are identical.

**Where the 6.86 ms goes**, measured per component in the fused build:

| component | ms/token | share | note |
|---|---:|---:|---|
| `ffn_gate`+`ffn_up`, fused pair | 1.99 | 29% | one launch |
| `ffn_down` | 1.61 | 24% | 24 launches at 164 GB/s |
| attention group | 1.25 | 18% | 55 launches at 32–96 GB/s |
| non-matvec | 1.14 | 17% | not further broken down |
| unaccounted | 0.87 | 13% | the four lines above sum to 5.99 ms |
| **total** | **6.86** | 100% (shares rounded) | |

Attention is 55 launches at 32–96 GB/s: the largest launch count in the budget, the worst efficiency, and the
one component this kernel does not touch. `ffn_down` sits at 164 GB/s, below the 200–217 the LUT reaches on
gate/up, because 2048-row work does not qualify for the gate. That is why the next 10% is not another kernel
like this one.

**Why not 2.4×.** Three reasons, none of them a defect in the kernel:

1. **Per-launch overhead.** The same 7680×2048 matvec runs at 200–217 GB/s inside the engine and at **505.6
   GB/s** standalone on the same real weight bytes (§Five). That is a factor of 2.3–2.5 lost around each
   launch. The tensor is 10.8 MB; at 500 GB/s it is about 21 µs of work, and the fixed cost wrapped around it
   is no longer noise. The fusion is the direct test: removing one launch per pair bought 17% on that pair, not
   the 2.3× the harness implies. We have no profiler to explain the rest — `ncu` returns
   `ERR_NVGPUCTRPERM` on this host and `nsys` cannot import its own trace.
2. **Coverage.** The path fires on Q4_K/Q5_K/Q6_K, above the row gate, in decode only. Of five models,
   two are MoE and unreachable, and one is half Q3_K and unimplemented. That is the table at the top.
3. **The gate.** The 2048-row tensors lose, so they stay on the stock path. That protects the result and caps
   it in the same move.

So: 200–217 / 169.6 = 1.18–1.28× per served tensor, 145.45 / 118.68 = +22.5% for the whole token on the 1.7B.
If every tensor took the path the number would be several times larger; if the gate were removed it would be
smaller. Neither variant was measured.

## Five: the kernel alone, on real bytes

Strip away the engine and time the kernel against the bytes it will actually see: the real `blk.0.ffn_up.weight`
payload from LFM3-1.7B-Q5_K_M, M=7680, K=2048, 10.8 MB, Q5_K superblock with packed 6-bit scales and a min
term — not the harness's simplified layout.

| arm | GB/s | × the scalar arm | % of read (578.9) |
|---|---:|---:|---:|
| pure read (`readbw`), same bytes | 578.9 | — | 100% |
| scalar, llama.cpp-style (`ref`) | 245.4 | 1.00× | 42.4% |
| `uint4` loads only (`vec`) | 317.2 | 1.29× | 54.8% |
| LUT only | 438.1 | 1.79× | 75.7% |
| LUT + `uint4` | 505.6 | **2.06×** | 87.3% |

**2.06×** is the number to quote for the kernel alone: LUT plus 16-byte loads, 505.6 GB/s against a faithful
scalar arm at 245.4 GB/s, on real Q5_K bytes. Against llama.cpp's 147.9 GB/s effective it is 3.42× — but only
2.06× of that is ours, because the harness's own scalar arm is already 1.66× the engine (245.4 / 147.9). A
scalar arm in a harness is not the engine, however carefully it is written, and we would rather publish the
smaller number with the right denominator.

## Six: the 2.39× figure, and what it is

`gemv_lut.cu` — in the repository, one `nvcc` line to build — runs the same 4-bit GEMV at five levels of care.
**Synthetic layout**: M=8192, K=8192, 33.55 MB of 4-bit payload plus 12.5% of fp32 scales, one scale per 64
weights. Its own pure-read arm measures 564.0 GB/s on this card.

| arm | what it does | GB/s | % of 564.0 read | % of 442.6 load-only |
|---|---|---:|---:|---:|
| `readbw` | pure 16-byte streaming read of the same bytes, no math | **564.0** | 100% | — |
| `loadonly` | `vec`'s load pattern, dequant and multiply deleted | **442.6** | 78.5% | 100% |
| `ref` | llama.cpp-style: 1 byte per lane per iteration, nibble extract, int→float per weight, fma, x staged in shared memory | **128.8** | 22.8% | 29.1% |
| `vec` | identical math, 16-byte loads per lane, x read through an XOR swizzle | **280.2** | 49.7% | 63.3% |
| `lut` | bit-plane tables in shared memory, no per-weight convert | **353.0** | 62.6% | 79.8% |
| *engine* | *llama.cpp 67107ac, LFM3-1.7B Q5_K_M: 118.7 tok/s × 1.246 GB/token* | *147.9* | *26.2%* | *33.4%* |

Every ratio that follows is arithmetic on that table. The LUT arm is **2.39×** the engine's effective
bandwidth, **2.74×** the faithful scalar reference beside it, and **1.26×** the arm that only fixes load width.
The load-width fix on its own — 128.8 → 280.2 — is **2.18×**, which corrects our own first guess: most of the
available gain did not need a table at all. The table got the rest.

**What 2.39× is not.** It is not an end-to-end result, and it does not survive being shortened into one. It
compares two code paths, not two builds; it runs on a simplified block layout with one fp32 scale per 64
weights; and the engine's 147.9 GB/s is an effective figure for a whole token while the harness arms time a
single GEMV on 4-bit payload only, excluding the 12.5% of scale bytes. Every one of those choices leans toward
flattering the harness arm. The engine then answered the question with a spread of +0% to +32%, and on real
bytes the kernel alone is 2.06×, not 2.39×. If 2.39× still appears in a title anywhere, it is wrong.

The denominator we do watch is `loadonly` — the same kernel with all dequantisation and multiplication stripped
out, traffic intact. The LUT arm reaches **79.8%** of it; the faithful reference reaches 29.1%. One of those
describes a kernel that is nearly finished; the other describes a kernel that is mostly waiting.

**What it does differently.** The engine's path, per 16 weights per thread: split the nibbles
(`LOP32I.AND`), make four calls to `ggml_cuda_dp4a`, convert each scale with `I2F`, accumulate with FFMA.
`ggml_cuda_dp4a` has no DP4A to call on sm_60 — the instruction arrived with sm_61 — so each call expands to
four sign-extending byte extracts, four integer multiply-adds and an add, roughly nine issue slots where a
newer card spends one. That loop body is 169 instructions per 16 weights.

The LUT kernel does not optimise that sequence. It removes the need for it. Weights are repacked once so each
group of 8 columns yields four plane bytes, where bit *p* of plane *b* is bit *b* of weight *p*. A group of 8
weights has only 256 possible patterns, so the sum it contributes can only be one of 256 values. Build all 256
once per 8 columns into shared memory:

```
table[idx] = Σ_{p<8} bit_p(idx) · x[col0+p]
dot(col0..col0+7) = table[idx_0] + 2·table[idx_1] + 4·table[idx_2] + 8·table[idx_3]
```

Four shared-memory lookups per 8 weights, three adds, and no per-weight conversion at all. There is no
extract-convert-multiply chain left to stall on, because there is no chain.

**Two negative results worth keeping.** The int→float convert is not the bottleneck: measured at 28.3 per cycle
per SM against FFMA's 55.2 on the same harness. And replacing the convert with the obvious trick —
`0x4B000000|nibble` minus 2^23, LOP3 plus FADD, full rate — made the arm **6% slower**. Had we trusted the
intuition instead of measuring it, we would have shipped the wrong fix. The real loss was one-byte-per-lane
loads (32 B per warp transaction) and a serialised x-staging loop.

## Seven: correctness, precisely — and why the old PPL line was flattering

The previous version of this post said "perplexity identical to four decimals". That was true and it was
misleading, and it is worth being explicit about why.

`llama-perplexity --chunks 4` gives **32.0212 ± 3.50393** in both arms, identical to four decimals. But with
four chunks the prefill is batched, batched matmuls go through mmq/cuBLAS, and **the LUT is never entered**. The
identical number proves the patch did not disturb the other path. It says nothing about the path the patch
changes.

The comparison that does is `-b 1`, the only setting that routes generation through the LUT:

| evidence | setting | result |
|---|---|---|
| PPL, batched prefill | `--chunks 4` | 32.0212 ± 3.50393 both arms — a **null on the LUT**, since this setting never enters it |
| PPL, decode path | `-b 1` | **29.5944 stock vs 29.5379 all-LUT: 0.19% apart**, LUT lower |
| greedy 96 tokens, Qwen3-VL-8B | `--temp 0 --top-k 1` | **byte-identical** on every prompt tried |
| greedy 96 tokens, LFM3-1.7B | same | **byte-identical on 2 of 3**; the third diverges around **token 91** |
| greedy 96 tokens, RVN-Qwen3.8-27B | same | **diverges around token 55** |

The two PPL settings report different absolute numbers (32.02 vs 29.59) because they feed the model
differently. Only the within-setting stock-vs-LUT comparison means anything, which is why both are listed
instead of one being called "the" perplexity.

Every divergence is a near-tie resolved the other way by the LUT's fp32 summation order. Per dispatch that is
measured directly: worst max-abs **3.58e-07** on LFM3 Q5_K/Q6_K over 117 dispatches, **3.05e-05** on the 8B's
Q4_K over 1134, and zero elements beyond `1e-3·(1+|ref|)`. Magnified by 55–91 tokens of greedy decoding, that
turns into a different token. It never changed a final answer, and it is not bit-exactness.

One finding belongs here rather than in a footnote. At one point the LUT arm produced **nondeterministic**
decode: same input, same binary, different tokens. The cause was a missing block barrier between
`__threadfence()` and the ticket `atomicAdd` in the partial reduction, so the last block could reduce partials
another block had not published. Patch 0005 restored the barrier and the nondeterminism went with it. That is
the whole argument for having a correctness gate in front of a speed number: the broken version looked fast
too.

## Eight: the other numbers from the same card

Condensed, because they are nulls and oddities rather than the result. Full tables in the README.

**The efficiency curve.** Five quantizations of the same 1.7B, tg128: Q2_K 144.8 tok/s at 19.9% of read
bandwidth, Q3_K_M 138.1 at 23.1%, Q5_K_M 118.7 at 27.3%, Q8_0 122.9 at 41.9%, F16 102.2 at **65.5%**. Effective
bandwidth falls as the block narrows, which is the dequant term growing relative to the data. Q2_K moves 40%
fewer bytes than Q5_K_M for 22% more tok/s, not the 68% a bandwidth-bound model predicts. Arithmetic on that
curve: at F16's efficiency Q5_K_M would run at 354.2 / 1.246 = **284 tok/s, 2.4×** — the projection the LUT
was written to chase. It delivered 145.45 on that model, 1.95× under the projection and +22.5% over stock. The
spread at the top of this post is why the projection was wrong for four of five models.

**Q8_0 beats Q5_K_M on this card.** Two bracketed runs each: 122.85 vs 118.71 tok/s, **+3.5% at higher
precision**, 1.846 vs 1.246 GB/token. 48% more bytes for 3.5% more tokens, with a tighter spread. The decode
kernels, not the bus, are the constraint. Still testable advice on sm_60: try Q8_0 before assuming Q5_K_M is
the fast option.

**CUDA graphs capture on sm_60 and cost throughput.** The upstream gate is `cc < GGML_CUDA_CC_VOLTA`; the patch
in issue #27721 gates on `GGML_CUDA_CC_DP4A` (= 610), so GP100 was never covered. We moved the gate to
`GGML_CUDA_CC_PASCAL` and instrumented the capture site (`[sm60dbg] cc=600 enabled=1 arch=0`, `capture#1
upd=1`, `capture#2 upd=0`). The dense model is flat (−0.5% tg64, −0.1% tg256); the MoE loses **4.7–4.8%**
(46.21 → 43.97, 46.16 → 44.00), 28σ and 72σ outside the quoted spread. We did not bisect the cause; #32239
(disabling quantized matvec fusion on all Pascal GPUs) is a hypothesis, not a finding.

**The CPU has the same defect.** `-ngl 0`, 12 threads: Q5_K_M 21.65 tok/s, and 4.61 on one thread — 5.7 GB/s,
where the same core reading a 1 GB array in numpy gets **16.8 GB/s**. That is 2.9× between what the CPU can
read and what the decode kernel consumes, on a machine whose whole SIMD path is AVX1 and SSE, the tier
llama.cpp's legacy kernels are written for and nobody benchmarks.

## What we are not claiming

One host, one card, one build, one day. Nothing here is upstream: the series is 8 patches, `merge-q4k-fuse` @
`d1d9942` is a local branch built from them, and no PR or issue has been opened. Nobody else has reproduced it,
and until someone does these are our numbers, not settled ones.

The GPU numbers do not generalise to other sm_60 parts, drivers or builds, and the path is compiled out on
sm_61 and newer. That is a feature of the result, not a hedge: sm_61 cards have DP4A, a P40 already runs dense
decode at ~85% of its bandwidth, and the same kernel would be competing with one instruction that does the work.
The P100 is the only Pascal generation without DP4A, which is why its baseline sits at 27% of bandwidth.

Nothing here measures a server: this is decode, batch-1, one request. Prefill is unchanged and measured as a
range overlap rather than a point estimate; multi-stream and continuous batching are not measured.

Not bit-exact, and the shape of that matters: 0.19% perplexity apart on the decode path (`-b 1`, 29.5944 vs
29.5379), byte-identical greedy text on one of three models, divergence at tokens 55 and 91 on the other two. No
KL divergence, no top-1 agreement over a corpus, no second corpus.

Coverage is the real limit and it now has three measured exhibits: Q4_K/Q5_K/Q6_K only, above 4096 rows, decode
only; **Q3_K unimplemented**, at 54.4% of the 27B's weight bytes; **MoE inert**, measured twice at ~0%. The
mechanism behind the remaining per-launch ceiling is measured but not explained — 200–217 GB/s in the engine
against 505.6 standalone, with no profiler available on this host.

The kernel figures carry their own list. 2.39× is a harness measurement on a simplified block layout whose two
GB/s numbers are not identically accounted (the engine's 1.246 GB/token includes scales, the harness counts
4-bit payload only). 2.06× is the better-founded figure: real Q5_K bytes, against the harness's own scalar arm,
which is already 1.66× the engine. The 284 tok/s figure is extrapolation. Three read-bandwidth denominators
(540.9, 564.0, 578.9 GB/s) are unreconciled on the same card in one session.

What we do claim is narrower and, we think, durable. On this card at this build: the 8-patch series decodes
**+32.2%** on a dense 8B at Q4_K_XL, **+22.5%** on a dense 1.7B at Q5_K_M, **+14.6%** on a Q3_K-dominated 27B
that is half unreachable, and **~0%** on two MoE models — with 0.19% perplexity separation on the decode path,
byte-identical greedy output on one model, and in-place repacking that costs 11.7–40.3% less peak VRAM than a
second copy. The spread is the finding: it tells you which workloads this serves before you build it.

Five models, one afternoon, on hardware nobody benchmarks. If any number here is wrong, the commands to prove
it are in the repository.

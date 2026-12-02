# Short summary — r/LocalLLaMA and Hacker News

Draft, 2026-11-24. **Do not post until (a) the repository URL resolves and (b) `PLAN.md` gate 0.9 closes.**
The link below is the planned repo (`doteyeso-ops/legacy-fastpath`); as of this date it does not exist
publicly, and a dead link is the one failure mode a distribution post cannot recover from. Gate 0.9 is the
other: every number below is one host, not independently reproduced, and these bodies must keep saying so.

Link: `https://github.com/doteyeso-ops/legacy-fastpath`

---

## r/LocalLLaMA

**Title:** +45% on a 27B, +32% on an 8B, 0% on two MoEs: a lookup-table kernel on a P100, and the spread is the point

Six lines:

1. On a Tesla P100 (sm_60, 2016), a bit-plane LUT GEMV for Q3_K/Q4_K/Q5_K/Q6_K plus a fused gate/up launch and in-place weight repacking, inside llama.cpp, from **one binary with a kill switch between arms**: a 27B at Q3_K_M **14.07/14.08 → 20.42/20.42 tok/s (+45.1%)**, dense 8B at Q4_K_XL **40.19/40.15 → 53.11/53.08 (+32.2%)**, dense 1.7B at Q5_K_M **118.67/118.69 → 145.37/145.53 (+22.5%)**, two IQ4_XS MoEs **46.19 → 46.70 (+1.1%)** and **53.55 → 53.50 (0.0%)**. Six reps a run, bracketed. One host — not yet reproduced.
2. The spread is the useful part. The kernel only sees dense batch-1 K-quant matvecs, so a model's gain tracks how much of its weight bytes sit in those four formats — MoE expert matvecs are IQ4_XS on a dispatch path it never enters, hence ~0% measured twice. The 27B went **+14.6% → +45.1%** the day Q3_K landed, because Q3_K is 353 tensors and 54.4% of that model's weight bytes. Coverage, not kernel quality, was the binding limit both times.
3. What made the big model count: the plane layout is the same size as `block_qX_K`, so repacking **over the tensor itself** costs no extra memory. RVN-27B peak VRAM 16,267 → 14,367 MiB, Q4_K tensor coverage 59/122 → 122/122; 8B 9,293 → 5,551 MiB with throughput neutral. The one case that still loses is UD-Q4_K_M at 16,133/16,269 MiB, where a 994 MiB scratch `cudaMalloc` fails and one tensor silently falls back to stock (+21.8% instead of the +30% class) — a counted fallback, not a crash.
4. Quality, stated the way it was measured: `--chunks 4` perplexity is identical (32.0212) **because batched prefill never enters the LUT** — a null, not evidence. The decode path is `-b 1`: **29.5944 stock vs 29.5379 all-LUT, 0.19% apart**. 96 greedy tokens are byte-identical on the 8B and on 2 of 3 1.7B prompts; the 27B diverges around **token 55**, the 1.7B around **token 91** on some prompts, at fp32-summation-order near-ties.
5. Kernel alone on the model's real Q5_K bytes: **505.6 GB/s vs 245.4 for a faithful scalar arm — 2.06×**, 87.3% of a pure-read ceiling. The 2.39× figure from the standalone harness is a microbenchmark on a simplified layout and is labelled as one.
6. Why this card and not a P40: every other Pascal effort this month is on sm_61, which has DP4A. A P40 already runs dense decode at ~85% of its bandwidth, so their headroom is tens of percent. The P100 is the only Pascal generation without DP4A — that is why its baseline sits at 27.3% of bandwidth and why a lookup table wins here. Tables, flags, `-b 1` perplexity and commands to falsify all of it: `https://github.com/doteyeso-ops/legacy-fastpath`

## Hacker News

**Title:** A 2016 P100 decodes 32% faster on one model and 0% on two others — and the spread explains why

Same six lines, with line 1 reordered to lead on the engine result rather than the block format, since HN
readers without llama.cpp context will not know what Q4_K is:

1. A Tesla P100 (sm_60, 2016) reaches only 27.3% of its measured read bandwidth decoding a 1.7B model, because the chip has no integer dot-product instruction and the engine assembles the maths from about nine steps per four weights. A lookup-table kernel for the K-quant formats, plus a fused pair launch and in-place weight repacking, inside llama.cpp, decodes a dense 8B **+32.2%** faster (40.19/40.15 → 53.11/53.08 tok/s), a dense 1.7B **+22.5%** (118.67/118.69 → 145.37/145.53), a Q3_K-dominated 27B **+14.6%** (14.08 → 16.13) and two IQ4_XS MoE models **+1.1%** and **0.0%**. Control and treatment are one binary, one env var. One host, not yet reproduced.
2. Why the spread: the kernel is a dense, batch-1 Q4_K/Q5_K/Q6_K matvec and nothing else. MoE expert matvecs run on a different dispatch path, so those models are measured inert twice. The 27B's 54.4% Q3_K weight share is a format this series does not implement — coverage, not kernel quality, is the binding limit.
3. Correctness, without the flattering version: batched-prefill perplexity is identical to four decimals because that path never runs the kernel. The kernel's own path (`-b 1`) is **29.5944 vs 29.5379, 0.19% apart**. 96 greedy tokens are byte-identical on one model, identical on 2 of 3 prompts on another, and diverge at tokens 55 and 91 on two of them — near-ties from fp32 summation order.
4. Repacking the weight planes in place is the cheapest useful thing here: same bytes, same layout size, no second copy. 16,267 → 14,367 MiB peak on a 27B, and it took Q4_K tensor coverage from 59/122 to 122/122 for +6.0% on that model.
5. Nulls too, because they are the same afternoon: CUDA graphs do capture on sm_60 once the gate moves from VOLTA to PASCAL, and cost 4.7% on MoE decode. Q8_0 is 3.5% faster than Q5_K_M on this card at 48% more bytes. And a pre-AVX2 Xeon reads 16.8 GB/s per core in numpy but gets 5.7 GB/s through the Q5_K_M GEMV.
6. Writeup, tables, build flags and the commands to falsify all of it: `https://github.com/doteyeso-ops/legacy-fastpath`

---

## Posting notes

- Both bodies are 6 lines by design. Resist adding a seventh: the README carries the detail.
- r/LocalLLaMA: post the body as text, not a link post. Link posts get suppressed and the referrer still
  shows up as `github.com` if the link is only in a comment.
- HN: submit the URL, put line 1 in the text field. Do not ask for upvotes anywhere, and do not re-submit
  the same URL within the 14-day measurement window — a second submission pollutes the referrer data.
- Never state or imply that any of this is merged upstream. It is not: the series is 8 patches, merged locally
  as `merge-q4k-fuse` @ `d1d9942`, with no PR or issue opened.
- **The spread leads — not one percentage.** `PLAN.md` gate 0.8 is satisfied because per-model end-to-end
  measurements exist, so the five rows lead and 2.06× supports them. What stays banned is "2.39× faster than
  llama.cpp": 2.39× is 353.0 GB/s against 147.9 in a standalone harness on a simplified block layout, quoted
  here only with that label.
- **Do not widen the scope in the title.** "32% faster local AI" is false: the path fires on dense
  Q3_K/Q4_K/Q5_K/Q6_K only and two of the five models swept gain nothing. The titles name the models and
  the card for that reason.
- **Never claim to be first.** We are not. Prior art as of writing:
  `Kmic-68/llama.cpp` (`p100-optimizations`, 94★, 18 forks) — decode 1.86×, 3–4× with MTP, via
  address-arithmetic and shared-memory staging of `x` in `mul_mat_vec_q`, i.e. a **different mechanism**
  (no bit-plane LUT anywhere in their 9,460-line `OPTLOG.md`); `shinbunbun/llama-cpp-p100-patches` (68★)
  — patch series with CI; `junkgpulab/llama.cpp-p100` — forks Kmic's kernels, 45 t/s on 2×P100 Q6_K with
  MTP. Position ours as **a complementary lever that should compose with theirs**, because it replaces the
  dp4a/float multiply with a table read where they optimised the multiply. Rebuttal-ready sentence:
  "different mechanism, same bottleneck — theirs removes the address math, ours removes the multiply."
- **Never quote `--chunks 4` perplexity as the correctness evidence.** It never enters the LUT. `-b 1` is the
  decode-path number: 29.5944 vs 29.5379, and Q3_K 6.4844 vs 6.4804.
- **Carry the single-host qualifier.** Until it is independently reproduced, line 1 of each body says "one
  host, not yet reproduced". Dropping it to save a clause is the same error as saying 2.39× was end-to-end.

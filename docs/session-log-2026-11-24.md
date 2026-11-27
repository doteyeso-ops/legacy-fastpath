# Legacy Fast-Path Plan — sm_60 GPU + pre-AVX2 CPU

> **For Hermes:** implement task-by-task. Gate after Phase 0 decides whether Phases 1–3 run at all.

**Goal:** Own the abandoned-hardware tier of local inference — Pascal (sm_60) GPUs and pre-AVX2 x86 CPUs — by landing measured patches and kernels into MIT llama.cpp, instead of writing a runtime that competes with vLLM/llama.cpp on their own silicon.

**Architecture:** A patch set + kernel work on top of upstream llama.cpp (`ggml-cuda` and `ggml-cpu`), shipped as (a) upstream PRs, (b) a pinned build, (c) published recipes with raw ledgers. No fork of the world; no scheduler, no HTTP server, no model hub.

**Constraints:** clout lane, not revenue — NotchCad stays the paid project. Hard stop at 10 working days. Every claim ships with an interleaved control and a recorded null floor.

---

## The bandwidth-efficiency curve — the case for a kernel (measured 2026-11-24)

Same model (LFM3-1.7B), five quantizations, `llama-bench -ngl 99`, 3–6 reps, against 540.9 GB/s measured read bandwidth:

| quant | GB/token | tg128 t/s | effective GB/s | % of read BW |
|---|---:|---:|---:|---:|
| Q2_K | 0.742 | 144.83 | 107.5 | 19.9% |
| Q3_K_M | 0.907 | 138.10 | 125.2 | 23.1% |
| Q5_K_M | 1.246 | 118.72 | 147.9 | 27.3% |
| Q8_0 | 1.846 | 122.85 | 226.8 | 41.9% |
| F16 | 3.467 | 102.16 | **354.2** | **65.5%** |

Read it as: the engine gets near the memory system at F16 and abandons 70–80% of it at 4–5 bits. If Q5_K ran at
F16's bandwidth efficiency it would be **284 t/s instead of 118.72 — 2.4×**. That is the kernel-level prize on this
card, and it is the same effect T-MAC exploits on CPU with lookup tables.

Two consequences already usable:

- **Q8_0 beats Q5_K on sm_60**: 122.79 / 122.90 vs 118.72 / 118.69, two bracketed 6-rep runs, +3.5%, at higher
  precision and with a tighter spread. Counterintuitive, reproducible, and nobody publishes it.
- The blocker for a dequant-free 4-bit path is architectural: GP100 has no DP4A and no IMMA, so "int8 dot" has to be
  emulated with floats — which is what dequant already does. A LUT/bit-slice kernel (nibble tables in shared memory)
  is the only route that removes the term, and it is unbuilt on Pascal.

## STATE at end of day (2026-11-24, ~22:00)

**Current best build:** worktree `~/llama-q3k`, branch `q3k-lut`, commit **01abc09** (base d1d9942) — adds
**Q3_K** to the Q4_K/Q5_K/Q6_K LUT, pair fusion and in-place repack. 9 patches from base `67107ac`; master-rebased
copy at `~/llama-master` (9 patches, `e6443bd`).

**Verified by me, bracketed:** **Qwen3.8-27B-Q3_K_M (clean base) 14.22 → 20.56 (+44.6%)**; 27B Q3_K fine-tune
14.07 → 20.42; **27B UD-Q4_K_M 13.44 → 16.37 (+21.8%)** but with `cudaMalloc(1042944000) failed, falling back
to the stock kernel` — one tensor off the fast path because the card is full, so the 4-bit flagship is leaving
gain on the floor; 8B Q4_K 40.17 → 53.10 (+32.2%); LFM3 1.7B 118.7 → 145.5 (+22.5%); Inkling-2-Mini 26B-MoE
22.86 → 23.38 (+2.3%); 30B-A3B MoE 67.1 → 70.6 (+5.2%); GLM 23B-MoE 46.2 → 46.7 (+1.1%); gemma 26B-MoE flat.
SenseNova-Loop-9B cannot load (`unknown model architecture: sensenova_loop`, absent from master).

**Next workers to re-dispatch (both were stopped for the night):** (a) shared grow-on-demand scratch buffer +
explicit fallback counting, aimed at the 27B Q4_K_M; (b) the write-up pass that lifts the pack from +22.4% to
the Q3_K numbers.

**Staged locally in `C:/Users/Laptop/publish/legacy-fastpath/`:** `README.md`, `RESULTS.md` (every number +
7 negative results + 5 bugs), `PR.md` (unsubmitted draft), `REPRODUCE.md`, `PLAN.md`, `patches/` (8, base
67107ac) and `patches-master/` (9, master), `posts/` (research post, layman explainer, kernel explainer,
#27721 comment, what-it-does-not-speed-up, blurb).

**Still running at sign-off:** Q3_K worker (353 tensors of the 27B — the biggest remaining coverage gap).

**Next actions, in order:**
1. Quiet re-run of LFM3 on the master-rebased build to replace the contended +17%.
2. Q3_K result -> merge if it verifies; re-sweep the 27B.
3. Bisect max context on the 27B, in-place on vs off, to convert the 1.9 GB saving into a token number.
4. `test-backend-ops` (CPU + CUDA) before any submission.
5. Only then: create the public repo and post. Nothing goes out before step 4.

## Competitive landscape (checked 2026-11-24)

Everyone else working this lane is on **sm_61**, which has DP4A. That is the whole distinction.

| who | what they did | card | result |
|---|---|---|---|
| @Cavemtech | 2-card tensor split + draft model + found silent GPU-to-GPU copy corruption under IOMMU (fixed by `iommu=pt`: 192/192 byte-exact, 14 µs → 1 µs) | 2× P40 (sm_61) | 32B 12.9 → 21.6 tok/s (+68%), 30.2 with draft (2.4×), 8B 47 → 68 (+44%) |
| cycle-five/pascal-mmq-autorunner | search over MMQ config rows; one field (tile width 64→128) | P40 (sm_61) | +16.31% prefill, PPL exact |
| madsteph74/pascallama.cpp | 96-row MMQ tiles + re-enable DP4A unrolls | P40 + P6000 | 70.8 tok/s on a 35B MoE |
| schmared | MTP draft depth 2 beats the default 3 on Pascal | P40 | 37.9 → 51.6 tok/s |
| zenn.dev measurement | dense decode on a P40 = **85% of its 235.9 GB/s bandwidth** | P40 | "software room is almost none" |

The P100 is **sm_60 — the only Pascal generation shipped without DP4A**. That is why the published P40
baseline sits at 30% of the dp4a roofline and 85% of its bandwidth, while the P100 sits at **27% of its
bandwidth** with the roofline far away. The lane everyone else is working is nearly closed; the DP4A-less
one was skipped, and that is exactly where a table lookup replaces an emulated dot product.

Positioning sentence for the write-up: *the Pascal optimisation wave targeted the cards that have DP4A;
the one card that doesn't is the one that needed it most.*

## Portability to current upstream (2026-11-24)

The series applies to master `e6443bd` with `git am --3way` (5/5 clean) and compiles after **one** fix:
`quantize_row_q8_1_cuda` dropped its `nullptr` + type arguments upstream, so the pair-fusion call site was
updated to the 11-argument form.

Measured on that master build (`LFM3-1.7B-Q5_K_M`, `-p 512 -n 64 -r 4`): **stock 118.94 ± 0.27 → LUT
146.16 ± 0.26 = +22.9%**. So the gain survives a jump of hundreds of upstream commits, and the patch is a PR
candidate rather than a fork. Remaining per CONTRIBUTING.md: `test-backend-ops` across CPU+CUDA, a PPL
comparison (done on the pinned base: 32.0212 both arms), and the review pass.

## Precedent: the RX 580 run (checked 2026-11-24, not remembered)

`doteyeso-ops/rx580-vulkan-agents` — local agents on a Polaris RX 580 over Vulkan, no CUDA, no modern ROCm.
The artifact was **good**: real before/after (`llama-bench` stock pp512 59.7 / tg128 10.6 → PL+20 ≈159 pp / ≈16.4 tg),
raw CSVs, a 72s demo MP4, an X post, an "AMD form" write-up, and a route map for spoof/OC/firmware.

What it earned:

| metric | value |
|---|---|
| stars | **1** |
| forks / watchers / issues | 0 / 0 / 0 |
| last push | 2026-07-29 — **once, never updated** |
| views, last 14 days | 3 (2 unique) |
| clones, last 14 days | 8 (8 unique) |
| referrers, last 14 days | `github.com` only — **no external link ever recorded** |
| upstream filing | none |

That is the whole lesson, and it is not about forks: **the artifact was fine and the distribution was zero.**
We even found the engine defects on that card (`maxComputeSharedMemorySize == 65536` exact-match caps, the
`eAmdProprietary` driver guard in ggml-vulkan) and filed none of them upstream, so the finding died in a README.

Three rules this imposes on the current run:

1. A deliverable does not count until something **outside our own repo** links to it: a PR or issue comment on
   `ggml-org/llama.cpp` (136k★, and the #27721 thread is already populated by exactly our cohort), one community
   post that carries the link, or a registry entry someone else cites.
2. Measure reach the same way we measure tok/s: views, clones, referrers. Zero external referrers = failure,
   whether the numbers were right or not.
3. Ship the negative findings too. "Power limit moves prefill, core/UV only move efficiency" is the kind of
   result that builds credibility; it is also the kind that gets quoted.

## Where we start (measured 2026-11-24, nothing assumed)

Host `p100` (10.0.0.7): Tesla P100-PCIE-16GB (CC 6.0, driver 580.178.04), Xeon **E5-1650 v1** (Sandy Bridge-EP, 6c/12t, **no AVX2, no FMA, no F16C**, `avx sse4_2` only), 31 GB DDR3, CUDA 12.0, llama.cpp build-cuda 67107ac.

| test | result | effective bandwidth |
|---|---|---|
| GPU LFM3-1.7B Q5_K_M tg128 | 117.0 t/s | 145.7 GB/s (27% of 541 GB/s read BW) |
| GPU LFM3 Q3_K_M tg128 | 138.1 t/s | 125 GB/s |
| GPU LFM3 Q2_K tg128 | 144.8 t/s | 107 GB/s |
| GPU GLM-4.7-REAP-23B-A3B IQ4_XS tg128 | 46.1 t/s | ~14–21% of read BW |
| CPU LFM3 Q5_K_M tg64, 12 threads | 21.65 t/s | 27.0 GB/s |
| CPU LFM3 Q3_K_M tg64, 12 threads | 23.22 t/s | 21.0 GB/s |
| CPU LFM3 Q2_K tg64, 12 threads | 26.73 t/s | **19.8 GB/s** |
| CPU LFM3 Q5_K_M tg64, 1 thread | 4.61 t/s | 5.7 GB/s |
| numpy 1 GB read, 1 thread | — | **16.8 GB/s** |
| Triton 3.3.1 | elementwise OK, fp32 `tl.dot` OK, **fp16 `tl.dot` = PassManager::run failed** | — |

Three things that fall out of this table:

1. **Halving bytes barely helps.** Q5→Q2 is −40% bytes but only +23% tok/s, and effective bandwidth *falls* 27→19.8 GB/s. llama.cpp's dequant cost grows as bit width shrinks — exactly the effect T-MAC was built to remove. Predicted linear gain would have been 36 t/s; we get 26.7 (74%).
2. **The CPU is not bandwidth-bound.** One core of numpy reads 16.8 GB/s; llama.cpp's Q5 GEMV gets 5.7 GB/s on one thread. That is 2.9× of per-core headroom, and it exists because this CPU has no AVX2 and llama.cpp's legacy path is untested.
3. **The GPU is dequant-bound, not bandwidth-bound.** Same story at 27% of read bandwidth.

Both fronts are the same defect class: *low-bit kernels for hardware nobody tests.*

## What other engines do, and what is worth stealing

| engine | core trick | usable by us? |
|---|---|---|
| llama.cpp (ggml) | per-block dequant SIMD kernels, MMQ/MMVQ CUDA, FA vec/tile, CUDA graphs (gated `cc < VOLTA` at `ggml-cuda.cu:5588`) | base of everything |
| ik_llama.cpp | IQK quants, K-cache/MLA tricks, faster prompt processing | steal: block layouts, MoE MMQ scheduling |
| T-MAC (MSR) | LUT mpGEMV, no dequant, `INT_N` layout; 3–11× kernel-level single-thread at 4→1 bits, 1.1–2.8× end-to-end | **steal the idea, not the code** — its kernels assume AVX2/AMX-class ISA |
| bitnet.cpp | ternary i2_s kernels, 1.58-bit models only | no (needs retrained models) |
| KTransformers | CPU/GPU hybrid MoE, AMX kernels, expert deferral, layerwise prefill | scheduling ideas portable; AMX kernels are not |
| vLLM / SGLang | PagedAttention, continuous batching, graphs, spec decoding | closed lane (sm_80+) |
| ExLlamaV2/V3 | EXL2/EXL3 + Trellis | closed lane (modern CUDA) |
| llamafile | single-binary, tinyBLAS, runtime ISA dispatch | steal: dispatch pattern for AVX1/SSE builds |

Nobody in that list supports, tunes, or tests: sm_60 CUDA graphs, or non-AVX2 low-bit CPU GEMV. That is the gap, and it is a gap because the hardware is abandoned — not because the work is trivial.

---

## Phase 0 — sm_60 CUDA graphs (1 day, hard gate)

**Why:** `llama.cpp#27721` measured +39.8% MoE / +78% tg64 (llama-bench) / +7% dense on a GTX 1080 (sm_61) by re-enabling graphs. The circulating patch gates on `GGML_CUDA_CC_DP4A` (= 610), so **sm_60 was never tested.** Upstream still has `cc < GGML_CUDA_CC_VOLTA` at `ggml-cuda.cu:5588`.

### Task 0.1: Capture the baseline, twice
**Files:** none (record in `PLAN.md`)
Run on `p100`, models `~/models/lfm3/LFM3-1.7B-Q5_K_M.gguf` and `~/models/glm47reap/GLM-4.7-Flash-REAP-23B-A3B-IQ4_XS.gguf`:
```
~/llama.cpp/build-cuda/bin/llama-bench -m <model> -p 512 -n 64 -r 6 -ngl 99
```
Expected: LFM3 tg≈117 (spread ±1), GLM tg≈46. Record median and spread as the **null floor**. Accept rule later requires beating this twice, bracketed.

### Task 0.2: Patch the gate to PASCAL
**Files:** `~/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` line ~5588
```c
- if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
+ if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_PASCAL) {
```
Branch first: `git checkout -b sm60-cuda-graphs`.

### Task 0.3: Build and check capture actually happens
```
cmake -B build-sm60 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
cmake --build build-sm60 -j12 --target llama-bench llama-cli
GGML_CUDA_GRAPH_DEBUG=1 ./build-sm60/bin/llama-bench -m <lfm3> -p 512 -n 64 -r 1 -ngl 99
```
**Pass:** log shows graphs instantiating (not "disabling CUDA graphs due to GPU architecture"), no CUDA error, output text matches the unpatched build greedily.

### Task 0.4: Interleaved A/B against controls
Run `baseline → patched → baseline → patched → baseline`, 6 samples each, both models, and record medians + p95. A second independent session repeats it (cross-session drift on this box has exceeded the effect size before).

**Gate 0 (decides the whole plan):** patched median ≥ +15% on LFM3 *and* no regression on the GLM MoE, reproducing on the second session.
- **Pass** → Phase 1 and the PR draft go ahead. The PR body is the sm_60 measurement the issue has never had.
- **Fail** → publish the null result as a comment on #27721 (`sm_60 does not capture / no gain`) and stop the GPU track. That is still a first, and it saves us from the rest of this plan.

## Phase 1 — sm_60 fp32 fast-path correctness (1–2 days, runs regardless of Gate 0)

**Why:** `llama.cpp#25593` — on 4× P100, sm_60 silently truncates some fp32 math to fp16: median KL 0.0023, 1-in-29 top tokens flipped. Verified in master today: `cm.cuh:284` and `:336`/`:342` carve out `610` only, so our 600 takes the fast path.

### Task 1.1: Reproduce the quality delta
Build an arm with `600` added to all three carve-outs, then compare greedy top-1 agreement over 50 fixed prompts against the CPU backend (the honest reference) and against the current build. Report top-1 agreement and mean KL. **Do not report speed until correctness is established** — and do report the tok/s cost of the fix, because that is the maintainer's next question and nobody has answered it.

**Gate 1:** ≥1-in-200 top-token divergence between stock and carved-out builds on our card → the bug is real here too, and the write-up pairs the fix with its speed cost. No divergence → say so on the issue; the bug may be model-specific.

## Phase 0 — RESULT (executed 2026-11-24, ~40 min)

Built `~/llama-sm60` (worktree, branch `sm60-cuda-graphs`) with the gate at `>= GGML_CUDA_CC_PASCAL`, arch 60.
Instrumented `ggml_cuda_graph_set_enabled` and the capture site to prove the path was taken.

**Capture works on sm_60.** First evidence anywhere:
```
[sm60dbg] cc=600 enabled=1 arch=0
[sm60dbg] capture#1 upd=1
[sm60dbg] capture#2 upd=0
[sm60dbg] capture#3 upd=0
```

**It does not pay.**

| model | control (arch gate) | graphs on sm_60 | delta |
|---|---:|---:|---:|
| LFM3-1.7B Q5_K tg64 | 118.75 ± 0.24 | 118.16 ± 0.28 | **−0.5%** |
| LFM3-1.7B Q5_K tg256 | 118.72 ± 0.09 | 118.58 ± 0.21 | −0.1% |
| GLM-4.7-REAP-23B-A3B tg64 | 46.21 ± 0.06 | 43.97 ± 0.08 | **−4.8%** |
| GLM-4.7-REAP-23B-A3B tg256 | 46.16 ± 0.03 | 44.00 ± 0.03 | **−4.7%** |
| pp512 (both models) | 2661 / 524 | 2650 / 524 | noise |

Note the direction: the case that regresses is the MoE, which is the headline of the sm_61 report (+39.8%).
Likely cause worth one probe: `#32239` (2026-11-14) disabled quantized matvec fusion on all Pascal GPUs, three
months after the 1080 numbers were taken on b10549. Different kernel mix, and the graph replay may serialize the
per-expert concurrency the scheduler otherwise gets for free.

**Gate 0 verdict: FAIL → GPU track stops, per the kill rule.** The contribution is the null, and it is a real one:
it is the only sm_60 CUDA-graph measurement in existence, and it stops the next P100 owner from chasing it.

## Phase 2 — pre-AVX2 low-bit CPU kernel (3–5 days, now the primary track)

**Why:** our Xeon has no AVX2. llama.cpp's AVX-only path gets 5.7 GB/s per core against numpy's 16.8, and effective bandwidth *falls* to 19.8 GB/s at Q2_K. T-MAC showed a LUT GEMV removes the dequant term entirely; its kernels assume AVX2+, so nobody has done this for AVX1/SSE.

### Task 2.1: Establish the ceiling (no code)
Compute for Q2_K/Q3_K: bytes per token ÷ measured bus bandwidth (measure the 12-thread read rate, not the spec sheet). This is the number the kernel is judged against.

### Task 2.2: Bit-sliced LUT GEMV for AVX1/SSE2, one shape
Single quant type (Q2_K or an `INT_N`-style repack), single matrix shape (ffn_down of LFM3), correctness by bit-exact comparison against the existing dequant kernel on the same input.

### Task 2.3: End-to-end
Swap the kernel in, run `llama-bench` CPU-only at 12 threads against the stock build, interleaved.

**Gate 2:** ≥1.3× median tg at 12 threads on the same GGUF file with identical output. Below that, llama.cpp's own path stays and we publish the negative result with the ceiling math.

## Phase 3 — publish (2 days)

Credit does not come from where the code lives; it comes from a **named artifact plus a number people can rerun.** Three shapes, use all three:

1. **Upstream PRs (audience + permanence).** PR 1: `ggml-cuda: enable CUDA graphs on sm_60` (Phase 0) with the interleaved table, null floor and greedy-equivalence check. PR 2 / issue comment: the pre-AVX2 low-bit GEMV or its measured rejection (Phase 2). 136k stars see the merge; the commit is attribution that cannot be edited away.
2. **A named distribution (the brand).** `legacy-fastpath`: a repo holding (a) a **patch series**, not a fork — `git format-patch` over a pinned llama.cpp tag, 2–3 files, rebased in minutes instead of daily; (b) pinned builds; (c) recipes + raw ledgers. Upstream drifts ~33 commits/day (100 commits between 2026-11-21 and 2026-11-24), so a full fork is a maintenance contract we cannot afford, and a patch series keeps the same name on the same work.
3. **The registry (the pure-credit artefact).** Measured numbers for hardware nobody else benchmarks: sm_60 GPUs, pre-AVX2 CPUs. No maintenance, no fork, and it is the thing that gets cited and linked.

Precedent that forks keep credit: `ik_llama.cpp` 3.4k★, `koboldcpp` 12.4k★, `llamafile` 26.7k★ — all forks of llama.cpp. Credit is not lost by forking; it is lost by shipping something unmeasured that nobody links to.

- Write it up with the loop credited to 0xSero's skill, and both of its open harness bugs (`ceiling.py:25` n² inflation, `bench.py` degenerate-run recording) cited as *why* our ledger looks the way it does. Correction, not beef.

## Kill rules

- Gate 0 fails → GPU track stops; publish the null; Phase 2 still allowed on its own gate.
- Phase 2 misses 1.3× → stop; no third attempt.
- Anything past 10 working days on any phase → stop and publish what exists.

## Risks

- **We already lost this bet once:** a hand-written Q4 GEMV reached 212 GB/s against llama.cpp's ~192 on this card, i.e. +10% — under the 1.3× gate. Phase 2 is the same bet at a lower bit width, where llama.cpp is measurably weaker; if it fails, the answer is that llama.cpp is closer to optimal than it looks and the lane is closed for good.
- **Audience is small.** Pascal and pre-AVX2 are niche. The clout is in the merge and the numbers, not in adoption.
- **Maintainers may decline sm_60 patches** as unsupported hardware. Mitigation: ship the measurement first, patch second; a maintainer can ignore a patch but not a number.
- **P100 is a single card with no redundancy** — a driver fault mid-experiment costs the session. Keep every run logged to a file.

## Explicitly not doing

- No new runtime, scheduler, server, or quant format.
- No vLLM/SGLang/EXL3 port (sm_80+ required), no MTP (broken on P100, `#27212`), no Triton fp16 dot (fails to compile on sm_60).
- No CPU tensor-parallel work; 12 threads on one socket is not a serving platform.

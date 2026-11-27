# RESULTS — every number from the sm_60 session, with provenance

One P100-PCIE-16GB (sm_60, 16 GB, driver 580.178.04, CUDA 12.0), Xeon E5-1650 v1 host, Ubuntu.
"Bracketed" means two rounds of 6 reps in one session with the arms alternated; "single" means one round.
Everything else is a negative result and is listed with the number that killed it.

## 1. Headline, current best build (`merge-q4k-fuse` @ `d1d9942`)

| model | mix | stock | patched | delta | rounds |
|---|---|---:|---:|---:|---|
| Qwen3-VL-8B UD-Q4_K_XL | Q4_K 55% | 40.19 / 40.15 | **53.11 / 53.08** | **+32.2%** | bracketed |
| LFM3-1.7B Q5_K_M | Q5_K 70% | 118.67 / 118.69 | **145.37 / 145.53** | **+22.5%** | bracketed |
| RVN-Qwen3.8-27B Q3_K_M | Q3_K 54%, Q4_K 35% | 14.08 | 16.13 | +14.6% | single |
| GLM-4.7-Flash-23B-A3B | IQ4_XS experts | 46.19 | 46.70 | +1.1% | single |
| gemma-4-26B-A4B | IQ4_XS experts | 53.55 | 53.50 | 0.0% | single |

Prefill (`pp512`) unchanged within noise on all five (2660–2705 on LFM3, 678–680 on the 8B).

## 2. Kernel-level, standalone harness (not a speedup — a microbenchmark)

Same card, 33.55 MB of 4-bit weights, 8192×8192:

| variant | ms/GEMV | GB/s |
|---|---:|---:|
| pure read (uint4 stream) | 0.0595 | 564.0 |
| load-only, same layout | 0.0758 | 442.6 |
| llama.cpp-style scalar (byte/lane, i2f, fma) | 0.2605 | 128.8 |
| vectorised loads, same math | 0.1197 | 280.2 |
| bit-plane LUT, 16 B loads | 0.0951 | **353.0** |

Ratio to the engine's own 147.9 GB/s: **2.39×**. Ratio to its faithful scalar reference: 2.74×. Only ~1.26× short
of the load-only ceiling; the remainder is table bank conflicts (measured: random index 0.18 warp-inst/cycle vs
0.55 clean).

On the **real** `blk.0.ffn_up.weight` bytes (M=7680, K=2048, replicated ×4 to amortise launches): scalar 245.4,
uint4 317.2, LUT 438.1, LUT+uint4 **505.6** GB/s against a 578.9 denominator — so 2.06× the scalar arm survives
the real block layout. Only 2.06× of the headline 3.42× is the LUT's doing; the rest is load patterns.

## 3. Pipeline / per-tensor (in-engine, CUDA events)

- `ffn_gate` / `ffn_up` 7680×2048: stock 0.064 ms / 169.6 GB/s → LUT 0.050–0.054 / 200–217 → fused pair
  83 µs for both vs 100 µs for two singles (−17%).
- In-place repack on the 27B: peak VRAM 16,267 → 14,367 MiB; Q4_K tensors on the fast path 59/122 → **122/122**;
  worth **+6.0%** on that model.
- Token budget, LFM3 at `aaf19c9` (7.02 ms): Q5_K matvecs 5.02, Q6_K 1.89, attention 0.47, f32 0.32,
  GET_ROWS 0.08, inter-launch gaps 0.45.

## 4. Lossless-ish claims, stated precisely

- Repack/unrepack byte-exact: `bytediff = 0` on all 166 (8B), 62 (LFM3) and 129 (27B) tensors.
- Bit-diff of LUT vs stock kernel: `nbad = 0`, worst 3.05e-05 over 1,341 dispatches.
- Perplexity, `-b 1` (only setting that routes through the LUT): **29.5944 stock vs 29.5379 patched, 0.19%**.
  `--chunks 4` reports identical PPL because batched prefill bypasses the path — earlier "identical to 4
  decimals" claims measure the wrong path.
- Greedy 96-token text: identical on the 8B and on 2 of 3 LFM3 prompts; near-tie flips at ~token 55 (27B) and
  ~91 (LFM3), logit delta ~2.4e-07.

## 5. Negative results (the reason the rest is believable)

| attempt | result | why |
|---|---|---|
| CUDA graphs on sm_60 | **−0.5% dense, −4.8% MoE** | capture works (verified `cc=600 enabled=1` + capture events), it just doesn't pay on build 67107ac |
| attention-group fusion (q/k/v) | **−0.8%** | shapes differ (2048/512/512/16), v is Q6_K, nodes non-adjacent; ideal bound +3.8% |
| 2 rows per lane | −8% | 109 registers vs 64, occupancy collapse |
| shared-table replication ×4 | −26% | occupancy fell to 1 block/SM; random 8-bit indices can't be de-conflicted |
| BATCH=8, 512-thread blocks, BATCH=1 | all slower | 1.2713 / 1.2622 / 1.2840 vs 1.1918 |
| lowering the LUT row gate 4096 → 1024 | neutral (142.13 vs 141.65) | below ~4096 rows the table build dominates |
| magic-number int→float conversion | 262.7 vs 280.2 GB/s | I2F is not the bottleneck (28.3/cycle/SM vs FFMA 55.2) |

## 6. Bugs this session found (and fixed)

1. `__threadfence()` → ticket `atomicAdd` with no `__syncthreads()` between them: the last block could reduce
   partials another block had not published. Present in **three** kernels (Q5_K, Q6_K, Q4_K). Symptom was
   nondeterministic decode — two different transcripts at `--temp 0` from the same weights.
2. `test harness`: an empty-valued kill switch (`VAR=`) still disables, because the code tests for presence —
   cost one false "no speedup" measurement.
3. `test harness`: piping `llama-cli` output picks up a debugger wrapper's `[New LWP n]` lines and interleaves
   them mid-line, producing a false DIFF; `-no-cnv` does not exist in this build and silently hashes empty files.
4. Q6_K repack read `qh`/`qs` at the wrong byte offsets (16/144 instead of 16/48).
5. Q4_K: a failed `cudaMalloc` was retried on every token (12,159 retries) instead of being cached.

## 7. What is not here

- No second machine, no second user. Independent reproduction has not happened.
- `test-backend-ops` not run.
- One text corpus for perplexity.
- No MoE expert-path work, no Q3_K (in progress), no IQ-quant coverage.
- No upstream submission yet; the PR draft is `PR.md`.

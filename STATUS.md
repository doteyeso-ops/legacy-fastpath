# STATUS — what is in this repo, and what is not

Written 2026-11-25, immediately after the working machine was powered off.

## In here and measured

Patches:
- `patches/` — 8 patches against llama.cpp `67107ac` (Q5_K, Q6_K, Q4_K LUT + gate/up pair fusion + in-place repack)
- `patches-master/` — 9 patches against master `e6443bd` (same, rebased, plus one signature adaptation)
- `gemv_lut.cu` — the standalone kernel harness the whole thing started from

Numbers (see `RESULTS.md`, `README.md` for tables and provenance):

| model | stock | patched | delta |
|---|---:|---:|---:|
| Qwen3.8-27B Q3_K_M (clean base) | 14.22 | 20.56 | +44.6% |
| RVN-Qwen3.8-27B Q3_K_M (fine-tune) | 14.07 | 20.42 | +45.1% |
| Qwen3-VL-8B Q4_K_XL | 40.19 | 53.11 | +32.2% |
| Qwen3.8-27B UD-Q4_K_M | 13.44 | 16.37 | +21.8% (one tensor fell back, card full) |
| LFM3-1.7B Q5_K_M | 118.68 | 145.45 | +22.5% |
| Huihui-30B-A3B Q3_K_S (MoE) | 67.12 | 70.59 | +5.2% |
| Inkling-2-Mini 26B (MoE) | 22.86 | 23.38 | +2.3% |
| GLM-4.7-23B-A3B (MoE) | 46.19 | 46.70 | +1.1% |
| gemma-4-26B-A4B (MoE) | 53.55 | 53.50 | 0.0% |

Correctness: per-dispatch bit-diff `nbad=0` (Q3_K: 2164 dispatches, max abs 3.8e-06); repack round-trip
byte-exact on every tensor of three models; perplexity `-b 1` within 0.1% either way, sign flipping with window
count, i.e. summation-order noise. Greedy text identical on most prompts, near-tie flips at ~token 55 (27B) and
~91 (1.7B).

## NOT in here yet — the machine went down

1. **The Q3_K patch is missing from both patch directories.** Q3_K is the biggest single result (+44.6% on the
   27B) and it lives as commit `01abc09` on branch `q3k-lut` in `~/llama-q3k` on the powered-off host. The
   patch directories here stop at `d1d9942` (pre-Q3_K). **First action when the box is back:**
   `git format-patch 67107ac..01abc09 -o patches/` and re-push, then the same for the master rebase.
2. **`RESULTS.md` and `README.md` predate the Q3_K, Inkling, and 27B-Q4_K_M measurements.** The table above is
   the current set; the docs need one pass to match.
3. **The scratch-buffer fix was started and stopped** (shared grow-on-demand allocation instead of per-tensor,
   aimed at the 27B Q4_K_M which loses half its gain to one failed 1 GB `cudaMalloc`). Nothing was committed.
4. **`test-backend-ops` has never been run.** Per llama.cpp `CONTRIBUTING.md` this is required before any
   submission. Nothing here should be posted as finished work until it passes.
5. **No independent reproduction.** One card, one operator, one corpus.

## What this is

A private working repo. Not upstreamed, not published, not reviewed. The point of it is that every claim has a
number, every failure is written down with the number that killed it, and anyone (including future us) can
re-run the measurement rather than trust the prose.

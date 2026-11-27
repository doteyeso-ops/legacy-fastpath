# Draft comment — ggml-org/llama.cpp#27721

Status: draft, not posted. Target issue: https://github.com/ggml-org/llama.cpp/issues/27721
Prepared 2026-11-24.

---

Adding an sm_60 data point to this thread, because the patch discussed here gates on
`GGML_CUDA_CC_DP4A` (= 610) and GP100 is 600, so it was never covered by the measurements above. We
expected either a smaller version of the sm_61 gain or nothing. On our card we get capture, and a small
regression.

**Setup.** Tesla P100-PCIE-16GB (cc 6.0), driver 580.178.04, CUDA 12.0, build **67107ac**. One-line change
in `ggml-cuda.cu` (~line 5588), `GGML_CUDA_CC_VOLTA` → `GGML_CUDA_CC_PASCAL`, built with
`-DCMAKE_CUDA_ARCHITECTURES=60`. We instrumented `ggml_cuda_graph_set_enabled` and the capture site rather
than inferring from timing, so that a silent fallback to stock execution could not masquerade as a result:

```
[sm60dbg] cc=600 enabled=1 arch=0
[sm60dbg] capture#1 upd=1
[sm60dbg] capture#2 upd=0
[sm60dbg] capture#3 upd=0
```

`enabled=1 arch=0` is the gate passing on cc 600. `upd=1` on the first capture followed by `upd=0` is the
graph being instantiated once and then replayed. Capture works on sm_60; this is the part we can state
without qualification.

**Numbers.** `llama-bench -ngl 99 -p 512`, 6 reps, control and patched interleaved, medians ± the spread
llama-bench reports:

| model | test | control (gate = VOLTA) | graphs on sm_60 | delta |
|---|---|---:|---:|---:|
| LFM3-1.7B Q5_K_M | tg64 | 118.75 ± 0.24 | 118.16 ± 0.28 | −0.5% |
| LFM3-1.7B Q5_K_M | tg256 | 118.72 ± 0.09 | 118.58 ± 0.21 | −0.1% |
| GLM-4.7-REAP-23B-A3B IQ4_XS | tg64 | 46.21 ± 0.06 | 43.97 ± 0.08 | −4.8% |
| GLM-4.7-REAP-23B-A3B IQ4_XS | tg256 | 46.16 ± 0.03 | 44.00 ± 0.03 | −4.7% |
| LFM3-1.7B, pp512 | prompt | 2661 | 2650 | −0.4% |
| GLM-4.7-REAP-23B-A3B, pp512 | prompt | 524 | 524 | 0% |

The gap between the two rows that matters: the MoE deltas are 28σ and 72σ outside the quoted spread, so the
regression is not noise on this host. The dense tg64 delta is ~2σ and −0.5%, which I would not call
anything on its own. Prefill is unchanged, consistent with graphs only affecting the decode loop.

**Why I am not claiming this contradicts the sm_61 result.** Two differences I can see and cannot separate:

1. Build. The 1080 numbers were taken on **b10549**; ours are on **67107ac**.
2. Kernel mix. **#32239** (2026-11-14) disabled quantized matvec fusion on all Pascal GPUs. If that is in
   the graph now, the replay is not replaying the same work the 1080 measured, and a fused per-expert
   launch pattern replaced by an unfused one could plausibly lose the concurrency the scheduler was getting
   for free.

I have not bisected either of these, so the mechanism is a hypothesis, not a finding. The only thing we can
say with confidence is that re-enabling graphs on GP100 at 67107ac does not reproduce the sm_61 direction,
and that the case which regresses is the MoE — the same case that is the headline of the sm_61 report.

If it is useful, the two experiments that would settle it are cheap and I am happy to run either:

- rebuild at b10549 and rerun this table, to separate build from architecture;
- rerun at 67107ac with the matvec-fusion path forced on, to test the #32239 hypothesis directly.

I am also not proposing that the gate be moved for sm_60 on the strength of this. A one-line change that
costs 4.7% on MoE decode is not a patch worth carrying. I am posting it so the next P100 owner searching for
this does not have to spend the afternoon on it, and because a null with a capture log attached is more use
than a null without one.

Happy to share the full `llama-bench` output, the build flags, or the instrumentation diff if anyone wants
to rerun it.

**Postscript, separate work.** CUDA graphs are not the only sm_60 work with an answer here: a bit-plane LUT
GEMV for the dense K-quant formats (Q4_K/Q5_K/Q6_K), gated to cc 6.0 and used for token generation only, plus a
fusion of the `ffn_gate`/`ffn_up` pair and an in-place repack of the weight planes, gains the following on the
same card. `llama-bench -p 512 -n 64 -ngl 99 -r 6`, stock and patched from one binary via a kill switch:

| model | stock → patched tok/s | delta |
|---|---|---:|
| Qwen3-VL-8B-UD-Q4_K_XL | 40.19/40.15 → 53.11/53.08 | **+32.2%** |
| LFM3-1.7B-Q5_K_M | 118.67/118.69 → 145.37/145.53 | **+22.5%** |
| RVN-Qwen3.8-27B-Q3_K_M | 14.08 → 16.13 | **+14.6%** |
| GLM-4.7-Flash-23B-A3B-IQ4_XS | 46.19 → 46.70 | +1.1% |
| gemma-4-26B-A4B-IQ4_XS | 53.55 → 53.50 | 0.0% |

The spread is format coverage, not noise: the kernel only reaches dense batch-1 K-quant matvecs, the two MoE
models route expert `IQ4_XS` work elsewhere, and the 27B is 54.4% Q3_K by weight bytes, a format this series
does not implement. On quality: `--chunks 4` perplexity is identical (32.0212 ± 3.50393) but that setting never
enters the LUT, so it is a null; the decode path at `-b 1` is 29.5944 stock vs 29.5379 all-LUT, **0.19% apart**.
96 greedy tokens are byte-identical on the 8B and on 2 of 3 1.7B prompts; the 27B diverges around token 55 and
the 1.7B around token 91 on some prompts, at fp32-summation-order near-ties.

So the graph null above is one result on one card, not a verdict on sm_60 — and the format coverage, not the
kernel's ceiling, is where the remaining gain is.

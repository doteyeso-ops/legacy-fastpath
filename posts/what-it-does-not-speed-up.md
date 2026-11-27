# What this does and does not speed up

The thing in this pack is narrow: a batch-1 quantised matrix-vector multiply for **Q4_K, Q5_K and Q6_K** weights,
inside llama.cpp's CUDA path, on compute capability 6.0, plus a fusion of the `ffn_gate`/`ffn_up` pair and an
in-place repack of the weight planes. If your workload does not go through that function, it gets nothing. That
is not modesty — it is why the five-model sweep reads +32.2%, +22.5%, +14.6%, +1.1%, 0.0%.

| model | kind | stock → patched tok/s | delta |
|---|---|---:|---:|
| Qwen3-VL-8B-UD-Q4_K_XL | dense, Q4_K_XL | 40.19/40.15 → 53.11/53.08 | **+32.2%** |
| LFM3-1.7B-Q5_K_M | dense, Q5_K_M | 118.67/118.69 → 145.37/145.53 | **+22.5%** |
| RVN-Qwen3.8-27B-Q3_K_M | dense, mostly Q3_K_M | 14.08 → 16.13 | **+14.6%** |
| GLM-4.7-Flash-23B-A3B-IQ4_XS | MoE, IQ4_XS | 46.19 → 46.70 | +1.1% |
| gemma-4-26B-A4B-IQ4_XS | MoE, IQ4_XS | 53.55 → 53.50 | 0.0% |

## Not speeded up

**MoE — measured twice, ~0%.** Two MoE models, two architectures, two active-parameter counts, both flat:
**46.19 → 46.70 tok/s (+1.1%)** on GLM-4.7-Flash-23B-A3B-IQ4_XS and **53.55 → 53.50 (0.0%)** on
gemma-4-26B-A4B-IQ4_XS. The expert matvecs are `IQ4_XS` and are dispatched through the expert path; this kernel
is not reachable from there at all. The 1.1% on the GLM is a handful of residual dense K-quant tensors moving,
which is a real separation on that model and still nothing on the token. A MoE owner should read these as "not
applicable", not "small gain available". Whether some other version of this kernel could help a MoE is
**not measured**.

**Q3_K — not implemented.** This is the row that matters most for anyone with a large quantized model.
**353 of the 27B's tensors are Q3_K, 54.4% of its weight bytes**, and there is no kernel for that format in this
series. That model's **+14.6%** comes only from its Q4_K/Q5_K/Q6_K minority: half of its bytes run stock no
matter what. The 14.6% is therefore a floor set by coverage, not by how fast the kernel is — and **6.0 points of
it came from the in-place repack alone**, because on a 16 GB card the second copy of the repacked planes did not
fit and tensors fell back to stock (Q4_K coverage went 59/122 → 122/122). If your model is Q3_K-dominant, expect
this number or less.

**Q8_0, Q2_K, F16 — different formats, no path.** The lookup table is built from K-quant block planes; there is
no equivalent for these. Note that on this card Q8_0 is already *faster* than Q5_K_M (122.85 vs 118.71 tok/s,
+3.5% for 48% more bytes), so a Q8_0 user has a different problem that this patch does not touch.

**Attention.** 55 launches per token at 32–96 GB/s on the 1.7B — the largest launch count and the worst
efficiency in a 6.86 ms token (1.25 ms, 18%) — and this kernel does not touch it.

**Prefill.** Measured unchanged: pp512 2665–2676 stock against 2660–2667 with the path on — a range overlap, no
point estimate claimed. The LUT is a decode-time, batch-1 path; a 512-token prompt is a batched GEMM and takes
the engine's normal route.

**Image generation (ComfyUI, Stable Diffusion, Flux).** ComfyUI dequantises GGUF weights into torch tensors and
runs them through cuBLAS. Our kernel only exists inside llama.cpp's own quantised matvec, so a ComfyUI workload
executes none of it. Not measured, because there is nothing to measure.

**Text-to-3D.** Same answer: those pipelines are torch. No mechanism by which this patch enters them.

**Other runtimes.** Not slow — inapplicable. vLLM and SGLang cannot run on sm_60 at all, so there is nothing to
install this into.

**sm_61 and newer.** The path is compiled out above cc 6.0, and that is not an oversight to fix later. sm_61
cards (P40, GTX 1080) have DP4A, the instruction this chip lacks; a P40 already runs dense decode at about 85%
of its measured read bandwidth, so the headroom there is tens of percent at most. The P100 is the only Pascal
generation without DP4A, which is why its dense decode baseline sits at 27.3% of bandwidth and why a lookup
table wins here by a lot.

## Speeded up

Any llama.cpp text generation whose weights are **Q4_K, Q5_K or Q6_K**, dense, at batch 1, with 4096 or more
rows per weight matrix, on sm_60 — which covers most local chat and agent workloads: one user, one stream,
tokens generated one at a time. Measured, per model, in one binary with a runtime kill switch between arms:

- **Qwen3-VL-8B-UD-Q4_K_XL: +32.2%** (40.19/40.15 → 53.11/53.08 tok/s; 24.88 → 18.83 ms per token)
- **LFM3-1.7B-Q5_K_M: +22.5%** (118.67/118.69 → 145.37/145.53; 8.43 → 6.88 ms)
- **RVN-Qwen3.8-27B-Q3_K_M: +14.6%** (14.08 → 16.13; 71.02 → 61.99 ms) — Q3_K-limited, see above

Quality, precisely: on the decode path perplexity is **29.5944 stock vs 29.5379 all-LUT, 0.19% apart** at
`-b 1` (the `--chunks 4` identity of 32.0212 is a null, because batched prefill never enters the LUT). Greedy
96-token text is byte-identical on the 8B and on two of three 1.7B prompts; the 27B diverges around token 55
and the 1.7B around token 91 on some prompts, at fp32-summation-order near-ties.

Anyone quoting this as a general "local AI speedup" is quoting something we did not measure: the two MoE models
in the sweep gained 0%, and 54.4% of the 27B's bytes are in a format that is not covered.

Not upstreamed, sm_60 only, decode only, dense matvec only. `REPRODUCE.md` has the commands.

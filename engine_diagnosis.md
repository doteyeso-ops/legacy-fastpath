# Engine diagnosis: LFM3-1.7B Q5_K_M on Tesla P100 (sm_60)

llama.cpp `67107ac`, build `build-cuda` with `CMAKE_CUDA_ARCHITECTURES=60`; the binary contains
sm_60 code only (`grep -o 'arch = sm_[0-9]*'` over the full `cuobjdump -sass` dump: 294 sections, all
`sm_60`, none other). Device properties read through `libcuda.so.1` (`cuDeviceGetAttribute`):
**56 multiprocessors**, 2048 threads/MP (64 warps), 65536 regs/MP. Clock: 1189 MHz observed with
`nvidia-smi --query-gpu=clocks.sm` at idle, **1328.5 MHz** from both `clocks.max.sm` and
`CU_DEVICE_ATTRIBUTE_CLOCK_RATE` — so every issue-rate figure below is given at both clocks;
memory clock 715 MHz ⇒ 732.2 GB/s theoretical (`715e6 * 2 * 4096/8`), of which 540.9 GB/s measured
is 74 %.

**Evidence classes used below.** *Measured* = a command I ran (output pasted). *Derived* = arithmetic
on measured/source numbers (arithmetic shown). *Inferred* = a hypothesis consistent with the
evidence, labelled as such. Hardware counters could not be collected: `ncu` returns
`ERR_NVGPUCTRPERM` (no counter permission), and `nsys` cannot import its own trace (its importer
binary is missing), so no stall/occupancy attribution is claimed as measured.

Model facts (measured, `llama-gguf .../LFM3-1.7B-Q5_K_M.gguf r`): 287 tensors —
**136 × q5_K, 18 × q6_K, 133 × f32**; `blk.N.ffn_gate/ffn_up` = q5_K (10813440 B = 61440
super-blocks), `blk.N.ffn_down/attn_v` = q6_K, `token_embd` = q6_K. So "Q5_K_M" runs *two*
MMVQ instantiations (Q5_K and Q6_K); everything below about Q5_K applies to 136 of 287 tensors.

---

## 1. Dispatch: MMVQ, not MMQ and not dequant+cuBLAS

`GGML_OP_MUL_MAT` lands in `ggml_cuda_mul_mat()` — **ggml-cuda.cu:2263** — which tries four
specialised kernels in a fixed order before falling back to cuBLAS:

| order | predicate | line | sm_60 + Q5_K, ne11=1 |
|---|---|---|---|
| 1 | `ggml_cuda_should_use_mmvf(...)` | ggml-cuda.cu:2283 | false — mmvf.cu:808-886 has no quantized case; quantized types fall through to `return false;` at **mmvf.cu:886** |
| 2 | `ggml_cuda_should_use_mmf(...)` | ggml-cuda.cu:2303 | false (`if (ggml_is_quantized(type)) return false;` **mmf.cu:139-141**) |
| 3 | `ggml_cuda_should_use_mmvq(...)` | ggml-cuda.cu:2307 | **true → takes it** |
| 4 | `ggml_cuda_should_use_mmq(...)` | ggml-cuda.cu:2311 | false |
| 5 | `ggml_cuda_mul_mat_cublas(...)` | ggml-cuda.cu:2315 | not reached for tg |

Why 3 is true and 4 is false, exactly:

* `ggml_cuda_should_use_mmvq` — **mmvq.cu:319**. Q5_K is not one of the per-CC tuned cases
  (those are Ada, Blackwell, DGX Spark, Orin, Volta, CDNA — mmvq.cu:323-425), so the function falls
  through to the generic rule **`return ne11 <= MMVQ_MAX_BATCH_SIZE;` mmvq.cu:428**, with
  `MMVQ_MAX_BATCH_SIZE 8` (**mmvq.cuh:3**). Token generation has `ne11 = 1` ⇒ true.
* `ggml_cuda_should_use_mmq` — **mmq.cu:389**. Q5_K is in the supported-type list, but SMQ needs
  DP4A. The gate is **mmq.cu:446-450**:
  ```cpp
  if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
      // for MoE, mmq is faster even without native dp4a
      return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
  }
  ```
  `GGML_CUDA_CC_DP4A = 610` (**common.cuh:51**), `GGML_CUDA_CC_PASCAL = 600` (**common.cuh:50**).
  This build compiles only sm_60, so `ggml_cuda_highest_compiled_arch(600) = 600 < 610`, and LFM3 is
  dense (`n_experts = 0`) ⇒ **false**. (The earlier `smpbo < 48 KiB` guard at mmq.cu:434-440 does not
  fire on this card — it reports 49152 B of shared memory — so it is the DP4A gate alone that
  rejects MMQ.)

The kernel actually launched is therefore
`mul_mat_vec_q<GGML_TYPE_Q5_K, ncols_dst=1, has_fusion=false, small_k=false, halve_iters=false>`,
declared at **mmvq.cu:622-624** and launched through `mul_mat_vec_q_switch_type` (**mmvq.cu:1304**,
`switch (type_x)` at **mmvq.cu:1312**, `case GGML_TYPE_Q5_K:` at **mmvq.cu:1385**).

Two build-time facts pin the shape of that launch (both from `cuobjdump` on the built
`libggml-cuda.so`, see Appendix A for the command):

* **51 registers, 384 B shared memory, 128 threads/block** (4 warps: `calc_nwarps` →
  `MMVQ_PARAMETERS_GENERIC` → `case 1: return 4`, **mmvq.cu:453-462**, table id from
  **mmvq.cu:143**).
* **`rows_per_cuda_block = 1`**: `calc_rows_per_block` returns
  `table_id == MMVQ_PARAMETERS_GENERIC && mmvq_two_rows_ncols1(type) ? 2 : 1` (**mmvq.cu:606**), and
  Q5_K is not in `mmvq_two_rows_ncols1` (**mmvq.cu:583-594**). So one 128-thread block produces **one**
  output element, with 1 accumulator per thread — this is the ILP constraint discussed in §2.

Also worth stating because it is Pascal-specific and easy to get wrong: the FFN gate/up MMVQ fusion
**never engages on sm_60**. `ggml_cuda_mul_mat_q_fusion_matches` bails out with
`if (use_mmvq || !ggml_cuda_should_use_mmq(...)) return false;` (**ggml-cuda.cu:2254-2257**) — i.e.
fusion is only for the MMQ path. Every dense matmul in tg runs the unfused, single-row kernel.

Prompt processing (ne11 = 512) leaves MMVQ at `ne11 > 8`, rejects MMQ at mmq.cu:446, and reaches
cuBLAS, which for quantized `src0` sets `compute_type = fast_fp16_hardware_available(cc) ? F16 : F32`
(**ggml-cuda.cu:1874-1875**) — on sm_60 `fast_fp16_hardware_available(600)` is true
(**common.cuh:331-334**: `cc >= PASCAL && cc != 610`), so pp is *dequantize-to-F16 + HGEMM*.

---

## 2. Why Q8_0 (226.9 GB/s) beats Q5_K_M (147.9 GB/s) while reading 48 % more bytes

### 2.1 The trivially important part: the metric is bytes ÷ time, and time barely changes

Derived from the measured columns (B/token from the parent's numbers; ms/token = 1000/tok/s;
weights = 1.73e9 params as printed by `llama-bench`):

| quant | B/token | tok/s | ms/token | eff GB/s | % of 540.9 | DRAM floor | ps/**weight** |
|---|---|---|---|---|---|---|---|
| Q2_K | 0.742 | 144.8 | 6.906 | 107.4 | 19.9 % | 1.372 ms | 3.99 |
| Q3_K_M | 0.907 | 138.1 | 7.241 | 125.3 | 23.2 % | 1.677 ms | 4.19 |
| Q5_K_M | 1.246 | 118.7 | 8.425 | 147.9 | **27.3 %** | 2.304 ms | 4.87 |
| Q8_0 | 1.846 | 122.9 | 8.137 | 226.9 | 41.9 % | 3.413 ms | 4.70 |
| F16 | 3.467 | 102.2 | 9.785 | 354.3 | 65.5 % | 6.410 ms | 5.66 |

Q5_K and Q8_0 have the **same cost per weight** (4.87 vs 4.70 ps) and therefore the same weight
throughput (2.05e11 vs 2.13e11 weights/s) — the 1.53× GB/s gap is almost entirely the 1.55× bytes
per weight, not extra efficiency. The engine is running at ~2.1e11 weights/s regardless of how many
bytes those weights occupy, which is the signature of a kernel whose cost is per *weight*, i.e. per
dot-product step, not per byte. F16 sits lower per weight (5.66 ps) because it is the one case that
gets close to the streaming limit (65 % of DRAM).

### 2.2 The instruction roofline caps both kernels at ~278 GB/s

Static count of the hot loop from the compiled binary (Appendix A; both figures are the whole
backward-branching loop body, 1 iteration = 1 `vec_dot_q_cuda` call per thread):

* Q5_K: **169 instructions** per iteration; each thread consumes **16 weights**
  (qi/vdr = 32/2 = 16 threads cover one 256-weight super-block, `blocks_per_iter = 8` at
  **mmvq.cu:742-744**) ⇒ 169/512 = **0.330 warp-inst per weight**.
* Q8_0: **130 instructions** per iteration; 8 weights/thread ⇒ 130/256 = **0.508 warp-inst per weight**.

sm_60 issues **2 warp-instructions per SM per clock** — "64 (compute capability 6.0) … CUDA cores"
and "2 (6.0) … warp schedulers" (CUDA C++ Programming Guide 16.5.1, cc 6.x architecture). That is
56 SM × 2 × clock = **1.332e11 warp-inst/s at 1189 MHz** or **1.488e11 at 1328.5 MHz**; the real
boost clock under load is somewhere between, so read the percentages as ±10 %:

| | warp-inst/weight | achieved inst/s | % of issue peak @1189 / @1328 MHz | inst-roofline ceiling @1189 / @1328 MHz |
|---|---|---|---|---|
| Q5_K | 0.330 | 6.78e10 | 50.9 % / 45.6 % | **277 / 310 GB/s** (peak/0.330 × 0.6875 B) |
| Q8_0 | 0.508 | 1.08e11 | 81.1 % / 72.6 % | **279 / 311 GB/s** (peak/0.508 × 1.0625 B) |

The comparison between the two kernels is unaffected by the clock uncertainty, since both scale
identically.

Two conclusions, both derived: (a) even at 100 % issue utilisation these kernels cannot exceed
~278 GB/s on this card, which is 51 % of the measured 540.9 GB/s — the "bandwidth" metric in the
benchmark is not the resource the kernel is short of (the roofline is 277/540.9 = 51.2 % of it);
(b) Q8_0 realises 81 % of that roofline while Q5_K realises 50.9 %, and 0.512 × 0.509 = 26.1 % against
a measured 27.3 % — the residual is the 1.09× sector over-fetch of the 176 B block and the clock
uncertainty.

### 2.3 Why Q5_K realises only 51 % of its issue roofline

Q5_K is *not* doing more instructions per weight than Q8_0 (it does 1.53× fewer, thanks to
256-weight super-blocks amortising the loop and address arithmetic). It stalls more, because its
per-iteration dependency graph is longer and its integer work is more serial:

* Layout: **`block_q5_K` = 176 B / 256 weights** (`dm` 4 B + `scales[12]` + `qh[32]` + `qs[128]`,
  **ggml-common.h:344-356**), i.e. a *second bit-plane* (`qh`) must be recombined with the low
  nibbles before the dot, and the 12-byte packed 6-bit scale/min must be unpacked per call.
* The scale/min decode is a branch-free bit-surgery chain of ~10 dependent integer ops per
  `vec_dot` call — `scales[jm]`, `scales[jm+2]`, `scales[jm+4]`, `hi = -(j>=2)` and
  `aux[0] = ((s0 & 0x3f3f) & ~hi) | ((((s4>>0) & 0x0f0f) | ((s0 & 0xc0c0)>>2)) & hi)`
  (**vecdotq.cuh:1044-1059**; Q4_K has the identical chain at **vecdotq.cuh:995-1009**). In SASS
  this is the `LOP32I.AND 0x3f3f / 0xc0c0 / 0xf0f0f0f` + `SHR` + `LOP3.LUT` + `@!P2`-predicated ops
  cluster, 20 `LOP32I` + 15 `SHR` + 4 `LOP3` per iteration.
* Then `sc[i]` and `m[i]` are converted to float in the loop body: **4 × `I2F.F32.S32`** per
  iteration (Q4_K/Q5_K: `sumf_d += d8[i]*(dot1*sc[i]); sumf_m += d8[i]*(dot2*m[i]);`
  **vecdotq.cuh:517-531 / 573-590**), plus 4 × `HADD2.F32` for the half2 super-block scale
  `__half22float2(dm5)`. Q8_0 has exactly **2** `I2F` and no min-term at all
  (`return d8_0*d8_1 * ((T) sumi);` **vecdotq.cuh:246-258**).
* The dot itself is 4-deep in Q5_K: `dot1 = dp4a(v0,u0, dp4a(v1,u1, 0))` per group and two groups
  chained into one `sumf_d` (vecdotq.cuh:565-592) — 4 serial `XMAD` on the critical path per call,
  versus 2 for Q8_0 (**vecdotq.cuh:246-258** with `vdr = VDR_Q8_0_Q8_1_MMVQ = 2`,
  **vecdotq.cuh:243**). With `rows_per_cuda_block = 1` and `ncols_dst = 1` there is **one**
  accumulator per thread, so a warp has no independent chain to switch to; the kernel must hide that
  latency with other warps.
* Occupancy is mediocre: 51 regs/thread (vs 45 for Q8_0) at 128 threads/block. With the measured
  65536 regs/MP and 8-register allocation granularity: 65536 ÷ (56 × 32) = 36 resident warps of the
  64-warp maximum, i.e. 9 blocks of 4 warps (Q8_0: 45→48 regs ⇒ 42 warps, 10 blocks). *(Derived; the
  8-register granularity is an assumption, the 51/45 register counts and 65536 regs/MP are measured.)*

So: Q5_K's effective-bandwidth deficit is not "it reads too few bytes per second", it is
"unpack + emulated dp4a cost per weight", and Q5_K additionally fails to saturate the pipeline it is
waiting on. Q8_0 has fewer, shorter dependent chains per weight, converts 2 scales instead of 4 and
carries no min term, so it reaches 81 % of the same roofline — and because it also carries 1.55×
more bytes per weight, its GB/s column wins by a wide margin.

Corollary: this is not a DRAM limit, so the number to optimise is **ps/weight**, not GB/s. Halving
instructions per weight would move the Q5_K issue roofline from 277 to 554 GB/s, at which point the
DRAM term (1.27 ps/weight ⇒ 541 GB/s ceiling) becomes binding — i.e. 3.0-3.7× headroom is available
from the dot-product instruction count alone, with no change to bytes moved.

---

## 3. The dequantisation instruction sequence, per weight group, on sm_60

### 3.1 What the code asks for (Q4_K and Q5_K are the same shape)

Per `vec_dot` call a thread owns 16 weights — 8 values from each of two adjacent 32-value K-quant
sub-blocks (`u[0..1]` from `bq8_1 + bq8_offset`, `u[2..3]` from `bq8_1 + bq8_offset + 1`,
**vecdotq.cuh:1011-1018 / 1062-1068**), hence `d8[2]`, `sc[0..1]`, `m[0..1]`. 16 such threads cover
one 256-value super-block. The sequence, with the source line for each step:

1. **load packed 4/5-bit payload** — Q4_K `v[0]=q4[0]; v[1]=q4[4];` (**vecdotq.cuh:990-992**);
   Q5_K adds the second bit-plane `vl[0]=ql[0]; vl[1]=ql[4]; vh[0]=qh[0]>>bq8_offset;`
   (**vecdotq.cuh:1037-1041**).
2. **unpack the 6-bit scale + 6-bit min** from `scales[12]`, 2 per call
   (**vecdotq.cuh:995-1009 / 1044-1059**), as above.
3. **split nibbles / merge the high bit**, per group `i` of the two groups (QR4_K = QR5_K = 2,
   **ggml-common.h:133-137**):
   `v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;` and for Q5_K additionally
   `vh0i = ((vh[0] >> i) << 4) & 0x10101010; v0i = vl0i | vh0i;`
   (**vecdotq.cuh:517-518 / 573-580**).
4. **int8 dot of 4 weights**: `dot1 = ggml_cuda_dp4a(v0i, u[2*i+0], ggml_cuda_dp4a(v1i, u[2*i+1], 0))`
   (**vecdotq.cuh:520 / 582**), plus the min term `dot2 = ggml_cuda_dp4a(0x01010101, u..., 0)`
   (**vecdotq.cuh:521 / 583**).
5. **scale**: `sumf_d += d8[i] * (dot1 * sc[i]); sumf_m += d8[i] * (dot2 * m[i]);`
   (**vecdotq.cuh:523-524 / 585-586**), then `dm5f = __half22float2(dm5); return dm5f.x*sumf_d -
   dm5f.y*sumf_m;` (**vecdotq.cuh:592-595**).

### 3.2 What the compiler emits for that, on sm_60

`ggml_cuda_dp4a` has no DP4A to call: **common.cuh:751-757**

```cpp
#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    return __dp4a(a, b, c);
#else
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif
```

With `__CUDA_ARCH__ = 600 < 610`, each `ggml_cuda_dp4a` becomes **4 sign-extending byte extract +
4 integer multiply-add + 1 add**, i.e. ~9 instructions instead of 1 `IDP.4A`.

Excerpt from the sm_60 SASS of `mul_mat_vec_q<Q5_K,1,false,false,false>` (`cuobjdump -sass`,
Appendix A). Address columns are elided; these are the instruction words as emitted, but the
scheduler interleaves the two nibble halves and the scale path, so the order below is *not* the
schedule order and one line does not map to one source expression:

```
BFE  R27, R35.reuse, 0x800 ;                  // byte extract (int8 lane), part of a8[k]*b8[k]
BFE  R28, R35.reuse, 0x808 ;                  // byte extract (int8 lane)
SHR  R33, R35, 0x18 ;                         // byte extract of the packed scale word
XMAD.S16.U16 R32, R37, R32, RZ ;              // integer multiply-add, acc starts at RZ (=+0)
XMAD.S16.U16 R45, R33, R35, R32 ;             // integer multiply-add, accumulating
XMAD.S16.U16 R38, R38, R40, R45 ;             // integer multiply-add, accumulating
IADD3 R36, R28, R27, R33 ;                    // 3-input integer add ties the chain together
LOP32I.AND R29, R36, 0xf0f0f0f ;              // nibble split: (v >> 4*i) & 0x0F0F0F0F
LOP3.LUT R39, R39, c[0x2][0x0], R40, 0xf8 ;   // ((qh >> i) << 4) & 0x10101010  |  nibble  (Q5_K)
@!P2 LOP32I.AND R40, R22, 0x3f3f ;            // 6-bit scale path, predicated on `hi = -(j>=2)`
LEA.HI R40, R40, R45, RZ, 0x1e ;              // the (s4 >> 2)/(s0 >> 2) fold-in of aux[0..1]
I2F.F32.S32 R33, R33 ;                        // sc[i] -> float   (4 of these per iteration)
HADD2.F32 R24, R24.H0_H0, -RZ.H0_H0 ;         // __half22float2(dm5): half2 -> float2
FFMA / FADD                                   // sumf_d, sumf_m accumulation
```

Accounting check: each iteration contains 4 `dp4a` calls, and the histogram has **BFE 20** (16 for
the four dots, 4 for the `qh`/`scales` extraction), **XMAD 36** (16 for the dots, 20 for the
`dot1*sc[i]` / `dot2*m[i]` / `d8[i]` scaling, which are integer multiplies because `sc`, `m` are
`uint8_t`), **IADD3 7** and **IADD 16** for the accumulators.

Whole-loop-body histogram (one iteration, 16 weights/thread; full list in Appendix A):
`XMAD 36, LOP32I 20, BFE 20, IADD 16, SHR 15, LDG 14, IADD3 7, DEPBAR 6, FFMA 5, SHL 4, LOP3 4,
I2F 4, HADD2 4, IADD32I 3, LEA 2, ISETP 2, FMUL 1, FADD 1` = 169.

### 3.3 Which instruction is throughput-limited, and the per-SM rate

**`XMAD.S16.U16`** — the integer multiply-add that replaces `IDP.4A` — 36 of 169 instructions (21 %)
and, more importantly, 70 % of the loop body (118 of 169) is integer-class
(`XMAD + LOP32I + BFE + IADD + SHR + IADD3 + SHL`).

The rate, on cc 6.0: **64 CUDA cores and 2 warp schedulers per SM** (CUDA C++ Programming Guide
16.5.1: "64 (compute capability 6.0) … CUDA cores for arithmetic operations … 2 (6.0) … warp
schedulers"). Cross-check against the FLOP/s identity: 56 × 64 = 3584 lanes, and
3584 × 2 FLOP × 1.3285 GHz = 9.52 TFLOP/s, which is the P100's published FP32 peak — so 64 lanes/SM
is confirmed, not just quoted. The guide describes **one** pool of 64 "cores for arithmetic" at cc
6.0 and only introduces explicit separate "64 INT32 cores" at cc 7.x, i.e. on sm_60 there is no
separately-documented integer pipe: the ceiling is 64 integer lane-ops/SM/clk = 2 warp-instructions
/SM/clk, shared by `XMAD`, `IADD`, `BFE`, `LOP32I` and the `FFMA`/`I2F` alike.

Per 4 weights the cost is therefore ~9 issue slots (`4 BFE + 4 XMAD + IADD`), so 4-bit MMVQ on
sm_60 spends ~2.25 issue slots per weight purely on replacing a single `IDP.4A` — the exact reason
the 0.25 dp4a/weight that Q5_K and Q8_0 share dominates both kernels' cost (§2.1) and why the
realised GB/s rises with bytes per weight.

*Caveat on rates:* 64 lanes and 2 schedulers per SM are NVIDIA's documented cc 6.x figures,
cross-checked above against the FLOP/s identity; I could not measure `XMAD` throughput itself
(`ncu` is blocked), so "integer and FP32 share those 64 lanes" is documentation + inference, not
measurement.

---

## 4. Where a bit-plane LUT GEMV would have to be registered

**Single integration point: the host-side type switch in `mul_mat_vec_q_switch_type` —
`switch (type_x)` at `ggml/src/ggml-cuda/mmvq.cu:1312`** (function at **mmvq.cu:1304**), keyed on
`ggml_type type_x`, e.g. `case GGML_TYPE_Q4_K:` at **mmvq.cu:1379** and `case GGML_TYPE_Q5_K:` at
**mmvq.cu:1385**.

Four things must agree for the dispatch to actually reach a new kernel, all keyed on the same
`ggml_type`:

1. **mmvq.cu:1312** — add the type (or point Q4_K/Q5_K at the new kernel under an sm_60 `cc` test,
   which is available here as `ggml_cuda_info().devices[device].cc` in the surrounding launcher,
   mmvq.cu:1130).
2. **mmvq.cu:40 `get_vec_dot_q_cuda()`** — the device-side twin, also keyed on `ggml_type`
   (`case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_1;` at **mmvq.cu:54**). A LUT kernel that needs no
   per-weight `I2F` replaces exactly this function pointer.
3. **mmvq.cu:69 `get_vdr_mmvq()`** — vector width (`VDR_Q5_K_Q8_1_MMVQ = 2`, **vecdotq.cuh:561**);
   controls how many 32-bit words one thread consumes per iteration and hence `blocks_per_iter`
   (**mmvq.cu:742**) and the grid size (**mmvq.cu:1037-1042**).
4. **mmvq.cu:319 `ggml_cuda_should_use_mmvq()`** — the only place to gate on architecture: per-CC
   tables already live there (Volta at mmvq.cu:357-370, the `slow_pascal` list at
   mmvq.cu:1157-1174). Eligibility must return true, and the earlier predicates must keep declining
   (mmvf.cu:886, mmf.cu:139, mmq.cu:446) — order fixed at ggml-cuda.cu:2283-2315.

If the new kernel uses an existing 4-bit block layout (Q4_K's 144 B/256 or Q4_0's 18 B/32), no
`ggml_type` change is needed and the two `switch` statements above are the whole integration. A new
bit-plane layout would additionally need a new `ggml_type` id and its `ggml_type_traits`
(`blck_size`, `type_size`, `from_float`) in `ggml/src/ggml.c`, plus size/BUILD registration — but
dispatch-wise it is still mmvq.cu:1312 that decides.

---

## Appendix A — reproduction

```bash
# dispatch / arch gates
ssh p100 'cd ~/llama.cpp/ggml/src/ggml-cuda && sed -n "2263,2316p" ggml-cuda.cu'
ssh p100 'cd ~/llama.cpp/ggml/src/ggml-cuda && sed -n "319,428p" mmvq.cu; sed -n "430,452p" mmq.cu'
grep CMAKE_CUDA_ARCHITECTURES ~/llama.cpp/build-cuda/CMakeCache.txt   # -> 60

# which instantiations exist in the sm_60 binary, and their resources
cd ~/llama.cpp/build-cuda/bin
cuobjdump -symbols libggml-cuda.so | grep 'mul_mat_vec_qIL9ggml_type1[3]ELi1ELb0ELb0ELb0'
cuobjdump --dump-resource-usage libggml-cuda.so | grep -A1 'mul_mat_vec_qIL9ggml_type13ELi1ELb0ELb0ELb0'
#   REG:51 STACK:0 SHARED:384 ...   (Q8_0: REG:45)
cuobjdump -sass libggml-cuda.so > /tmp/all.sass      # 645 MB, 6787 functions
# then: split on "Function :", take the Q5_K/Q8_0 ncols_dst=1 bodies, find the backward BRA,
# and histogram the instructions between its target and itself:
#   Q5_K loop [0x3f8..0xaf8] = 169 inst   Q8_0 loop [0x840..0xda8] = 130 inst
#   (/tmp/analyze_sass.py on the host does this)

# model tensor mix
./llama-gguf ~/models/lfm3/LFM3-1.7B-Q5_K_M.gguf r | grep -o 'type = [a-zA-Z0-9_]*' | sort | uniq -c
#   133 type = f32 / 136 type = q5_K / 18 type = q6_K

# one bench (under the GPU lock): tg16 = 103.45 t/s with nsys tracing attached, i.e. perturbed,
# so the parent's 118.7 t/s (uninstrumented) remains the reference number.
flock /tmp/gpu.lock -c 'nsys profile -t cuda -o /tmp/prof_q5 --force-overwrite=true \
  ~/llama.cpp/build-cuda/bin/llama-bench -m ~/models/lfm3/LFM3-1.7B-Q5_K_M.gguf -p 0 -n 16 -r 1 -ngl 99'
```

Not available on this host: `ncu` → `ERR_NVGPUCTRPERM` (no counter permission, no sudo);
`nsys` → "importer binary not found", so its `.qdstrm` cannot be turned into a report. All
per-kernel time attribution is therefore absent from this report by necessity, not by choice.

## Appendix B — derived arithmetic

```
DRAM theoretical = 715e6 * 2 * 4096/8                          = 732.2 GB/s  (540.9 measured = 73.9 %)
                   Q5_K's 147.9 GB/s = 20.2 % of theoretical peak, 27.3 % of the 540.9 measured
peak issue      = 56 SM * 2 warp-sched * 1.189e9 Hz            = 1.332e11 warp-inst/s
                = 56 SM * 2 warp-sched * 1.3285e9 Hz           = 1.488e11 warp-inst/s
Q5_K issue term = 0.3301 warp-inst/weight / 1.332e11           = 2.48 ps/weight -> cap 277 GB/s
                                                    (at 1.488e11: 2.22 ps/weight -> 310 GB/s)
Q5_K DRAM term  = 0.6875 B/weight / 540.9e9 B/s                = 1.27 ps/weight -> cap 541 GB/s
Q8_0 issue term = 0.5078 / 1.332e11                            = 3.81 ps/weight -> cap 279 GB/s
                                                    (at 1.488e11: 3.41 ps/weight -> 311 GB/s)
measured Q5_K   = 4.87 ps/weight  -> 4.87/2.48 = 51 % of issue roofline
measured Q8_0   = 4.70 ps/weight  -> 4.70/3.81 = 81 % of issue roofline
Q5_K sector check (176 B block, 16-byte-aligned stride, 32 B sectors, 16 consecutive blocks):
                6.00 sectors = 192 B fetched per 176 B payload (1.091x) -> over-fetch is NOT the cause
```

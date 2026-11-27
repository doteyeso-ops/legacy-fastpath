// gemv_lut.cu -- 4-bit GEMV arms on Tesla P100 (sm_60), 33.55 MB of weights
//
//   ref       : llama.cpp-style.  1 byte per lane per iteration, nibble extract,
//               int->float convert per weight, fma.  x staged in shared.
//   vec       : same math, uint4 (16 B) loads per lane, x read as float4 through
//               an XOR swizzle so the shared read is bank-conflict free.
//   loadonly  : identical memory traffic to vec, dequant+multiply deleted.
//   lut       : bit-plane LUT, 4-byte weight loads per lane.
//   lut4      : bit-plane LUT, uint4 (16 B = 4 groups) weight loads per lane.
//   magic     : vec with the int->float convert replaced by the magic-number
//               trick  (0x4B000000|nibble) - 2^23  (LOP3 + FADD, full rate).
//   readbw    : pure uint4 streaming read of the same bytes (denominator).
//   u_i2f/u_fma/u_lds_* : micro-benchmarks for the per-SM pipe rates.
//
// LUT scheme.  Weights are repacked once (host) so that each group of 8 columns
// yields 4 plane bytes: plane b's byte has bit p = bit b of weight p, i.e.
// nibble_p = sum_b 2^b * bit_b(p).  With
//        table[idx] = sum_{p<8} bit_p(idx) * x[col0+p]
// plane b's contribution is 2^b * table[idx_b], so ONE 256-entry table per
// 8 columns serves all four planes:
//        dot(col0..col0+7) = table[idx_0] + 2*table[idx_1] + 4*table[idx_2]
//                            + 8*table[idx_3]
// i.e. 4 shared lookups per 8 weights and no int->float convert at all.
//
// build: nvcc -O3 -arch=sm_60 -o gemv_lut gemv_lut.cu

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>

#ifndef M
#define M 8192
#endif
#ifndef K
#define K 8192
#endif
#ifndef RP_REF
#define RP_REF 1
#endif
#ifndef RP_VEC
#define RP_VEC 4
#endif
#ifndef RP_LD
#define RP_LD 2
#endif
#ifndef RP_MAG
#define RP_MAG 4
#endif
#ifndef LUT_NG
#define LUT_NG 8
#endif
#ifndef LUT_RD
#define LUT_RD 8
#endif

#define GPW    64
#define CHUNKS (K / GPW)
#define ROWB   (K / 2)
#define BLK    256
#define WARPS  (BLK / 32)
#define NST    (K / 4 / BLK)

#define LUT_RPB  (M / LUT_RD)
#define LUT_RPT  (LUT_RPB / BLK)
#define LUT_KT   (K / 8 / LUT_NG)
#define LUT_T    (LUT_NG / 4)

#define CK(x) do { cudaError_t e_=(x); if(e_){ \
    printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1);} } while(0)

static const double WT_GB = (double)M * ROWB / 1e9;

__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int swz4(int f) { return f ^ ((f >> 3) & 7); }

__device__ __forceinline__ void stage_x(float* xs, const float* __restrict__ x) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    float4 t[NST];
    #pragma unroll
    for (int j = 0; j < NST; ++j) t[j] = __ldg(&xv[threadIdx.x + j * BLK]);
    #pragma unroll
    for (int j = 0; j < NST; ++j) xs4[threadIdx.x + j * BLK] = t[j];
}

__device__ __forceinline__ void stage_x_swz(float* xs, const float* __restrict__ x) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    float4 t[NST];
    #pragma unroll
    for (int j = 0; j < NST; ++j) t[j] = __ldg(&xv[threadIdx.x + j * BLK]);
    #pragma unroll
    for (int j = 0; j < NST; ++j) { const int f = threadIdx.x + j * BLK; xs4[swz4(f)] = t[j]; }
}

/* magic-number int->float: (0x4B000000|n) is exactly 2^23+n, subtract 2^23.
   LOP3 + FADD instead of a 1/8-rate I2F. Exact for n < 2^23. */
#define NIB2F(u, sh) (__int_as_float(0x4B000000u | (((u) >> (sh)) & 15u)) - 8388608.0f)

/* ------------------------------------------------------------------ ref */
template <int RP>
__global__ void k_ref(const unsigned char* __restrict__ W,
                      const float* __restrict__ s,
                      const float* __restrict__ x,
                      float* __restrict__ y)
{
    __shared__ float xs[K];
    stage_x(xs, x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * (WARPS * RP) + warp;

    #pragma unroll
    for (int r = 0; r < RP; ++r) {
        const int row = row0 + r * WARPS;
        const unsigned char* rp = W + (size_t)row * ROWB;
        const float* sr = s + (size_t)row * CHUNKS;
        float acc = 0.f;
        for (int c = 0; c < CHUNKS; c += 8) {
            unsigned char b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = rp[(c + j) * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = (c + j) * GPW + lane * 2;
                float p = fmaf((float)(b[j] & 0x0F), xs[v], (float)(b[j] >> 4) * xs[v + 1]);
                acc = fmaf(p, sr[c + j], acc);
            }
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[row] = acc;
    }
}

/* ------------------------------------------------------------ vec / magic */
template <int RP, bool MAGIC>
__global__ void k_vec(const unsigned char* __restrict__ W,
                      const float* __restrict__ s,
                      const float* __restrict__ x,
                      float* __restrict__ y)
{
    __shared__ float xs[K];
    stage_x_swz(xs, x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * (WARPS * RP) + warp;
    const int IT = ROWB / 512;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);

    #pragma unroll
    for (int r = 0; r < RP; ++r) {
        const int row = row0 + r * WARPS;
        const unsigned char* rp = W + (size_t)row * ROWB;
        const float* sr = s + (size_t)row * CHUNKS;
        float acc = 0.f;
        #pragma unroll 2
        for (int it = 0; it < IT; ++it) {
            const uint4 v = *reinterpret_cast<const uint4*>(rp + (size_t)it * 512 + lane * 16);
            const int fb = it * 256 + lane * 8;
            const int kk = lane & 7;
            const unsigned u[4] = {v.x, v.y, v.z, v.w};
            float q[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 a  = xs4[(fb + 2 * w)     ^ kk];
                const float4 b4 = xs4[(fb + 2 * w + 1) ^ kk];
                const unsigned t = u[w];
                float n0, n1, n2, n3, n4, n5, n6, n7;
                if (MAGIC) {
                    n0 = NIB2F(t, 0);  n1 = NIB2F(t, 4);  n2 = NIB2F(t, 8);  n3 = NIB2F(t, 12);
                    n4 = NIB2F(t, 16); n5 = NIB2F(t, 20); n6 = NIB2F(t, 24); n7 = NIB2F(t, 28);
                } else {
                    n0 = (float)( t        & 15); n1 = (float)((t >> 4)  & 15);
                    n2 = (float)((t >> 8)  & 15); n3 = (float)((t >> 12) & 15);
                    n4 = (float)((t >> 16) & 15); n5 = (float)((t >> 20) & 15);
                    n6 = (float)((t >> 24) & 15); n7 = (float)((t >> 28) & 15);
                }
                float p0 = fmaf(n0, a.x,  n1 * a.y);
                float p1 = fmaf(n2, a.z,  n3 * a.w);
                float p2 = fmaf(n4, b4.x, n5 * b4.y);
                float p3 = fmaf(n6, b4.z, n7 * b4.w);
                q[w] = (p0 + p1) + (p2 + p3);
            }
            const float p = (q[0] + q[1]) + (q[2] + q[3]);
            acc = fmaf(p, sr[it * 16 + (lane >> 1)], acc);
        }
        acc = warp_reduce(acc);
        if (lane == 0) y[row] = acc;
    }
}

/* ------------------------------------------------------------- loadonly */
template <int RP>
__global__ void k_loadonly(const unsigned char* __restrict__ W,
                           const float* __restrict__ s,
                           const float* __restrict__ x,
                           float* __restrict__ y)
{
    __shared__ float xs[K];
    stage_x_swz(xs, x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * (WARPS * RP) + warp;
    const int IT = ROWB / 512;

    #pragma unroll
    for (int r = 0; r < RP; ++r) {
        const int row = row0 + r * WARPS;
        const unsigned char* rp = W + (size_t)row * ROWB;
        const float* sr = s + (size_t)row * CHUNKS;
        unsigned acc = 0;
        float sc = 0.f;
        #pragma unroll 2
        for (int it = 0; it < IT; ++it) {
            const uint4 v = *reinterpret_cast<const uint4*>(rp + (size_t)it * 512 + lane * 16);
            acc += v.x ^ v.y ^ v.z ^ v.w;
            sc  += sr[it * 16 + (lane >> 1)];
        }
        /* touch shared x so ptxas cannot drop the staging (keeps the smem
           footprint, and therefore the occupancy, equal to vec) */
        const float a = warp_reduce((float)(acc & 0xFFFFu) + sc * 1e-30f
                                    + xs[(lane * 37 + row) & (K - 1)] * 0.f);
        if (lane == 0) y[row] = a;
    }
}

/* ---------------------------------------------------------------- readbw */
__global__ void k_read(const uint4* __restrict__ p, size_t n4, unsigned* __restrict__ out)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (; i < n4; i += stride) { uint4 v = __ldg(&p[i]); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicXor(out, acc);
}

/* ------------------------------------------------------------------ lut */
__device__ __forceinline__ void build_tables(float* tbl, float* ab, const float* xsm)
{
    if (threadIdx.x < LUT_NG * 2) {
        const int g = threadIdx.x >> 1;
        const int h = threadIdx.x & 1;
        const float* xh = &xsm[g * 8 + h * 4];
        const float x0 = xh[0], x1 = xh[1], x2 = xh[2], x3 = xh[3];
        #pragma unroll
        for (int idx = 0; idx < 16; ++idx) {
            float v = 0.f;
            if (idx & 1) v += x0;
            if (idx & 2) v += x1;
            if (idx & 4) v += x2;
            if (idx & 8) v += x3;
            ab[g * 32 + h * 16 + idx] = v;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < LUT_NG * 256; e += BLK) {
        const int g = e >> 8, idx = e & 255;
        tbl[e] = ab[g * 32 + (idx & 15)] + ab[g * 32 + 16 + (idx >> 4)];
    }
    __syncthreads();
}

__device__ __forceinline__ float lut_dot8(unsigned v, const float* tp)
{
    const float t0 = tp[ v        & 255];
    const float t1 = tp[(v >> 8)  & 255];
    const float t2 = tp[(v >> 16) & 255];
    const float t3 = tp[ v >> 24        ];
    return (t0 + 2.f * t1) + (4.f * t2 + 8.f * t3);
}

__global__ void k_lut(const unsigned* __restrict__ LP,
                      const float* __restrict__ s,
                      const float* __restrict__ x,
                      float* __restrict__ y)
{
    __shared__ float tbl[LUT_NG * 256];
    __shared__ float ab[LUT_NG * 32];
    __shared__ float xsm[LUT_NG * 8];

    const int g0 = blockIdx.y * LUT_NG, row0 = blockIdx.x * LUT_RPB;
    for (int i = threadIdx.x; i < LUT_NG * 8; i += BLK) xsm[i] = x[g0 * 8 + i];
    __syncthreads();
    build_tables(tbl, ab, xsm);

    const int tid = threadIdx.x;
    float acc[LUT_RPT], loc[LUT_RPT];
    #pragma unroll
    for (int r = 0; r < LUT_RPT; ++r) { acc[r] = 0.f; loc[r] = 0.f; }

    #pragma unroll 4
    for (int g = 0; g < LUT_NG; ++g) {
        const float* tp = &tbl[g * 256];
        const unsigned* lp = LP + (size_t)(g0 + g) * M + row0 + tid;
        #pragma unroll
        for (int r = 0; r < LUT_RPT; ++r) loc[r] += lut_dot8(lp[r * BLK], tp);
        if ((g & 7) == 7) {
            const int sc = (g0 + g) >> 3;
            #pragma unroll
            for (int r = 0; r < LUT_RPT; ++r) {
                acc[r] = fmaf(loc[r], s[(size_t)(row0 + tid + r * BLK) * CHUNKS + sc], acc[r]);
                loc[r] = 0.f;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < LUT_RPT; ++r) atomicAdd(&y[row0 + tid + r * BLK], acc[r]);
}

__global__ void k_lut4(const uint4* __restrict__ LP4,
                       const float* __restrict__ s,
                       const float* __restrict__ x,
                       float* __restrict__ y)
{
    __shared__ float tbl[LUT_NG * 256];
    __shared__ float ab[LUT_NG * 32];
    __shared__ float xsm[LUT_NG * 8];

    const int g0 = blockIdx.y * LUT_NG, row0 = blockIdx.x * LUT_RPB;
    for (int i = threadIdx.x; i < LUT_NG * 8; i += BLK) xsm[i] = x[g0 * 8 + i];
    __syncthreads();
    build_tables(tbl, ab, xsm);

    const int tid = threadIdx.x;
    float acc[LUT_RPT], loc[LUT_RPT];
    #pragma unroll
    for (int r = 0; r < LUT_RPT; ++r) { acc[r] = 0.f; loc[r] = 0.f; }

    #pragma unroll 2
    for (int tt = 0; tt < LUT_T; ++tt) {
        const uint4* lp = LP4 + (size_t)(g0 / 4 + tt) * M + row0 + tid;
        uint4 vv[LUT_RPT];
        #pragma unroll
        for (int r = 0; r < LUT_RPT; ++r) vv[r] = lp[r * BLK];
        #pragma unroll
        for (int r = 0; r < LUT_RPT; ++r) {
            const uint4 v = vv[r];
            loc[r] += lut_dot8(v.x, &tbl[(tt * 4 + 0) * 256]);
            loc[r] += lut_dot8(v.y, &tbl[(tt * 4 + 1) * 256]);
            loc[r] += lut_dot8(v.z, &tbl[(tt * 4 + 2) * 256]);
            loc[r] += lut_dot8(v.w, &tbl[(tt * 4 + 3) * 256]);
        }
        if ((tt & 1) == 1) {
            const int sc = (g0 + tt * 4 + 3) >> 3;
            #pragma unroll
            for (int r = 0; r < LUT_RPT; ++r) {
                acc[r] = fmaf(loc[r], s[(size_t)(row0 + tid + r * BLK) * CHUNKS + sc], acc[r]);
                loc[r] = 0.f;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < LUT_RPT; ++r) atomicAdd(&y[row0 + tid + r * BLK], acc[r]);
}

/* --------------------------------------------------- pipe-rate microbench */
__global__ void u_fma(float* out, int reps)
{
    float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    float b0 = a0, b1 = a1, b2 = a2, b3 = a3;
    for (int r = 0; r < reps; ++r) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a0 = fmaf(a0, 1.0000001f, 0.5f); a1 = fmaf(a1, 1.0000001f, 0.5f);
            a2 = fmaf(a2, 1.0000001f, 0.5f); a3 = fmaf(a3, 1.0000001f, 0.5f);
            b0 = fmaf(b0, 1.0000001f, 0.5f); b1 = fmaf(b1, 1.0000001f, 0.5f);
            b2 = fmaf(b2, 1.0000001f, 0.5f); b3 = fmaf(b3, 1.0000001f, 0.5f);
        }
    }
    out[threadIdx.x] = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
}

__global__ void u_i2f(int* out, int reps, int base)
{
    float a0 = 0.5f, a1 = 0.6f, a2 = 0.7f, a3 = 0.8f;
    int v = base + (int)threadIdx.x;
    for (int r = 0; r < reps; ++r) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            /* v changes every iteration, so nothing can be hoisted; the IADD is
               an integer-pipe op and does not compete with I2F/FFMA */
            a0 = fmaf(__int2float_rn(v),      1.0000001f, a0);
            a1 = fmaf(__int2float_rn(v + 1),  1.0000001f, a1);
            a2 = fmaf(__int2float_rn(v + 2),  1.0000001f, a2);
            a3 = fmaf(__int2float_rn(v + 3),  1.0000001f, a3);
            v += 4;
        }
    }
    out[threadIdx.x] = (int)(a0 + a1 + a2 + a3) + v;
}

/* RAND=0: index depends only on lane (conflict free).  RAND=1: random
   per-lane index over the same 256-entry (1 KB) table, as in the LUT. */
template <int RAND>
__global__ void u_lds(const unsigned* rnd, float* out, int reps)
{
    __shared__ float tbl[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) tbl[i] = (float)i * 0.001f;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const unsigned seed = rnd[lane];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    for (int r = 0; r < reps; ++r) {
        unsigned i0, i1, i2, i3, j0, j1, j2, j3;
        if (RAND) {
            i0 = seed * 2654435761u + r * 977u;  i1 = seed * 40503u      + r * 131u;
            i2 = seed * 2246822519u + r * 61u;   i3 = seed * 3266489917u + r * 29u;
            j0 = seed * 668265263u + r * 7u;     j1 = seed * 374761393u + r * 1019u;
            j2 = seed * 1274126177u + r * 173u;  j3 = seed * 2654435761u + r * 317u;
        } else {
            i0 = lane + r * 32; i1 = lane + r * 32 + 1; i2 = lane + r * 32 + 2; i3 = lane + r * 32 + 3;
            j0 = i0 + 4; j1 = i1 + 4; j2 = i2 + 4; j3 = i3 + 4;
        }
        a0 += tbl[i0 & 255]; a1 += tbl[i1 & 255]; a2 += tbl[i2 & 255]; a3 += tbl[i3 & 255];
        b0 += tbl[j0 & 255]; b1 += tbl[j1 & 255]; b2 += tbl[j2 & 255]; b3 += tbl[j3 & 255];
    }
    out[threadIdx.x] = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
}

/* ------------------------------------------------------- host reference */
static void prepack(const unsigned char* W, unsigned* LP, uint4* LP4)
{
    for (int r = 0; r < M; ++r) {
        const unsigned char* rp = W + (size_t)r * ROWB;
        for (int g = 0; g < K / 8; ++g) {
            unsigned planes = 0;
            for (int b = 0; b < 4; ++b) {
                unsigned byte = 0;
                for (int p = 0; p < 8; ++p) {
                    const int j   = 4 * g + (p >> 1);
                    const int nib = (p & 1) ? (rp[j] >> 4) : (rp[j] & 15);
                    byte |= (unsigned)((nib >> b) & 1) << p;
                }
                planes |= byte << (8 * b);
            }
            LP[(size_t)g * M + r] = planes;
            uint4* q = &LP4[(size_t)(g >> 2) * M + r];
            switch (g & 3) {
                case 0: q->x = planes; break;
                case 1: q->y = planes; break;
                case 2: q->z = planes; break;
                default: q->w = planes; break;
            }
        }
    }
}

static void cpu_ref(const unsigned char* W, const float* s, const float* x, double* y)
{
    for (int r = 0; r < M; ++r) {
        const unsigned char* rp = W + (size_t)r * ROWB;
        double acc = 0.0;
        for (int c = 0; c < CHUNKS; ++c) {
            double g = 0.0;
            for (int i = 0; i < 32; ++i) {
                const unsigned char b = rp[c * 32 + i];
                g += (double)(b & 0xF) * (double)x[c * GPW + 2 * i]
                   + (double)(b >> 4)  * (double)x[c * GPW + 2 * i + 1];
            }
            acc += g * (double)s[(size_t)r * CHUNKS + c];
        }
        y[r] = acc;
    }
}

int main(int argc, char** argv)
{
    const int iters = (argc > 1) ? atoi(argv[1]) : 30;

    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    const double clk = pr.clockRate * 1e3;            /* Hz */
    const int SMS = pr.multiProcessorCount;
    printf("GPU: %s  SMs=%d  clock=%.2f GHz  memclock=%d MHz  L2=%d KB\n",
           pr.name, SMS, clk / 1e9, pr.memoryClockRate / 1000, pr.l2CacheSize / 1024);
    printf("shape M=%d K=%d  4-bit weights = %.2f MB (+%.2f MB fp32 scales = +12.5%%)\n",
           M, K, WT_GB * 1000, (double)M * CHUNKS * 4 / 1e6);
    printf("cfg: RP ref/vec/loadonly/magic = %d/%d/%d/%d   lut NG=%d RD=%d grid=%dx%d\n\n",
           RP_REF, RP_VEC, RP_LD, RP_MAG, LUT_NG, LUT_RD, M / LUT_RPB, LUT_KT);

    const size_t wbytes = (size_t)M * ROWB;
    unsigned char* hW = (unsigned char*)malloc(wbytes);
    float* hs = (float*)malloc(sizeof(float) * (size_t)M * CHUNKS);
    float* hx = (float*)malloc(sizeof(float) * K);
    double* hyref = (double*)malloc(sizeof(double) * M);
    float* hy  = (float*)malloc(sizeof(float) * M);
    float* hy2 = (float*)malloc(sizeof(float) * M);
    unsigned* hLP = (unsigned*)malloc(wbytes);
    uint4* hLP4 = (uint4*)malloc(wbytes);
    unsigned* hrnd = (unsigned*)malloc(sizeof(unsigned) * 32);

    srand(7);
    for (size_t i = 0; i < wbytes; ++i) hW[i] = rand() & 0xFF;
    for (size_t i = 0; i < (size_t)M * CHUNKS; ++i) hs[i] = 0.001f + 0.0005f * (rand() % 100) / 100.f;
    for (int i = 0; i < K; ++i) hx[i] = (rand() % 2000 - 1000) / 1000.f;
    for (int i = 0; i < 32; ++i) hrnd[i] = (unsigned)rand();

    printf("building double-precision CPU reference ...\n"); fflush(stdout);
    cpu_ref(hW, hs, hx, hyref);
    printf("prepacking bit-planes ...\n"); fflush(stdout);
    memset(hLP4, 0, wbytes);
    prepack(hW, hLP, hLP4);

    unsigned char *dW; float *ds, *dx, *dy; unsigned *dLP, *dout, *drnd; uint4 *dLP4;
    float* dfo; int* dio;
    CK(cudaMalloc(&dW, wbytes));
    CK(cudaMalloc(&ds, sizeof(float) * (size_t)M * CHUNKS));
    CK(cudaMalloc(&dx, sizeof(float) * K));
    CK(cudaMalloc(&dy, sizeof(float) * M));
    CK(cudaMalloc(&dLP, wbytes));
    CK(cudaMalloc(&dLP4, wbytes));
    CK(cudaMalloc(&dout, 4));
    CK(cudaMalloc(&drnd, sizeof(unsigned) * 32));
    CK(cudaMalloc(&dfo, sizeof(float) * 1024));
    CK(cudaMalloc(&dio, sizeof(int) * 1024));
    CK(cudaMemcpy(dW, hW, wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs, sizeof(float) * (size_t)M * CHUNKS, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx, sizeof(float) * K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLP, hLP, wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLP4, hLP4, wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drnd, hrnd, sizeof(unsigned) * 32, cudaMemcpyHostToDevice));

    const dim3 gref(M / (WARPS * RP_REF)), gvec(M / (WARPS * RP_VEC)),
               gld(M / (WARPS * RP_LD)), gmag(M / (WARPS * RP_MAG)), b1(BLK);
    const dim3 glut(M / LUT_RPB, LUT_KT);
    const size_t n4 = wbytes / 16;

    double t_ms[10]; const char* t_name[10]; int nres = 0;

    #define TIMEIT(NAME, ...)                                                    \
    {                                                                            \
        for (int i_ = 0; i_ < 5; ++i_) { __VA_ARGS__; }                           \
        CK(cudaDeviceSynchronize());                                             \
        cudaEvent_t a_, b_; cudaEventCreate(&a_); cudaEventCreate(&b_);           \
        cudaEventRecord(a_);                                                     \
        for (int i_ = 0; i_ < iters; ++i_) { __VA_ARGS__; }                       \
        cudaEventRecord(b_); CK(cudaEventSynchronize(b_));                        \
        float ms_ = 0; cudaEventElapsedTime(&ms_, a_, b_);                        \
        t_ms[nres] = ms_ / iters; t_name[nres] = NAME; ++nres;                    \
        printf("%-9s %8.4f ms/pass  %7.1f GB/s\n", NAME, ms_ / iters,             \
               WT_GB / (ms_ / iters / 1000.0));                                   \
        fflush(stdout);                                                          \
        cudaEventDestroy(a_); cudaEventDestroy(b_);                              \
    }

    printf("--- GEMV timing (%d iters, warmup 5) ---\n", iters);
    TIMEIT("readbw",   k_read<<<2048, BLK>>>((const uint4*)dW, n4, dout));
    TIMEIT("loadonly", k_loadonly<RP_LD><<<gld, b1>>>(dW, ds, dx, dy));
    TIMEIT("ref",      k_ref<RP_REF><<<gref, b1>>>(dW, ds, dx, dy));
    TIMEIT("vec",      k_vec<RP_VEC, false><<<gvec, b1>>>(dW, ds, dx, dy));
    TIMEIT("magic",    k_vec<RP_MAG, true><<<gmag, b1>>>(dW, ds, dx, dy));
    TIMEIT("lut",      k_lut<<<glut, b1>>>(dLP, ds, dx, dy));
    TIMEIT("lut4",     k_lut4<<<glut, b1>>>(dLP4, ds, dx, dy));

    printf("\n--- pipe rates (56 blocks x 1024 threads, 1 block/SM) ---\n"); fflush(stdout);
    {
        const int reps = 2000, nblk = SMS, nthr = 1024;
        cudaEvent_t a, b; float ms;
        #define RATE(NAME, OPS_PER_THR, DIV, ...)                                  \
        {                                                                          \
            __VA_ARGS__; CK(cudaDeviceSynchronize());                              \
            cudaEventCreate(&a); cudaEventCreate(&b);                              \
            cudaEventRecord(a); __VA_ARGS__; cudaEventRecord(b);                   \
            CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);          \
            const double cyc = ms * 1e-3 * clk;                                    \
            printf("%-24s %7.3f ms   %6.2f per cycle per SM\n", NAME, ms,          \
                   (double)(OPS_PER_THR) * nthr / ((DIV) * cyc));                  \
            cudaEventDestroy(a); cudaEventDestroy(b);                              \
        }
        RATE("FFMA",                     reps * 8 * 8, 1,  u_fma<<<nblk, nthr>>>(dfo, reps));
        RATE("I2F (+1 FFMA each)",       reps * 8 * 8, 1,  u_i2f<<<nblk, nthr>>>(dio, reps, 1));
        RATE("LDS.32 clean (warp inst)", reps * 8,     32, u_lds<0><<<112, 512>>>(drnd, dfo, reps));
        RATE("LDS.32 random (warp inst)",reps * 8,     32, u_lds<1><<<112, 512>>>(drnd, dfo, reps));
        printf("(FFMA/I2F rows: lane ops per cycle per SM; LDS rows: warp "
               "instructions per cycle per SM, 2 blocks x 512 thr per SM)\n");
        fflush(stdout);
    }

    printf("\n--- correctness vs double-precision CPU reference ---\n"); fflush(stdout);
    k_ref<RP_REF><<<gref, b1>>>(dW, ds, dx, dy); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy, dy, sizeof(float) * M, cudaMemcpyDeviceToHost));
    double maxabs = 0.0, maxy = 0.0;
    for (int i = 0; i < M; ++i) {
        maxabs = fmax(maxabs, fabs((double)hy[i] - hyref[i]));
        maxy   = fmax(maxy,   fabs(hyref[i]));
    }
    printf("%-9s: max|y - y_dbl| = %.3e   (max|y| = %.3e)\n", "ref", maxabs, maxy);

    #define CHECK(NAME, ZERO, ...)                                               \
    {                                                                            \
        if (ZERO) CK(cudaMemset(dy, 0, sizeof(float) * M));                       \
        __VA_ARGS__; CK(cudaDeviceSynchronize());                                 \
        CK(cudaMemcpy(hy2, dy, sizeof(float) * M, cudaMemcpyDeviceToHost));       \
        double ma = 0.0, mrel = 0.0, vref = 0.0;                                  \
        int nbitexact = 1, nmax = 0;                                              \
        for (int i = 0; i < M; ++i) {                                             \
            ma   = fmax(ma,   fabs((double)hy2[i] - hyref[i]));                   \
            vref = fmax(vref, fabs((double)hy2[i] - hy[i]));                      \
            if (memcmp(&hy2[i], &hy[i], 4)) { nbitexact = 0; ++nmax; }            \
            if (fabs(hyref[i]) > 1e-2)                                            \
                mrel = fmax(mrel, fabs((double)hy2[i] - hyref[i]) / fabs(hyref[i]));\
        }                                                                         \
        printf("%-9s: max|y - y_dbl| = %.3e   max rel = %.2e   |  vs ref kernel: "  \
               "max|dy| = %.3e  bit-exact = %s (%d/%d elems differ)\n",            \
               NAME, ma, mrel, vref, nbitexact ? "YES" : "no", nmax, M);           \
    }

    CHECK("vec",  0, k_vec<RP_VEC, false><<<gvec, b1>>>(dW, ds, dx, dy));
    CHECK("magic", 0, k_vec<RP_MAG, true><<<gmag, b1>>>(dW, ds, dx, dy));
    CHECK("lut",  1, k_lut<<<glut, b1>>>(dLP, ds, dx, dy));
    CHECK("lut4", 1, k_lut4<<<glut, b1>>>(dLP4, ds, dx, dy));

    {   /* magic must reproduce vec bit for bit: same math, only the convert differs */
        float* hv = (float*)malloc(sizeof(float) * M);
        k_vec<RP_VEC, false><<<gvec, b1>>>(dW, ds, dx, dy); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hv, dy, sizeof(float) * M, cudaMemcpyDeviceToHost));
        CK(cudaMemset(dy, 0, sizeof(float) * M));
        k_vec<RP_MAG, true><<<gmag, b1>>>(dW, ds, dx, dy); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hy2, dy, sizeof(float) * M, cudaMemcpyDeviceToHost));
        int nd = 0;
        for (int i = 0; i < M; ++i) if (memcmp(&hv[i], &hy2[i], 4)) ++nd;
        printf("magic vs vec: %d/%d elements differ -> %s\n", nd, M,
               nd ? "NOT bit-exact" : "bit-exact");
        free(hv);
    }

    printf("\n--- summary (M=%d K=%d, %.2f MB of 4-bit weights) ---\n", M, K, WT_GB * 1000);
    printf("%-9s %10s %10s\n", "variant", "ms/GEMV", "GB/s");
    for (int i = 0; i < nres; ++i)
        printf("%-9s %10.4f %10.1f\n", t_name[i], t_ms[i], WT_GB / (t_ms[i] / 1000.0));
    return 0;
}

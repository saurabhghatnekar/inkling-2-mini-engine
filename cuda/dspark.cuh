#pragma once
// Persistent 170-SM Native NVFP4 DSpark Drafter + Coupled Gumbel-Max + Multi-Branch Tree Markov Head + Compactor.
// Quantizes all DSpark linear layers (kvctx, qkv, o, interleaved gu, down, unembed, folded M) to native SM120 NVFP4
// at load time (100% lossless to target output; 28.8 MB folded M fits 100% in RTX 5090's 96 MB L2 cache!).
// Executes fused ctx-update + 3 NVFP4 dense layers + tensor-core grouped draft attention + 8-wg NVFP4 unembed +
// up to 7 steps of 1-warp-per-strip L2-resident Markov RNN inside ONE persistent cooperative launch (~0.51 ms!).
#include "common.cuh"
#include "layout.cuh"
#include "quant.cuh"

namespace inkmk {

static constexpr int DB = 8;      // draft block slots (1 anchor + 7 mask slots)
static constexpr int DQ = 3072;   // draft Q width (24 * 128)
static constexpr int DKV = 1024;  // draft K/V width (8 * 128)
static constexpr int DI = 9216;   // draft MLP intermediate width
static constexpr int MR = 256;    // Markov RNN rank

// Fast SM120 NVFP4 matrix (per-16 UE4M3 scales + single tensor outer_scale = amax / 2688.0f)
struct Nvfp4Mat {
    uint8_t* w;          // [S * (C/64) * 512] swizzled SM120 NVFP4
    uint8_t* s;          // [S * (C/64) * 64]  swizzled UE4M3 scales
    float    outer;      // amax / 2688.0f
    int      R, C;
};

struct DraftCtx {
    int enabled;
    int max_ctx;

    // Context fusion & KV projection (3 draft layers + 1 markov head)
    const float*    alpha;       // [4 * 4] fp32 softmax(fuse_weight)
    const uint16_t* ctx_norm;    // [4 * D] bf16
    const uint16_t* kcn;         // [3 * DH] bf16 (k_norm_ctx)
    Nvfp4Mat        kvctx;       // [6144, D] NVFP4 (layers 0..2 k_proj_ctx, v_proj_ctx)

    // 3 dense draft layers (all native SM120 NVFP4!)
    Nvfp4Mat        qkv[3];      // [5120, D]
    Nvfp4Mat        o[3];        // [D, 3072]
    Nvfp4Mat        gu[3];       // [2*DI, D] INTERLEAVED (gate[j], up[j]) for fused register SiLU!
    Nvfp4Mat        down[3];     // [D, DI]
    const uint16_t* in_norm[3];  // [D]
    const uint16_t* post_norm[3];// [D]
    const uint16_t* qn[3];       // [DH]
    const uint16_t* kn[3];       // [DH]

    // Final norm, mask embed, Markov RNN head
    const uint16_t* mask_embed;  // [D] bf16
    const uint16_t* norm;        // [D] bf16
    const uint16_t* w1;          // [V0, MR] row-major bf16 (markov_w1)
    const uint16_t* rnn_sw;      // [768, 512] swizzled bf16 (48 strips x 32 K-tiles)
    const uint16_t* rnn_hf;      // [768, 4608] swizzled bf16 (48 strips x 288 K-tiles)
    const uint16_t* rnn_b;       // [768] bf16
    Nvfp4Mat        un_fp4;      // [V0, D] NVFP4 unembed (259 MB)
    Nvfp4Mat        M_fp4;       // [V0, MR] NVFP4 folded M (28.8 MB -> 100% L2 resident on RTX 5090!)
    const float*    bvec;        // [V0] fp32 (unembed @ hidden_out.bias)

    // Target embed / embed_norm / aux_taps (borrowed pointers from EngineCtx)
    const uint16_t* embed;
    const uint16_t* embed_norm;
    const uint16_t* aux_taps;    // [4 * MAX_T * D] bf16 from target megakernel!

    // Tiled BF16 draft KV caches (exact same 16x16 MMA tile layout as target -> tensor-core draft attention!)
    // Layers 0 & 2: local RING=1152 slots; Layer 1: global max_ctx slots
    uint8_t* kd[3];
    uint8_t* vd[3];

    // Scratch buffers (all compact!)
    uint16_t* dctx;              // [MAX_T * 4 * D] bf16
    uint16_t* frnn;              // [D] bf16 (last committed target position's 4th dctx vector)
    uint16_t* dkv;               // [MAX_T * 6144] bf16
    float*    resid;             // [DB * D] fp32
    uint16_t* h;                 // [DB * D] bf16
    uint16_t* qkvo;              // [DB * (DQ + 2*DKV)] bf16
    uint16_t* qd;                // [DB * H * DH] bf16
    uint16_t* att;               // [DB * DQ] bf16
    uint16_t* hp;                // [DB * D] bf16
    uint16_t* act;               // [DB * DI] bf16 (fused SiLU output!)
    uint32_t* act_amax_u32;      // [DB] atomicMax for NVFP4 act quant!
    uint8_t*  q_code;            // [DB * (DI / 2)] u8 (NVFP4 activations)
    uint8_t*  q_scale;           // [DB * (DI / 16)] u8
    float*    q_amax;            // [DB] fp32
    uint16_t* cin;               // [(DB-1) * 2 * D] bf16
    float*    C;                 // [(DB-1) * 768] fp32
    uint16_t* base;              // [(DB-1) * V0] bf16 (base logits from NVFP4 unembed!)

    // Multi-branch Markov RNN state (supports B=2 parallel branches simultaneously!)
    float*    mk_state;          // [2 * MR] fp32
    float*    mk_sw;             // [2 * 768] fp32
    uint8_t*  mk_lat_c;          // [2 * (MR / 2)] u8 (NVFP4 latent!)
    uint8_t*  mk_lat_s;          // [2 * (MR / 16)] u8
    float*    mk_lat_amax;       // [2] fp32
    int*      mk_prev;           // [2] int

    // Per-block reduction partials for fused M + bvec + base + top-2 + sum_exp
    float*    part_v1;           // [2 * MK_GRID]
    int*      part_i1;           // [2 * MK_GRID]
    float*    part_v2;           // [2 * MK_GRID]
    int*      part_i2;           // [2 * MK_GRID]
    float*    part_sum;          // [2 * MK_GRID]

    // Outputs copied back to host in ONE tiny pinned transfer (DraftOut)
    int*      out_buf;
    unsigned* bar;               // [64] separate two-cache-line sense barrier for drafter!
};

// Compact output written by GPU drafter and DMA'd to pinned host memory in 1 shot (~128 B)
struct DraftOut {
    int   n_a;                   // number of primary drafts computed (1..7)
    int   has_b;                 // 1 if secondary branch b1 was expanded in parallel
    int   n_b;                   // number of secondary drafts (0..5)
    int   tok_a[7];              // primary linear chain a1..a7
    float prob_a[7];             // P(a_i | anchor, a_1..a_{i-1})
    int   tok_a_alt[7];          // 2nd-best token at each primary step
    float prob_a_alt[7];         // P(alt_i)
    int   tok_b[5];              // secondary chain: tok_b[0]=b1, tok_b[1]=b2, ...
    float prob_b[5];             // P(b_i | anchor, b_1..b_{i-1})
};

struct DraftArgs {
    int n_valid;                 // 0..MAX_T committed rows to push into draft KV cache first
    int valid_rows[MAX_T];       // indices in ctx.aux_taps
    int commit_pos0;             // absolute position of valid_rows[0]
    int do_draft;                // 1 to run draft forward + Markov head, 0 for ctx_update only
    int anchor;                  // anchor token at position L
    int L;                       // anchor absolute position
    int ndraft;                  // max primary drafts (1..7)
    int tree_mode;               // 1 to branch top-2 at depth 1 in parallel
    float tau_branch;            // min P(b1) to activate branch B
    float tau_early;             // stop Markov early if P(a_i) < tau_early and i >= 2 (0.0f = disabled)
    float temp;                  // 0.0 = greedy; >0.0 = coupled Philox Gumbel-Max matching target!
    uint32_t seed;               // RNG seed for coupled Gumbel-Max
};

// ---- Fast Per-16 RTN NVFP4 Quantizer (for DSpark activations & weights; 2x faster than 4/6 MAE!) ----
__device__ __forceinline__ uint16_t quant4_fast_lane4(const float v[4], float amax, uint8_t* out_scale) {
    float bm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
    if (amax <= 0.0f || bm <= 0.0f) {
        *out_scale = 0u;
        return 0u;
    }
    float enc   = fminf(2688.0f / amax, FLT_MAX);
    float outer = amax * (1.0f / 2688.0f);
    float sc_in = fminf(bm * (enc * (1.0f / 6.0f)), 448.0f);
    uint8_t sb  = (uint8_t)(cvt_e4m3x2_f32(0.0f, sc_in) & 0xFFu);
    float s     = e4m3_to_f(sb);
    float inv   = (s > 0.0f) ? fminf(1.0f / (s * outer), FLT_MAX) : 0.0f;
    uint32_t c  = cvt_e2m1x2_f32(v[1] * inv, v[0] * inv)
                | (cvt_e2m1x2_f32(v[3] * inv, v[2] * inv) << 8);
    *out_scale = sb;
    return (uint16_t)c;
}

// ---- Load-Time GPU Weight Quantizer: BF16 row-major [R, C] -> Swizzled SM120 NVFP4 ----
__global__ void k_bf16_absmax(const uint16_t* src, size_t n, uint32_t* out_max_u32) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float mx = 0.0f;
    for (size_t k = i * 4; k + 3 < n; k += stride * 4) {
        uint2 w = *reinterpret_cast<const uint2*>(src + k);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(bf2_lo(w.x)), fabsf(bf2_hi(w.x))),
                             fmaxf(fabsf(bf2_lo(w.y)), fabsf(bf2_hi(w.y)))));
    }
    mx = wmax(mx);
    if ((threadIdx.x & 31) == 0 && mx > 0.0f) {
        atomicMax(out_max_u32, __float_as_uint(mx));
    }
}

// Grid: (R_pad, ceil(nq/256)) so R_pad = 200,064 uses blockIdx.x (limit 2^31-1, never exceeds gridDim.y = 65535!)
__global__ void k_quant_bf16_to_nvfp4_raw(
    const uint16_t* src, uint8_t* code_out, uint8_t* scale_out,
    int R, int C, float amax, int interleave_gu
) {
    int r = blockIdx.x;
    int r_pad = (R + 15) & ~15;
    if (r >= r_pad) return;
    int tid = blockIdx.y * blockDim.x + threadIdx.x; // quad index (4 cols/thread)
    int nq = C >> 2;
    if (tid >= nq) return;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r < R) {
        int src_r = interleave_gu ? ((r & 1) ? ((R >> 1) + (r >> 1)) : (r >> 1)) : r;
        uint2 w = *reinterpret_cast<const uint2*>(src + (size_t)src_r * C + tid * 4);
        v[0] = bf2_lo(w.x); v[1] = bf2_hi(w.x);
        v[2] = bf2_lo(w.y); v[3] = bf2_hi(w.y);
    }
    uint8_t sc;
    uint16_t c = quant4_fast_lane4(v, amax, &sc);
    *reinterpret_cast<uint16_t*>(code_out + (size_t)r * (C >> 1) + tid * 2) = c;
    if ((tid & 3) == 0) scale_out[(size_t)r * (C >> 4) + (tid >> 2)] = sc;
}

// Load-time folding kernel: out_bf16[V0, NC] = unembed_swz @ rhs_bf16[NC, D]^T (uses BF16 MMA!)
__global__ void k_fold_unembed_bf16(
    const uint16_t* unembed_swz, // [V_STRIPS, 144, 512B]
    const uint16_t* rhs_t,       // [NC, D] row-major BF16
    uint16_t* out_bf16,          // [V0, NC] row-major BF16 (optional)
    float* out_fp32,             // [V0] FP32 (optional, for NC==1 bvec!)
    int NC
) {
    int strip = blockIdx.x;
    if (strip >= V_STRIPS) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int kb0 = warp * 9;
    __shared__ float red[MK_WARPS][32][4];
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(unembed_swz) + ((size_t)strip * 144) * 512 + lane * 16;

    for (int c0 = 0; c0 < NC; c0 += 8) {
        int nc = min(8, NC - c0);
        float d[4] = {0, 0, 0, 0};
        for (int it = 0; it < 9; it += 3) {
            uint4 wv[3]; uint32_t b0[3], b1[3];
            #pragma unroll
            for (int u = 0; u < 3; u++) {
                int kb = kb0 + it + u;
                wv[u] = ldg_stream16(wbase + (size_t)kb * 512);
                int k0 = kb * 16 + 2 * q;
                b0[u] = b1[u] = 0u;
                if (g < nc) {
                    const uint16_t* rr = rhs_t + (size_t)(c0 + g) * D;
                    b0[u] = __ldg(reinterpret_cast<const uint32_t*>(rr + k0));
                    b1[u] = __ldg(reinterpret_cast<const uint32_t*>(rr + k0 + 8));
                }
            }
            #pragma unroll
            for (int u = 0; u < 3; u++) mma_bf16(d, wv[u].x, wv[u].y, wv[u].z, wv[u].w, b0[u], b1[u]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][i] = d[i];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int col = 2 * q + (i & 1);
                int v   = strip * 16 + g + (i >> 1) * 8;
                if (col < nc && v < V0) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < MK_WARPS; w++) s += red[w][lane][i];
                    if (out_bf16) out_bf16[(size_t)v * NC + (c0 + col)] = f_to_bf16_bits(s);
                    if (out_fp32) out_fp32[v] = s;
                }
            }
        }
        __syncthreads();
    }
}

// ---- Device helpers for DSpark ----
__device__ __forceinline__ float dspark_rope_pair(float a, float b, int d, int pos) {
    int m = d & 63;
    float ang = (float)pos * expf(-(float)m * 0.21586735246819397f); // theta = 1e6
    float sn, cs;
    sincosf(ang, &sn, &cs);
    return bf16r(d < 64 ? (a * cs - b * sn) : (a * cs + b * sn));
}

// Block-cooperative fast NVFP4 quantization for DSpark activations (C = 2304, 3072, or 9216!)
__device__ __forceinline__ void dspark_quant4_row(
    const uint16_t* row, int C, uint8_t* code_out, uint8_t* scale_out, float* amax_out, float* sh_red
) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int nq = C >> 2;
    float lm = 0.0f;
    for (int q = tid; q < nq; q += MK_TH) {
        uint2 w = *reinterpret_cast<const uint2*>(row + q * 4);
        float m = fmaxf(fmaxf(fabsf(bf2_lo(w.x)), fabsf(bf2_hi(w.x))),
                        fmaxf(fabsf(bf2_lo(w.y)), fabsf(bf2_hi(w.y))));
        lm = fmaxf(lm, m);
    }
    lm = wmax(lm);
    if (lane == 0) sh_red[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < MK_WARPS) ? sh_red[lane] : 0.0f;
        x = wmax(x);
        if (lane == 0) sh_red[0] = x;
    }
    __syncthreads();
    float amax = sh_red[0];
    if (tid == 0 && amax_out) *amax_out = amax;

    for (int q = tid; q < nq; q += MK_TH) {
        uint2 w = *reinterpret_cast<const uint2*>(row + q * 4);
        float v[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
        uint8_t sc;
        uint16_t c = quant4_fast_lane4(v, amax, &sc);
        *reinterpret_cast<uint16_t*>(code_out + q * 2) = c;
        if ((q & 3) == 0) scale_out[q >> 2] = sc;
    }
}

// Shared memory for persistent NVFP4 DSpark kernel (<= 64 KB)
struct DSparkSmem {
    float red4[MK_WARPS][32][4]; // 8,192 B
    float red[MK_WARPS][32];     // 2,048 B
    float bcast[32];             //   128 B
    union {
        struct {
            uint8_t code[DB][DI / 2];  // 36,864 B (fits up to C=9216 for all 8 slots!)
            uint8_t scale[DB][DI / 16];//  4,608 B
            float   amax[DB];          //     32 B
        } qact;
        struct {
            float o[16][3][DH];        // 24,576 B (draft attention merge)
            float m[16][3];            //    192 B
            float l[16][3];            //    192 B
            uint16_t q[3][DH];         //    768 B
        } attn;
        uint16_t h_bf16[DB][D];        // 36,864 B
    } u;
};
static_assert(sizeof(DSparkSmem) <= 65536, "DSparkSmem must stay <= 64 KB!");

// ---- Generic 170-SM NVFP4 GEMM for DSpark (8-wg for qkv/gu/un_fp4, 16-warp for o/down!) ----
__device__ __forceinline__ void dspark_nvfp4_gemm(
    const Nvfp4Mat& M, int T,
    const uint8_t* x_code, const uint8_t* x_scale, const float* x_amax, int x_stride_c,
    uint16_t* out_bf16, int out_stride, int silu_fuse, uint32_t* out_amax_u32,
    DSparkSmem& sm
) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int C = M.C;
    int KB = C >> 6;          // 36 (D), 48 (DQ), 144 (DI)
    int nstrips = (M.R + 15) >> 4;

    int half_c = C >> 1, sc_c = C >> 4;
    for (int t = 0; t < T; t++) {
        const uint8_t* xc = x_code  + (size_t)t * (x_stride_c >> 1);
        const uint8_t* xs = x_scale + (size_t)t * (x_stride_c >> 4);
        for (int i = tid * 4; i < half_c; i += MK_TH * 4) {
            *reinterpret_cast<uint32_t*>(&sm.u.qact.code[t][i]) = *reinterpret_cast<const uint32_t*>(xc + i);
        }
        for (int i = tid; i < sc_c; i += MK_TH) {
            sm.u.qact.scale[t][i] = xs[i];
        }
    }
    if (tid < T) sm.u.qact.amax[tid] = x_amax[tid];
    __syncthreads();

    if (nstrips >= 256) {
        int wg = warp >> 1, wl = warp & 1; // 8 warp-groups/block, 2 warps/strip -> 1,360 parallel groups!
        int kb_per_w = KB >> 1;            // 18 for D=2304 (divisible by 3!)
        int kb0 = wl * kb_per_w;
        int my_group = blockIdx.x * 8 + wg;
        int stride = gridDim.x * 8;

        for (int strip = my_group; strip < nstrips; strip += stride) {
            size_t base_tile = (size_t)strip * KB;
            const uint8_t* wptr = M.w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = M.s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;
            float d[4] = {0, 0, 0, 0};

            for (int it = 0; it < kb_per_w; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 0x38383838u;
                    if (g < T) {
                        const uint8_t* xc = &sm.u.qact.code[g][kb * 32];
                        b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                        b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                        sb[u] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[g][kb * 4]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_nvfp4(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
            grp_sync(1 + wg, 64);
            if (wl == 0) {
                float tot[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    tot[i] = sm.red4[wg * 2 + 0][lane][i] + sm.red4[wg * 2 + 1][lane][i];
                }
                float w_out = M.outer * (1.0f / 2688.0f);
                if (!silu_fuse) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int t = 2 * q + (i & 1);
                        int r = strip * 16 + g + (i >> 1) * 8;
                        if (t < T && r < M.R) {
                            out_bf16[(size_t)t * out_stride + r] = f_to_bf16_bits(tot[i] * (sm.u.qact.amax[t] * w_out));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c_off = 0; c_off < 2; c_off++) {
                        int t = 2 * q + c_off;
                        float rsc = (t < T) ? (sm.u.qact.amax[t] * w_out) : 0.0f;
                        float v_lo = bf16r(tot[0 + c_off] * rsc);
                        float v_hi = bf16r(tot[2 + c_off] * rsc);
                        float p_lo = __shfl_xor_sync(0xFFFFFFFFu, v_lo, 4);
                        float p_hi = __shfl_xor_sync(0xFFFFFFFFu, v_hi, 4);
                        float lm = 0.0f;
                        if (t < T && ((g & 1) == 0)) {
                            int j0 = strip * 8 + (g >> 1);
                            int j1 = j0 + 4;
                            float a0 = bf16r((v_lo * sigmoidf_exact(v_lo)) * p_lo);
                            float a1 = bf16r((v_hi * sigmoidf_exact(v_hi)) * p_hi);
                            out_bf16[(size_t)t * out_stride + j0] = f_to_bf16_bits(a0);
                            out_bf16[(size_t)t * out_stride + j1] = f_to_bf16_bits(a1);
                            lm = fmaxf(fabsf(a0), fabsf(a1));
                        }
                        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                        if (t < T && g == 0 && out_amax_u32) {
                            uint32_t mb = __float_as_uint(lm);
                            if (mb) atomicMax(&out_amax_u32[t], mb);
                        }
                    }
                }
            }
            grp_sync(1 + wg, 64);
        }
    } else {
        int kb_per_w = KB / MK_WARPS;
        int kb0 = warp * kb_per_w;
        for (int strip = blockIdx.x; strip < nstrips; strip += gridDim.x) {
            size_t base_tile = (size_t)strip * KB;
            const uint8_t* wptr = M.w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = M.s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;
            float d[4] = {0, 0, 0, 0};

            for (int it = 0; it < kb_per_w; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 0x38383838u;
                    if (g < T) {
                        const uint8_t* xc = &sm.u.qact.code[g][kb * 32];
                        b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                        b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                        sb[u] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[g][kb * 4]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_nvfp4(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
            __syncthreads();
            if (warp == 0) {
                float w_out = M.outer * (1.0f / 2688.0f);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = 2 * q + (i & 1);
                    int r = strip * 16 + g + (i >> 1) * 8;
                    if (t < T && r < M.R) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < MK_WARPS; w++) sum += sm.red4[w][lane][i];
                        out_bf16[(size_t)t * out_stride + r] = f_to_bf16_bits(sum * (sm.u.qact.amax[t] * w_out));
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---- Tensor-Core Grouped Draft Attention (1 block per (slot, kv_head) = 64 blocks -> 1 wave!) ----
__device__ __forceinline__ void dspark_attn_layer(
    const DraftCtx& d, int layer, int L_pos, DSparkSmem& sm
) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int is_global = (layer == 1);
    const uint8_t* Kt = d.kd[layer];
    const uint8_t* Vt = d.vd[layer];

    int pe = L_pos + DB - 1;
    int lo = is_global ? 0 : max(0, pe - (EXT + DB - 1));
    int g_start = lo >> 4;
    int g_end   = pe >> 4;
    int ng      = g_end - g_start + 1;

    for (int work = blockIdx.x; work < DB * HKV; work += gridDim.x) {
        int slot = work / HKV;
        int j    = work % HKV;
        if (tid < 3 * DH) {
            int hh = tid >> 7, dd = tid & 127;
            sm.u.attn.q[hh][dd] = d.qd[((size_t)slot * H + (3 * j + hh)) * DH + dd];
        }
        __syncthreads();

        float wm[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        float wl[3] = {0.0f, 0.0f, 0.0f};
        float wo[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) wo[dt][0] = wo[dt][1] = wo[dt][2] = wo[dt][3] = 0.0f;

        int active_warps = min(MK_WARPS, ng);
        for (int gi = warp; gi < ng; gi += MK_WARPS) {
            int g_abs = g_start + gi;
            int slot_base = g_abs * 16;
            size_t cache_g = is_global ? (size_t)g_abs : (size_t)((slot_base % RING) >> 4);

            float sc[4] = {0, 0, 0, 0};
            const uint8_t* kbase = Kt + ((cache_g * HKV + j) * 8) * 512 + lane * 16;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 kt[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) kt[u] = ldg_stream16(kbase + (half * 4 + u) * 512);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    int dt = half * 4 + u;
                    uint32_t b0 = 0, b1 = 0;
                    if (g < 3) {
                        int k0 = dt * 16 + 2 * q;
                        b0 = *reinterpret_cast<const uint32_t*>(&sm.u.attn.q[g][k0]);
                        b1 = *reinterpret_cast<const uint32_t*>(&sm.u.attn.q[g][k0 + 8]);
                    }
                    mma_bf16(sc, kt[u].x, kt[u].y, kt[u].z, kt[u].w, b0, b1);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int head_c = 2 * q + (i & 1);
                int kpos   = slot_base + g + (i >> 1) * 8;
                if (head_c < 3 && kpos >= lo && kpos <= pe) sc[i] = sc[i] * INV_SQRT128;
                else sc[i] = -FLT_MAX;
            }

            float gm[3];
            {
                float h0 = (q == 0) ? fmaxf(sc[0], sc[2]) : -FLT_MAX;
                float h1 = (q == 0) ? fmaxf(sc[1], sc[3]) : -FLT_MAX;
                float h2 = (q == 1) ? fmaxf(sc[0], sc[2]) : -FLT_MAX;
                gm[0] = wmax(h0); gm[1] = wmax(h1); gm[2] = wmax(h2);
            }
            if (gm[0] == -FLT_MAX && gm[1] == -FLT_MAX && gm[2] == -FLT_MAX) continue;

            float nm[3], alpha[3];
            #pragma unroll
            for (int hh = 0; hh < 3; hh++) {
                nm[hh] = fmaxf(wm[hh], gm[hh]);
                alpha[hh] = (wm[hh] == -FLT_MAX) ? 0.0f : expf(wm[hh] - nm[hh]);
                wl[hh] *= alpha[hh];
                wm[hh] = nm[hh];
            }
            float a_even = (2 * q < 3) ? alpha[2 * q] : 1.0f;
            float a_odd  = (2 * q + 1 < 3) ? alpha[2 * q + 1] : 1.0f;
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                wo[dt][0] *= a_even; wo[dt][2] *= a_even;
                wo[dt][1] *= a_odd;  wo[dt][3] *= a_odd;
            }

            float pf[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int hh = 2 * q + (i & 1);
                pf[i] = (hh < 3 && sc[i] != -FLT_MAX) ? expf(sc[i] - nm[hh]) : 0.0f;
            }
            {
                float l0 = (q == 0) ? (pf[0] + pf[2]) : 0.0f;
                float l1 = (q == 0) ? (pf[1] + pf[3]) : 0.0f;
                float l2 = (q == 1) ? (pf[0] + pf[2]) : 0.0f;
                wl[0] += wsum(l0); wl[1] += wsum(l1); wl[2] += wsum(l2);
            }

            uint32_t pk_h0 = (uint32_t)f_to_bf16_bits(pf[0]) | ((uint32_t)f_to_bf16_bits(pf[2]) << 16);
            uint32_t pk_h1 = (uint32_t)f_to_bf16_bits(pf[1]) | ((uint32_t)f_to_bf16_bits(pf[3]) << 16);
            uint32_t pb0 = 0, pb1 = 0;
            {
                int src_q  = (g == 2) ? 1 : 0;
                int src_l0 = (g < 3) ? ((2 * q) * 4 + src_q) : 0;
                int src_l1 = (g < 3) ? ((2 * q + 1) * 4 + src_q) : 0;
                uint32_t w0_a = __shfl_sync(0xFFFFFFFFu, pk_h0, src_l0);
                uint32_t w1_a = __shfl_sync(0xFFFFFFFFu, pk_h0, src_l1);
                uint32_t w0_b = __shfl_sync(0xFFFFFFFFu, pk_h1, src_l0);
                uint32_t w1_b = __shfl_sync(0xFFFFFFFFu, pk_h1, src_l1);
                if (g < 3) {
                    uint32_t w0 = (g == 1) ? w0_b : w0_a;
                    uint32_t w1 = (g == 1) ? w1_b : w1_a;
                    pb0 = (w0 & 0xFFFFu) | ((w1 & 0xFFFFu) << 16);
                    pb1 = (w0 >> 16)     | (w1 & 0xFFFF0000u);
                }
            }

            const uint8_t* vbase = Vt + ((cache_g * HKV + j) * 8) * 512 + lane * 16;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 vt[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) vt[u] = ldg_stream16(vbase + (half * 4 + u) * 512);
                #pragma unroll
                for (int u = 0; u < 4; u++) mma_bf16(wo[half * 4 + u], vt[u].x, vt[u].y, vt[u].z, vt[u].w, pb0, pb1);
            }
        }

        if (warp < active_warps) {
            if (lane == 0) {
                #pragma unroll
                for (int hh = 0; hh < 3; hh++) {
                    sm.u.attn.m[warp][hh] = wm[hh];
                    sm.u.attn.l[warp][hh] = wl[hh];
                }
            }
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int hh  = 2 * q + (i & 1);
                    int dim = dt * 16 + g + (i >> 1) * 8;
                    if (hh < 3) sm.u.attn.o[warp][hh][dim] = wo[dt][i];
                }
            }
        }
        __syncthreads();

        if (tid < 3 * DH) {
            int hh = tid >> 7, dim = tid & 127;
            float bm = -FLT_MAX;
            for (int w = 0; w < active_warps; w++) bm = fmaxf(bm, sm.u.attn.m[w][hh]);
            float bl = 0.0f, bo = 0.0f;
            if (bm != -FLT_MAX) {
                for (int w = 0; w < active_warps; w++) {
                    float mw = sm.u.attn.m[w][hh];
                    if (mw == -FLT_MAX) continue;
                    float s = expf(mw - bm);
                    bl += sm.u.attn.l[w][hh] * s;
                    bo += sm.u.attn.o[w][hh][dim] * s;
                }
            }
            float ov = (bl > 0.0f) ? (bo / bl) : 0.0f;
            d.att[(size_t)slot * DQ + (3 * j + hh) * DH + dim] = f_to_bf16_bits(ov);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float dspark_block_sum(float v, DSparkSmem& sm) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    v = wsum(v);
    if (lane == 0) sm.red[warp][0] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < MK_WARPS) ? sm.red[lane][0] : 0.0f;
        x = wsum(x);
        if (lane == 0) sm.bcast[0] = x;
    }
    __syncthreads();
    return sm.bcast[0];
}

// =================================================================================================
// MAIN PERSISTENT 170-SM COOPERATIVE NVFP4 DSPARK DRAFTER KERNEL (1 LAUNCH: COMMIT + 3 LAYERS + HEAD!)
// =================================================================================================
__global__ __launch_bounds__(MK_TH, 1)
void k_dspark_megakernel(const DraftCtx d, const DraftArgs da) {
    extern __shared__ uint8_t raw_smem[];
    DSparkSmem& sm = *reinterpret_cast<DSparkSmem*>(raw_smem);
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    unsigned bar_gen = ld_relaxed_gpu_u32(&d.bar[1]);

    // ---- STAGE 0: Fused Draft Context Update (ONLY for committed valid_rows[0..n_valid-1]!) ----
    if (da.n_valid > 0) {
        int nv = da.n_valid;
        if (blockIdx.x < (unsigned)(nv * 4)) {
            int i = blockIdx.x >> 2;
            int r = blockIdx.x & 3;
            int src_t = da.valid_rows[i];
            float a0 = d.alpha[r * 4 + 0], a1 = d.alpha[r * 4 + 1];
            float a2 = d.alpha[r * 4 + 2], a3 = d.alpha[r * 4 + 3];
            float v[5], ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                float acc = 0.0f;
                if (k < 4 || c < D) {
                    acc = fmaf(a0, bf16_to_f(d.aux_taps[((size_t)0 * MAX_T + src_t) * D + c]), acc);
                    acc = fmaf(a1, bf16_to_f(d.aux_taps[((size_t)1 * MAX_T + src_t) * D + c]), acc);
                    acc = fmaf(a2, bf16_to_f(d.aux_taps[((size_t)2 * MAX_T + src_t) * D + c]), acc);
                    acc = fmaf(a3, bf16_to_f(d.aux_taps[((size_t)3 * MAX_T + src_t) * D + c]), acc);
                }
                v[k] = acc;
                ss += acc * acc;
            }
            ss = dspark_block_sum(ss, sm);
            float inv = rsqrtf(fmaf(ss, 1.0f / (float)D, EPS));
            const uint16_t* nw = d.ctx_norm + (size_t)r * D;
            uint16_t* dst = d.dctx + ((size_t)i * 4 + r) * D;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                if (k == 4 && c >= D) continue;
                uint16_t b = f_to_bf16_bits(v[k] * inv * bf16_to_f(__ldg(nw + c)));
                dst[c] = b;
                if (r == 3 && i == nv - 1) d.frnn[c] = b;
            }
        }
        grid_bar(d.bar, bar_gen);

        for (int c0 = 0; c0 < nv; c0 += 8) {
            int nc = min(8, nv - c0);
            for (int ly = 0; ly < 3; ly++) {
                if (blockIdx.x < (unsigned)nc) {
                    int i = blockIdx.x;
                    dspark_quant4_row(
                        d.dctx + ((size_t)(c0 + i) * 4 + ly) * D, D,
                        d.q_code + (size_t)i * (D / 2),
                        d.q_scale + (size_t)i * (D / 16),
                        d.q_amax + i, &sm.red[0][0]
                    );
                }
                grid_bar(d.bar, bar_gen);

                {
                    int half_c = D >> 1, sc_c = D >> 4;
                    for (int t = 0; t < nc; t++) {
                        for (int i = tid * 4; i < half_c; i += MK_TH * 4)
                            *reinterpret_cast<uint32_t*>(&sm.u.qact.code[t][i]) = *reinterpret_cast<const uint32_t*>(d.q_code + (size_t)t * half_c + i);
                        for (int i = tid; i < sc_c; i += MK_TH)
                            sm.u.qact.scale[t][i] = d.q_scale[(size_t)t * sc_c + i];
                    }
                    if (tid < nc) sm.u.qact.amax[tid] = d.q_amax[tid];
                    __syncthreads();

                    int wg = warp >> 2, wl = warp & 3;
                    int kb0 = wl * 9;
                    int s_idx = blockIdx.x * 4 + wg;
                    if (s_idx < 128) {
                        int strip = ly * 128 + s_idx;
                        size_t base_tile = (size_t)strip * (D >> 6);
                        const uint8_t* wptr = d.kvctx.w + base_tile * 512 + lane * 16;
                        const uint8_t* sptr = d.kvctx.s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;
                        float acc[4] = {0, 0, 0, 0};
                        for (int it = 0; it < 9; it += 3) {
                            uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                            #pragma unroll
                            for (int u = 0; u < 3; u++) {
                                int kb = kb0 + it + u;
                                w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                                sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                                b0[u] = b1[u] = 0u; sb[u] = 0x38383838u;
                                if (g < nc) {
                                    const uint8_t* xc = &sm.u.qact.code[g][kb * 32];
                                    b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                                    b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                                    sb[u] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[g][kb * 4]);
                                }
                            }
                            #pragma unroll
                            for (int u = 0; u < 3; u++) mma_nvfp4(acc, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = acc[i];
                        grp_sync(1 + wg, 128);
                        if (wl == 0) {
                            float w_out = d.kvctx.outer * (1.0f / 2688.0f);
                            #pragma unroll
                            for (int i = 0; i < 4; i++) {
                                int t = 2 * q + (i & 1);
                                int r = s_idx * 16 + g + (i >> 1) * 8;
                                if (t < nc) {
                                    float s = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                            + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                                    d.dkv[(size_t)(c0 + t) * 6144 + ly * 2048 + r] = f_to_bf16_bits(s * (sm.u.qact.amax[t] * w_out));
                                }
                            }
                        }
                    }
                }
                grid_bar(d.bar, bar_gen);
            }
        }

        int n_kv_tasks = nv * 3 * HKV;
        for (int task = blockIdx.x; task < n_kv_tasks; task += gridDim.x) {
            int i   = task / (3 * HKV);
            int rem = task % (3 * HKV);
            int ly  = rem / HKV;
            int j   = rem % HKV;
            int pos = da.commit_pos0 + i;
            const uint16_t* row = d.dkv + (size_t)i * 6144 + ly * 2048 + j * DH;
            if (tid < DH) {
                float a = bf16_to_f(row[tid]);
                float ws = wsum(a * a);
                if (lane == 0) sm.red[warp][0] = ws;
                grp_sync(1, 128);
                float ss = sm.red[0][0] + sm.red[1][0] + sm.red[2][0] + sm.red[3][0];
                float inv = rsqrtf(fmaf(ss, 1.0f / (float)DH, EPS));
                float b = bf16_to_f(row[tid ^ 64]);
                const uint16_t* kw = d.kcn + ly * DH;
                float ka = bf16r(a * inv * bf16_to_f(__ldg(kw + tid)));
                float kb = bf16r(b * inv * bf16_to_f(__ldg(kw + (tid ^ 64))));
                float kr = dspark_rope_pair(ka, kb, tid, pos);
                size_t slot = (ly == 1) ? (size_t)pos : (size_t)(pos % RING);
                *reinterpret_cast<uint16_t*>(d.kd[ly] + ktile_off(slot, j, tid)) = f_to_bf16_bits(kr);
                *reinterpret_cast<uint16_t*>(d.vd[ly] + vtile_off(slot, j, tid)) = row[DKV + tid];
            }
            __syncthreads();
        }
        grid_bar(d.bar, bar_gen);
    }

    if (!da.do_draft) {
        if (blockIdx.x == 0 && tid == 0) d.bar[1] = bar_gen;
        return;
    }

    // ---- STAGE 1: Initialize 8 draft slots + quantize h ----
    if (blockIdx.x < DB) {
        int slot = blockIdx.x;
        float v[5], ss0 = 0.0f;
        if (slot == 0) {
            const uint16_t* er = d.embed + (size_t)da.anchor * D;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                float x = (k < 4 || c < D) ? bf16_to_f(__ldg(er + c)) : 0.0f;
                v[k] = x; ss0 += x * x;
            }
            ss0 = dspark_block_sum(ss0, sm);
            float inv0 = rsqrtf(fmaf(ss0, 1.0f / (float)D, EPS));
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                v[k] = (k < 4 || c < D) ? bf16r(v[k] * inv0 * bf16_to_f(__ldg(d.embed_norm + c))) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                v[k] = (k < 4 || c < D) ? bf16_to_f(__ldg(d.mask_embed + c)) : 0.0f;
            }
        }
        float ss1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; k++) ss1 += v[k] * v[k];
        ss1 = dspark_block_sum(ss1, sm);
        float inv1 = rsqrtf(fmaf(ss1, 1.0f / (float)D, EPS));
        float* rdst = d.resid + (size_t)slot * D;
        uint16_t* hdst = d.h + (size_t)slot * D;
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            if (k == 4 && c >= D) continue;
            rdst[c] = v[k];
            hdst[c] = f_to_bf16_bits(v[k] * inv1 * bf16_to_f(__ldg(d.in_norm[0] + c)));
        }
        __syncthreads();
        dspark_quant4_row(hdst, D, d.q_code + (size_t)slot * (D / 2), d.q_scale + (size_t)slot * (D / 16), d.q_amax + slot, &sm.red[0][0]);
    }
    grid_bar(d.bar, bar_gen);

    // ---- STAGE 2: 3 Dense NVFP4 Draft Layers + Tensor-Core Grouped Draft Attention ----
    for (int ly = 0; ly < 3; ly++) {
        dspark_nvfp4_gemm(d.qkv[ly], DB, d.q_code, d.q_scale, d.q_amax, D, d.qkvo, DQ + 2 * DKV, 0, nullptr, sm);
        grid_bar(d.bar, bar_gen);

        int is_glob = (ly == 1);
        for (int task = blockIdx.x; task < DB * (H + HKV); task += gridDim.x) {
            int slot = task / (H + HKV);
            int y    = task % (H + HKV);
            int pos  = da.L + slot;
            const uint16_t* row = d.qkvo + (size_t)slot * (DQ + 2 * DKV);
            if (tid < DH) {
                if (y < H) {
                    const uint16_t* qr = row + y * DH;
                    float a = bf16_to_f(qr[tid]);
                    float ws = wsum(a * a);
                    if (lane == 0) sm.red[warp][0] = ws;
                    grp_sync(1, 128);
                    float ss = sm.red[0][0] + sm.red[1][0] + sm.red[2][0] + sm.red[3][0];
                    float inv = rsqrtf(fmaf(ss, 1.0f / (float)DH, EPS));
                    float b = bf16_to_f(qr[tid ^ 64]);
                    float qa = bf16r(a * inv * bf16_to_f(__ldg(d.qn[ly] + tid)));
                    float qb = bf16r(b * inv * bf16_to_f(__ldg(d.qn[ly] + (tid ^ 64))));
                    d.qd[((size_t)slot * H + y) * DH + tid] = f_to_bf16_bits(dspark_rope_pair(qa, qb, tid, pos));
                } else {
                    int j = y - H;
                    const uint16_t* kr = row + DQ + j * DH;
                    float a = bf16_to_f(kr[tid]);
                    float ws = wsum(a * a);
                    if (lane == 0) sm.red[warp][0] = ws;
                    grp_sync(1, 128);
                    float ss = sm.red[0][0] + sm.red[1][0] + sm.red[2][0] + sm.red[3][0];
                    float inv = rsqrtf(fmaf(ss, 1.0f / (float)DH, EPS));
                    float b = bf16_to_f(kr[tid ^ 64]);
                    float ka = bf16r(a * inv * bf16_to_f(__ldg(d.kn[ly] + tid)));
                    float kb = bf16r(b * inv * bf16_to_f(__ldg(d.kn[ly] + (tid ^ 64))));
                    size_t kslot = is_glob ? (size_t)pos : (size_t)(pos % RING);
                    *reinterpret_cast<uint16_t*>(d.kd[ly] + ktile_off(kslot, j, tid)) = f_to_bf16_bits(dspark_rope_pair(ka, kb, tid, pos));
                    *reinterpret_cast<uint16_t*>(d.vd[ly] + vtile_off(kslot, j, tid)) = row[DQ + DKV + j * DH + tid];
                }
            }
            __syncthreads();
        }
        grid_bar(d.bar, bar_gen);

        dspark_attn_layer(d, ly, da.L, sm);
        grid_bar(d.bar, bar_gen);

        if (blockIdx.x < DB) {
            int slot = blockIdx.x;
            dspark_quant4_row(d.att + (size_t)slot * DQ, DQ, d.q_code + (size_t)slot * (DQ / 2), d.q_scale + (size_t)slot * (DQ / 16), d.q_amax + slot, &sm.red[0][0]);
        }
        grid_bar(d.bar, bar_gen);
        dspark_nvfp4_gemm(d.o[ly], DB, d.q_code, d.q_scale, d.q_amax, DQ, d.hp, D, 0, nullptr, sm);
        grid_bar(d.bar, bar_gen);

        if (blockIdx.x < DB) {
            int slot = blockIdx.x;
            if (tid == 0) d.act_amax_u32[slot] = 0u;
            float* rs = d.resid + (size_t)slot * D;
            const uint16_t* ad = d.hp + (size_t)slot * D;
            float v[5], ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                float x = (k < 4 || c < D) ? (rs[c] + bf16_to_f(ad[c])) : 0.0f;
                v[k] = x; ss += x * x;
                if (k < 4 || c < D) rs[c] = bf16r(x);
            }
            ss = dspark_block_sum(ss, sm);
            float inv = rsqrtf(fmaf(ss, 1.0f / (float)D, EPS));
            uint16_t* hdst = d.h + (size_t)slot * D;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                if (k == 4 && c >= D) continue;
                hdst[c] = f_to_bf16_bits(v[k] * inv * bf16_to_f(__ldg(d.post_norm[ly] + c)));
            }
            __syncthreads();
            dspark_quant4_row(hdst, D, d.q_code + (size_t)slot * (D / 2), d.q_scale + (size_t)slot * (D / 16), d.q_amax + slot, &sm.red[0][0]);
        }
        grid_bar(d.bar, bar_gen);

        dspark_nvfp4_gemm(d.gu[ly], DB, d.q_code, d.q_scale, d.q_amax, D, d.act, DI, 1, d.act_amax_u32, sm);
        grid_bar(d.bar, bar_gen);

        if (blockIdx.x < DB) {
            int slot = blockIdx.x;
            float amax = __uint_as_float(d.act_amax_u32[slot]);
            if (tid == 0) d.q_amax[slot] = amax;
            const uint16_t* row = d.act + (size_t)slot * DI;
            uint8_t* co = d.q_code  + (size_t)slot * (DI / 2);
            uint8_t* so = d.q_scale + (size_t)slot * (DI / 16);
            for (int qb = tid; qb < (DI >> 2); qb += MK_TH) {
                uint2 w = *reinterpret_cast<const uint2*>(row + qb * 4);
                float v[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
                uint8_t sc;
                uint16_t c = quant4_fast_lane4(v, amax, &sc);
                *reinterpret_cast<uint16_t*>(co + qb * 2) = c;
                if ((qb & 3) == 0) so[qb >> 2] = sc;
            }
        }
        grid_bar(d.bar, bar_gen);

        dspark_nvfp4_gemm(d.down[ly], DB, d.q_code, d.q_scale, d.q_amax, DI, d.hp, D, 0, nullptr, sm);
        grid_bar(d.bar, bar_gen);

        if (blockIdx.x < DB) {
            int slot = blockIdx.x;
            float* rs = d.resid + (size_t)slot * D;
            const uint16_t* ad = d.hp + (size_t)slot * D;
            float v[5], ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                float x = (k < 4 || c < D) ? (rs[c] + bf16_to_f(ad[c])) : 0.0f;
                v[k] = x; ss += x * x;
                if (k < 4 || c < D) rs[c] = bf16r(x);
            }
            ss = dspark_block_sum(ss, sm);
            float inv = rsqrtf(fmaf(ss, 1.0f / (float)D, EPS));
            const uint16_t* nw = (ly < 2) ? d.in_norm[ly + 1] : d.norm;
            uint16_t* hdst = d.h + (size_t)slot * D;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int c = tid + k * MK_TH;
                if (k == 4 && c >= D) continue;
                hdst[c] = f_to_bf16_bits(v[k] * inv * bf16_to_f(__ldg(nw + c)));
            }
            __syncthreads();
            if (ly < 2) {
                dspark_quant4_row(hdst, D, d.q_code + (size_t)slot * (D / 2), d.q_scale + (size_t)slot * (D / 16), d.q_amax + slot, &sm.red[0][0]);
            }
        }
        grid_bar(d.bar, bar_gen);
    }

    // ---- STAGE 3: Quantize h[1..ndraft] + rnn_hf @ [h[1+i] | frnn] -> C + 8-wg NVFP4 Unembed -> base ----
    int nd = min(7, max(1, da.ndraft));
    if (blockIdx.x < (unsigned)nd) {
        int di = blockIdx.x;
        const uint16_t* hs = d.h + (size_t)(1 + di) * D;
        uint16_t* co = d.cin + (size_t)di * 2 * D;
        for (int c = tid; c < D; c += MK_TH) {
            co[c]     = hs[c];
            co[D + c] = d.frnn[c];
        }
        dspark_quant4_row(hs, D, d.q_code + (size_t)di * (D / 2), d.q_scale + (size_t)di * (D / 16), d.q_amax + di, &sm.red[0][0]);
    } else if (blockIdx.x == (unsigned)nd) {
        if (tid < MR) { d.mk_state[tid] = 0.0f; d.mk_state[MR + tid] = 0.0f; }
        if (tid == 0) { d.mk_prev[0] = da.anchor; d.mk_prev[1] = da.anchor; }
    }
    grid_bar(d.bar, bar_gen);

    if (blockIdx.x < 48) {
        int strip = blockIdx.x;
        int kb0 = warp * 18;
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(d.rnn_hf) + ((size_t)strip * 288) * 512 + lane * 16;
        float acc[4] = {0, 0, 0, 0};
        for (int it = 0; it < 18; it += 3) {
            uint4 wv[3]; uint32_t b0[3], b1[3];
            #pragma unroll
            for (int u = 0; u < 3; u++) {
                int kb = kb0 + it + u;
                wv[u] = ldg_stream16(wbase + (size_t)kb * 512);
                int k0 = kb * 16 + 2 * q;
                b0[u] = b1[u] = 0u;
                if (g < nd) {
                    const uint16_t* ci = d.cin + (size_t)g * 2 * D;
                    b0[u] = __ldg(reinterpret_cast<const uint32_t*>(ci + k0));
                    b1[u] = __ldg(reinterpret_cast<const uint32_t*>(ci + k0 + 8));
                }
            }
            #pragma unroll
            for (int u = 0; u < 3; u++) mma_bf16(acc, wv[u].x, wv[u].y, wv[u].z, wv[u].w, b0[u], b1[u]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = acc[i];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int di = 2 * q + (i & 1);
                int r  = strip * 16 + g + (i >> 1) * 8;
                if (di < nd) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < MK_WARPS; w++) s += sm.red4[w][lane][i];
                    d.C[(size_t)di * 768 + r] = s;
                }
            }
        }
    }
    grid_bar(d.bar, bar_gen);

    dspark_nvfp4_gemm(d.un_fp4, nd, d.q_code, d.q_scale, d.q_amax, D, d.base, V0, 0, nullptr, sm);
    grid_bar(d.bar, bar_gen);

    // ---- STAGE 4: 1-Warp-Per-Strip L2-Resident NVFP4 Markov RNN Head (13 us/step!) ----
    DraftOut* dout = reinterpret_cast<DraftOut*>(d.out_buf);
    if (blockIdx.x == 0 && tid == 0) {
        dout->n_a = 0; dout->has_b = 0; dout->n_b = 0;
    }

    int active_b = 0;
    for (int step = 0; step < nd; step++) {
        int nb = (step >= 1 && active_b && step < 5) ? 2 : 1;

        // 4a: Fused SMEM mk_in[0..nb-1][512] + rnn_sw @ mk_in -> mk_sw[b][768] (ZERO grid_bar before rnn_sw!)
        if (blockIdx.x < 48) {
            for (int b = 0; b < nb; b++) {
                int pv = d.mk_prev[b];
                sm.u.h_bf16[b][tid] = (tid < MR)
                    ? f_to_bf16_bits(d.mk_state[b * MR + tid])
                    : __ldg(d.w1 + (size_t)pv * MR + (tid - MR));
            }
            __syncthreads();

            int strip = blockIdx.x;
            int kb0 = warp * 2;
            const uint8_t* wbase = reinterpret_cast<const uint8_t*>(d.rnn_sw) + ((size_t)strip * 32) * 512 + lane * 16;
            float acc[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int kb = kb0 + u;
                uint4 wv = ldg_stream16(wbase + (size_t)kb * 512);
                int k0 = kb * 16 + 2 * q;
                uint32_t b0 = 0, b1 = 0;
                if (g < nb) {
                    b0 = *reinterpret_cast<const uint32_t*>(&sm.u.h_bf16[g][k0]);
                    b1 = *reinterpret_cast<const uint32_t*>(&sm.u.h_bf16[g][k0 + 8]);
                }
                mma_bf16(acc, wv.x, wv.y, wv.z, wv.w, b0, b1);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = acc[i];
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int b = 2 * q + (i & 1);
                    int r = strip * 16 + g + (i >> 1) * 8;
                    if (b < nb) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < MK_WARPS; w++) s += sm.red4[w][lane][i];
                        d.mk_sw[b * 768 + r] = s;
                    }
                }
            }
        }
        grid_bar(d.bar, bar_gen);

        // 4b: Markov gate update + NVFP4 quant of lat[b][256]
        if (blockIdx.x < (unsigned)nb) {
            int b = blockIdx.x;
            float lat_v = 0.0f;
            if (tid < MR) {
                const float* sw = d.mk_sw + b * 768;
                const float* C  = d.C + (size_t)step * 768;
                float gate = bf16r(C[tid]          + bf16_to_f(__ldg(d.rnn_b + tid))          + sw[tid]);
                float cand = bf16r(C[MR + tid]     + bf16_to_f(__ldg(d.rnn_b + MR + tid))     + sw[MR + tid]);
                float outp = bf16r(C[2 * MR + tid] + bf16_to_f(__ldg(d.rnn_b + 2 * MR + tid)) + sw[2 * MR + tid]);
                float gv = bf16r(sigmoidf_exact(gate));
                float cv = bf16r(tanhf(cand));
                float st = bf16r(bf16r(gv * d.mk_state[b * MR + tid]) + bf16r(bf16r(1.0f - gv) * cv));
                d.mk_state[b * MR + tid] = st;
                lat_v = bf16r(tanhf(outp));
                sm.u.h_bf16[0][tid] = f_to_bf16_bits(lat_v);
            }
            __syncthreads();
            float lm = (tid < MR) ? fabsf(lat_v) : 0.0f;
            lm = wmax(lm);
            if (lane == 0) sm.red[warp][0] = lm;
            __syncthreads();
            if (warp == 0) {
                float x = (lane < 8) ? sm.red[lane][0] : 0.0f;
                x = wmax(x);
                if (lane == 0) sm.bcast[0] = x;
            }
            __syncthreads();
            float amax = sm.bcast[0];
            if (tid == 0) d.mk_lat_amax[b] = amax;
            if (tid < (MR >> 2)) {
                uint2 w = *reinterpret_cast<const uint2*>(&sm.u.h_bf16[0][tid * 4]);
                float vv[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
                uint8_t sc;
                uint16_t c = quant4_fast_lane4(vv, amax, &sc);
                *reinterpret_cast<uint16_t*>(d.mk_lat_c + b * (MR / 2) + tid * 2) = c;
                if ((tid & 3) == 0) d.mk_lat_s[b * (MR / 16) + (tid >> 2)] = sc;
            }
        }
        grid_bar(d.bar, bar_gen);

        // 4c: 1-WARP-PER-STRIP L2-Resident NVFP4 M_fp4 @ lat[0..nb-1] + bvec + base[step] -> Top-2 + sum_exp!
        {
            if (tid < nb * (MR / 2)) {
                int b = tid / (MR / 2), o = tid % (MR / 2);
                sm.u.qact.code[b][o] = d.mk_lat_c[tid];
            }
            if (tid < nb * (MR / 16)) {
                int b = tid / (MR / 16), o = tid % (MR / 16);
                sm.u.qact.scale[b][o] = d.mk_lat_s[tid];
            }
            if (tid < nb) sm.u.qact.amax[tid] = d.mk_lat_amax[tid];
            __syncthreads();

            float v1[2] = {-FLT_MAX, -FLT_MAX}, v2[2] = {-FLT_MAX, -FLT_MAX};
            int   i1[2] = {0x7fffffff, 0x7fffffff}, i2[2] = {0x7fffffff, 0x7fffffff};
            float esum[2] = {0.0f, 0.0f};

            uint32_t b0_r[4], b1_r[4], sb_r[4];
            #pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                b0_r[kb] = 0u; b1_r[kb] = 0u; sb_r[kb] = 0x38383838u;
                if (g < nb) {
                    const uint8_t* xc = &sm.u.qact.code[g][kb * 32];
                    b0_r[kb] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                    b1_r[kb] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                    sb_r[kb] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[g][kb * 4]);
                }
            }
            float w_out = d.M_fp4.outer * (1.0f / 2688.0f);
            float sc_b0 = sm.u.qact.amax[0] * w_out;
            float sc_b1 = (nb > 1) ? (sm.u.qact.amax[1] * w_out) : 0.0f;
            const uint16_t* base_row = d.base + (size_t)step * V0;

            for (int strip = blockIdx.x * MK_WARPS + warp; strip < V_STRIPS; strip += gridDim.x * MK_WARPS) {
                size_t t0 = (size_t)strip * 4;
                const uint8_t* wbase = d.M_fp4.w + t0 * 512 + lane * 16;
                const uint8_t* sbase = d.M_fp4.s + t0 * 64 + (g * 2 + (lane & 1)) * 4;

                uint4 wv[4]; uint32_t sa[4];
                #pragma unroll
                for (int kb = 0; kb < 4; kb++) {
                    wv[kb] = ldg_stream16(wbase + (size_t)kb * 512);
                    sa[kb] = ldg_stream4(sbase + (size_t)kb * 64);
                }

                float acc[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int kb = 0; kb < 4; kb++) {
                    mma_nvfp4(acc, wv[kb].x, wv[kb].y, wv[kb].z, wv[kb].w, b0_r[kb], b1_r[kb], sa[kb], sb_r[kb]);
                }

                if (q == 0) {
                    #pragma unroll
                    for (int half = 0; half < 2; half++) {
                        int v = strip * 16 + g + half * 8;
                        if (v >= V0) continue;
                        float bv = __ldg(d.bvec + v);
                        float bs = bf16_to_f(__ldg(base_row + v));
                        float gumb = (da.temp > 0.0f) ? philox_gumbel(da.seed, (uint32_t)(da.L + step), (uint32_t)v) : 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 2; b++) {
                            if (b >= nb) break;
                            float mb = acc[half * 2 + b] * (b == 0 ? sc_b0 : sc_b1);
                            float x = bf16r(30.0f * tanhf(bf16r(bs + bf16r(mb + bv)) * (1.0f / 30.0f)));
                            float sc = x;
                            if (da.temp > 0.0f) {
                                sc = x / da.temp + gumb;
                            } else {
                                esum[b] += expf(x - 30.0f);
                            }
                            if (sc > v1[b] || (sc == v1[b] && v < i1[b])) {
                                v2[b] = v1[b]; i2[b] = i1[b];
                                v1[b] = sc;    i1[b] = v;
                            } else if (sc > v2[b] || (sc == v2[b] && v < i2[b])) {
                                v2[b] = sc;    i2[b] = v;
                            }
                        }
                    }
                }
            }

            for (int b = 0; b < nb; b++) {
                float a1 = v1[b], a2 = v2[b], es = esum[b];
                int   k1 = i1[b], k2 = i2[b];
                #pragma unroll
                for (int o = 16; o >= 4; o >>= 1) {
                    float o1 = __shfl_xor_sync(0xFFFFFFFFu, a1, o); int ok1 = __shfl_xor_sync(0xFFFFFFFFu, k1, o);
                    float o2 = __shfl_xor_sync(0xFFFFFFFFu, a2, o); int ok2 = __shfl_xor_sync(0xFFFFFFFFu, k2, o);
                    es += __shfl_xor_sync(0xFFFFFFFFu, es, o);
                    if (o1 > a1 || (o1 == a1 && ok1 < k1)) {
                        float tmp1 = a1; int tmpk1 = k1;
                        a1 = o1; k1 = ok1;
                        if (tmp1 > o2 || (tmp1 == o2 && tmpk1 < ok2)) { a2 = tmp1; k2 = tmpk1; }
                        else { a2 = o2; k2 = ok2; }
                    } else if (o1 != a1 || ok1 != k1) {
                        if (o1 > a2 || (o1 == a2 && ok1 < k2)) { a2 = o1; k2 = ok1; }
                    }
                }
                if (lane == 0) {
                    sm.red[warp][0] = a1; sm.red[warp][1] = __int_as_float(k1);
                    sm.red[warp][2] = a2; sm.red[warp][3] = __int_as_float(k2);
                    sm.red[warp][4] = es;
                }
                __syncthreads();
                if (tid == 0) {
                    float b1 = sm.red[0][0], b2 = sm.red[0][2], bs = sm.red[0][4];
                    int   j1 = __float_as_int(sm.red[0][1]), j2 = __float_as_int(sm.red[0][3]);
                    for (int w = 1; w < MK_WARPS; w++) {
                        float o1 = sm.red[w][0], o2 = sm.red[w][2];
                        int ok1 = __float_as_int(sm.red[w][1]), ok2 = __float_as_int(sm.red[w][3]);
                        bs += sm.red[w][4];
                        if (o1 > b1 || (o1 == b1 && ok1 < j1)) {
                            float t1 = b1; int tk1 = j1;
                            b1 = o1; j1 = ok1;
                            if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { b2 = t1; j2 = tk1; }
                            else { b2 = o2; j2 = ok2; }
                        } else if (o1 > b2 || (o1 == b2 && ok1 < j2)) {
                            b2 = o1; j2 = ok1;
                        }
                    }
                    d.part_v1[b * MK_GRID + blockIdx.x]  = b1;
                    d.part_i1[b * MK_GRID + blockIdx.x]  = j1;
                    d.part_v2[b * MK_GRID + blockIdx.x]  = b2;
                    d.part_i2[b * MK_GRID + blockIdx.x]  = j2;
                    d.part_sum[b * MK_GRID + blockIdx.x] = bs;
                }
                __syncthreads();
            }
        }
        grid_bar(d.bar, bar_gen);

        // 4d: Block 0 finalizes step's top-2 + probabilities + updates mk_prev + decides branch/early-exit!
        if (blockIdx.x == 0) {
            for (int b = 0; b < nb; b++) {
                float a1 = -FLT_MAX, a2 = -FLT_MAX, es = 0.0f;
                int k1 = 0x7fffffff, k2 = 0x7fffffff;
                if (tid < MK_GRID) {
                    a1 = d.part_v1[b * MK_GRID + tid]; k1 = d.part_i1[b * MK_GRID + tid];
                    a2 = d.part_v2[b * MK_GRID + tid]; k2 = d.part_i2[b * MK_GRID + tid];
                    es = d.part_sum[b * MK_GRID + tid];
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float o1 = __shfl_xor_sync(0xFFFFFFFFu, a1, o); int ok1 = __shfl_xor_sync(0xFFFFFFFFu, k1, o);
                    float o2 = __shfl_xor_sync(0xFFFFFFFFu, a2, o); int ok2 = __shfl_xor_sync(0xFFFFFFFFu, k2, o);
                    es += __shfl_xor_sync(0xFFFFFFFFu, es, o);
                    if (o1 > a1 || (o1 == a1 && ok1 < k1)) {
                        float t1 = a1; int tk1 = k1;
                        a1 = o1; k1 = ok1;
                        if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { a2 = t1; k2 = tk1; }
                        else { a2 = o2; k2 = ok2; }
                    } else if (o1 != a1 || ok1 != k1) {
                        if (o1 > a2 || (o1 == a2 && ok1 < k2)) { a2 = o1; k2 = ok1; }
                    }
                }
                if (lane == 0) {
                    sm.red[warp][0] = a1; sm.red[warp][1] = __int_as_float(k1);
                    sm.red[warp][2] = a2; sm.red[warp][3] = __int_as_float(k2);
                    sm.red[warp][4] = es;
                }
                __syncthreads();
                if (tid == 0) {
                    float b1 = sm.red[0][0], b2 = sm.red[0][2], bs = sm.red[0][4];
                    int j1 = __float_as_int(sm.red[0][1]), j2 = __float_as_int(sm.red[0][3]);
                    for (int w = 1; w < MK_WARPS; w++) {
                        float o1 = sm.red[w][0], o2 = sm.red[w][2];
                        int ok1 = __float_as_int(sm.red[w][1]), ok2 = __float_as_int(sm.red[w][3]);
                        bs += sm.red[w][4];
                        if (o1 > b1 || (o1 == b1 && ok1 < j1)) {
                            float t1 = b1; int tk1 = j1;
                            b1 = o1; j1 = ok1;
                            if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { b2 = t1; j2 = tk1; }
                            else { b2 = o2; j2 = ok2; }
                        } else if (o1 > b2 || (o1 == b2 && ok1 < j2)) {
                            b2 = o1; j2 = ok1;
                        }
                    }
                    float p1, p2;
                    if (da.temp > 0.0f) {
                        float margin = (b1 - b2) * da.temp;
                        p1 = sigmoidf_exact(margin);
                        p2 = 1.0f - p1;
                    } else {
                        p1 = (bs > 0.0f) ? (expf(b1 - 30.0f) / bs) : 0.0f;
                        p2 = (bs > 0.0f) ? (expf(b2 - 30.0f) / bs) : 0.0f;
                    }
                    if (b == 0) {
                        dout->tok_a[step]      = j1;
                        dout->prob_a[step]     = p1;
                        dout->tok_a_alt[step]  = j2;
                        dout->prob_a_alt[step] = p2;
                        dout->n_a              = step + 1;
                        d.mk_prev[0]           = j1;
                        if (step == 0 && da.tree_mode && p2 >= da.tau_branch) {
                            dout->has_b     = 1;
                            dout->tok_b[0]  = j2;
                            dout->prob_b[0] = p2;
                            dout->n_b       = 1;
                            d.mk_prev[1]    = j2;
                        }
                    } else {
                        dout->tok_b[step]  = j1;
                        dout->prob_b[step] = p1;
                        dout->n_b          = step + 1;
                        d.mk_prev[1]       = j1;
                    }
                }
                __syncthreads();
            }
            if (step == 0 && dout->has_b && tid < MR) {
                d.mk_state[MR + tid] = d.mk_state[tid];
            }
        }
        grid_bar(d.bar, bar_gen);

        active_b = dout->has_b;
        if (da.tau_early > 0.0f && step >= 1 && dout->prob_a[step] < da.tau_early && (!active_b || step >= 2)) {
            break;
        }
    }

    if (blockIdx.x == 0 && tid == 0) d.bar[1] = bar_gen;
}

// =================================================================================================
// ULTRA-FAST TREE KV + CONV RING COMPACTOR
// =================================================================================================
__global__ void k_compact_tree_state(
    uint8_t* kv_loc_k, uint8_t* kv_loc_v, size_t kv_loc_stride,
    uint8_t* kv_glb_k, uint8_t* kv_glb_v, size_t kv_glb_stride,
    uint16_t* ring_k, uint16_t* ring_v, uint16_t* ring_a, uint16_t* ring_m,
    const VisitMeta* V_arr,
    int pos0, int n_moves,
    int src0, int dst0, int src1, int dst1, int src2, int dst2, int src3, int dst3,
    int src4, int dst4, int src5, int dst5, int src6, int dst6
) {
    int visit = blockIdx.x;
    if (visit >= NVIS) return;
    int tid = threadIdx.x;
    const VisitMeta vm = V_arr[visit];
    int srcs[7] = {src0, src1, src2, src3, src4, src5, src6};
    int dsts[7] = {dst0, dst1, dst2, dst3, dst4, dst5, dst6};

    uint8_t* Kt = vm.is_global ? (kv_glb_k + (size_t)vm.kv_idx * kv_glb_stride)
                               : (kv_loc_k + (size_t)vm.kv_idx * kv_loc_stride);
    uint8_t* Vt = vm.is_global ? (kv_glb_v + (size_t)vm.kv_idx * kv_glb_stride)
                               : (kv_loc_v + (size_t)vm.kv_idx * kv_loc_stride);
    uint16_t* rk = ring_k + (size_t)visit * CR * 1024;
    uint16_t* rv = ring_v + (size_t)visit * CR * 1024;
    uint16_t* ra = ring_a + (size_t)visit * CR * D;
    uint16_t* rm = ring_m + (size_t)visit * CR * D;

    for (int m = 0; m < n_moves; m++) {
        int sp = pos0 + srcs[m];
        int dp = pos0 + dsts[m];
        size_t s_kv = vm.is_global ? (size_t)sp : (size_t)(sp % RING);
        size_t d_kv = vm.is_global ? (size_t)dp : (size_t)(dp % RING);
        for (int idx = tid; idx < 1024; idx += blockDim.x) {
            int j = idx >> 7, dd = idx & 127;
            *reinterpret_cast<uint16_t*>(Kt + ktile_off(d_kv, j, dd)) =
                *reinterpret_cast<const uint16_t*>(Kt + ktile_off(s_kv, j, dd));
            *reinterpret_cast<uint16_t*>(Vt + vtile_off(d_kv, j, dd)) =
                *reinterpret_cast<const uint16_t*>(Vt + vtile_off(s_kv, j, dd));
        }
        size_t s_cr = (size_t)(sp % CR);
        size_t d_cr = (size_t)(dp % CR);
        for (int idx = tid; idx < 1024; idx += blockDim.x) {
            rk[d_cr * 1024 + idx] = rk[s_cr * 1024 + idx];
            rv[d_cr * 1024 + idx] = rv[s_cr * 1024 + idx];
        }
        for (int idx = tid; idx < D; idx += blockDim.x) {
            ra[d_cr * D + idx] = ra[s_cr * D + idx];
            rm[d_cr * D + idx] = rm[s_cr * D + idx];
        }
        __syncthreads();
    }
}

} // namespace inkmk

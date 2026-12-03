#pragma once
// 170-SM Persistent Cooperative Megakernel for Inkling 2 Mini on RTX 5090 (sm_120a).
// Executes all 48 layer visits (6 prelude + 12x3 looped core with MSGZ + 6 coda) + final norm + output head
// inside ONE persistent cooperative kernel launch with zero host synchronization.
// Supports T = 1..16 rows (linear decode/verify AND arbitrary speculation trees via lag1..3 + anc_mask),
// native SM120 NVFP4 (m16n8k64) & MXFP8 (m16n8k32) experts, BF16 / lossless W12 dense GEMV, and
// both full FP32 head and certified exact two-stage MXFP8->FP32 output head.
#include "common.cuh"
#include "layout.cuh"
#include "mkprof.cuh"
#include "quant.cuh"

namespace inkmk {

struct LayerWeights {
    // Attention projections (BF16 swizzled 512B tiles AND optional lossless W12)
    // qkvr layout: strips [0..410) = x_q (q, r, gate, sink_pad),
    //              strips [410..410+kv_strips) = x_k (k, [dk]),
    //              strips [410+kv_strips..410+2*kv_strips) = x_v (v, [dv])
    const uint16_t* qkvr_bf16;
    const uint16_t* wo_bf16;
    W12Mat qkvr_w12;
    W12Mat wo_w12;
    int kv_strips;      // 64 (local) or 66 (global)
    int qkvr_strips;    // 410 + 2 * kv_strips (538 local, 542 global)

    // Attention small tensors (BF16 / F32)
    const uint16_t* q_scale;      // [24 * 128] bf16
    const uint16_t* r_scale;      // [24 * 16]  bf16
    const uint16_t* rel_proj;     // [16 * 1024] bf16 (row-major [d_rel, dist])
    const uint16_t* k_sconv_w;    // local: [1024 * 4] (oldest..cur); global: static_w [4 * 1024] (cur..oldest)
    const uint16_t* v_sconv_w;
    const uint16_t* attn_sconv_w; // [2304 * 4] bf16
    const uint16_t* mlp_sconv_w;  // [2304 * 4] bf16

    // Norms (BF16)
    const uint16_t* attn_norm[3]; // local: all 3 point to attn_norm; global: q/k/v_input_norm
    const uint16_t* mlp_norm;     // [2304]

    // AttnRes queries (F32, pre-scaled by 1/48 at load!)
    const float* attn_q;          // [1 or 3, 2304] for layer i (nullptr for layer 0)
    const float* mlp_q;           // [2304]

    // Loop core controllers (layers 6..17 only; 4 streams: 0=attn, 1=k, 2=v, 3=mlp)
    const float*    msg_q[4];      // [2304] F32 pre-scaled by 1/48
    const uint16_t* ctl_down_lo[4]; // [64, 2304] swizzled BF16 (4 strips x 144 KB)
    const uint16_t* ctl_down_hi[4]; // [64, 2304] swizzled BF16 (4 strips x 144 KB)
    const uint16_t* ctl_gain[4];    // [2304, 64] swizzled BF16 (144 strips x 4 KB)
    const uint16_t* ctl_forget[4];  // [2304, 64] swizzled BF16 (144 strips x 4 KB)

    // MoE router & experts
    const uint16_t* router_w;     // [128, 2304] swizzled BF16 (8 strips x 144 KB)
    const float*    router_b;     // [128] F32
    const uint8_t*  w13_w;        // swizzled NVFP4 or MXFP8
    const uint8_t*  w13_s;        // swizzled scales
    const float*    w13_scale;    // [128] F32 pre-multiplied amax[e] / (1536 * den) (NVFP4 only)
    const uint8_t*  w2_w;
    const uint8_t*  w2_s;
    const float*    w2_scale;     // [128] F32 pre-multiplied amax[e] / (1536 * den) (NVFP4 only)
    int is_global;
    int is_fp8;
};

struct ExpertTask {
    int exp;
    int ncols;
    int col_idx[8]; // token*8 + slot
};

// Complete GPU context passed by value/pointer to the persistent megakernel
struct EngineCtx {
    LayerWeights L[NL];
    VisitMeta    V[NVIS];

    const uint16_t* embed;       // [V_PAD, D] row-major BF16
    const uint16_t* embed_norm;  // [D] BF16
    const float*    output_q;    // [D] F32 pre-scaled by 1/48
    const uint16_t* final_norm;  // [D] BF16
    const uint16_t* unembed;     // [V_STRIPS * (D/16) * 256] swizzled BF16 (for exact scoring)
    HeadSketch      head_sk;     // certified MXFP8 sketch for exact two-stage head

    // KV caches (BF16 16x16 tiled): 40 local (RING=1152 slots), 8 global (max_ctx slots)
    uint8_t* kv_loc_k;           // [40 * (RING/16) * HKV * 8 * 512]
    uint8_t* kv_loc_v;
    uint8_t* kv_glb_k;           // [8  * (max_ctx/16) * HKV * 8 * 512]
    uint8_t* kv_glb_v;
    size_t   kv_loc_stride;      // bytes per local visit
    size_t   kv_glb_stride;      // bytes per global visit
    int      max_ctx;

    // Conv history rings (ALL BF16! 48 visits x CR=40 slots)
    uint16_t* ring_k;            // [48 * CR * 1024]
    uint16_t* ring_v;            // [48 * CR * 1024]
    uint16_t* ring_a;            // [48 * CR * 2304]
    uint16_t* ring_m;            // [48 * CR * 2304]

    // Persistent activation scratch (FP32 residual stack fits 100% in L2 and matches vLLM/PyTorch exact!)
    float*    stack;             // [6 * MAX_T * D] fp32 (slots 0..5 = 884 KB, L2 resident!)
    float*    prelude_dest;      // [MAX_T * D] fp32
    uint16_t* prelude_dest_bf16; // [MAX_T * D] bf16 (pre-computed unit_rms(prelude_dest)!)
    float*    mix_fp32;          // [3 * MAX_T * D] fp32 (pass 1-2 unnormalized AttnRes mix)
    uint16_t* ctl_dest_bf16;     // [3 * MAX_T * D] bf16 (pre-computed unit_rms(mix_fp32)!)
    float*    msg_fp32;          // [NCORE * 4 * MAX_T * D] fp32 (hoisted MSGZ per core layer!)
    float*    h_msg_fp32;        // [NCORE * 4 * MAX_T * 64] fp32 (hoisted down_hi @ pm!)
    float*    ctl_h_part;        // [3 * 4 * 9 * MAX_T * 16] fp32 (108-SM K-split partials of down_lo!)
    float*    ctl_x_fp32;        // [3 * MAX_T * D] fp32 (144-SM blended x before rmsnorm!)
    float*    ctl_ss_part;       // [3 * MAX_T * (D/16)] fp32 (144 strip sum-of-squares partials!)
    uint16_t* ctl_h;             // [3 * MAX_T * 64] bf16 (controller rank-64 latent)
    uint16_t* x_in;              // [3 * MAX_T * D] bf16 (sublayer normalized inputs)
    uint16_t* proj;              // [MAX_T * QKVR_PAD] bf16
    uint16_t* q_clip;            // [MAX_T * H * DH] bf16
    uint16_t* rel_bias;          // [MAX_T * H * EXT] bf16
    float*    attn_part_o;       // [MAX_T * H * 8 * DH] fp32 (split-KV partial outputs, up to 8 splits)
    float*    attn_part_ml;      // [MAX_T * H * 8 * 2]  fp32 (split-KV partial max & sum_exp)
    uint16_t* att_y;             // [MAX_T * H * DH] bf16
    uint16_t* attn_raw;          // [MAX_T * D] bf16
    uint16_t* attn_out;          // [MAX_T * D] bf16

    // MoE scratch
    float*      rlog;            // [MAX_T * NE] fp32
    float*      rlog_part;       // [8 * 16 * MAX_T * 16] fp32 (128-SM router K-split partials!)
    int*        route_ids;       // [MAX_T * TOPK]
    float*      route_gamma;     // [MAX_T * TOPK]
    ExpertTask* tasks;           // [MAX_TASKS]
    int*        ntasks;          // [1]
    uint8_t*    xq_code;         // [MAX_T * D] u8 (NVFP4 uses D/2, MXFP8 uses D)
    uint8_t*    xq_scale;        // [MAX_T * (D/16)] u8
    float*      xq_amax;         // [MAX_T] fp32
    uint16_t*   gu_a;            // [MAX_T * TOPK * I2] bf16 (SwiGLU output a, fused in W13!)
    uint32_t*   a_amax_u32;      // [MAX_T * TOPK] atomicMax of positive float bits!
    uint8_t*    aq_code;         // [MAX_T * TOPK * I2] u8
    uint8_t*    aq_scale;        // [MAX_T * TOPK * (I2/16)] u8
    uint16_t*   down;            // [MAX_T * TOPK * D] bf16
    uint16_t*   moe_comb;        // [MAX_T * D] bf16 (sum of 8 experts ONCE per token!)

    // DSpark target taps (4 taps x MAX_T x D bf16)
    uint16_t* aux_taps;          // [4 * MAX_T * D] bf16

    // Output head & sampling scratch
    float*    logits_buf;        // [MAX_T * V0] fp32 (used for full head & two-stage approx logits)
    float*    head_part_v;       // [MAX_T * MK_GRID] fp32 (greedy & sample partial winners)
    int*      head_part_i;       // [MAX_T * MK_GRID] int
    float*    head_samp_v;       // [MAX_T * MK_GRID] fp32
    int*      head_samp_i;       // [MAX_T * MK_GRID] int
    float*    head_hnorm;        // [MAX_T * 2] fp32 ({||h~||, ||h - h~|| + eps})
    float*    head_thr;          // [MAX_T * 2] fp32 ({greedy_thr, sample_thr})
    int*      head_cand;         // [4096] candidate strip indices
    int*      head_ncand;        // [1] candidate strip count (if > 4096 -> fallback full head!)
    int*      out_greedy;        // [MAX_T]
    int*      out_sample;        // [MAX_T]

    // Cooperative barrier & profiling
    unsigned* bar;               // [4] zeroed before launch (or monotonically bumped!)
    uint64_t* prof;              // [PROF_NUM]
    float*    trace_buf;         // optional debug trace [NVIS * 4 * D] fp32
};

// Step descriptor passed in constant/global memory
struct StepDesc {
    StepRow rows[MAX_T];
    int T;
    int head_mode;     // 0 = none, 1 = full FP32 logits, 2 = exact two-stage (greedy + sample)
    int use_w12;       // 1 = lossless 12-bit BF16 for qkvr & wo, 0 = plain BF16 tiles
    int write_logits;  // 1 = copy fp32 logits out
    int trace_on;      // 1 = dump per-visit trace for token 0
};

// Shared memory layout (<= 60 KB total — comfortably under RTX 5090's 100 KB SMEM!)
struct MkSmem {
    float red4[MK_WARPS][32][4]; // 8,192 B: GEMV warp-group K-split reduction
    float red[MK_WARPS][32];     // 2,048 B: block reductions (up to 32 scalars)
    float bcast[64];             //   256 B
    union {
        uint16_t x_bf16[8][3072]; // 49,152 B: up to 8 rows staged for dense/o_proj GEMV
        struct {
            uint8_t code[MAX_T][D];     // 36,864 B: staged NVFP4 (D/2) or MXFP8 (D) activations
            uint8_t scale[MAX_T][144];  //  2,304 B
            float   amax[MAX_T];        //     64 B
        } qact;
        struct {
            float sel[4][NE];     // 4-way parallel Top-8 routing inside block 0 (2 KB)
            float sg[4][TOPK];
            int   id[4][TOPK];
            uint32_t mask[NE];
            uint32_t slot_hi[NE]; // 16 tokens x 4 bits = 64 bits split across 2 u32
            uint32_t slot_lo[NE];
            int wsum_s[4];
        } rt;
        struct {
            float s_max[3];
            float s_sum[3];
            float q_reg[3][DH];   // 1,536 B
            float o_acc[3][DH];   // 1,536 B
        } at;
    } u;
};

static_assert(sizeof(MkSmem) <= 65536, "MkSmem must stay <= 64 KB on RTX 5090!");

// ---- Block-wide multi-scalar reduction (up to 32 floats) ----
template <int NV>
__device__ __forceinline__ void block_sum_n(float v[NV], MkSmem& sm) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        float s = wsum(v[k]);
        if (lane == 0) sm.red[warp][k] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < NV) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < MK_WARPS; w++) tot += sm.red[w][lane];
        sm.bcast[lane] = tot;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < NV; k++) v[k] = sm.bcast[k];
    __syncthreads();
}

// ---- Exact AttnRes depth mix inside one block (512 threads over D=2304 -> 4 or 5 elements/thread) ----
// Sources: src_fp32[0..NS-1] (nullable last entry) + optional last_add_bf16 added to source NS-1.
// If norm_w[q] != nullptr: writes bf16(rmsnorm(mixed, norm_w[q])) to out_bf16[q]
// Else: writes fp32 mixed to out_fp32[q] AND (if out_bf16[q] != nullptr) writes bf16(unit_rms(mixed)) to out_bf16[q]!
template <int NS, int NQ>
__device__ __forceinline__ void block_attn_res(
    const float* const src_fp32[NS],      // completed FP32 residual blocks (src_fp32[NS-1] may be nullptr!)
    const uint16_t* last_add_bf16,        // optional addend to src_fp32[NS-1] in fp32 (for attn_out)
    const float* const queries[NQ],       // F32 [D], pre-scaled by 1/48
    const uint16_t* const norm_w[NQ],     // BF16 [D] or nullptr -> fp32 output (+ optional unit_rms bf16!)
    uint16_t* const out_bf16[NQ],
    float* const out_fp32[NQ],
    MkSmem& sm
) {
    int tid = threadIdx.x;
    float sv[NS][5];
    float red[NS + NQ * NS];
    #pragma unroll
    for (int i = 0; i < NS + NQ * NS; i++) red[i] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 5; k++) {
        int c = tid + k * MK_TH;
        bool valid = (k < 4) || (c < D);
        #pragma unroll
        for (int s = 0; s < NS; s++) {
            float x = 0.0f;
            if (valid) {
                if (s < NS - 1) {
                    x = src_fp32[s][c];
                } else {
                    if (src_fp32[s]) x = src_fp32[s][c];
                    if (last_add_bf16) x = x + bf16_to_f(last_add_bf16[c]);
                }
            }
            sv[s][k] = x;
            red[s] += x * x;
        }
        #pragma unroll
        for (int q = 0; q < NQ; q++) {
            float qval = valid ? __ldg(queries[q] + c) : 0.0f;
            #pragma unroll
            for (int s = 0; s < NS; s++) {
                red[NS + q * NS + s] += sv[s][k] * qval;
            }
        }
    }

    block_sum_n<NS + NQ * NS>(red, sm);

    float inv_s[NS];
    #pragma unroll
    for (int s = 0; s < NS; s++) {
        inv_s[s] = rsqrtf(fmaf(red[s], 1.0f / (float)D, EPS));
    }

    float mixed[NQ][5];
    float m_ss[NQ];
    bool need_norm = false;
    #pragma unroll
    for (int q = 0; q < NQ; q++) {
        if (norm_w[q] || out_bf16[q]) need_norm = true;
        m_ss[q] = 0.0f;
        float lg[NS], mx = -FLT_MAX;
        #pragma unroll
        for (int s = 0; s < NS; s++) {
            lg[s] = red[NS + q * NS + s] * inv_s[s];
            mx = fmaxf(mx, lg[s]);
        }
        float p[NS], den = 0.0f;
        #pragma unroll
        for (int s = 0; s < NS; s++) {
            p[s] = expf(lg[s] - mx);
            den += p[s];
        }
        float inv_den = 1.0f / den;
        float coef[NS];
        #pragma unroll
        for (int s = 0; s < NS; s++) coef[s] = (p[s] * inv_s[s]);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            float acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < NS; s++) acc = fmaf(coef[s], sv[s][k], acc);
            float mv = acc * inv_den;
            mixed[q][k] = mv;
            m_ss[q] += mv * mv;
        }
    }

    if (need_norm) {
        block_sum_n<NQ>(m_ss, sm);
    }

    #pragma unroll
    for (int q = 0; q < NQ; q++) {
        float inv_m = (norm_w[q] || out_bf16[q]) ? rsqrtf(fmaf(m_ss[q], 1.0f / (float)D, EPS)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            if (k == 4 && c >= D) continue;
            if (norm_w[q]) {
                float nw = bf16_to_f(__ldg(norm_w[q] + c));
                out_bf16[q][c] = f_to_bf16_bits(mixed[q][k] * inv_m * nw);
            } else {
                if (out_fp32[q]) out_fp32[q][c] = mixed[q][k];
                if (out_bf16[q]) out_bf16[q][c] = f_to_bf16_bits(mixed[q][k] * inv_m);
            }
        }
    }
}

// ---- Helper: read a static/dynamic sconv lag element (supports linear AND tree batches!) ----
__device__ __forceinline__ float read_conv_lag(
    const StepRow& rw, int lag, // lag = 1, 2, 3
    const uint16_t* batch_buf, int batch_stride, int batch_off,
    const uint16_t* ring_buf, int C, int ch
) {
    int src = (lag == 1) ? rw.lag1 : (lag == 2 ? rw.lag2 : rw.lag3);
    if (src >= 0) {
        return bf16_to_f(batch_buf[(size_t)src * batch_stride + batch_off + ch]);
    }
    int rpos = -(src + 1);
    if (rpos < 0 || src == -999999) return 0.0f;
    return bf16_to_f(ring_buf[(size_t)(rpos % CR) * C + ch]);
}

// ---- Stage A: BF16 / W12 Streaming Dense GEMV (16-warp K-split per 16-row strip, 1..16 rows!) ----
// Distributes strips [0..nstrips) across all 170 persistent blocks.
// Uses sm.u.x_bf16 for T<=8 (zero global re-reads of activations!), direct __ldg for T>8.
// Exact same accumulation order for BF16 and W12 (0 bit differences!).
// ---- Stage A: 1-Wave Warp-Balanced QKVR GEMV (4 warp-groups/block = 680 groups >= 542 strips!) ----
// 4 warps/strip over D=2304 -> EXACTLY 9 W12 units/warp (36 BF16 tiles/warp), ZERO tail wave, ZERO warp imbalance!
// Double-buffered W12 & 3-ahead BF16 prefetch + compile-time TB specialization (TB=1, 8, 16)!
template <bool USE_W12, int TB>
__device__ __forceinline__ void phase_dense_gemv_3in(
    const uint16_t* W_bf16, const W12Mat& W12,
    int T_rt,
    const uint16_t* x0, const uint16_t* x1, const uint16_t* x2,
    int s1, int s2, int total_strips,
    int v_pad_shift_strip,
    uint16_t* out_bf16, int out_stride,
    MkSmem& sm
) {
    constexpr int NCG = (TB > 8) ? 2 : 1;
    const int T = (TB == 1) ? 1 : T_rt;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int wg = warp >> 2; // 0..3 (4 warp-groups/block -> 680 parallel strips!)
    int wl = warp & 3;  // 0..3 (4 warps K-split -> 9 W12 units or 36 BF16 tiles/warp!)
    constexpr int KB = D >> 4; // 144
    constexpr int U  = D >> 6; // 36

    // Stage x0 in SMEM only for TB == 8 (T in 2..8) when all 3 inputs share x0!
    // At TB == 1, x0 is 4.6 KB -> 100% L1 hit via __ldg with ZERO SMEM copy & ZERO __syncthreads()!
    const bool stage_x = (TB == 8 && x0 == x1 && x1 == x2);
    if (stage_x) {
        int tot_u32 = (T * D) >> 1;
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x0);
        for (int i = tid; i < tot_u32; i += MK_TH) {
            int t = (i * 2) / D;
            int c = (i * 2) % D;
            *reinterpret_cast<uint32_t*>(&sm.u.x_bf16[t][c]) = __ldg(x32 + i);
        }
        __syncthreads();
    }

    int my_group = blockIdx.x * 4 + wg;
    int group_stride = gridDim.x * 4;

    for (int strip = my_group; strip < total_strips; strip += group_stride) {
        const uint16_t* xb = (strip < s1) ? x0 : ((strip < s2) ? x1 : x2);
        int r0 = strip * 16;

        float d[NCG][4];
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;

        if constexpr (USE_W12) {
            uint32_t e0_lo = (uint32_t)__ldg(W12.e0_base + r0 + g);
            uint32_t e0_hi = (uint32_t)__ldg(W12.e0_base + r0 + g + 8);
            uint32_t base_lo = (e0_lo << 7) | (e0_lo << 23);
            uint32_t base_hi = (e0_hi << 7) | (e0_hi << 23);
            int u0 = wl * 9;
            // Software-pipelined 2-unit prefetch!
            int su0 = strip * U + u0;
            const uint8_t* up0 = W12.data + (size_t)su0 * 1536 + lane * 16;
            uint4 c0  = ldg_stream16(up0);
            uint4 c1  = ldg_stream16(up0 + 512);
            uint4 nw  = ldg_stream16(up0 + 1024);
            uint32_t hdr = __ldg(W12.hdr + su0);

            #pragma unroll 1
            for (int ui = 0; ui < 9; ui++) {
                int u = u0 + ui;
                uint4 c0_n, c1_n, nw_n;
                uint32_t hdr_n = 0;
                if (ui + 1 < 9) {
                    int su_n = strip * U + u + 1;
                    const uint8_t* up_n = W12.data + (size_t)su_n * 1536 + lane * 16;
                    c0_n  = ldg_stream16(up_n);
                    c1_n  = ldg_stream16(up_n + 512);
                    nw_n  = ldg_stream16(up_n + 1024);
                    hdr_n = __ldg(W12.hdr + su_n);
                }

                uint4 tiles[4];
                tiles[0] = w12_decode_tile(make_uint2(c0.x, c0.y), nw.x, base_lo, base_hi);
                tiles[1] = w12_decode_tile(make_uint2(c0.z, c0.w), nw.y, base_lo, base_hi);
                tiles[2] = w12_decode_tile(make_uint2(c1.x, c1.y), nw.z, base_lo, base_hi);
                tiles[3] = w12_decode_tile(make_uint2(c1.z, c1.w), nw.w, base_lo, base_hi);
                w12_patch_escapes(tiles, hdr, W12.esc, lane);

                #pragma unroll
                for (int kt = 0; kt < 4; kt++) {
                    int k0 = (u * 4 + kt) * 16 + 2 * q;
                    if constexpr (TB == 1) {
                        uint32_t b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xb + k0)) : 0u;
                        uint32_t b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xb + k0 + 8)) : 0u;
                        mma_bf16(d[0], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                    } else {
                        #pragma unroll
                        for (int cg = 0; cg < NCG; cg++) {
                            int t = cg * 8 + g;
                            uint32_t b0 = 0, b1 = 0;
                            if (t < T) {
                                if (stage_x) {
                                    b0 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0]);
                                    b1 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0 + 8]);
                                } else {
                                    b0 = __ldg(reinterpret_cast<const uint32_t*>(xb + (size_t)t * D + k0));
                                    b1 = __ldg(reinterpret_cast<const uint32_t*>(xb + (size_t)t * D + k0 + 8));
                                }
                            }
                            mma_bf16(d[cg], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                        }
                    }
                }
                c0 = c0_n; c1 = c1_n; nw = nw_n; hdr = hdr_n;
            }
        } else {
            const uint8_t* wbase = reinterpret_cast<const uint8_t*>(W_bf16) + ((size_t)strip * KB) * 512 + lane * 16;
            int kb0 = wl * 36;
            for (int it = 0; it < 36; it += 3) {
                uint4 tiles[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) tiles[u] = ldg_stream16(wbase + (size_t)(kb0 + it + u) * 512);
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int k0 = (kb0 + it + u) * 16 + 2 * q;
                    if constexpr (TB == 1) {
                        uint32_t b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xb + k0)) : 0u;
                        uint32_t b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xb + k0 + 8)) : 0u;
                        mma_bf16(d[0], tiles[u].x, tiles[u].y, tiles[u].z, tiles[u].w, b0, b1);
                    } else {
                        #pragma unroll
                        for (int cg = 0; cg < NCG; cg++) {
                            int t = cg * 8 + g;
                            uint32_t b0 = 0, b1 = 0;
                            if (t < T) {
                                if (stage_x) {
                                    b0 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0]);
                                    b1 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0 + 8]);
                                } else {
                                    b0 = __ldg(reinterpret_cast<const uint32_t*>(xb + (size_t)t * D + k0));
                                    b1 = __ldg(reinterpret_cast<const uint32_t*>(xb + (size_t)t * D + k0 + 8));
                                }
                            }
                            mma_bf16(d[cg], tiles[u].x, tiles[u].y, tiles[u].z, tiles[u].w, b0, b1);
                        }
                    }
                }
            }
        }

        // Reduce across the 4 warps of this warp-group using named barrier (zero full-block sync!)
        int out_r0 = (v_pad_shift_strip > 0 && strip >= v_pad_shift_strip) ? (r0 + 32) : r0;
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
            grp_sync(1 + wg, 128);
            if (wl == 0) {
                if constexpr (TB == 1) {
                    if (q == 0) {
                        float s0 = sm.red4[wg * 4 + 0][lane][0] + sm.red4[wg * 4 + 1][lane][0]
                                 + sm.red4[wg * 4 + 2][lane][0] + sm.red4[wg * 4 + 3][lane][0];
                        float s1 = sm.red4[wg * 4 + 0][lane][2] + sm.red4[wg * 4 + 1][lane][2]
                                 + sm.red4[wg * 4 + 2][lane][2] + sm.red4[wg * 4 + 3][lane][2];
                        int r_lo = out_r0 + g;
                        int r_hi = r_lo + 8;
                        if (r_lo < out_stride) out_bf16[r_lo] = f_to_bf16_bits(s0);
                        if (r_hi < out_stride) out_bf16[r_hi] = f_to_bf16_bits(s1);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int t = cg * 8 + 2 * q + (i & 1);
                        int row = out_r0 + g + (i >> 1) * 8;
                        if (t < T && row < out_stride) {
                            float sum = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                      + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                            out_bf16[(size_t)t * out_stride + row] = f_to_bf16_bits(sum);
                        }
                    }
                }
            }
            if constexpr (NCG > 1) grp_sync(1 + wg, 128);
        }
    }
}

// ---- Stage B: Fused O-Proj GEMV (BF16 or SWAR Double-Buffered W12) + attn_sconv -> attn_out! ----
// TB == 1 fast path: zero SMEM staging, zero sh_raw, zero 2nd __syncthreads()!
template <bool USE_W12, int TB>
__device__ __forceinline__ void phase_oproj_fused_sconv(
    const uint16_t* W_bf16, const W12Mat& W12,
    const uint16_t* att_y, const uint16_t* attn_sconv_w,
    uint16_t* ring_a, uint16_t* attn_out,
    const StepDesc& sd, MkSmem& sm
) {
    constexpr int NCG = (TB > 8) ? 2 : 1;
    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    constexpr int C = H * DH; // 3072
    constexpr int KB = C >> 4; // 192
    constexpr int U  = C >> 6; // 48
    constexpr int nstrips = D >> 4; // 144

    // Only blocks 0..143 have work (144 < 170)! Skip SMEM staging on idle blocks & at TB == 1!
    if (blockIdx.x >= (unsigned)nstrips) return;

    const bool stage_x = (TB == 8);
    if (stage_x) {
        int tot_u32 = (T * C) >> 1;
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(att_y);
        for (int i = tid; i < tot_u32; i += MK_TH) {
            int t = (i * 2) / C;
            int c = (i * 2) % C;
            *reinterpret_cast<uint32_t*>(&sm.u.x_bf16[t][c]) = __ldg(x32 + i);
        }
        __syncthreads();
    }

    int strip = blockIdx.x;
    int r0 = strip * 16;
    int u0 = warp * 3;

    float d[NCG][4];
    #pragma unroll
    for (int cg = 0; cg < NCG; cg++) d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;

    if constexpr (USE_W12) {
        uint32_t e0_lo = (uint32_t)__ldg(W12.e0_base + r0 + g);
        uint32_t e0_hi = (uint32_t)__ldg(W12.e0_base + r0 + g + 8);
        uint32_t base_lo = (e0_lo << 7) | (e0_lo << 23);
        uint32_t base_hi = (e0_hi << 7) | (e0_hi << 23);
        // Double-buffered 3 W12 units per warp!
        int su0 = strip * U + u0;
        const uint8_t* up0 = W12.data + (size_t)su0 * 1536 + lane * 16;
        uint4 c0 = ldg_stream16(up0);
        uint4 c1 = ldg_stream16(up0 + 512);
        uint4 nw = ldg_stream16(up0 + 1024);
        uint32_t hdr = __ldg(W12.hdr + su0);

        #pragma unroll
        for (int ui = 0; ui < 3; ui++) {
            int u = u0 + ui;
            uint4 c0_n, c1_n, nw_n;
            uint32_t hdr_n = 0;
            if (ui + 1 < 3) {
                int su_n = strip * U + u + 1;
                const uint8_t* up_n = W12.data + (size_t)su_n * 1536 + lane * 16;
                c0_n = ldg_stream16(up_n);
                c1_n = ldg_stream16(up_n + 512);
                nw_n = ldg_stream16(up_n + 1024);
                hdr_n = __ldg(W12.hdr + su_n);
            }
            uint4 tiles[4];
            tiles[0] = w12_decode_tile(make_uint2(c0.x, c0.y), nw.x, base_lo, base_hi);
            tiles[1] = w12_decode_tile(make_uint2(c0.z, c0.w), nw.y, base_lo, base_hi);
            tiles[2] = w12_decode_tile(make_uint2(c1.x, c1.y), nw.z, base_lo, base_hi);
            tiles[3] = w12_decode_tile(make_uint2(c1.z, c1.w), nw.w, base_lo, base_hi);
            w12_patch_escapes(tiles, hdr, W12.esc, lane);

            #pragma unroll
            for (int kt = 0; kt < 4; kt++) {
                int k0 = (u * 4 + kt) * 16 + 2 * q;
                if constexpr (TB == 1) {
                    uint32_t b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(att_y + k0)) : 0u;
                    uint32_t b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(att_y + k0 + 8)) : 0u;
                    mma_bf16(d[0], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                } else {
                    #pragma unroll
                    for (int cg = 0; cg < NCG; cg++) {
                        int t = cg * 8 + g;
                        uint32_t b0 = 0, b1 = 0;
                        if (t < T) {
                            if (stage_x) {
                                b0 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0]);
                                b1 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0 + 8]);
                            } else {
                                b0 = __ldg(reinterpret_cast<const uint32_t*>(att_y + (size_t)t * C + k0));
                                b1 = __ldg(reinterpret_cast<const uint32_t*>(att_y + (size_t)t * C + k0 + 8));
                            }
                        }
                        mma_bf16(d[cg], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                    }
                }
            }
            c0 = c0_n; c1 = c1_n; nw = nw_n; hdr = hdr_n;
        }
    } else {
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(W_bf16) + ((size_t)strip * KB) * 512 + lane * 16;
        int kb0 = warp * 12;
        #pragma unroll
        for (int it = 0; it < 12; it += 4) {
            uint4 tiles[4];
            #pragma unroll
            for (int kt = 0; kt < 4; kt++) tiles[kt] = ldg_stream16(wbase + (size_t)(kb0 + it + kt) * 512);
            #pragma unroll
            for (int kt = 0; kt < 4; kt++) {
                int k0 = (kb0 + it + kt) * 16 + 2 * q;
                if constexpr (TB == 1) {
                    uint32_t b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(att_y + k0)) : 0u;
                    uint32_t b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(att_y + k0 + 8)) : 0u;
                    mma_bf16(d[0], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                } else {
                    #pragma unroll
                    for (int cg = 0; cg < NCG; cg++) {
                        int t = cg * 8 + g;
                        uint32_t b0 = 0, b1 = 0;
                        if (t < T) {
                            if (stage_x) {
                                b0 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0]);
                                b1 = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0 + 8]);
                            } else {
                                b0 = __ldg(reinterpret_cast<const uint32_t*>(att_y + (size_t)t * C + k0));
                                b1 = __ldg(reinterpret_cast<const uint32_t*>(att_y + (size_t)t * C + k0 + 8));
                            }
                        }
                        mma_bf16(d[cg], tiles[kt].x, tiles[kt].y, tiles[kt].z, tiles[kt].w, b0, b1);
                    }
                }
            }
        }
    }

    if constexpr (TB == 1) {
        // Ultra-fast TB == 1 epilogue: 1 __syncthreads(), warp 0 q==0 computes fused sconv directly in registers!
        sm.red4[warp][lane][0] = d[0][0];
        sm.red4[warp][lane][2] = d[0][2];
        __syncthreads();
        if (warp == 0 && q == 0) {
            const StepRow& rw = sd.rows[0];
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int ch = r0 + g + half * 8;
                int idx = half * 2;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < MK_WARPS; w++) sum += sm.red4[w][lane][idx];
                uint16_t raw_b = f_to_bf16_bits(sum);
                float x0 = bf16_to_f(raw_b);
                float x3 = (rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag3 + 1)) % CR) * D + ch]);
                float x2 = (rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag2 + 1)) % CR) * D + ch]);
                float x1 = (rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag1 + 1)) % CR) * D + ch]);
                float w0 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 0));
                float w1 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 1));
                float w2 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 2));
                float w3 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 3));
                float acc = 0.0f;
                acc = fmaf(w0, x3, acc);
                acc = fmaf(w1, x2, acc);
                acc = fmaf(w2, x1, acc);
                acc = fmaf(w3, x0, acc);
                attn_out[ch] = f_to_bf16_bits((acc + x0) * INV_SQRT5);
                ring_a[(size_t)(rw.kv_slot % CR) * D + ch] = raw_b;
            }
        }
    } else {
        uint16_t* sh_raw = reinterpret_cast<uint16_t*>(sm.bcast); // reuse sm.bcast [256 B]? Wait: MAX_T*16*2 = 512 B!
        // Use sm.u.at area or stack-safe small static smem only for TB > 1
        __shared__ uint16_t sh_raw_m[TB][16];
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = cg * 8 + 2 * q + (i & 1);
                    int r_local = g + (i >> 1) * 8;
                    if (t >= T) continue;
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < MK_WARPS; w++) sum += sm.red4[w][lane][i];
                    sh_raw_m[t][r_local] = f_to_bf16_bits(sum);
                }
            }
            __syncthreads();
        }
        if (warp == 0 && lane < 16) {
            int ch = r0 + lane;
            float w0 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 0));
            float w1 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 1));
            float w2 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 2));
            float w3 = bf16_to_f(__ldg(attn_sconv_w + ch * 4 + 3));
            for (int t = 0; t < T; t++) {
                const StepRow& rw = sd.rows[t];
                float x3 = (rw.lag3 >= 0) ? bf16_to_f(sh_raw_m[rw.lag3][lane])
                         : ((rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag3 + 1)) % CR) * D + ch]));
                float x2 = (rw.lag2 >= 0) ? bf16_to_f(sh_raw_m[rw.lag2][lane])
                         : ((rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag2 + 1)) % CR) * D + ch]));
                float x1 = (rw.lag1 >= 0) ? bf16_to_f(sh_raw_m[rw.lag1][lane])
                         : ((rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring_a[(size_t)((-(rw.lag1 + 1)) % CR) * D + ch]));
                float x0 = bf16_to_f(sh_raw_m[t][lane]);
                float acc = 0.0f;
                acc = fmaf(w0, x3, acc);
                acc = fmaf(w1, x2, acc);
                acc = fmaf(w2, x1, acc);
                acc = fmaf(w3, x0, acc);
                attn_out[(size_t)t * D + ch] = f_to_bf16_bits((acc + x0) * INV_SQRT5);
            }
            for (int t = 0; t < T; t++) {
                ring_a[(size_t)(sd.rows[t].kv_slot % CR) * D + ch] = sh_raw_m[t][lane];
            }
        }
        (void)sh_raw;
    }
}

// ---- Stage C: Attention Prep (Q/R L2 clip + rel bias + K/V sconv + K clip + V norm + tiled KV write) ----
// Distributed across blocks by (t, kv_h) for K/V + (t, q_h) for Q/R/bias!
template <int TB>
__device__ __forceinline__ void phase_attn_prep_v(
    const EngineCtx& ctx, int visit, const LayerWeights& L, const VisitMeta& vm, const StepDesc& sd, MkSmem& sm
) {
    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int is_global = vm.is_global;
    uint8_t* Kt = is_global ? (ctx.kv_glb_k + (size_t)vm.kv_idx * ctx.kv_glb_stride)
                            : (ctx.kv_loc_k + (size_t)vm.kv_idx * ctx.kv_loc_stride);
    uint8_t* Vt = is_global ? (ctx.kv_glb_v + (size_t)vm.kv_idx * ctx.kv_glb_stride)
                            : (ctx.kv_loc_v + (size_t)vm.kv_idx * ctx.kv_loc_stride);
    uint16_t* ring_k = ctx.ring_k + (size_t)visit * CR * 1024;
    uint16_t* ring_v = ctx.ring_v + (size_t)visit * CR * 1024;

    // Part 1: Q/R L2-clip + rel_bias [T * H] tasks (24 tasks at T=1, 192 at T=8)
    // Part 2: K/V sconv + K clip + V norm + KV write [HKV] tasks (each handles ALL T rows of 1 KV head so ring write is race-free!)
    int n_qr = T * H;
    int total_tasks = n_qr + HKV;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        if (task < n_qr) {
            int t = task / H;
            int h = task % H;
            const StepRow& rw = sd.rows[t];
            const uint16_t* pj = ctx.proj + (size_t)t * QKVR_PAD;
            float tau = (is_global && rw.pos >= 8192)
                ? (1.0f + 0.1f * logf((float)(rw.pos + 1) * (1.0f / 8192.0f)))
                : 1.0f;

            // Warp 0: Q L2 clip (128 dims -> 4 dims per lane!)
            if (warp == 0) {
                float qv[4], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int d = lane + i * 32;
                    float x = bf16_to_f(pj[R_Q + h * DH + d]) * bf16_to_f(__ldg(L.q_scale + h * DH + d));
                    qv[i] = x;
                    ss += x * x;
                }
                ss = wsum(ss);
                float n = (ss > 0.0f) ? (ss * rsqrtf(ss)) : 0.0f;
                float sc = fminf(QK_CLIP / (n + EPS), 1.0f);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int d = lane + i * 32;
                    float qc = qv[i] * sc;
                    if (is_global) qc = bf16r(qc) * tau;
                    ctx.q_clip[((size_t)t * H + h) * DH + d] = f_to_bf16_bits(qc);
                }
            }

            // Warp 1 (lanes 0..15): R L2 clip (16 dims) -> broadcast rc[16] into sm.bcast[0..15]
            if (warp == 1) {
                float rv = 0.0f;
                if (lane < DR) {
                    rv = bf16_to_f(pj[R_R + h * DR + lane]) * bf16_to_f(__ldg(L.r_scale + h * DR + lane));
                }
                float ss = wsum(rv * rv);
                float n = (ss > 0.0f) ? (ss * rsqrtf(ss)) : 0.0f;
                float sc = fminf(REL_CLIP / (n + EPS), 1.0f);
                if (lane < DR) {
                    float rc = rv * sc;
                    if (is_global) rc = bf16r(rc) * tau;
                    sm.bcast[lane] = bf16r(rc);
                }
            }
            __syncthreads();

            // All 512 threads compute rel_bias[t, h, 0..max_dist) (skips unread distances > rw.pos!)
            uint16_t* bdst = ctx.rel_bias + ((size_t)t * H + h) * EXT;
            int max_dist = min(EXT, rw.pos + 1);
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                int dist = tid + k * MK_TH;
                if (dist >= max_dist) continue;
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < DR; d++) {
                    acc = fmaf(sm.bcast[d], bf16_to_f(__ldg(L.rel_proj + d * EXT + dist)), acc);
                }
                bdst[dist] = f_to_bf16_bits(acc);
            }
            __syncthreads();
        } else {
            // K/V sconv + K clip + V norm + tiled KV write for KV head j across ALL T rows!
            int j = task - n_qr;
            // Warps 0..3 handle K (4 warps x 32 = 128 dims -> 1 thread per dim!); Warps 4..7 handle V (128 dims!)
            if (warp < 8) {
                int is_v = (warp >= 4);
                int d = (warp & 3) * 32 + lane; // 0..127
                int ch = j * DH + d;
                int proj_off = is_v ? R_V : R_K;
                int dyn_off  = is_v ? R_DV : R_DK;
                uint16_t* ring = is_v ? ring_v : ring_k;
                const uint16_t* sw = is_v ? L.v_sconv_w : L.k_sconv_w;

                float sw0, sw1, sw2, sw3;
                if (!is_global) {
                    sw0 = bf16_to_f(__ldg(sw + ch * 4 + 0)); // lag 3 (oldest)
                    sw1 = bf16_to_f(__ldg(sw + ch * 4 + 1)); // lag 2
                    sw2 = bf16_to_f(__ldg(sw + ch * 4 + 2)); // lag 1
                    sw3 = bf16_to_f(__ldg(sw + ch * 4 + 3)); // lag 0 (cur)
                } else {
                    sw0 = bf16_to_f(__ldg(sw + 0 * 1024 + ch)); // lag 0 (cur)
                    sw1 = bf16_to_f(__ldg(sw + 1 * 1024 + ch)); // lag 1
                    sw2 = bf16_to_f(__ldg(sw + 2 * 1024 + ch)); // lag 2
                    sw3 = bf16_to_f(__ldg(sw + 3 * 1024 + ch)); // lag 3 (oldest)
                }

                // Store raw projections for all T rows in registers before updating ring!
                uint16_t raw_t[TB];
                for (int t = 0; t < T; t++) {
                    raw_t[t] = ctx.proj[(size_t)t * QKVR_PAD + proj_off + ch];
                }

                for (int t = 0; t < T; t++) {
                    const StepRow& rw = sd.rows[t];
                    float x0 = bf16_to_f(raw_t[t]);
                    float x1 = (rw.lag1 >= 0) ? bf16_to_f(raw_t[rw.lag1])
                             : ((rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring[(size_t)((-(rw.lag1 + 1)) % CR) * 1024 + ch]));
                    float x2 = (rw.lag2 >= 0) ? bf16_to_f(raw_t[rw.lag2])
                             : ((rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring[(size_t)((-(rw.lag2 + 1)) % CR) * 1024 + ch]));
                    float x3 = (rw.lag3 >= 0) ? bf16_to_f(raw_t[rw.lag3])
                             : ((rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring[(size_t)((-(rw.lag3 + 1)) % CR) * 1024 + ch]));

                    float y;
                    if (!is_global) {
                        float acc = 0.0f;
                        acc = fmaf(sw0, x3, acc);
                        acc = fmaf(sw1, x2, acc);
                        acc = fmaf(sw2, x1, acc);
                        acc = fmaf(sw3, x0, acc);
                        y = bf16r((acc + x0) * INV_SQRT5);
                    } else {
                        const uint16_t* dp = ctx.proj + (size_t)t * QKVR_PAD + dyn_off + j * 4;
                        float t0 = sw0 + bf16_to_f(dp[0]);
                        float t1 = sw1 + bf16_to_f(dp[1]);
                        float t2 = sw2 + bf16_to_f(dp[2]);
                        float t3 = sw3 + bf16_to_f(dp[3]);
                        float acc = t0 * x0;
                        acc = fmaf(t1, x1, acc);
                        acc = fmaf(t2, x2, acc);
                        acc = fmaf(t3, x3, acc);
                        y = bf16r((acc + x0) * (1.0f / 3.0f));
                    }

                    // Reduce y^2 across the 4 warps (128 dims) using named barrier (1 for K, 2 for V)!
                    float ws = wsum(y * y);
                    if (lane == 0) sm.red[warp][0] = ws;
                    grp_sync(is_v ? 2 : 1, 128);
                    float ss = sm.red[is_v ? 4 : 0][0] + sm.red[is_v ? 5 : 1][0]
                             + sm.red[is_v ? 6 : 2][0] + sm.red[is_v ? 7 : 3][0];
                    grp_sync(is_v ? 2 : 1, 128);

                    uint16_t val_bf16;
                    if (!is_v) {
                        float n = (ss > 0.0f) ? (ss * rsqrtf(ss)) : 0.0f;
                        float sc = fminf(QK_CLIP / (n + EPS), 1.0f);
                        val_bf16 = f_to_bf16_bits(y * sc);
                        size_t slot = is_global ? (size_t)rw.kv_slot : (size_t)(rw.kv_slot % RING);
                        *reinterpret_cast<uint16_t*>(Kt + ktile_off(slot, j, d)) = val_bf16;
                    } else {
                        float inv = rsqrtf(fmaf(ss, 1.0f / (float)DH, EPS));
                        val_bf16 = f_to_bf16_bits(y * inv);
                        size_t slot = is_global ? (size_t)rw.kv_slot : (size_t)(rw.kv_slot % RING);
                        *reinterpret_cast<uint16_t*>(Vt + vtile_off(slot, j, d)) = val_bf16;
                    }
                }
                // Update conv history ring after all T rows have read their lags
                for (int t = 0; t < T; t++) {
                    ring[(size_t)(sd.rows[t].kv_slot % CR) * 1024 + ch] = raw_t[t];
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage D: Tensor-Core Split-KV Attention (Scores + Online Softmax + PV + Sink + Gate!) ----
// Supports arbitrary context length, local sliding window (1024), AND tree speculation masks!
// Part 1: 8 splits per (t, kv_h) -> 64 blocks at T=1, 512 at T=8 (saturates RTX 5090 SMs cleanly!).
//         Each block processes key groups of 16 keys using BF16 mma_bf16 for BOTH QK^T and PV!
// Part 2: Merge splits + apply sigmoid(gate) * sigmoid(lse - sink) -> att_y!
__device__ __forceinline__ void phase_attn_split_kv(
    const EngineCtx& ctx, const VisitMeta& vm, const StepDesc& sd, MkSmem& sm, unsigned& bar_gen
) {
    int T = sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int is_global = vm.is_global;
    const uint8_t* Kt = is_global ? (ctx.kv_glb_k + (size_t)vm.kv_idx * ctx.kv_glb_stride)
                                  : (ctx.kv_loc_k + (size_t)vm.kv_idx * ctx.kv_loc_stride);
    const uint8_t* Vt = is_global ? (ctx.kv_glb_v + (size_t)vm.kv_idx * ctx.kv_glb_stride)
                                  : (ctx.kv_loc_v + (size_t)vm.kv_idx * ctx.kv_loc_stride);

    // Compute representative ng to pick split count dynamically (T-invariant for bit-exact batching!):
    // Local attention (EXT=1024, ng<=65) and global attention up to ctx=1024 (ng<=64) use nsplits=1
    // (0 extra grid_bar, 0 attn_part round-trip). Above ctx=1024, fixed 64-group (1024-tok) splits keep
    // exact bit-identical reduction order across ALL T=1..16 (and even across the ctx=1024 boundary!).
    int lo0   = is_global ? 0 : max(0, sd.rows[0].pos - EXT + 1);
    int ng_est = ((sd.rows[0].ctx_before + T - 1) >> 4) - (lo0 >> 4) + 1;
    int nsplits = (!is_global || ng_est <= 64) ? 1 : min(8, (ng_est + 63) >> 6);
    int n_work = T * HKV * nsplits;

    float* sh_o = reinterpret_cast<float*>(sm.u.x_bf16); // [16][3][128] = 24,576 B
    float* sh_m = sh_o + 16 * 3 * DH;                  // [16][3] = 192 B
    float* sh_l = sh_m + 16 * 3;                       // [16][3] = 192 B

    for (int work = blockIdx.x; work < n_work; work += gridDim.x) {
        int split = work % nsplits;
        int tj    = work / nsplits;
        int t     = tj / HKV;
        int j     = tj % HKV;
        const StepRow& rw = sd.rows[t];
        int p = rw.pos;
        int ctx0 = rw.ctx_before;
        int lo_pos = is_global ? 0 : max(0, p - EXT + 1);
        int g_start = lo_pos >> 4;
        int g_end   = (ctx0 + T - 1) >> 4;
        int ng      = g_end - g_start + 1;

        uint16_t* sh_q = reinterpret_cast<uint16_t*>(sh_l + 16 * 3); // [3][128] = 768 B
        if (tid < 3 * DH) {
            int hh = tid >> 7, dd = tid & 127;
            sh_q[tid] = ctx.q_clip[((size_t)t * H + (3 * j + hh)) * DH + dd];
        }
        __syncthreads();

        // Fixed 64-group splits up to ctx=8192 guarantee T-invariant bit-identical softmax reduction!
        int per_sp = (nsplits == 1) ? ng : ((ng <= 512) ? 64 : ((ng + nsplits - 1) / nsplits));
        int gi0 = split * per_sp;
        int gi1 = min(ng, gi0 + per_sp);
        int my_ng = max(0, gi1 - gi0);
        int active_warps = min(MK_WARPS, my_ng);

        float wm[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        float wl[3] = {0.0f, 0.0f, 0.0f};
        float wo[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) wo[dt][0] = wo[dt][1] = wo[dt][2] = wo[dt][3] = 0.0f;

        const uint16_t* bias0 = ctx.rel_bias + ((size_t)t * H + (3 * j + 0)) * EXT;
        const uint16_t* bias1 = ctx.rel_bias + ((size_t)t * H + (3 * j + 1)) * EXT;
        const uint16_t* bias2 = ctx.rel_bias + ((size_t)t * H + (3 * j + 2)) * EXT;

        for (int gi = gi0 + warp; gi < gi1; gi += MK_WARPS) {
            int g_abs = g_start + gi;
            int slot_base = g_abs * 16;
            size_t cache_g = is_global ? (size_t)g_abs : (size_t)((slot_base % RING) >> 4);

            // 1. QK^T via 8 BF16 MMAs (4-ahead prefetch!)
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
                        b0 = *reinterpret_cast<const uint32_t*>(&sh_q[g * DH + k0]);
                        b1 = *reinterpret_cast<const uint32_t*>(&sh_q[g * DH + k0 + 8]);
                    }
                    mma_bf16(sc, kt[u].x, kt[u].y, kt[u].z, kt[u].w, b0, b1);
                }
            }

            // Apply visibility mask + scale + relative bias!
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int head_c = 2 * q + (i & 1);
                int kpos   = slot_base + g + (i >> 1) * 8;
                bool vis = false;
                int dist = 0;
                if (head_c < 3) {
                    if (kpos < ctx0) {
                        dist = p - kpos;
                        vis = (dist >= 0) && (is_global || dist < EXT);
                    } else if (kpos < ctx0 + T) {
                        int bidx = kpos - ctx0;
                        if ((rw.anc_mask >> bidx) & 1u) {
                            dist = p - sd.rows[bidx].pos;
                            vis = (dist >= 0) && (is_global || dist < EXT);
                        }
                    }
                }
                if (vis) {
                    float bval = 0.0f;
                    if (dist < EXT) {
                        const uint16_t* bp = (head_c == 0) ? bias0 : ((head_c == 1) ? bias1 : bias2);
                        bval = bf16_to_f(__ldg(bp + dist));
                    }
                    sc[i] = sc[i] * INV_SQRT128 + bval;
                } else {
                    sc[i] = -FLT_MAX;
                }
            }

            float gm[3];
            {
                float h0 = (q == 0) ? fmaxf(sc[0], sc[2]) : -FLT_MAX;
                float h1 = (q == 0) ? fmaxf(sc[1], sc[3]) : -FLT_MAX;
                float h2 = (q == 1) ? fmaxf(sc[0], sc[2]) : -FLT_MAX;
                gm[0] = wmax(h0);
                gm[1] = wmax(h1);
                gm[2] = wmax(h2);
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
                wl[0] += wsum(l0);
                wl[1] += wsum(l1);
                wl[2] += wsum(l2);
            }

            uint16_t p0_lo = f_to_bf16_bits(pf[0]), p0_hi = f_to_bf16_bits(pf[2]);
            uint16_t p1_lo = f_to_bf16_bits(pf[1]), p1_hi = f_to_bf16_bits(pf[3]);
            uint32_t pk_h0 = (uint32_t)p0_lo | ((uint32_t)p0_hi << 16);
            uint32_t pk_h1 = (uint32_t)p1_lo | ((uint32_t)p1_hi << 16);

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

            // 2. PV via 8 BF16 MMAs (4-ahead prefetch!)
            const uint8_t* vbase = Vt + ((cache_g * HKV + j) * 8) * 512 + lane * 16;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 vt[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) vt[u] = ldg_stream16(vbase + (half * 4 + u) * 512);
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    mma_bf16(wo[half * 4 + u], vt[u].x, vt[u].y, vt[u].z, vt[u].w, pb0, pb1);
                }
            }
        }

        // ONLY active warps write sh_m, sh_l, sh_o!
        if (warp < active_warps) {
            if (lane == 0) {
                #pragma unroll
                for (int hh = 0; hh < 3; hh++) {
                    sh_m[warp * 3 + hh] = wm[hh];
                    sh_l[warp * 3 + hh] = wl[hh];
                }
            }
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int hh  = 2 * q + (i & 1);
                    int dim = dt * 16 + g + (i >> 1) * 8;
                    if (hh < 3) sh_o[(warp * 3 + hh) * DH + dim] = wo[dt][i];
                }
            }
        }
        __syncthreads();

        // Merge ONLY active_warps!
        if (tid < 3 * DH) {
            int hh  = tid >> 7;
            int dim = tid & 127;
            float bm = -FLT_MAX;
            for (int w = 0; w < active_warps; w++) bm = fmaxf(bm, sh_m[w * 3 + hh]);
            float bl = 0.0f, bo = 0.0f;
            if (bm != -FLT_MAX) {
                for (int w = 0; w < active_warps; w++) {
                    float m_w = sh_m[w * 3 + hh];
                    if (m_w == -FLT_MAX) continue;
                    float s = expf(m_w - bm);
                    bl += sh_l[w * 3 + hh] * s;
                    bo += sh_o[(w * 3 + hh) * DH + dim] * s;
                }
            }
            int h_abs = 3 * j + hh;
            if (nsplits == 1) {
                // Directly finalize sink + gate + write att_y (ZERO extra barrier when nsplits==1!)
                const uint16_t* pj = ctx.proj + (size_t)t * QKVR_PAD;
                float lse = (bl > 0.0f) ? (bm + logf(bl)) : -FLT_MAX;
                float o_val = (bl > 0.0f) ? (bo / bl) : 0.0f;
                float gv = bf16_to_f(pj[R_GATE + h_abs * DH + dim]);
                float sk = bf16_to_f(pj[R_SINK + h_abs]);
                float yv = o_val * sigmoidf_exact(gv) * sigmoidf_exact(lse - sk);
                ctx.att_y[((size_t)t * H + h_abs) * DH + dim] = f_to_bf16_bits(yv);
            } else {
                size_t sp_idx = ((size_t)t * H + h_abs) * 8 + split;
                ctx.attn_part_o[sp_idx * DH + dim] = bo;
                if (dim == 0) {
                    ctx.attn_part_ml[sp_idx * 2 + 0] = bm;
                    ctx.attn_part_ml[sp_idx * 2 + 1] = bl;
                }
            }
        }
        __syncthreads();
    }

    if (nsplits > 1) {
        grid_bar(ctx.bar, bar_gen);
        // Merge the nsplits partials per (t, h) across blocks!
        int n_th = T * H;
        for (int th = blockIdx.x; th < n_th; th += gridDim.x) {
            int t = th / H, h = th % H;
            if (tid < DH) {
                size_t base = ((size_t)t * H + h) * 8;
                float bm = -FLT_MAX;
                for (int s = 0; s < nsplits; s++) bm = fmaxf(bm, ctx.attn_part_ml[(base + s) * 2 + 0]);
                float bl = 0.0f, bo = 0.0f;
                if (bm != -FLT_MAX) {
                    for (int s = 0; s < nsplits; s++) {
                        float m_s = ctx.attn_part_ml[(base + s) * 2 + 0];
                        if (m_s == -FLT_MAX) continue;
                        float sc = expf(m_s - bm);
                        bl += ctx.attn_part_ml[(base + s) * 2 + 1] * sc;
                        bo += ctx.attn_part_o[(base + s) * DH + tid] * sc;
                    }
                }
                const uint16_t* pj = ctx.proj + (size_t)t * QKVR_PAD;
                float lse = (bl > 0.0f) ? (bm + logf(bl)) : -FLT_MAX;
                float o_val = (bl > 0.0f) ? (bo / bl) : 0.0f;
                float gv = bf16_to_f(pj[R_GATE + h * DH + tid]);
                float sk = bf16_to_f(pj[R_SINK + h]);
                float yv = o_val * sigmoidf_exact(gv) * sigmoidf_exact(lse - sk);
                ctx.att_y[((size_t)t * H + h) * DH + tid] = f_to_bf16_bits(yv);
            }
        }
    }
}

// ---- Stage E: Loop Message Hoist (MSGZ) at Start of Pass 1 & Pass 2 ----
// Computes ALL 12 core layers x 4 streams:
//   (1) msg[j][s][t] = mix([bank0, bank1], msg_q[j][s], norm=None)
//   (2) h_msg[j][s][t] = unit_rms(msg) @ ctl_down_hi[j][s].T (FP32 [64])
// Runs ONCE per pass across all 170 SMs in parallel!
__device__ __forceinline__ void phase_msgz_hoist(
    const EngineCtx& ctx, int bank_base, const StepDesc& sd, MkSmem& sm, unsigned& bar_gen
) {
    int T = sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int ncg = (T + 7) >> 3;

    // Step 1: 48 (core_layer j, stream s) x T mixes -> write msg_fp32 AND unit-rms bf16 into sm/temp
    // Wait: we can compute msg_fp32[j][s][t] AND immediately unit-rms + project down_hi[j][s]
    // inside the SAME block if T <= 8! Let's check: 48 (j, s) items across 170 blocks!
    // Each of the 48 blocks handles 1 (j, s) for all T rows:
    //   - Computes msg_fp32[j][s][t] for each t=0..T-1 and stores bf16(unit_rms(msg)) into sm.u.x_bf16[t][D] (for T<=8)!
    //   - Immediately computes the 4 strips (64 rows) of ctl_down_hi[j][s] in 4 warp-groups (4 warps/strip)!
    // ZERO extra grid barrier! ALL 48 core message projections finish in ONE shot (~15 µs total for the WHOLE PASS!!)!
    for (int js = blockIdx.x; js < NCORE * 4; js += gridDim.x) {
        int j = js >> 2;
        int s = js & 3;
        const LayerWeights& L = ctx.L[CORE0 + j];
        const float* mq_arr[1] = { L.msg_q[s] };
        const uint16_t* nw_arr[1] = { nullptr };
        uint16_t* ob_arr[1] = { nullptr };

        for (int t = 0; t < T; t++) {
            const float* srcs[2] = {
                ctx.stack + ((size_t)(bank_base + 0) * MAX_T + t) * D,
                ctx.stack + ((size_t)(bank_base + 1) * MAX_T + t) * D
            };
            float* msg_dst = ctx.msg_fp32 + (((size_t)js * MAX_T) + t) * D;
            float* of_arr[1] = { msg_dst };
            uint16_t* ob_t[1] = { (t < 8) ? &sm.u.x_bf16[t][0] : nullptr };
            block_attn_res<2, 1>(srcs, nullptr, mq_arr, nw_arr, ob_t, of_arr, sm);
            __syncthreads();
        }

        // Now project ctl_down_hi[j][s] [64, 2304] (4 strips x 144 K-tiles) using 4 warp groups of 4 warps!
        // Warp group wg = warp / 4 (0..3 = strip 0..3), wl = warp & 3 (0..3, each handles 36 K-tiles!)
        int wg = warp >> 2;
        int wl = warp & 3;
        int kb0 = wl * 36;
        int kb1 = kb0 + 36;
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(L.ctl_down_hi[s]) + ((size_t)wg * 144) * 512 + lane * 16;

        // First half (rows 0..min(T,8)-1) from sm.u.x_bf16!
        float d[4] = {0, 0, 0, 0};
        for (int kb = kb0; kb < kb1; kb += 3) {
            uint4 w[3];
            uint32_t b0[3], b1[3];
            #pragma unroll
            for (int u = 0; u < 3; u++) {
                w[u] = ldg_stream16(wbase + (size_t)(kb + u) * 512);
                int k0 = (kb + u) * 16 + 2 * q;
                b0[u] = b1[u] = 0;
                if (g < T && g < 8) {
                    b0[u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[g][k0]);
                    b1[u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[g][k0 + 8]);
                }
            }
            #pragma unroll
            for (int u = 0; u < 3; u++) mma_bf16(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
        grp_sync(1 + wg, 128);
        if (wl == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int t = 2 * q + (i & 1);
                int r = wg * 16 + g + (i >> 1) * 8;
                if (t < T && t < 8) {
                    float sum = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                              + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                    ctx.h_msg_fp32[((size_t)js * MAX_T + t) * 64 + r] = sum;
                }
            }
        }
        __syncthreads();

        // Second half if T > 8 (rows 8..T-1): re-stage unit_rms(msg) for t=8..T-1 into sm.u.x_bf16[0..7]!
        if (T > 8) {
            for (int t = 8; t < T; t++) {
                float* msg_dst = ctx.msg_fp32 + (((size_t)js * MAX_T) + t) * D;
                float ss[1] = {0.0f};
                float mv[5];
                #pragma unroll
                for (int k = 0; k < 5; k++) {
                    int c = tid + k * MK_TH;
                    float v = (k < 4 || c < D) ? msg_dst[c] : 0.0f;
                    mv[k] = v;
                    ss[0] += v * v;
                }
                block_sum_n<1>(ss, sm);
                float inv = rsqrtf(fmaf(ss[0], 1.0f / (float)D, EPS));
                #pragma unroll
                for (int k = 0; k < 5; k++) {
                    int c = tid + k * MK_TH;
                    if (k == 4 && c >= D) continue;
                    sm.u.x_bf16[t - 8][c] = f_to_bf16_bits(mv[k] * inv);
                }
                __syncthreads();
            }
            float d2[4] = {0, 0, 0, 0};
            for (int kb = kb0; kb < kb1; kb += 3) {
                uint4 w[3];
                uint32_t b0[3], b1[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    w[u] = ldg_stream16(wbase + (size_t)(kb + u) * 512);
                    int k0 = (kb + u) * 16 + 2 * q;
                    b0[u] = b1[u] = 0;
                    if (8 + g < T) {
                        b0[u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[g][k0]);
                        b1[u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[g][k0 + 8]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) mma_bf16(d2, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u]);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d2[i];
            grp_sync(1 + wg, 128);
            if (wl == 0) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = 8 + 2 * q + (i & 1);
                    int r = wg * 16 + g + (i >> 1) * 8;
                    if (t < T) {
                        float sum = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                  + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                        ctx.h_msg_fp32[((size_t)js * MAX_T + t) * 64 + r] = sum;
                    }
                }
            }
            __syncthreads();
        }
    }
    grid_bar(ctx.bar, bar_gen);
}

// ---- Stage F: 170-SM Parallel Loop Blend (108/36-SM ctl_down_lo + 108/144-SM ctl_gain/forget + L2 RMSNorm!) ----
// Eliminates the 1-3 SM bottleneck that cost ~800 us/step in v0.1!
template <int NS_STR, int TB>
__device__ __forceinline__ void phase_loop_blend(
    const EngineCtx& ctx, int core_j, int s_off,
    const float* dest_base, const uint16_t* dest_bf16_base, int dest_is_shared_1,
    const uint16_t* const norm_w[NS_STR],
    uint16_t* out_x, // [NS_STR * MAX_T * D]
    const StepDesc& sd, MkSmem& sm, unsigned& bar_gen
) {
    constexpr int NCG = (TB > 8) ? 2 : 1;
    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    const LayerWeights& L = ctx.L[CORE0 + core_j];

    // Step 1: 108 blocks (attn) or 36 blocks (mlp) = NS_STR * 4 strips * 9 K-splits (16 warps x 1 tile/warp = 16 tiles/split!)
    if (blockIdx.x < (unsigned)(NS_STR * 36)) {
        int s_loc = blockIdx.x / 36;
        int rem   = blockIdx.x % 36;
        int strip = rem / 9;
        int ks    = rem % 9;
        int s_abs = s_off + s_loc;
        int d_idx = dest_is_shared_1 ? 0 : s_loc;
        int kb    = ks * 16 + warp; // 0..143
        int k0    = kb * 16 + 2 * q;

        const uint8_t* wptr = reinterpret_cast<const uint8_t*>(L.ctl_down_lo[s_abs])
                            + ((size_t)strip * 144 + kb) * 512 + lane * 16;
        uint4 w = ldg_stream16(wptr);
        const uint16_t* db = dest_bf16_base + ((size_t)d_idx * MAX_T) * D;

        float d[NCG][4];
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) {
            d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;
            uint32_t b0 = 0, b1 = 0;
            if constexpr (TB == 1) {
                if (g == 0) {
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(db + k0));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(db + k0 + 8));
                }
            } else {
                int t = cg * 8 + g;
                if (t < T) {
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(db + (size_t)t * D + k0));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(db + (size_t)t * D + k0 + 8));
                }
            }
            mma_bf16(d[cg], w.x, w.y, w.z, w.w, b0, b1);
        }

        float* out_p = ctx.ctl_h_part + ((size_t)(s_loc * 4 + strip) * 9 + ks) * MAX_T * 16;
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
            __syncthreads();
            if (warp == 0) {
                if constexpr (TB == 1) {
                    if (q == 0) {
                        float s0 = 0.0f, s1 = 0.0f;
                        #pragma unroll
                        for (int ww = 0; ww < MK_WARPS; ww++) {
                            s0 += sm.red4[ww][lane][0];
                            s1 += sm.red4[ww][lane][2];
                        }
                        out_p[g]     = s0;
                        out_p[g + 8] = s1;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int t = cg * 8 + 2 * q + (i & 1);
                        int r_in = g + (i >> 1) * 8;
                        if (t < T) {
                            float s = 0.0f;
                            #pragma unroll
                            for (int ww = 0; ww < MK_WARPS; ww++) s += sm.red4[ww][lane][i];
                            out_p[t * 16 + r_in] = s;
                        }
                    }
                }
            }
            if constexpr (NCG > 1) __syncthreads();
        }
    }
    grid_bar(ctx.bar, bar_gen);

    // Step 2: 1-Wave 108-SM (attn: 3 streams x 36 blocks x 4 wg/blk) or 144-SM (mlp: 144 blocks) gain/forget + blend + partial ss!
    uint16_t* sh_h = sm.u.x_bf16[0]; // [TB][64] <= 2 KB
    constexpr int NBLK2 = (NS_STR == 3) ? 108 : 144;
    if (blockIdx.x < (unsigned)NBLK2) {
        int s_loc = (NS_STR == 3) ? (blockIdx.x / 36) : 0;
        int s_abs = s_off + s_loc;
        int js    = core_j * 4 + s_abs;
        int d_idx = dest_is_shared_1 ? 0 : s_loc;

        // Fuse 9-partial sum of ctl_h_part + h_msg_fp32 -> sh_h[t][64] in < 0.1 us (saves a full grid_bar!)
        for (int idx = tid; idx < T * 64; idx += MK_TH) {
            int t = idx >> 6, r = idx & 63;
            int r_strip = r >> 4, r_in = r & 15;
            const float* hp = ctx.ctl_h_part + ((size_t)(s_loc * 4 + r_strip) * 9) * MAX_T * 16 + t * 16 + r_in;
            float sum = ctx.h_msg_fp32[((size_t)js * MAX_T + t) * 64 + r];
            #pragma unroll
            for (int ks = 0; ks < 9; ks++) sum += hp[(size_t)ks * MAX_T * 16];
            sh_h[idx] = f_to_bf16_bits(sum);
        }
        __syncthreads();

        if constexpr (NS_STR == 3) {
            // 4 warp-groups/block -> 4 strips/block -> 108 * 4 = 432 strips in 1 SINGLE WAVE!
            int wg = warp >> 2;
            int wl = warp & 3; // kt = 0..3
            int strip = (blockIdx.x % 36) * 4 + wg;
            int r0 = strip * 16;
            size_t off = ((size_t)strip * 4 + wl) * 512 + lane * 16;
            uint4 tg = ldg_stream16(reinterpret_cast<const uint8_t*>(L.ctl_gain[s_abs])   + off);
            uint4 tf = ldg_stream16(reinterpret_cast<const uint8_t*>(L.ctl_forget[s_abs]) + off);

            float dg[NCG][4], df[NCG][4];
            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) {
                dg[cg][0] = dg[cg][1] = dg[cg][2] = dg[cg][3] = 0.0f;
                df[cg][0] = df[cg][1] = df[cg][2] = df[cg][3] = 0.0f;
                uint32_t b0 = 0, b1 = 0;
                int k0 = wl * 16 + 2 * q;
                if constexpr (TB == 1) {
                    if (g == 0) {
                        b0 = *reinterpret_cast<const uint32_t*>(&sh_h[k0]);
                        b1 = *reinterpret_cast<const uint32_t*>(&sh_h[k0 + 8]);
                    }
                } else {
                    int t = cg * 8 + g;
                    if (t < T) {
                        b0 = *reinterpret_cast<const uint32_t*>(&sh_h[t * 64 + k0]);
                        b1 = *reinterpret_cast<const uint32_t*>(&sh_h[t * 64 + k0 + 8]);
                    }
                }
                mma_bf16(dg[cg], tg.x, tg.y, tg.z, tg.w, b0, b1);
                mma_bf16(df[cg], tf.x, tf.y, tf.z, tf.w, b0, b1);
            }

            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = dg[cg][i];
                grp_sync(1 + wg, 128);
                float g_tot[4];
                if (wl == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        g_tot[i] = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                 + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                    }
                }
                grp_sync(1 + wg, 128);
                #pragma unroll
                for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = df[cg][i];
                grp_sync(1 + wg, 128);
                if (wl == 0) {
                    float f_tot[4];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        f_tot[i] = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                 + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                    }
                    #pragma unroll
                    for (int c_off = 0; c_off < ((TB == 1) ? 1 : 2); c_off++) {
                        int t = (TB == 1) ? 0 : (cg * 8 + 2 * q + c_off);
                        float sq = 0.0f;
                        if (TB == 1 ? (q == 0) : (t < T)) {
                            int r_lo = r0 + g, r_hi = r_lo + 8;
                            const float* dp = dest_base + ((size_t)d_idx * MAX_T + t) * D;
                            const float* mp = ctx.msg_fp32 + ((size_t)js * MAX_T + t) * D;
                            float* xp = ctx.ctl_x_fp32 + ((size_t)s_loc * MAX_T + t) * D;
                            float x_lo = (1.0f - tanhf(f_tot[0 + c_off])) * dp[r_lo] + tanhf(g_tot[0 + c_off]) * mp[r_lo];
                            float x_hi = (1.0f - tanhf(f_tot[2 + c_off])) * dp[r_hi] + tanhf(g_tot[2 + c_off]) * mp[r_hi];
                            xp[r_lo] = x_lo;
                            xp[r_hi] = x_hi;
                            sq = x_lo * x_lo + x_hi * x_hi;
                        }
                        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
                        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
                        if (g == 0 && (TB == 1 ? (q == 0) : (t < T))) {
                            ctx.ctl_ss_part[((size_t)s_loc * MAX_T + t) * 144 + strip] = sq;
                        }
                    }
                }
                if constexpr (NCG > 1) grp_sync(1 + wg, 128);
            }
        } else {
            // NS_STR == 1 (MLP): 144 blocks -> 1 strip/block, warps 0..3 = gain, warps 4..7 = forget (1 uint4/thread!)
            int strip = blockIdx.x;
            int r0 = strip * 16;
            if (warp < 8) {
                int is_f = (warp >= 4);
                int kt   = warp & 3;
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(is_f ? L.ctl_forget[s_abs] : L.ctl_gain[s_abs]);
                uint4 tw = ldg_stream16(wbase + ((size_t)strip * 4 + kt) * 512 + lane * 16);
                int k0 = kt * 16 + 2 * q;

                float d[NCG][4];
                #pragma unroll
                for (int cg = 0; cg < NCG; cg++) {
                    d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;
                    uint32_t b0 = 0, b1 = 0;
                    if constexpr (TB == 1) {
                        if (g == 0) {
                            b0 = *reinterpret_cast<const uint32_t*>(&sh_h[k0]);
                            b1 = *reinterpret_cast<const uint32_t*>(&sh_h[k0 + 8]);
                        }
                    } else {
                        int t = cg * 8 + g;
                        if (t < T) {
                            b0 = *reinterpret_cast<const uint32_t*>(&sh_h[t * 64 + k0]);
                            b1 = *reinterpret_cast<const uint32_t*>(&sh_h[t * 64 + k0 + 8]);
                        }
                    }
                    mma_bf16(d[cg], tw.x, tw.y, tw.z, tw.w, b0, b1);
                }

                #pragma unroll
                for (int cg = 0; cg < NCG; cg++) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
                    grp_sync(1, 256); // 8 warps = 256 threads!
                    if (warp == 0) {
                        float g_tot[4], f_tot[4];
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            g_tot[i] = sm.red4[0][lane][i] + sm.red4[1][lane][i] + sm.red4[2][lane][i] + sm.red4[3][lane][i];
                            f_tot[i] = sm.red4[4][lane][i] + sm.red4[5][lane][i] + sm.red4[6][lane][i] + sm.red4[7][lane][i];
                        }
                        #pragma unroll
                        for (int c_off = 0; c_off < ((TB == 1) ? 1 : 2); c_off++) {
                            int t = (TB == 1) ? 0 : (cg * 8 + 2 * q + c_off);
                            float sq = 0.0f;
                            if (TB == 1 ? (q == 0) : (t < T)) {
                                int r_lo = r0 + g, r_hi = r_lo + 8;
                                const float* dp = dest_base + ((size_t)t) * D;
                                const float* mp = ctx.msg_fp32 + ((size_t)js * MAX_T + t) * D;
                                float* xp = ctx.ctl_x_fp32 + ((size_t)t) * D;
                                float x_lo = (1.0f - tanhf(f_tot[0 + c_off])) * dp[r_lo] + tanhf(g_tot[0 + c_off]) * mp[r_lo];
                                float x_hi = (1.0f - tanhf(f_tot[2 + c_off])) * dp[r_hi] + tanhf(g_tot[2 + c_off]) * mp[r_hi];
                                xp[r_lo] = x_lo;
                                xp[r_hi] = x_hi;
                                sq = x_lo * x_lo + x_hi * x_hi;
                            }
                            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
                            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
                            if (g == 0 && (TB == 1 ? (q == 0) : (t < T))) {
                                ctx.ctl_ss_part[((size_t)t) * 144 + strip] = sq;
                            }
                        }
                    }
                    if constexpr (NCG > 1) grp_sync(1, 256);
                }
            }
        }
    }
    grid_bar(ctx.bar, bar_gen);

    // Step 3: Fast L2 RMSNorm across NS_STR * T blocks (1 warp sums 144 strip partials in ~0.1 us!)
    if (blockIdx.x < (unsigned)(NS_STR * T)) {
        int s_loc = blockIdx.x / T;
        int t     = blockIdx.x % T;
        if (warp == 0) {
            const float* ssp = ctx.ctl_ss_part + ((size_t)s_loc * MAX_T + t) * 144;
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                int idx = lane + k * 32;
                if (idx < 144) s += ssp[idx];
            }
            s = wsum(s);
            if (lane == 0) sm.bcast[0] = rsqrtf(fmaf(s, 1.0f / (float)D, EPS));
        }
        __syncthreads();
        float inv = sm.bcast[0];
        const float* xp = ctx.ctl_x_fp32 + ((size_t)s_loc * MAX_T + t) * D;
        const uint16_t* nw = norm_w[s_loc];
        uint16_t* dst = out_x + ((size_t)s_loc * MAX_T + t) * D;
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            if (k == 4 && c >= D) continue;
            dst[c] = f_to_bf16_bits(xp[c] * inv * bf16_to_f(__ldg(nw + c)));
        }
    }
}

// ---- Stage G: 128-SM Router GEMV + Parallel Act Quant + 4-Way Parallel Top-8 Routing! ----
template <int TB>
__device__ __forceinline__ void phase_route_and_quant(
    const EngineCtx& ctx, const LayerWeights& L, const StepDesc& sd, MkSmem& sm, unsigned& bar_gen
) {
    constexpr int NCG = (TB > 8) ? 2 : 1;
    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;

    if (blockIdx.x < 128) {
        // 128 blocks = 8 strips x 16 K-splits (9 K-tiles/split -> warps 0..8 do 1 tile each!)
        int strip = blockIdx.x >> 4;
        int ks    = blockIdx.x & 15;
        float d[NCG][4];
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;

        if (warp < 9) {
            int kb = ks * 9 + warp;
            int k0 = kb * 16 + 2 * q;
            const uint8_t* wptr = reinterpret_cast<const uint8_t*>(L.router_w)
                                + ((size_t)strip * 144 + kb) * 512 + lane * 16;
            uint4 w = ldg_stream16(wptr);
            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) {
                uint32_t b0 = 0, b1 = 0;
                if constexpr (TB == 1) {
                    if (g == 0) {
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(ctx.x_in + k0));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(ctx.x_in + k0 + 8));
                    }
                } else {
                    int t = cg * 8 + g;
                    if (t < T) {
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(ctx.x_in + (size_t)t * D + k0));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(ctx.x_in + (size_t)t * D + k0 + 8));
                    }
                }
                mma_bf16(d[cg], w.x, w.y, w.z, w.w, b0, b1);
            }
        }

        float* out_p = ctx.rlog_part + ((size_t)(strip * 16 + ks)) * MAX_T * 16;
        #pragma unroll
        for (int cg = 0; cg < NCG; cg++) {
            if (warp < 9) {
                #pragma unroll
                for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
            }
            __syncthreads();
            if (warp == 0) {
                if constexpr (TB == 1) {
                    if (q == 0) {
                        float s0 = 0.0f, s1 = 0.0f;
                        #pragma unroll
                        for (int ww = 0; ww < 9; ww++) {
                            s0 += sm.red4[ww][lane][0];
                            s1 += sm.red4[ww][lane][2];
                        }
                        out_p[g]     = s0;
                        out_p[g + 8] = s1;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int t = cg * 8 + 2 * q + (i & 1);
                        int r_in = g + (i >> 1) * 8;
                        if (t < T) {
                            float s = 0.0f;
                            #pragma unroll
                            for (int ww = 0; ww < 9; ww++) s += sm.red4[ww][lane][i];
                            out_p[t * 16 + r_in] = s;
                        }
                    }
                }
            }
            if constexpr (NCG > 1) __syncthreads();
        }
    } else if (blockIdx.x < (unsigned)(128 + T)) {
        // IN PARALLEL with 128-SM Router GEMV: quantize mlp_in[t] to NVFP4 or MXFP8!
        int t = blockIdx.x - 128;
        const uint16_t* row = ctx.x_in + (size_t)t * D;
        if (!L.is_fp8) {
            block_quant_nvfp4_bf16(
                row, D,
                ctx.xq_code + (size_t)t * (D / 2),
                ctx.xq_scale + (size_t)t * (D / 16),
                ctx.xq_amax + t,
                &sm.red[0][0]
            );
        } else {
            block_quant_mxfp8_bf16(
                row, D,
                ctx.xq_code + (size_t)t * D,
                ctx.xq_scale + (size_t)t * (D / 32)
            );
        }
    }
    grid_bar(ctx.bar, bar_gen);

    // Block 0: Reduce 16 K-partials + Top-8 routing + union task table!
    if (blockIdx.x == 0) {
        if constexpr (TB == 1) {
            // Ultra-fast TB == 1 path: 128 threads, ZERO mask/atomics/prefix-sum, always exactly 8 tasks!
            if (tid < TOPK) ctx.a_amax_u32[tid] = 0u;
            if (tid < NE) {
                int e_strip = tid >> 4, e_in = tid & 15;
                const float* rp = ctx.rlog_part + ((size_t)(e_strip * 16)) * MAX_T * 16 + e_in;
                float l = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ks++) l += rp[(size_t)ks * MAX_T * 16];
                float sig = sigmoidf_exact(l);
                float my_sel = sig + __ldg(L.router_b + tid);
                sm.u.rt.sel[0][tid] = my_sel;
                grp_sync(1, 128);
                int rank = 0;
                #pragma unroll 8
                for (int j = 0; j < NE; j++) {
                    float sj = sm.u.rt.sel[0][j];
                    rank += (sj > my_sel) || (sj == my_sel && j < tid);
                }
                if (rank < TOPK) {
                    sm.u.rt.id[0][rank] = tid;
                    sm.u.rt.sg[0][rank] = sig;
                }
                grp_sync(1, 128);
                if (tid < TOPK) {
                    float s = (sm.u.rt.sg[0][0] + sm.u.rt.sg[0][1]) + (sm.u.rt.sg[0][2] + sm.u.rt.sg[0][3])
                            + (sm.u.rt.sg[0][4] + sm.u.rt.sg[0][5]) + (sm.u.rt.sg[0][6] + sm.u.rt.sg[0][7]);
                    int e = sm.u.rt.id[0][tid];
                    ctx.route_ids[tid] = e;
                    ctx.route_gamma[tid] = (sm.u.rt.sg[0][tid] / s) * 8.0f;
                    ExpertTask* tk = ctx.tasks + tid;
                    tk->exp = e;
                    tk->ncols = 1;
                    tk->col_idx[0] = tid;
                    if (tid == 0) *ctx.ntasks = TOPK;
                }
            }
        } else {
            if (tid < T * TOPK) ctx.a_amax_u32[tid] = 0u;
            if (tid < NE) {
                sm.u.rt.mask[tid] = 0u;
                sm.u.rt.slot_lo[tid] = 0u;
                sm.u.rt.slot_hi[tid] = 0u;
            }
            __syncthreads();

            int tw = warp >> 2;
            int e_id = (warp & 3) * 32 + lane;
            int e_strip = e_id >> 4, e_in = e_id & 15;

            for (int t0 = 0; t0 < T; t0 += 4) {
                int t = t0 + tw;
                if (t < T) {
                    const float* rp = ctx.rlog_part + ((size_t)(e_strip * 16)) * MAX_T * 16 + t * 16 + e_in;
                    float l = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 16; ks++) l += rp[(size_t)ks * MAX_T * 16];
                    float sig = sigmoidf_exact(l);
                    sm.u.rt.sel[tw][e_id] = sig + __ldg(L.router_b + e_id);
                    grp_sync(1 + tw, 128);

                    float my_sel = sm.u.rt.sel[tw][e_id];
                    int rank = 0;
                    #pragma unroll 8
                    for (int j = 0; j < NE; j++) {
                        float sj = sm.u.rt.sel[tw][j];
                        rank += (sj > my_sel) || (sj == my_sel && j < e_id);
                    }
                    if (rank < TOPK) {
                        sm.u.rt.id[tw][rank] = e_id;
                        sm.u.rt.sg[tw][rank] = sig;
                    }
                    grp_sync(1 + tw, 128);

                    if (e_id < TOPK) {
                        float s = (sm.u.rt.sg[tw][0] + sm.u.rt.sg[tw][1]) + (sm.u.rt.sg[tw][2] + sm.u.rt.sg[tw][3])
                                + (sm.u.rt.sg[tw][4] + sm.u.rt.sg[tw][5]) + (sm.u.rt.sg[tw][6] + sm.u.rt.sg[tw][7]);
                        int e = sm.u.rt.id[tw][e_id];
                        ctx.route_ids[t * TOPK + e_id] = e;
                        ctx.route_gamma[t * TOPK + e_id] = (sm.u.rt.sg[tw][e_id] / s) * 8.0f;
                        atomicOr(&sm.u.rt.mask[e], 1u << t);
                        if (t < 8) atomicOr(&sm.u.rt.slot_lo[e], ((uint32_t)e_id) << (4 * t));
                        else       atomicOr(&sm.u.rt.slot_hi[e], ((uint32_t)e_id) << (4 * (t - 8)));
                    }
                }
                __syncthreads();
            }

            if (tid < NE) {
                uint32_t m = sm.u.rt.mask[tid];
                int cnt = __popc(m);
                int mine = (cnt + 7) >> 3;
                int incl = mine;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                    if ((tid & 31) >= o) incl += v;
                }
                if ((tid & 31) == 31) sm.u.rt.wsum_s[tid >> 5] = incl;
                grp_sync(1, 128);
                int rank = incl - mine;
                for (int w = 0; w < (tid >> 5); w++) rank += sm.u.rt.wsum_s[w];

                int k = 0;
                while (m) {
                    int t = __ffs(m) - 1;
                    m &= m - 1;
                    int slot = (t < 8) ? ((sm.u.rt.slot_lo[tid] >> (4 * t)) & 15)
                                       : ((sm.u.rt.slot_hi[tid] >> (4 * (t - 8))) & 15);
                    ExpertTask* tk = ctx.tasks + (rank + (k >> 3));
                    if ((k & 7) == 0) {
                        tk->exp = tid;
                        tk->ncols = min(8, cnt - k);
                    }
                    tk->col_idx[k & 7] = t * TOPK + slot;
                    k++;
                }
                if (tid == NE - 1) *ctx.ntasks = rank + mine;
            }
        }
    }
    grid_bar(ctx.bar, bar_gen);
}

// ---- Stage H: Expert W13 (NVFP4 m16n8k64 OR MXFP8 m16n8k32) + FUSED SwiGLU + amax (or direct MXFP8 quant!) ----
// 170 blocks x 4 warp-groups (4 warps per group, named barrier grp_sync) = 680 parallel warp-groups!
// Each warp-group computes 1 (task, 16-row strip = 8 interleaved (gate, up) pairs) across all ncols (1..8) of that task!
// Epilogue IMMEDIATELY computes SwiGLU * gamma in registers, writes gu_a[n, 8*strip..8*strip+7] (bf16),
// and atomically updates a_amax_u32[n] (for NVFP4) — OR writes MXFP8 directly (layers 20-23, wait: 16 rows = 8 pairs;
// 4 strips = 32 elements for MXFP8, so using a tiny 1-pass MXFP8 quant on gu_a is < 0.8 µs and super clean)!
__device__ __forceinline__ void phase_expert_w13(
    const EngineCtx& ctx, const LayerWeights& L, const StepDesc& sd, MkSmem& sm
) {
    int ntasks = *ctx.ntasks;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int wg = warp >> 2;   // 0..3 (4 warp-groups per block!)
    int wl = warp & 3;    // 0..3 (4 warps K-split per strip!)
    int total_items = ntasks * (D >> 4); // ntasks * 144

    // Stage xq_code & xq_scale for all T rows into sm.u.qact! (only 20 KB for NVFP4, 38 KB for MXFP8!)
    int T = sd.T;
    if (!L.is_fp8) {
        int nbytes = T * (D / 2);
        for (int i = tid * 4; i < nbytes; i += MK_TH * 4) {
            int t = i / (D / 2), o = i % (D / 2);
            *reinterpret_cast<uint32_t*>(&sm.u.qact.code[t][o]) = *reinterpret_cast<const uint32_t*>(ctx.xq_code + i);
        }
        int ns = T * (D / 16);
        for (int i = tid; i < ns; i += MK_TH) {
            sm.u.qact.scale[i / (D / 16)][i % (D / 16)] = ctx.xq_scale[i];
        }
        if (tid < T) sm.u.qact.amax[tid] = ctx.xq_amax[tid];
    } else {
        int nbytes = T * D;
        for (int i = tid * 4; i < nbytes; i += MK_TH * 4) {
            int t = i / D, o = i % D;
            *reinterpret_cast<uint32_t*>(&sm.u.qact.code[t][o]) = *reinterpret_cast<const uint32_t*>(ctx.xq_code + i);
        }
        int ns = T * (D / 32);
        for (int i = tid; i < ns; i += MK_TH) {
            sm.u.qact.scale[i / (D / 32)][i % (D / 32)] = ctx.xq_scale[i];
        }
    }
    __syncthreads();

    if (!L.is_fp8) {
        // 8-WARP-GROUP NVFP4 W13 (2 warps/strip x 18 tiles/warp -> 1,360 parallel groups across 170 SMs!)
        // 1 single wave at T=1 AND half the sm.red4/grp_sync overhead + 4x fewer atomicMax at T=2..16!
        int wg2 = warp >> 1; // 0..7
        int wl2 = warp & 1;  // 0..1 (18 tiles/warp!)
        int my_group = blockIdx.x * 8 + wg2;
        int stride2  = gridDim.x * 8;
        constexpr int KB = D >> 6; // 36
        int kb0 = wl2 * 18;

        for (int item = my_group; item < total_items; item += stride2) {
            int task_i = item / (D >> 4);
            int strip  = item % (D >> 4);
            const ExpertTask tk = ctx.tasks[task_i];
            int e = tk.exp, ncols = tk.ncols;
            int col_tok = (g < ncols) ? (tk.col_idx[g] / TOPK) : -1;

            size_t base_tile = ((size_t)e * (D >> 4) + strip) * KB;
            const uint8_t* wptr = L.w13_w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = L.w13_s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;

            float d[4] = {0, 0, 0, 0};
            for (int it = 0; it < 18; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 0x38383838u;
                    if (col_tok >= 0) {
                        const uint8_t* xc = &sm.u.qact.code[col_tok][kb * 32];
                        b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                        b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                        sb[u] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[col_tok][kb * 4]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_nvfp4(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
            grp_sync(1 + wg2, 64);
            if (wl2 == 0) {
                float tot[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    tot[i] = sm.red4[wg2 * 2 + 0][lane][i] + sm.red4[wg2 * 2 + 1][lane][i];
                }
                float wsc = __ldg(L.w13_scale + e);
                #pragma unroll
                for (int c_off = 0; c_off < 2; c_off++) {
                    int col = 2 * q + c_off;
                    int n = (col < ncols) ? tk.col_idx[col] : -1;
                    float rscale = (n >= 0) ? (sm.u.qact.amax[n / TOPK] * wsc) : 1.0f;
                    float gamma  = (n >= 0) ? ctx.route_gamma[n] : 0.0f;
                    float v_lo = bf16r(tot[0 + c_off] * rscale);
                    float v_hi = bf16r(tot[2 + c_off] * rscale);
                    float p_lo = __shfl_xor_sync(0xFFFFFFFFu, v_lo, 4);
                    float p_hi = __shfl_xor_sync(0xFFFFFFFFu, v_hi, 4);
                    float lm = 0.0f;
                    if (n >= 0 && ((g & 1) == 0)) {
                        int j0 = strip * 8 + (g >> 1);
                        int j1 = j0 + 4;
                        float a0 = ink_swiglu_bf16(v_lo, p_lo, gamma);
                        float a1 = ink_swiglu_bf16(v_hi, p_hi, gamma);
                        ctx.gu_a[(size_t)n * I2 + j0] = f_to_bf16_bits(a0);
                        ctx.gu_a[(size_t)n * I2 + j1] = f_to_bf16_bits(a1);
                        lm = fmaxf(fabsf(a0), fabsf(a1));
                    }
                    // Warp-reduce absmax across g={0,2,4,6} (same q => same col/n) -> 4x fewer global atomicMax!
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                    if (n >= 0 && g == 0) {
                        uint32_t m_bits = __float_as_uint(lm);
                        if (m_bits) atomicMax(&ctx.a_amax_u32[n], m_bits);
                    }
                }
            }
            grp_sync(1 + wg2, 64);
        }
        return;
    }

    int my_group = blockIdx.x * 4 + wg;
    int group_stride = gridDim.x * 4; // 680 warp-groups!

    for (int item = my_group; item < total_items; item += group_stride) {
        int task_i = item / (D >> 4);
        int strip  = item % (D >> 4);
        const ExpertTask tk = ctx.tasks[task_i];
        int e = tk.exp, ncols = tk.ncols;
        int col_tok = (g < ncols) ? (tk.col_idx[g] / TOPK) : -1;

        float d[4] = {0, 0, 0, 0};

        if (!L.is_fp8) {
            // NVFP4: KB = 2304 / 64 = 36 tiles -> 4 warps x 9 tiles/warp!
            constexpr int KB = D >> 6; // 36
            int kb0 = wl * 9;
            size_t base_tile = ((size_t)e * (D >> 4) + strip) * KB;
            const uint8_t* wptr = L.w13_w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = L.w13_s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;

            for (int it = 0; it < 9; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 0x38383838u; // 1.0 in E4M3 for unused lanes
                    if (col_tok >= 0) {
                        const uint8_t* xc = &sm.u.qact.code[col_tok][kb * 32];
                        b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                        b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                        sb[u] = *reinterpret_cast<const uint32_t*>(&sm.u.qact.scale[col_tok][kb * 4]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_nvfp4(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }
        } else {
            // MXFP8: KB = 2304 / 32 = 72 tiles -> 4 warps x 18 tiles/warp!
            constexpr int KB = D >> 5; // 72
            int kb0 = wl * 18;
            size_t base_tile = ((size_t)e * (D >> 4) + strip) * KB;
            const uint8_t* wptr = L.w13_w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = L.w13_s + base_tile * 16 + g * 2 + (lane & 1);

            for (int it = 0; it < 18; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = (uint32_t)ldg_stream1(sptr + (size_t)kb * 16);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 127u;
                    if (col_tok >= 0) {
                        const uint8_t* xc = &sm.u.qact.code[col_tok][kb * 32];
                        b0[u] = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                        b1[u] = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                        sb[u] = (uint32_t)sm.u.qact.scale[col_tok][kb];
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_mxfp8(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }
        }

        // Reduce across the 4 warps of this warp-group using named barrier (no full-block sync!)
        #pragma unroll
        for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
        grp_sync(1 + wg, 128);

        if (wl == 0) {
            float tot[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                tot[i] = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                       + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
            }
            // Fused SwiGLU epilogue!
            // Rows of this strip: g (0..7) and g+8 (8..15).
            // Notice: even g (0,2,4,6) = gate, odd g (1,3,5,7) = up!
            // Lane (g, q) has gate in even g and up in lane ((g+1)*4 + q) = lane ^ 4!!
            // A SINGLE __shfl_xor_sync(4) pairs EVERY (gate, up) in registers!!
            float wsc = L.is_fp8 ? 1.0f : __ldg(L.w13_scale + e);
            #pragma unroll
            for (int c_off = 0; c_off < 2; c_off++) {
                int col = 2 * q + c_off;
                int n = (col < ncols) ? tk.col_idx[col] : -1;
                float rscale = 1.0f;
                float gamma = 0.0f;
                if (n >= 0) {
                    if (!L.is_fp8) rscale = sm.u.qact.amax[n / TOPK] * wsc;
                    gamma = ctx.route_gamma[n];
                }
                // Round gu to bf16 before SwiGLU (exact spec §5.2!)
                float v_lo = bf16r(tot[0 + c_off] * rscale); // row g
                float v_hi = bf16r(tot[2 + c_off] * rscale); // row g+8
                float p_lo = __shfl_xor_sync(0xFFFFFFFFu, v_lo, 4); // partner row g^1
                float p_hi = __shfl_xor_sync(0xFFFFFFFFu, v_hi, 4); // partner row (g^1)+8

                if (n >= 0 && ((g & 1) == 0)) {
                    int j0 = strip * 8 + (g >> 1);
                    int j1 = j0 + 4;
                    float a0 = ink_swiglu_bf16(v_lo, p_lo, gamma);
                    float a1 = ink_swiglu_bf16(v_hi, p_hi, gamma);
                    ctx.gu_a[(size_t)n * I2 + j0] = f_to_bf16_bits(a0);
                    ctx.gu_a[(size_t)n * I2 + j1] = f_to_bf16_bits(a1);
                    if (!L.is_fp8) {
                        uint32_t m_bits = __float_as_uint(fmaxf(fabsf(a0), fabsf(a1)));
                        if (m_bits) atomicMax(&ctx.a_amax_u32[n], m_bits);
                    }
                }
            }
        }
        grp_sync(1 + wg, 128);
    }
}

// ---- Stage I: Fast SwiGLU Activation Quant (NVFP4 with precomputed a_amax_u32, OR MXFP8!) ----
// 1 block per active (token, slot) pair (8 blocks at T=1, 64 at T=8) -> < 0.9 µs!
__device__ __forceinline__ void phase_quant_swiglu(
    const EngineCtx& ctx, const LayerWeights& L, const StepDesc& sd
) {
    int N = sd.T * TOPK;
    int tid = threadIdx.x;
    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const uint16_t* row = ctx.gu_a + (size_t)n * I2;
        if (!L.is_fp8) {
            // I2 = 1152 -> 288 quads -> 1 single pass of 288 threads! amax is ALREADY in a_amax_u32[n]!!
            if (tid < (I2 >> 2)) {
                float amax = __uint_as_float(ctx.a_amax_u32[n]);
                uint2 w = *reinterpret_cast<const uint2*>(row + tid * 4);
                float v[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
                uint8_t sc;
                uint16_t c = quant4_lane4(v, amax, &sc);
                *reinterpret_cast<uint16_t*>(ctx.aq_code + (size_t)n * (I2 / 2) + tid * 2) = c;
                if ((tid & 3) == 0) ctx.aq_scale[(size_t)n * (I2 / 16) + (tid >> 2)] = sc;
            }
        } else {
            block_quant_mxfp8_bf16(
                row, I2,
                ctx.aq_code + (size_t)n * I2,
                ctx.aq_scale + (size_t)n * (I2 / 32)
            );
        }
    }
}

// ---- Stage J: Expert W2 (NVFP4 nsplit=2 -> 1360 warp-groups = 1 SINGLE WAVE at T=1! / MXFP8 nsplit=4!) ----
__device__ __forceinline__ void phase_expert_w2(
    const EngineCtx& ctx, const LayerWeights& L, const StepDesc& sd, MkSmem& sm
) {
    int ntasks = *ctx.ntasks;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int total_items = ntasks * (D >> 4); // ntasks * 144

    if (!L.is_fp8) {
        // NVFP4 W2: C = 1152 -> KB = 18 tiles -> nsplit = 2 (9 tiles/warp)!
        // 8 warp-groups per block x 170 blocks = 1,360 parallel warp-groups (>= 1,152 items at T=1 -> 1 WAVE!)
        int wg = warp >> 1; // 0..7
        int wl = warp & 1;  // 0..1
        int kb0 = wl * 9;
        int my_group = blockIdx.x * 8 + wg;
        int group_stride = gridDim.x * 8;

        for (int item = my_group; item < total_items; item += group_stride) {
            int task_i = item / (D >> 4);
            int strip  = item % (D >> 4);
            const ExpertTask tk = ctx.tasks[task_i];
            int e = tk.exp, ncols = tk.ncols;
            int n_col = (g < ncols) ? tk.col_idx[g] : -1;

            constexpr int KB = I2 >> 6; // 18
            size_t base_tile = ((size_t)e * (D >> 4) + strip) * KB;
            const uint8_t* wptr = L.w2_w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = L.w2_s + base_tile * 64 + (g * 2 + (lane & 1)) * 4;
            const uint8_t* xc_base = (n_col >= 0) ? (ctx.aq_code  + (size_t)n_col * (I2 / 2)) : nullptr;
            const uint8_t* xs_base = (n_col >= 0) ? (ctx.aq_scale + (size_t)n_col * (I2 / 16)) : nullptr;

            float d[4] = {0, 0, 0, 0};
            for (int it = 0; it < 9; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = ldg_stream4(sptr + (size_t)kb * 64);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 0x38383838u;
                    if (xc_base) {
                        b0[u] = __ldg(reinterpret_cast<const uint32_t*>(xc_base + kb * 32 + 4 * q));
                        b1[u] = __ldg(reinterpret_cast<const uint32_t*>(xc_base + kb * 32 + 16 + 4 * q));
                        sb[u] = __ldg(reinterpret_cast<const uint32_t*>(xs_base + kb * 4));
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
                float wsc = __ldg(L.w2_scale + e);
                #pragma unroll
                for (int c_off = 0; c_off < 2; c_off++) {
                    int col = 2 * q + c_off;
                    if (col >= ncols) continue;
                    int n = tk.col_idx[col];
                    float rsc = __uint_as_float(ctx.a_amax_u32[n]) * wsc;
                    float v0 = (sm.red4[wg * 2 + 0][lane][0 + c_off] + sm.red4[wg * 2 + 1][lane][0 + c_off]) * rsc;
                    float v1 = (sm.red4[wg * 2 + 0][lane][2 + c_off] + sm.red4[wg * 2 + 1][lane][2 + c_off]) * rsc;
                    ctx.down[(size_t)n * D + strip * 16 + g]     = f_to_bf16_bits(v0);
                    ctx.down[(size_t)n * D + strip * 16 + g + 8] = f_to_bf16_bits(v1);
                }
            }
            grp_sync(1 + wg, 64);
        }
    } else {
        // MXFP8 W2: C = 1152 -> KB = 36 tiles -> nsplit = 4 (9 tiles/warp)! 680 warp-groups!
        int wg = warp >> 2;
        int wl = warp & 3;
        int kb0 = wl * 9;
        int my_group = blockIdx.x * 4 + wg;
        int group_stride = gridDim.x * 4;

        for (int item = my_group; item < total_items; item += group_stride) {
            int task_i = item / (D >> 4);
            int strip  = item % (D >> 4);
            const ExpertTask tk = ctx.tasks[task_i];
            int e = tk.exp, ncols = tk.ncols;
            int n_col = (g < ncols) ? tk.col_idx[g] : -1;

            constexpr int KB = I2 >> 5; // 36
            size_t base_tile = ((size_t)e * (D >> 4) + strip) * KB;
            const uint8_t* wptr = L.w2_w + base_tile * 512 + lane * 16;
            const uint8_t* sptr = L.w2_s + base_tile * 16 + g * 2 + (lane & 1);
            const uint8_t* xc_base = (n_col >= 0) ? (ctx.aq_code  + (size_t)n_col * I2) : nullptr;
            const uint8_t* xs_base = (n_col >= 0) ? (ctx.aq_scale + (size_t)n_col * (I2 / 32)) : nullptr;

            float d[4] = {0, 0, 0, 0};
            for (int it = 0; it < 9; it += 3) {
                uint4 w[3]; uint32_t sa[3], b0[3], b1[3], sb[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = (uint32_t)ldg_stream1(sptr + (size_t)kb * 16);
                    b0[u] = b1[u] = 0u;
                    sb[u] = 127u;
                    if (xc_base) {
                        b0[u] = __ldg(reinterpret_cast<const uint32_t*>(xc_base + kb * 32 + 4 * q));
                        b1[u] = __ldg(reinterpret_cast<const uint32_t*>(xc_base + kb * 32 + 16 + 4 * q));
                        sb[u] = (uint32_t)__ldg(xs_base + kb);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    mma_mxfp8(d, w[u].x, w[u].y, w[u].z, w[u].w, b0[u], b1[u], sa[u], sb[u]);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[i];
            grp_sync(1 + wg, 128);
            if (wl == 0) {
                #pragma unroll
                for (int c_off = 0; c_off < 2; c_off++) {
                    int col = 2 * q + c_off;
                    if (col >= ncols) continue;
                    int n = tk.col_idx[col];
                    float v0 = sm.red4[wg * 4 + 0][lane][0 + c_off] + sm.red4[wg * 4 + 1][lane][0 + c_off]
                             + sm.red4[wg * 4 + 2][lane][0 + c_off] + sm.red4[wg * 4 + 3][lane][0 + c_off];
                    float v1 = sm.red4[wg * 4 + 0][lane][2 + c_off] + sm.red4[wg * 4 + 1][lane][2 + c_off]
                             + sm.red4[wg * 4 + 2][lane][2 + c_off] + sm.red4[wg * 4 + 3][lane][2 + c_off];
                    ctx.down[(size_t)n * D + strip * 16 + g]     = f_to_bf16_bits(v0);
                    ctx.down[(size_t)n * D + strip * 16 + g + 8] = f_to_bf16_bits(v1);
                }
            }
            grp_sync(1 + wg, 128);
        }
    }
}

// ---- Stage K: Output Head (Full Exact FP32 OR Certified Exact Two-Stage MXFP8->FP32!) + Keyed Sampling ----
template <int TB>
__device__ __forceinline__ void phase_output_head(
    const EngineCtx& ctx, const StepDesc& sd, MkSmem& sm, unsigned& bar_gen
) {
    if (sd.head_mode == 0) return;
    constexpr int NCG = (TB > 8) ? 2 : 1;
    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int g = lane >> 2, q = lane & 3;
    int ncg = NCG;
    const uint16_t* h_final = ctx.x_in; // final normed hidden state [T][D] bf16

    if (sd.head_mode == 2 && ctx.head_sk.w_fp8 != nullptr) {
        // === CERTIFIED EXACT TWO-STAGE HEAD ===
        // Stage 1a: Quantize h_final[t] -> MXFP8 + compute exact Cauchy-Schwarz ||h~|| and ||h - h~||!
        if (blockIdx.x < (unsigned)T) {
            int t = blockIdx.x;
            const uint16_t* row = h_final + (size_t)t * D;
            // Quantize in 32-element blocks (72 blocks -> 576 quads -> 2 passes over 512 threads)
            float n2_q = 0.0f, e2_q = 0.0f;
            for (int qb = tid; qb < (D >> 2); qb += MK_TH) {
                uint2 w = *reinterpret_cast<const uint2*>(row + qb * 4);
                float v[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
                uint8_t sc;
                uint32_t c = quant8_lane4(v, &sc);
                *reinterpret_cast<uint32_t*>(ctx.xq_code + (size_t)t * D + qb * 4) = c;
                if ((qb & 7) == 0) ctx.xq_scale[(size_t)t * (D / 32) + (qb >> 3)] = sc;
                float s_val = scalbnf(1.0f, (int)sc - 127);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    float vq = e4m3_to_f((uint8_t)((c >> (8 * i)) & 0xFFu)) * s_val;
                    float df = v[i] - vq;
                    n2_q += vq * vq;
                    e2_q += df * df;
                }
            }
            float sums[2] = {n2_q, e2_q};
            block_sum_n<2>(sums, sm);
            if (tid == 0) {
                ctx.head_hnorm[t * 2 + 0] = sqrtf(sums[0]) * 1.0001f;
                ctx.head_hnorm[t * 2 + 1] = sqrtf(sums[1]) * 1.0001f + 5e-4f * sqrtf(sums[0]);
            }
        }
        if (blockIdx.x == 0 && tid == 0) *ctx.head_ncand = 0;
        grid_bar(ctx.bar, bar_gen);

        // Stage 1b: Stream MXFP8 unembed (461 MB, half of BF16!) across all 170 blocks -> approx logits + approx winners!
        // Stage xq_code/xq_scale in SMEM (38 KB for T<=16!)
        {
            int nbytes = T * D;
            for (int i = tid * 4; i < nbytes; i += MK_TH * 4) {
                int t = i / D, o = i % D;
                *reinterpret_cast<uint32_t*>(&sm.u.qact.code[t][o]) = *reinterpret_cast<const uint32_t*>(ctx.xq_code + i);
            }
            int ns = T * (D / 32);
            for (int i = tid; i < ns; i += MK_TH) {
                sm.u.qact.scale[i / (D / 32)][i % (D / 32)] = ctx.xq_scale[i];
            }
            __syncthreads();
        }

        // 4 warp-groups per block (4 warps K-split over KB=72 -> 18 tiles/warp) -> 680 warp-groups over 12,504 strips!
        int wg = warp >> 2, wl = warp & 3;
        int kb0 = wl * 18;
        float best_g[TB], best_s[TB];
        int   best_gi[TB], best_si[TB];
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            best_g[t] = -FLT_MAX; best_gi[t] = 0x7fffffff;
            best_s[t] = -FLT_MAX; best_si[t] = 0x7fffffff;
        }

        for (int strip = blockIdx.x * 4 + wg; strip < V_STRIPS; strip += gridDim.x * 4) {
            constexpr int KB = D >> 5; // 72
            size_t base_tile = (size_t)strip * KB;
            const uint8_t* wptr = ctx.head_sk.w_fp8 + base_tile * 512 + lane * 16;
            const uint8_t* sptr = ctx.head_sk.s_fp8 + base_tile * 16 + g * 2 + (lane & 1);

            float d[NCG][4];
            #pragma unroll
            for (int cg = 0; cg < NCG; cg++) d[cg][0] = d[cg][1] = d[cg][2] = d[cg][3] = 0.0f;

            for (int it = 0; it < 18; it += 3) {
                uint4 w[3]; uint32_t sa[3];
                #pragma unroll
                for (int u = 0; u < 3; u++) {
                    int kb = kb0 + it + u;
                    w[u]  = ldg_stream16(wptr + (size_t)kb * 512);
                    sa[u] = (uint32_t)ldg_stream1(sptr + (size_t)kb * 16);
                }
                #pragma unroll
                for (int cg = 0; cg < NCG; cg++) {
                    int t = cg * 8 + g;
                    #pragma unroll
                    for (int u = 0; u < 3; u++) {
                        int kb = kb0 + it + u;
                        uint32_t b0 = 0, b1 = 0, sb = 127u;
                        if (t < T) {
                            const uint8_t* xc = &sm.u.qact.code[t][kb * 32];
                            b0 = *reinterpret_cast<const uint32_t*>(xc + 4 * q);
                            b1 = *reinterpret_cast<const uint32_t*>(xc + 16 + 4 * q);
                            sb = (uint32_t)sm.u.qact.scale[t][kb];
                        }
                        mma_mxfp8(d[cg], w[u].x, w[u].y, w[u].z, w[u].w, b0, b1, sa[u], sb);
                    }
                }
            }

            for (int cg = 0; cg < ncg; cg++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
                grp_sync(1 + wg, 128);
                if (wl == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int t = cg * 8 + 2 * q + (i & 1);
                        int v = strip * 16 + g + (i >> 1) * 8;
                        if (t >= T || v >= V0) continue;
                        float raw = sm.red4[wg * 4 + 0][lane][i] + sm.red4[wg * 4 + 1][lane][i]
                                  + sm.red4[wg * 4 + 2][lane][i] + sm.red4[wg * 4 + 3][lane][i];
                        ctx.logits_buf[(size_t)t * V0 + v] = raw;
                        float cap = 30.0f * tanhf(raw * (1.0f / 30.0f));
                        if (cap > best_g[t] || (cap == best_g[t] && v < best_gi[t])) {
                            best_g[t] = cap; best_gi[t] = v;
                        }
                        float temp = sd.rows[t].temp;
                        if (temp > 0.0f) {
                            float sc = cap / temp + philox_gumbel(sd.rows[t].seed, (uint32_t)sd.rows[t].pos, (uint32_t)v);
                            if (sc > best_s[t] || (sc == best_s[t] && v < best_si[t])) {
                                best_s[t] = sc; best_si[t] = v;
                            }
                        }
                    }
                }
                grp_sync(1 + wg, 128);
            }
        }

        // Reduce per-block approx winners across threads -> global head_part_v/i
        for (int t = 0; t < T; t++) {
            float bg = best_g[t]; int bgi = best_gi[t];
            float bs = best_s[t]; int bsi = best_si[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
                if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
                if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
            }
            if (lane == 0) {
                sm.red[warp][0] = bg; sm.red[warp][1] = __int_as_float(bgi);
                sm.red[warp][2] = bs; sm.red[warp][3] = __int_as_float(bsi);
            }
            __syncthreads();
            if (tid == 0) {
                for (int w = 1; w < MK_WARPS; w++) {
                    float og = sm.red[w][0]; int ogi = __float_as_int(sm.red[w][1]);
                    if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                    float os = sm.red[w][2]; int osi = __float_as_int(sm.red[w][3]);
                    if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
                }
                ctx.head_part_v[t * MK_GRID + blockIdx.x] = bg;
                ctx.head_part_i[t * MK_GRID + blockIdx.x] = bgi;
                ctx.head_samp_v[t * MK_GRID + blockIdx.x] = bs;
                ctx.head_samp_i[t * MK_GRID + blockIdx.x] = bsi;
            }
            __syncthreads();
        }
        grid_bar(ctx.bar, bar_gen);

        // Stage 1c: Pick global approx winner per row t AND compute its EXACT BF16 logit to set tight threshold!
        if (blockIdx.x < (unsigned)T) {
            int t = blockIdx.x;
            float bg = -FLT_MAX, bs = -FLT_MAX;
            int bgi = 0x7fffffff, bsi = 0x7fffffff;
            if (tid < MK_GRID) {
                bg = ctx.head_part_v[t * MK_GRID + tid]; bgi = ctx.head_part_i[t * MK_GRID + tid];
                bs = ctx.head_samp_v[t * MK_GRID + tid]; bsi = ctx.head_samp_i[t * MK_GRID + tid];
            }
            // Reduce over 512 threads
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
                if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
                if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
            }
            if (lane == 0) {
                sm.red[warp][0] = bg; sm.red[warp][1] = __int_as_float(bgi);
                sm.red[warp][2] = bs; sm.red[warp][3] = __int_as_float(bsi);
            }
            __syncthreads();
            if (tid == 0) {
                for (int w = 1; w < MK_WARPS; w++) {
                    float og = sm.red[w][0]; int ogi = __float_as_int(sm.red[w][1]);
                    if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                    float os = sm.red[w][2]; int osi = __float_as_int(sm.red[w][3]);
                    if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
                }
                sm.bcast[0] = __int_as_float(bgi);
                sm.bcast[1] = __int_as_float(bsi);
            }
            __syncthreads();

            // Score exact BF16 dot product of row bgi (and bsi if temp > 0) using exact MMA strip!
            int wids[2] = { __float_as_int(sm.bcast[0]), __float_as_int(sm.bcast[1]) };
            int nw = (sd.rows[t].temp > 0.0f) ? 2 : 1;
            for (int wi = 0; wi < nw; wi++) {
                int vid = wids[wi];
                int strip = vid >> 4;
                int r_in_s = vid & 15;
                int kb0_e = warp * 9;
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ctx.unembed) + ((size_t)strip * 144) * 512 + lane * 16;
                float dd[4] = {0,0,0,0};
                for (int it = 0; it < 9; it += 3) {
                    uint4 wv[3]; uint32_t b0[3], b1[3];
                    #pragma unroll
                    for (int u = 0; u < 3; u++) {
                        int kb = kb0_e + it + u;
                        wv[u] = ldg_stream16(wbase + (size_t)kb * 512);
                        int k0 = kb * 16 + 2 * q;
                        b0[u] = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0)) : 0u;
                        b1[u] = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0 + 8)) : 0u;
                    }
                    #pragma unroll
                    for (int u = 0; u < 3; u++) mma_bf16(dd, wv[u].x, wv[u].y, wv[u].z, wv[u].w, b0[u], b1[u]);
                }
                #pragma unroll
                for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = dd[i];
                __syncthreads();
                if (warp == 0 && q == 0 && (g == (r_in_s & 7))) {
                    int idx_i = (r_in_s >= 8) ? 2 : 0;
                    float exact_raw = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < MK_WARPS; w++) exact_raw += sm.red4[w][lane][idx_i];
                    float exact_cap = 30.0f * tanhf(exact_raw * (1.0f / 30.0f));
                    if (wi == 0) {
                        ctx.head_thr[t * 2 + 0] = exact_cap;
                    } else {
                        float gumb = philox_gumbel(sd.rows[t].seed, (uint32_t)sd.rows[t].pos, (uint32_t)vid);
                        ctx.head_thr[t * 2 + 1] = exact_cap / sd.rows[t].temp + gumb;
                    }
                }
                __syncthreads();
            }
        }
        grid_bar(ctx.bar, bar_gen);

        // Stage 1d: 16-warp parallel scan of all 12,504 strips against certified Cauchy-Schwarz upper bound!
        for (int strip = blockIdx.x * MK_WARPS + warp; strip < V_STRIPS; strip += gridDim.x * MK_WARPS) {
            int keep = 0;
            if (lane < 16) {
                int v = strip * 16 + lane;
                if (v < V0) {
                    float u_err = __ldg(ctx.head_sk.row_err + v);
                    float u_nrm = __ldg(ctx.head_sk.row_nrm + v);
                    for (int t = 0; t < T; t++) {
                        float h_nrm = ctx.head_hnorm[t * 2 + 0];
                        float h_err = ctx.head_hnorm[t * 2 + 1];
                        float bound = u_err * h_nrm + u_nrm * h_err;
                        float ub_raw = ctx.logits_buf[(size_t)t * V0 + v] + bound;
                        float ub_cap = 30.0f * tanhf(ub_raw * (1.0f / 30.0f));
                        if (ub_cap >= ctx.head_thr[t * 2 + 0]) { keep = 1; break; }
                        float temp = sd.rows[t].temp;
                        if (temp > 0.0f) {
                            float ub_s = ub_cap / temp + philox_gumbel(sd.rows[t].seed, (uint32_t)sd.rows[t].pos, (uint32_t)v);
                            if (ub_s >= ctx.head_thr[t * 2 + 1]) { keep = 1; break; }
                        }
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, keep) && lane == 0) {
                int idx = atomicAdd(ctx.head_ncand, 1);
                if (idx < 4096) ctx.head_cand[idx] = strip;
            }
        }
        grid_bar(ctx.bar, bar_gen);

        int ncand = *ctx.head_ncand;
        if (ncand <= 4096) {
            // Stage 2: Exact BF16 scoring of ONLY the ~10-50 surviving candidate strips (microseconds!)
            for (int t = 0; t < T; t++) {
                best_g[t] = -FLT_MAX; best_gi[t] = 0x7fffffff;
                best_s[t] = -FLT_MAX; best_si[t] = 0x7fffffff;
            }
            for (int ci = blockIdx.x; ci < ncand; ci += gridDim.x) {
                int strip = ctx.head_cand[ci];
                int kb0_e = warp * 9;
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ctx.unembed) + ((size_t)strip * 144) * 512 + lane * 16;
                float d[2][4];
                d[0][0] = d[0][1] = d[0][2] = d[0][3] = 0.0f;
                d[1][0] = d[1][1] = d[1][2] = d[1][3] = 0.0f;
                for (int it = 0; it < 9; it += 3) {
                    uint4 wv[3]; uint32_t b0[2][3], b1[2][3];
                    #pragma unroll
                    for (int u = 0; u < 3; u++) {
                        int kb = kb0_e + it + u;
                        wv[u] = ldg_stream16(wbase + (size_t)kb * 512);
                        int k0 = kb * 16 + 2 * q;
                        #pragma unroll
                        for (int cg = 0; cg < 2; cg++) {
                            b0[cg][u] = b1[cg][u] = 0u;
                            if (cg < ncg) {
                                int t = cg * 8 + g;
                                if (t < T) {
                                    b0[cg][u] = __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0));
                                    b1[cg][u] = __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0 + 8));
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < 3; u++)
                        #pragma unroll
                        for (int cg = 0; cg < 2; cg++)
                            if (cg < ncg) mma_bf16(d[cg], wv[u].x, wv[u].y, wv[u].z, wv[u].w, b0[cg][u], b1[cg][u]);
                }
                for (int cg = 0; cg < ncg; cg++) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
                    __syncthreads();
                    if (warp == 0) {
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            int t = cg * 8 + 2 * q + (i & 1);
                            int v = strip * 16 + g + (i >> 1) * 8;
                            if (t >= T || v >= V0) continue;
                            float raw = 0.0f;
                            #pragma unroll
                            for (int w = 0; w < MK_WARPS; w++) raw += sm.red4[w][lane][i];
                            float cap = 30.0f * tanhf(raw * (1.0f / 30.0f));
                            if (cap > best_g[t] || (cap == best_g[t] && v < best_gi[t])) {
                                best_g[t] = cap; best_gi[t] = v;
                            }
                            float temp = sd.rows[t].temp;
                            if (temp > 0.0f) {
                                float sc = cap / temp + philox_gumbel(sd.rows[t].seed, (uint32_t)sd.rows[t].pos, (uint32_t)v);
                                if (sc > best_s[t] || (sc == best_s[t] && v < best_si[t])) {
                                    best_s[t] = sc; best_si[t] = v;
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            // Reduce exact winners across blocks -> out_greedy & out_sample
            for (int t = 0; t < T; t++) {
                float bg = best_g[t]; int bgi = best_gi[t];
                float bs = best_s[t]; int bsi = best_si[t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
                    if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                    float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
                    if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
                }
                if (lane == 0 && warp == 0) {
                    ctx.head_part_v[t * MK_GRID + blockIdx.x] = bg;
                    ctx.head_part_i[t * MK_GRID + blockIdx.x] = bgi;
                    ctx.head_samp_v[t * MK_GRID + blockIdx.x] = bs;
                    ctx.head_samp_i[t * MK_GRID + blockIdx.x] = bsi;
                }
            }
            grid_bar(ctx.bar, bar_gen);
            if (blockIdx.x < (unsigned)T) {
                int t = blockIdx.x;
                float bg = -FLT_MAX, bs = -FLT_MAX;
                int bgi = 0x7fffffff, bsi = 0x7fffffff;
                if (tid < MK_GRID) {
                    bg = ctx.head_part_v[t * MK_GRID + tid]; bgi = ctx.head_part_i[t * MK_GRID + tid];
                    bs = ctx.head_samp_v[t * MK_GRID + tid]; bsi = ctx.head_samp_i[t * MK_GRID + tid];
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
                    if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                    float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
                    if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
                }
                if (lane == 0) {
                    sm.red[warp][0] = bg; sm.red[warp][1] = __int_as_float(bgi);
                    sm.red[warp][2] = bs; sm.red[warp][3] = __int_as_float(bsi);
                }
                __syncthreads();
                if (tid == 0) {
                    for (int w = 1; w < MK_WARPS; w++) {
                        float og = sm.red[w][0]; int ogi = __float_as_int(sm.red[w][1]);
                        if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                        float os = sm.red[w][2]; int osi = __float_as_int(sm.red[w][3]);
                        if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
                    }
                    ctx.out_greedy[t] = bgi;
                    ctx.out_sample[t] = (sd.rows[t].temp > 0.0f) ? bsi : bgi;
                }
            }
            return;
        }
        // If ncand > 4096 (extremely rare overflow), fall through cleanly to full exact BF16 head!
    }

    // === FULL EXACT BF16 HEAD (also used for head_mode == 1 / logit verification!) ===
    float best_g[TB], best_s[TB];
    int   best_gi[TB], best_si[TB];
    #pragma unroll
    for (int t = 0; t < TB; t++) {
        best_g[t] = -FLT_MAX; best_gi[t] = 0x7fffffff;
        best_s[t] = -FLT_MAX; best_si[t] = 0x7fffffff;
    }

    // Stage h_final in SMEM for TB == 8
    const bool stage_x = (TB == 8);
    if (stage_x) {
        int tot_u32 = (T * D) >> 1;
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(h_final);
        for (int i = tid; i < tot_u32; i += MK_TH) {
            int t = (i * 2) / D, c = (i * 2) % D;
            *reinterpret_cast<uint32_t*>(&sm.u.x_bf16[t][c]) = __ldg(x32 + i);
        }
        __syncthreads();
    }

    int kb0_e = warp * 9;
    for (int strip = blockIdx.x; strip < V_STRIPS; strip += gridDim.x) {
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ctx.unembed) + ((size_t)strip * 144) * 512 + lane * 16;
        float d[2][4];
        d[0][0] = d[0][1] = d[0][2] = d[0][3] = 0.0f;
        d[1][0] = d[1][1] = d[1][2] = d[1][3] = 0.0f;
        for (int it = 0; it < 9; it += 3) {
            uint4 wv[3]; uint32_t b0[2][3], b1[2][3];
            #pragma unroll
            for (int u = 0; u < 3; u++) {
                int kb = kb0_e + it + u;
                wv[u] = ldg_stream16(wbase + (size_t)kb * 512);
                int k0 = kb * 16 + 2 * q;
                #pragma unroll
                for (int cg = 0; cg < 2; cg++) {
                    b0[cg][u] = b1[cg][u] = 0u;
                    if (cg < ncg) {
                        int t = cg * 8 + g;
                        if (t < T) {
                            if (stage_x) {
                                b0[cg][u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0]);
                                b1[cg][u] = *reinterpret_cast<const uint32_t*>(&sm.u.x_bf16[t][k0 + 8]);
                            } else {
                                b0[cg][u] = __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0));
                                b1[cg][u] = __ldg(reinterpret_cast<const uint32_t*>(h_final + (size_t)t * D + k0 + 8));
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < 3; u++)
                #pragma unroll
                for (int cg = 0; cg < 2; cg++)
                    if (cg < ncg) mma_bf16(d[cg], wv[u].x, wv[u].y, wv[u].z, wv[u].w, b0[cg][u], b1[cg][u]);
        }
        for (int cg = 0; cg < ncg; cg++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) sm.red4[warp][lane][i] = d[cg][i];
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int t = cg * 8 + 2 * q + (i & 1);
                    int v = strip * 16 + g + (i >> 1) * 8;
                    if (t >= T || v >= V0) continue;
                    float raw = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < MK_WARPS; w++) raw += sm.red4[w][lane][i];
                    float cap = 30.0f * tanhf(raw * (1.0f / 30.0f));
                    if (sd.write_logits) ctx.logits_buf[(size_t)t * V0 + v] = cap;
                    if (cap > best_g[t] || (cap == best_g[t] && v < best_gi[t])) {
                        best_g[t] = cap; best_gi[t] = v;
                    }
                    float temp = sd.rows[t].temp;
                    if (temp > 0.0f) {
                        float sc = cap / temp + philox_gumbel(sd.rows[t].seed, (uint32_t)sd.rows[t].pos, (uint32_t)v);
                        if (sc > best_s[t] || (sc == best_s[t] && v < best_si[t])) {
                            best_s[t] = sc; best_si[t] = v;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int t = 0; t < T; t++) {
        float bg = best_g[t]; int bgi = best_gi[t];
        float bs = best_s[t]; int bsi = best_si[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
            if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
            if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
        }
        if (warp == 0 && lane == 0) {
            ctx.head_part_v[t * MK_GRID + blockIdx.x] = bg;
            ctx.head_part_i[t * MK_GRID + blockIdx.x] = bgi;
            ctx.head_samp_v[t * MK_GRID + blockIdx.x] = bs;
            ctx.head_samp_i[t * MK_GRID + blockIdx.x] = bsi;
        }
    }
    grid_bar(ctx.bar, bar_gen);
    if (blockIdx.x < (unsigned)T) {
        int t = blockIdx.x;
        float bg = -FLT_MAX, bs = -FLT_MAX;
        int bgi = 0x7fffffff, bsi = 0x7fffffff;
        if (tid < MK_GRID) {
            bg = ctx.head_part_v[t * MK_GRID + tid]; bgi = ctx.head_part_i[t * MK_GRID + tid];
            bs = ctx.head_samp_v[t * MK_GRID + tid]; bsi = ctx.head_samp_i[t * MK_GRID + tid];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float og = __shfl_xor_sync(0xFFFFFFFFu, bg, o); int ogi = __shfl_xor_sync(0xFFFFFFFFu, bgi, o);
            if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o); int osi = __shfl_xor_sync(0xFFFFFFFFu, bsi, o);
            if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
        }
        if (lane == 0) {
            sm.red[warp][0] = bg; sm.red[warp][1] = __int_as_float(bgi);
            sm.red[warp][2] = bs; sm.red[warp][3] = __int_as_float(bsi);
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < MK_WARPS; w++) {
                float og = sm.red[w][0]; int ogi = __float_as_int(sm.red[w][1]);
                if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
                float os = sm.red[w][2]; int osi = __float_as_int(sm.red[w][3]);
                if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
            }
            ctx.out_greedy[t] = bgi;
            ctx.out_sample[t] = (sd.rows[t].temp > 0.0f) ? bsi : bgi;
        }
    }
}

// =================================================================================================
// MAIN PERSISTENT COOPERATIVE MEGAKERNEL (170 blocks x 512 threads, ALL 48 visits + output head!)
// Templated on USE_W12 (false/true) and TB (1, 8, 16) for zero register spills & zero stack frames at TB=1!
// =================================================================================================
template <bool USE_W12, int TB>
__global__ __launch_bounds__(MK_TH, 1)
void k_inkling2_megakernel(const EngineCtx ctx, const StepDesc sd) {
    extern __shared__ uint8_t raw_smem[];
    MkSmem& sm = *reinterpret_cast<MkSmem*>(raw_smem);

    const int T = (TB == 1) ? 1 : sd.T;
    int tid = threadIdx.x;
    unsigned bar_gen = ld_relaxed_gpu_u32(&ctx.bar[1]);
    PROF_START(pt0);

    // ---- 0. Embedding + embed_norm -> FP32 stack[0] AND layer 0 input x_in[0] ----
    if (blockIdx.x < (unsigned)T) {
        int t = blockIdx.x;
        const uint16_t* erow = ctx.embed + (size_t)sd.rows[t].tok * D;
        float ev[5], ss[1] = {0.0f};
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            float v = (k < 4 || c < D) ? bf16_to_f(__ldg(erow + c)) : 0.0f;
            ev[k] = v;
            ss[0] += v * v;
        }
        block_sum_n<1>(ss, sm);
        float inv0 = rsqrtf(fmaf(ss[0], 1.0f / (float)D, EPS));

        float* s0 = ctx.stack + (size_t)t * D;
        float n0[5], ss1[1] = {0.0f};
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            if (k == 4 && c >= D) { n0[k] = 0.0f; continue; }
            float v = bf16r(ev[k] * inv0 * bf16_to_f(__ldg(ctx.embed_norm + c)));
            s0[c] = v;
            n0[k] = v;
            ss1[0] += v * v;
        }
        block_sum_n<1>(ss1, sm);
        float inv1 = rsqrtf(fmaf(ss1[0], 1.0f / (float)D, EPS));
        const uint16_t* l0_nw = ctx.L[0].attn_norm[0];
        uint16_t* x0 = ctx.x_in + (size_t)t * D;
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            int c = tid + k * MK_TH;
            if (k == 4 && c >= D) continue;
            x0[c] = f_to_bf16_bits(n0[k] * inv1 * bf16_to_f(__ldg(l0_nw + c)));
        }
    }
    grid_bar(ctx.bar, bar_gen);
    PROF_END(ctx.prof, PROF_EMBED, pt0);

    // ---- Main Loop over ALL 48 Layer Visits! ----
    for (int visit = 0; visit < NVIS; visit++) {
        const VisitMeta& vm = ctx.V[visit];
        const LayerWeights& L = ctx.L[vm.layer];
        bool looped = (vm.pass > 0);
        int core_j = vm.layer - CORE0;

        // Pass restart bookkeeping at (layer=6, pass=1) and (layer=6, pass=2)
        if (vm.layer == CORE0 && looped) {
            if (vm.pass == 1) {
                // Compute prelude_dest (FP32) AND prelude_dest_bf16 (unit_rms BF16) ONCE!
                if (blockIdx.x < (unsigned)T) {
                    int t = blockIdx.x;
                    const float* srcs[2] = {
                        ctx.stack + (0 * MAX_T + t) * D,
                        ctx.stack + (1 * MAX_T + t) * D
                    };
                    const float* qs[1] = { L.attn_q };
                    const uint16_t* nw[1] = { nullptr };
                    uint16_t* ob[1] = { ctx.prelude_dest_bf16 + (size_t)t * D };
                    float* of[1] = { ctx.prelude_dest + (size_t)t * D };
                    block_attn_res<2, 1>(srcs, nullptr, qs, nw, ob, of, sm);
                }
            }
            // Hoisted MSGZ over bank [bank_base, bank_base+1] across all 12 core layers x 4 streams!
            phase_msgz_hoist(ctx, vm.bank_base, sd, sm, bar_gen);
            PROF_END(ctx.prof, PROF_MSGZ, pt0);
        }

        // Capture DSpark target tap at visits {5, 23, 41}: stack[tap_slot] at start of visit!
        if (vm.tap_idx >= 0) {
            int tap_slot = (visit == 5) ? 1 : ((visit == 23) ? 4 : 3);
            if (blockIdx.x < (unsigned)T) {
                int t = blockIdx.x;
                const float* src = ctx.stack + ((size_t)tap_slot * MAX_T + t) * D;
                uint16_t* dst = ctx.aux_taps + ((size_t)vm.tap_idx * MAX_T + t) * D;
                for (int c = tid; c < D; c += MK_TH) dst[c] = f_to_bf16_bits(src[c]);
            }
        }

        // For looped visits (passes 1 & 2): 170-SM parallel blend of dest + hoisted msg -> x_in[0..2]!
        if (looped) {
            const float* dest_ptr     = (vm.layer == CORE0) ? ctx.prelude_dest      : ctx.mix_fp32;
            const uint16_t* dest_bf16 = (vm.layer == CORE0) ? ctx.prelude_dest_bf16 : ctx.ctl_dest_bf16;
            int dest_shared = (vm.is_global ? 0 : 1);
            phase_loop_blend<3, TB>(ctx, core_j, 0, dest_ptr, dest_bf16, dest_shared, L.attn_norm, ctx.x_in, sd, sm, bar_gen);
            grid_bar(ctx.bar, bar_gen);
            PROF_END(ctx.prof, PROF_PROLOGUE, pt0);
        }

        // 1. 1-Wave Warp-Balanced QKVR GEMV (BF16 or SWAR Double-Buffered W12)
        {
            const uint16_t* xq = ctx.x_in + 0 * MAX_T * D;
            const uint16_t* xk = (looped || vm.is_global) ? (ctx.x_in + 1 * MAX_T * D) : xq;
            const uint16_t* xv = (looped || vm.is_global) ? (ctx.x_in + 2 * MAX_T * D) : xq;
            phase_dense_gemv_3in<USE_W12, TB>(
                L.qkvr_bf16, L.qkvr_w12, T,
                xq, xk, xv,
                Q_STRIPS, Q_STRIPS + L.kv_strips, L.qkvr_strips,
                vm.is_global ? 0 : (Q_STRIPS + KV_STRIPS_LOC),
                ctx.proj, QKVR_PAD, sm
            );
            grid_bar(ctx.bar, bar_gen);
            PROF_END(ctx.prof, PROF_QKVR, pt0);
        }

        // 2. Attention Prep (Q/R clip + capped rel_bias + K/V sconv + K clip + V norm + tiled KV write)
        phase_attn_prep_v<TB>(ctx, visit, L, vm, sd, sm);
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_ATTN_PREP, pt0);

        // 3. Tensor-Core Split-KV Attention (+ online softmax + sink + gate -> att_y)
        phase_attn_split_kv(ctx, vm, sd, sm, bar_gen);
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_ATTN_CORE, pt0);

        // 4. Fused O-Proj GEMV (BF16 or SWAR Double-Buffered W12) + attn_sconv -> attn_out!
        phase_oproj_fused_sconv<USE_W12, TB>(
            L.wo_bf16, L.wo_w12, ctx.att_y, L.attn_sconv_w,
            ctx.ring_a + (size_t)visit * CR * D, ctx.attn_out, sd, sm
        );
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_OPROJ, pt0);

        // 5. MoE Input AttnRes (+ 170-SM loop blend in passes 1 & 2) -> x_in[0]
        {
            if (blockIdx.x < (unsigned)T) {
                int t = blockIdx.x;
                const float* mq[1] = { L.mlp_q };
                const uint16_t* nw[1] = { looped ? nullptr : L.mlp_norm };
                uint16_t* ob[1] = { looped ? (ctx.ctl_dest_bf16 + (size_t)t * D) : (ctx.x_in + (size_t)t * D) };
                float*    of[1] = { ctx.mix_fp32 + (size_t)t * D };
                const uint16_t* ao = ctx.attn_out + (size_t)t * D;
                int blk_idx = vm.layer / 6;
                int cur0 = (vm.pass == 1) ? 4 : 2;

                if (blk_idx == 0) {
                    const float* s[2] = { ctx.stack + (0 * MAX_T + t) * D, vm.is_first ? nullptr : (ctx.stack + (1 * MAX_T + t) * D) };
                    block_attn_res<2, 1>(s, ao, mq, nw, ob, of, sm);
                } else if (blk_idx == 1) {
                    const float* s[3] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, vm.is_first ? nullptr : (ctx.stack + ((size_t)cur0 * MAX_T + t) * D) };
                    block_attn_res<3, 1>(s, ao, mq, nw, ob, of, sm);
                } else if (blk_idx == 2) {
                    const float* s[4] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + ((size_t)cur0 * MAX_T + t) * D, vm.is_first ? nullptr : (ctx.stack + ((size_t)(cur0 + 1) * MAX_T + t) * D) };
                    block_attn_res<4, 1>(s, ao, mq, nw, ob, of, sm);
                } else {
                    const float* s[5] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + (2 * MAX_T + t) * D, ctx.stack + (3 * MAX_T + t) * D, vm.is_first ? nullptr : (ctx.stack + (4 * MAX_T + t) * D) };
                    block_attn_res<5, 1>(s, ao, mq, nw, ob, of, sm);
                }
            }
            grid_bar(ctx.bar, bar_gen);

            if (looped) {
                const uint16_t* nw[1] = { L.mlp_norm };
                phase_loop_blend<1, TB>(ctx, core_j, 3, ctx.mix_fp32, ctx.ctl_dest_bf16, 0, nw, ctx.x_in, sd, sm, bar_gen);
                grid_bar(ctx.bar, bar_gen);
            }
        }

        // 6. 128-SM Router GEMV + Parallel Act Quant + 4-Way Parallel Top-8 + Union Task Table
        phase_route_and_quant<TB>(ctx, L, sd, sm, bar_gen);
        PROF_END(ctx.prof, PROF_MID, pt0);

        // 7. Expert W13 (1-Wave NVFP4 at T=1!) + Fused SwiGLU + atomic amax
        phase_expert_w13(ctx, L, sd, sm);
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_W13, pt0);

        // 8. SwiGLU Act Quant (NVFP4 with precomputed amax / MXFP8)
        phase_quant_swiglu(ctx, L, sd);
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_Q4A, pt0);

        // 9. Expert W2
        phase_expert_w2(ctx, L, sd, sm);
        grid_bar(ctx.bar, bar_gen);
        PROF_END(ctx.prof, PROF_W2, pt0);

        // 10. Fused Post-MoE: Combine 8 experts ONCE + mlp_sconv + FP32 stack update + Next-Visit AttnRes (or Final Norm)!
        if (blockIdx.x < (unsigned)T) {
            int t = blockIdx.x;
            uint16_t* dst = ctx.moe_comb + (size_t)t * D;
            for (int c = tid; c < D; c += MK_TH) {
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < TOPK; k++) {
                    sum += bf16_to_f(ctx.down[((size_t)(t * TOPK + k)) * D + c]);
                }
                dst[c] = f_to_bf16_bits(sum);
            }
        }
        if constexpr (TB > 1) {
            if (T > 1) grid_bar(ctx.bar, bar_gen);
        }

        if (blockIdx.x < (unsigned)T) {
            int t = blockIdx.x;
            const StepRow& rw = sd.rows[t];
            uint16_t* ring_m = ctx.ring_m + (size_t)visit * CR * D;
            int blk_idx = vm.layer / 6;
            int cur0 = (vm.pass == 1) ? 4 : 2;
            int write_slot = (blk_idx == 0) ? 1 : ((blk_idx == 1) ? cur0 : ((blk_idx == 2) ? (cur0 + 1) : 4));
            float* dst_stack = ctx.stack + ((size_t)write_slot * MAX_T + t) * D;
            const uint16_t* ao = ctx.attn_out + (size_t)t * D;

            for (int c = tid; c < D; c += MK_TH) {
                float w0 = bf16_to_f(__ldg(L.mlp_sconv_w + c * 4 + 0));
                float w1 = bf16_to_f(__ldg(L.mlp_sconv_w + c * 4 + 1));
                float w2 = bf16_to_f(__ldg(L.mlp_sconv_w + c * 4 + 2));
                float w3 = bf16_to_f(__ldg(L.mlp_sconv_w + c * 4 + 3));
                float x3 = read_conv_lag(rw, 3, ctx.moe_comb, D, 0, ring_m, D, c);
                float x2 = read_conv_lag(rw, 2, ctx.moe_comb, D, 0, ring_m, D, c);
                float x1 = read_conv_lag(rw, 1, ctx.moe_comb, D, 0, ring_m, D, c);
                uint16_t raw_c = ctx.moe_comb[(size_t)t * D + c];
                float x0 = bf16_to_f(raw_c);

                // Safe for ALL T<=16 (CR=32): negative lags only read slots < pos0, disjoint from (pos0+t)%32!
                ring_m[(size_t)(rw.kv_slot % CR) * D + c] = raw_c;

                float acc = 0.0f;
                acc = fmaf(w0, x3, acc);
                acc = fmaf(w1, x2, acc);
                acc = fmaf(w2, x1, acc);
                acc = fmaf(w3, x0, acc);
                float y = bf16r((acc + x0) * INV_SQRT5);

                float a_val = bf16_to_f(ao[c]);
                float res = vm.is_first ? (a_val + y) : ((dst_stack[c] + a_val) + y);
                dst_stack[c] = res; // Exact FP32 residual stack!
            }
            __syncthreads();

            if (!vm.next_restart) {
                if (visit == NVIS - 1) {
                    const float* s[5] = {
                        ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D,
                        ctx.stack + (2 * MAX_T + t) * D, ctx.stack + (3 * MAX_T + t) * D,
                        ctx.stack + (4 * MAX_T + t) * D
                    };
                    const float* qs[1] = { ctx.output_q };
                    const uint16_t* nw[1] = { ctx.final_norm };
                    uint16_t* ob[1] = { ctx.x_in + (size_t)t * D };
                    float* of[1] = { nullptr };
                    block_attn_res<5, 1>(s, nullptr, qs, nw, ob, of, sm);
                    uint16_t* tap3 = ctx.aux_taps + ((size_t)3 * MAX_T + t) * D;
                    for (int c = tid; c < D; c += MK_TH) tap3[c] = ctx.x_in[(size_t)t * D + c];
                } else {
                    const LayerWeights& NLW = ctx.L[vm.next_layer];
                    bool nl_loop = (vm.next_looped != 0);
                    bool nl_glob = (vm.next_global != 0);
                    if (!nl_glob) {
                        const float* qs[1] = { NLW.attn_q };
                        const uint16_t* nw[1] = { nl_loop ? nullptr : NLW.attn_norm[0] };
                        uint16_t* ob[1] = { nl_loop ? (ctx.ctl_dest_bf16 + (size_t)t * D) : (ctx.x_in + (size_t)t * D) };
                        float* of[1] = { ctx.mix_fp32 + (size_t)t * D };
                        if (blk_idx == 0) {
                            const float* s[2] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D };
                            block_attn_res<2, 1>(s, nullptr, qs, nw, ob, of, sm);
                        } else if (blk_idx == 1) {
                            const float* s[3] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + ((size_t)cur0 * MAX_T + t) * D };
                            block_attn_res<3, 1>(s, nullptr, qs, nw, ob, of, sm);
                        } else if (blk_idx == 2) {
                            const float* s[4] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + ((size_t)cur0 * MAX_T + t) * D, ctx.stack + ((size_t)(cur0 + 1) * MAX_T + t) * D };
                            block_attn_res<4, 1>(s, nullptr, qs, nw, ob, of, sm);
                        } else {
                            const float* s[5] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + (2 * MAX_T + t) * D, ctx.stack + (3 * MAX_T + t) * D, ctx.stack + (4 * MAX_T + t) * D };
                            block_attn_res<5, 1>(s, nullptr, qs, nw, ob, of, sm);
                        }
                    } else {
                        const float* qs[3] = { NLW.attn_q + 0 * D, NLW.attn_q + 1 * D, NLW.attn_q + 2 * D };
                        const uint16_t* nw[3] = {
                            nl_loop ? nullptr : NLW.attn_norm[0],
                            nl_loop ? nullptr : NLW.attn_norm[1],
                            nl_loop ? nullptr : NLW.attn_norm[2]
                        };
                        uint16_t* ob[3] = {
                            nl_loop ? (ctx.ctl_dest_bf16 + (0 * MAX_T + t) * D) : (ctx.x_in + (0 * MAX_T + t) * D),
                            nl_loop ? (ctx.ctl_dest_bf16 + (1 * MAX_T + t) * D) : (ctx.x_in + (1 * MAX_T + t) * D),
                            nl_loop ? (ctx.ctl_dest_bf16 + (2 * MAX_T + t) * D) : (ctx.x_in + (2 * MAX_T + t) * D)
                        };
                        float* of[3] = {
                            ctx.mix_fp32 + (0 * MAX_T + t) * D,
                            ctx.mix_fp32 + (1 * MAX_T + t) * D,
                            ctx.mix_fp32 + (2 * MAX_T + t) * D
                        };
                        if (blk_idx == 0) {
                            const float* s[2] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D };
                            block_attn_res<2, 3>(s, nullptr, qs, nw, ob, of, sm);
                        } else if (blk_idx == 1) {
                            const float* s[3] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + ((size_t)cur0 * MAX_T + t) * D };
                            block_attn_res<3, 3>(s, nullptr, qs, nw, ob, of, sm);
                        } else if (blk_idx == 2) {
                            const float* s[4] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + ((size_t)cur0 * MAX_T + t) * D, ctx.stack + ((size_t)(cur0 + 1) * MAX_T + t) * D };
                            block_attn_res<4, 3>(s, nullptr, qs, nw, ob, of, sm);
                        } else {
                            const float* s[5] = { ctx.stack + (0 * MAX_T + t) * D, ctx.stack + (1 * MAX_T + t) * D, ctx.stack + (2 * MAX_T + t) * D, ctx.stack + (3 * MAX_T + t) * D, ctx.stack + (4 * MAX_T + t) * D };
                            block_attn_res<5, 3>(s, nullptr, qs, nw, ob, of, sm);
                        }
                    }
                }
            }
        }
        grid_bar(ctx.bar, bar_gen);

        PROF_END(ctx.prof, PROF_PROLOGUE, pt0);
    }

    // ---- 11. Output Head + Keyed Gumbel-Max Sampling ----
    phase_output_head<TB>(ctx, sd, sm, bar_gen);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctx.bar[1] = bar_gen;
    }
    PROF_END(ctx.prof, PROF_HEAD, pt0);
}

} // namespace inkmk

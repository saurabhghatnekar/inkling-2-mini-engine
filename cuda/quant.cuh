#pragma once
// Native Blackwell SM120 activation quantizers (NVFP4 fouroversix_mae and MXFP8) + SwiGLU fusion.
#include "common.cuh"

namespace inkmk {

__device__ __forceinline__ float e4m3_to_f(uint8_t c) {
    int m = c & 7, e = (c >> 3) & 15;
    float mag = e ? scalbnf((float)(8 + m), e - 10) : scalbnf((float)m, -9);
    return (c & 0x80) ? -mag : mag;
}

// E2M1 code -> 2 * value in {0, 1, 2, 3, 4, 6, 8, 12} with sign
__device__ __forceinline__ float e2m1_x2_f(uint32_t code) {
    float v = (float)((0xC8643210u >> ((code & 7u) * 4u)) & 15u);
    return (code & 8u) ? -v : v;
}

// Exact Inkling 2 Mini NVFP4 fouroversix_mae rule for 4 elements per lane (4 lanes = 16-element block).
// Preserves exact reference multiplication order (value * scale * outer) and pairwise error sum!
__device__ __forceinline__ uint16_t quant4_lane4(const float v[4], float amax, uint8_t* out_scale) {
    float bm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));

    float enc   = fminf(1536.0f / amax, FLT_MAX);
    float dec   = 1.0f / enc;
    float outer = amax * (1.0f / 1536.0f);

    uint32_t code[2];
    uint8_t  scode[2];
    float    err[2];

    #pragma unroll
    for (int cnd = 0; cnd < 2; cnd++) {
        float sc_in = fminf(bm * (enc * (cnd ? 0.25f : (1.0f / 6.0f))), 448.0f);
        uint8_t sb  = (uint8_t)(cvt_e4m3x2_f32(0.0f, sc_in) & 0xFFu);
        float s     = e4m3_to_f(sb);
        float inv   = fminf(1.0f / (s * dec), FLT_MAX);
        // First arg -> high nibble, second arg -> low nibble (even col in low nibble!)
        uint32_t c  = cvt_e2m1x2_f32(v[1] * inv, v[0] * inv)
                    | (cvt_e2m1x2_f32(v[3] * inv, v[2] * inv) << 8);
        float e0 = fabsf(e2m1_x2_f(c)       * 0.5f * s * outer - v[0]);
        float e1 = fabsf(e2m1_x2_f(c >> 4)  * 0.5f * s * outer - v[1]);
        float e2 = fabsf(e2m1_x2_f(c >> 8)  * 0.5f * s * outer - v[2]);
        float e3 = fabsf(e2m1_x2_f(c >> 12) * 0.5f * s * outer - v[3]);
        float e  = (e0 + e1) + (e2 + e3);
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 1);
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 2);
        code[cnd]  = c;
        scode[cnd] = sb;
        err[cnd]   = e;
    }
    int pick = (err[1] < err[0]);
    *out_scale = amax > 0.0f ? scode[pick] : (uint8_t)0;
    return amax > 0.0f ? (uint16_t)code[pick] : (uint16_t)0;
}

// Exact MXFP8 per-32 block quantization for 4 elements per lane (8 lanes = 32-element block).
__device__ __forceinline__ uint32_t quant8_lane4(const float v[4], uint8_t* out_scale) {
    float bm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
    float raw = bm / 448.0f;
    uint32_t bits = __float_as_uint(raw);
    int ex = (raw <= 5.877471754111438e-39f) ? 0 : (int)(((bits + 0x007FFFFFu) & 0x7F800000u) >> 23);
    if (ex > 254) ex = 254;
    float inv = scalbnf(1.0f, 127 - ex);
    *out_scale = (uint8_t)ex;
    return cvt_e4m3x2_f32(v[1] * inv, v[0] * inv) | (cvt_e4m3x2_f32(v[3] * inv, v[2] * inv) << 16);
}

// Softcapped SwiGLU for Inkling 2 Mini: ((4*tanh(g/4) * sigmoid(g)) * (25*tanh(u/25))) * gamma, rounded to bf16
__device__ __forceinline__ float ink_swiglu_bf16(float g, float u, float gamma) {
    float sg = sigmoidf_exact(g);
    float gc = 4.0f * tanhf(g * 0.25f);
    float uc = 25.0f * tanhf(u * 0.04f);
    return bf16r(((gc * sg) * uc) * gamma);
}

// Block-cooperative NVFP4 quantization of a bf16 row of length N (N=2304 or 1152; uses 512 threads).
// Writes packed U8 codes [N/2], U8 scales [N/16], and float amax.
__device__ __forceinline__ void block_quant_nvfp4_bf16(
    const uint16_t* row_bf16, int N,
    uint8_t* code_out, uint8_t* scale_out, float* amax_out,
    float* sh_red // [16]
) {
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    int nq = N >> 2; // 576 for N=2304, 288 for N=1152

    // Pass 1: find row amax (at most 2 quads per thread for N=2304, 1 for N=1152)
    float local_m = 0.0f;
    float v0[4] = {0,0,0,0}, v1[4] = {0,0,0,0};
    if (tid < nq) {
        uint2 w = *reinterpret_cast<const uint2*>(row_bf16 + tid * 4);
        v0[0] = bf2_lo(w.x); v0[1] = bf2_hi(w.x);
        v0[2] = bf2_lo(w.y); v0[3] = bf2_hi(w.y);
        local_m = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    }
    if (tid + MK_TH < nq) {
        uint2 w = *reinterpret_cast<const uint2*>(row_bf16 + (tid + MK_TH) * 4);
        v1[0] = bf2_lo(w.x); v1[1] = bf2_hi(w.x);
        v1[2] = bf2_lo(w.y); v1[3] = bf2_hi(w.y);
        float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
        local_m = fmaxf(local_m, m1);
    }
    local_m = wmax(local_m);
    if (lane == 0) sh_red[warp] = local_m;
    __syncthreads();
    float amax = 0.0f;
    if (warp == 0) {
        float x = (lane < MK_WARPS) ? sh_red[lane] : 0.0f;
        x = wmax(x);
        if (lane == 0) sh_red[0] = x;
    }
    __syncthreads();
    amax = sh_red[0];
    if (tid == 0 && amax_out) *amax_out = amax;

    // Pass 2: quantize quads in parallel (note: 512 is a multiple of 4, so every 4-lane group is aligned!)
    if (tid < nq) {
        uint8_t sc;
        uint16_t c = quant4_lane4(v0, amax, &sc);
        *reinterpret_cast<uint16_t*>(code_out + tid * 2) = c;
        if ((tid & 3) == 0) scale_out[tid >> 2] = sc;
    }
    if (tid + MK_TH < nq) {
        int q = tid + MK_TH;
        uint8_t sc;
        uint16_t c = quant4_lane4(v1, amax, &sc);
        *reinterpret_cast<uint16_t*>(code_out + q * 2) = c;
        if ((q & 3) == 0) scale_out[q >> 2] = sc;
    }
}

// Block-cooperative MXFP8 quantization of a bf16 row of length N (N=2304 or 1152; uses 512 threads).
__device__ __forceinline__ void block_quant_mxfp8_bf16(
    const uint16_t* row_bf16, int N,
    uint8_t* code_out, uint8_t* scale_out
) {
    int tid = threadIdx.x;
    int nq = N >> 2;
    for (int q = tid; q < nq; q += MK_TH) {
        uint2 w = *reinterpret_cast<const uint2*>(row_bf16 + q * 4);
        float v[4] = {bf2_lo(w.x), bf2_hi(w.x), bf2_lo(w.y), bf2_hi(w.y)};
        uint8_t sc;
        uint32_t c = quant8_lane4(v, &sc);
        *reinterpret_cast<uint32_t*>(code_out + q * 4) = c;
        if ((q & 7) == 0) scale_out[q >> 3] = sc;
    }
}

} // namespace inkmk

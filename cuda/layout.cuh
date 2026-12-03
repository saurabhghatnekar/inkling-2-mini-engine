#pragma once
// GPU-side weight swizzling and lossless W12 (12-bit BF16) + INT8/MXFP8 head sketch builders.
#include "common.cuh"
#include "quant.cuh"

namespace inkmk {

// Lossless 12-bit BF16 matrix descriptor (25% smaller than BF16, 100% bit-identical decode!).
// Per (16-row strip s, 64-K unit u): 1536 bytes in 3 chunks of 512 bytes (16B/lane each):
//   chunk 0: tiles 0 & 1 sign|mantissa bytes (8 bytes/tile per lane)
//   chunk 1: tiles 2 & 3 sign|mantissa bytes
//   chunk 2: 4 uint32_t nibble words per lane (one per tile: bits [4r..4r+3]=half0, [16+4r..]=half1)
// Per row r: e0_base[r] (exponent window base in [0..240]).
// Per (s, u): hdr[s*U + u] = (count & 0xFF) | (offset << 8) into esc[] entries:
//   (lane << 27) | (reg16 << 23) | (half << 22) | bf16_bits
struct W12Mat {
    uint8_t*  data    = nullptr; // [S * U * 1536]
    uint8_t*  e0_base = nullptr; // [S * 16] (padded rows = 0)
    uint32_t* hdr     = nullptr; // [S * U]
    uint32_t* esc     = nullptr; // [n_escapes]
    int S = 0, U = 0, n_esc = 0;
};

// Certified exact two-stage head sketch (MXFP8 weights + exact per-row L2 error & norm bounds)
struct HeadSketch {
    uint8_t* w_fp8   = nullptr; // swizzled MXFP8 [V_STRIPS * (D/32) * 512]
    uint8_t* s_fp8   = nullptr; // swizzled UE8M0 [V_STRIPS * (D/32) * 16]
    float*   row_err = nullptr; // [V0] ||u - u~||_2 (rounded up)
    float*   row_nrm = nullptr; // [V0] ||u||_2 (rounded up)
};

// Swizzle row-major BF16 [R_src, C] -> MMA m16n8k16 512B tiles [ceil(R_src/16), C/16, 32 lanes, 16B]
// Zero-pads rows >= R_src up to strip boundary.
__global__ void k_swizzle_bf16(
    const uint16_t* src, uint16_t* dst, int R_src, int C, int dst_strip_offset
) {
    int s = blockIdx.y;       // strip 0..ceil(R_src/16)-1
    int kb = blockIdx.x;      // K tile 0..(C/16)-1
    int lane = threadIdx.x;   // 0..31
    int g = lane >> 2, q = lane & 3;
    int r0 = s * 16 + g;
    int r1 = r0 + 8;
    int k0 = kb * 16 + 2 * q;
    int k1 = k0 + 8;

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (r0 < R_src) {
        a0 = (uint32_t)src[(size_t)r0 * C + k0] | ((uint32_t)src[(size_t)r0 * C + k0 + 1] << 16);
        a2 = (uint32_t)src[(size_t)r0 * C + k1] | ((uint32_t)src[(size_t)r0 * C + k1 + 1] << 16);
    }
    if (r1 < R_src) {
        a1 = (uint32_t)src[(size_t)r1 * C + k0] | ((uint32_t)src[(size_t)r1 * C + k0 + 1] << 16);
        a3 = (uint32_t)src[(size_t)r1 * C + k1] | ((uint32_t)src[(size_t)r1 * C + k1 + 1] << 16);
    }
    int KB = C >> 4;
    uint4* out = reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(dst) + ((size_t)(dst_strip_offset + s) * KB + kb) * 512 + lane * 16
    );
    *out = make_uint4(a0, a1, a2, a3);
}

// Swizzle NVFP4 expert weights [NE, R, C/2] -> [NE, R/16, C/64, 32 lanes, 16B]
// AND scales [NE, R, C/16] -> [NE, R/16, C/64, 16 u32 (64B)]
__global__ void k_swizzle_nvfp4(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int R, int C
) {
    int e  = blockIdx.z;
    int s  = blockIdx.y;      // 0..R/16-1
    int kb = blockIdx.x;      // 0..C/64-1
    int lane = threadIdx.x;   // 0..31
    int g = lane >> 2, q = lane & 3;
    int r0 = s * 16 + g, r1 = r0 + 8;
    int KB = C >> 6;
    int row_bytes = C >> 1;
    int nblk = C >> 4;

    const uint8_t* wr0 = src_w + ((size_t)e * R + r0) * row_bytes + kb * 32;
    const uint8_t* wr1 = src_w + ((size_t)e * R + r1) * row_bytes + kb * 32;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + 4 * q);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + 4 * q);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + 16 + 4 * q);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + 16 + 4 * q);

    size_t tile_idx = ((size_t)e * (R >> 4) + s) * KB + kb;
    *reinterpret_cast<uint4*>(dst_w + tile_idx * 512 + lane * 16) = make_uint4(a0, a1, a2, a3);

    if (q < 2) {
        int r = (q == 0) ? r0 : r1;
        uint32_t sc = *reinterpret_cast<const uint32_t*>(src_s + ((size_t)e * R + r) * nblk + kb * 4);
        *reinterpret_cast<uint32_t*>(dst_s + tile_idx * 64 + (g * 2 + q) * 4) = sc;
    }
}

// Swizzle MXFP8 expert weights [NE, R, C] -> [NE, R/16, C/32, 32 lanes, 16B]
// AND scales [NE, R, C/32] -> [NE, R/16, C/32, 16 bytes]
__global__ void k_swizzle_mxfp8(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int R, int C
) {
    int e  = blockIdx.z;
    int s  = blockIdx.y;      // 0..R/16-1
    int kb = blockIdx.x;      // 0..C/32-1
    int lane = threadIdx.x;   // 0..31
    int g = lane >> 2, q = lane & 3;
    int r0 = s * 16 + g, r1 = r0 + 8;
    int KB = C >> 5;

    const uint8_t* wr0 = src_w + ((size_t)e * R + r0) * C + kb * 32;
    const uint8_t* wr1 = src_w + ((size_t)e * R + r1) * C + kb * 32;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + 4 * q);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + 4 * q);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + 16 + 4 * q);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + 16 + 4 * q);

    size_t tile_idx = ((size_t)e * (R >> 4) + s) * KB + kb;
    *reinterpret_cast<uint4*>(dst_w + tile_idx * 512 + lane * 16) = make_uint4(a0, a1, a2, a3);

    if (q < 2) {
        int r = (q == 0) ? r0 : r1;
        uint8_t sc = src_s[((size_t)e * R + r) * KB + kb];
        dst_s[tile_idx * 16 + g * 2 + q] = sc;
    }
}

// Quantize a row-major BF16 matrix [R_src, C] -> swizzled MXFP8 + optional per-row L2 error & norm (and optional GU interleaving!)
__global__ void k_quant_bf16_to_mxfp8_err(
    const uint16_t* src, uint8_t* dst_w, uint8_t* dst_s,
    float* row_err, float* row_nrm, int R_src, int C, int interleave_gu = 0
) {
    // 1 block per strip (16 rows), 512 threads = 16 warps (1 warp per row of the strip!)
    int s = blockIdx.x;
    int r_in_s = threadIdx.x >> 5; // 0..15
    int lane = threadIdx.x & 31;
    int row = s * 16 + r_in_s;
    int src_row = (row < R_src) ? (interleave_gu ? ((row & 1) ? ((R_src >> 1) + (row >> 1)) : (row >> 1)) : row) : 0;
    int KB = C >> 5; // C / 32

    // Quantize row in 32-element blocks, accumulate ||u||^2 and ||u - u~||^2 in FP64 for exact upper bound!
    __shared__ uint8_t sh_q[16][32];
    __shared__ uint8_t sh_s[16];

    double n2 = 0.0, e2 = 0.0;
    for (int kb = 0; kb < KB; kb++) {
        float v = (row < R_src) ? bf16_to_f(src[(size_t)src_row * C + kb * 32 + lane]) : 0.0f;
        float bm = wmax(fabsf(v));
        float raw = bm / 448.0f;
        uint32_t bits = __float_as_uint(raw);
        int ex = (raw <= 5.877471754111438e-39f) ? 0 : (int)(((bits + 0x007FFFFFu) & 0x7F800000u) >> 23);
        if (ex > 254) ex = 254;
        float inv = scalbnf(1.0f, 127 - ex);
        uint8_t c = (uint8_t)(cvt_e4m3x2_f32(0.0f, v * inv) & 0xFFu);
        sh_q[r_in_s][lane] = c;
        if (lane == 0) sh_s[r_in_s] = (uint8_t)ex;

        if (row < R_src) {
            double vd = (double)v;
            double vq = (double)e4m3_to_f(c) * (double)scalbnf(1.0f, ex - 127);
            double diff = vd - vq;
            n2 += vd * vd;
            e2 += diff * diff;
        }
        __syncthreads();

        // Warp 0 writes the swizzled 512B tile + 16B scales for this (strip, kb)
        if (r_in_s == 0) {
            int g = lane >> 2, q = lane & 3;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[g][4 * q]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[g + 8][4 * q]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[g][16 + 4 * q]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[g + 8][16 + 4 * q]);
            size_t tidx = (size_t)s * KB + kb;
            *reinterpret_cast<uint4*>(dst_w + tidx * 512 + lane * 16) = make_uint4(a0, a1, a2, a3);
            if (q < 2) {
                dst_s[tidx * 16 + g * 2 + q] = sh_s[g + 8 * q];
            }
        }
        __syncthreads();
    }

    if (row < R_src && row_err && row_nrm) {
        // Warp-reduce FP64 sums via shuffle
        for (int o = 16; o > 0; o >>= 1) {
            n2 += __shfl_xor_sync(0xFFFFFFFFu, n2, o);
            e2 += __shfl_xor_sync(0xFFFFFFFFu, e2, o);
        }
        if (lane == 0) {
            // Round UP slightly (1 + 1e-5) so Cauchy-Schwarz bound is mathematically airtight!
            row_nrm[row] = (float)(sqrt(n2) * 1.00001);
            row_err[row] = (float)(sqrt(e2) * 1.00001);
        }
    }
}

// ---- W12 (Lossless 12-bit BF16) Packing Kernels ----
// Step 1: Find optimal 16-wide exponent window base e0[r] per row (1 block per row, 256 threads)
__global__ void k_w12_find_base(const uint16_t* src, uint8_t* e0_base, int R_src, int C, int dst_row_offset) {
    __shared__ int hist[256];
    int r = blockIdx.x;
    if (threadIdx.x < 256) hist[threadIdx.x] = 0;
    __syncthreads();
    if (r < R_src) {
        const uint16_t* row = src + (size_t)r * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            int e = (row[c] >> 7) & 0xFF;
            atomicAdd(&hist[e], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best_e = 0, best_sum = -1;
        int cur = 0;
        for (int i = 0; i < 16; i++) cur += hist[i];
        best_sum = cur;
        for (int e = 1; e <= 240; e++) {
            cur += hist[e + 15] - hist[e - 1];
            if (cur > best_sum) { best_sum = cur; best_e = e; }
        }
        e0_base[dst_row_offset + r] = (uint8_t)best_e;
    }
}

// Find optimal 16-wide exponent window base e0[r] directly from swizzled BF16 tiles [S, KB, 32, 16B]
// Grid: (S), Block: (512 = 16 warps, 1 warp per row of the strip!)
__global__ void k_w12_find_base_from_tiles(const uint16_t* bf16_tiles, uint8_t* e0_base, int KB) {
    __shared__ int hist[16][256];
    int s = blockIdx.x;
    int r_in_s = threadIdx.x >> 5; // 0..15
    int lane = threadIdx.x & 31;
    for (int i = lane; i < 256; i += 32) hist[r_in_s][i] = 0;
    __syncthreads();

    // Every warp walks all KB tiles; row r_in_s lives in g = r_in_s & 7, reg_parity = r_in_s >> 3!
    int g = r_in_s & 7;
    int rp = r_in_s >> 3; // 0 -> regs (0, 2), 1 -> regs (1, 3)
    // 32 lanes of this warp step over (kb, q=0..3): lane = kb_off*4 + q -> 8 tiles per iteration!
    int q = lane & 3;
    int kb_step = lane >> 2; // 0..7
    int src_lane = g * 4 + q;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(bf16_tiles) + ((size_t)s * KB) * 512 + src_lane * 16;

    for (int kb0 = 0; kb0 < KB; kb0 += 8) {
        int kb = kb0 + kb_step;
        if (kb < KB) {
            uint4 w = *reinterpret_cast<const uint4*>(base + (size_t)kb * 512);
            uint32_t v0 = rp ? w.y : w.x;
            uint32_t v1 = rp ? w.w : w.z;
            atomicAdd(&hist[r_in_s][(v0 >> 7) & 0xFFu], 1);
            atomicAdd(&hist[r_in_s][(v0 >> 23) & 0xFFu], 1);
            atomicAdd(&hist[r_in_s][(v1 >> 7) & 0xFFu], 1);
            atomicAdd(&hist[r_in_s][(v1 >> 23) & 0xFFu], 1);
        }
    }
    __syncthreads();

    if (lane == 0) {
        int best_e = 0, cur = 0;
        for (int i = 0; i < 16; i++) cur += hist[r_in_s][i];
        int best_sum = cur;
        for (int e = 1; e <= 240; e++) {
            cur += hist[r_in_s][e + 15] - hist[r_in_s][e - 1];
            if (cur > best_sum) { best_sum = cur; best_e = e; }
        }
        e0_base[s * 16 + r_in_s] = (uint8_t)best_e;
    }
}

// Step 2: Pack already-swizzled BF16 [S, U*4, 32, 16B] -> W12 data [S*U*1536] + per-unit escape counts.
// Pass 1 (esc == nullptr): writes data[] and fills unit_counts[s*U + u].
// Pass 2 (esc != nullptr): writes escape entries into esc[hdr[su] >> 8 ..].
__global__ void k_w12_pack_from_bf16_tiles(
    const uint16_t* bf16_tiles, const uint8_t* e0_base,
    uint8_t* w12_data, uint32_t* unit_hdr, uint32_t* esc_out,
    int S, int U, int write_esc
) {
    int s = blockIdx.y;
    int u = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    int g = lane >> 2;
    int e0_lo = (int)e0_base[s * 16 + g];
    int e0_hi = (int)e0_base[s * 16 + g + 8];
    int su = s * U + u;

    __shared__ uint32_t sh_cnt;
    if (lane == 0) sh_cnt = 0;
    __syncwarp();

    uint8_t sm_bytes[4][8];
    uint32_t nibs[4];
    uint32_t esc_base = write_esc ? (unit_hdr[su] >> 8) : 0u;

    for (int t = 0; t < 4; t++) {
        uint4 w = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(bf16_tiles) + ((size_t)s * (U * 4) + u * 4 + t) * 512 + lane * 16
        );
        uint32_t regs[4] = {w.x, w.y, w.z, w.w};
        uint32_t nw = 0;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int base = (r & 1) ? e0_hi : e0_lo;
            #pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                uint32_t v = (hf == 0) ? (regs[r] & 0xFFFFu) : (regs[r] >> 16);
                int ev = (int)((v >> 7) & 0xFFu);
                int off = ev - base;
                if (off < 0 || off > 15) {
                    off = 0;
                    uint32_t pos = atomicAdd(&sh_cnt, 1u);
                    if (write_esc) {
                        uint32_t reg16 = (uint32_t)(t * 4 + r);
                        esc_out[esc_base + pos] =
                            ((uint32_t)lane << 27) | (reg16 << 23) | ((uint32_t)hf << 22) | v;
                    }
                }
                sm_bytes[t][r * 2 + hf] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                nw |= ((uint32_t)off) << (r * 4 + hf * 16);
            }
        }
        nibs[t] = nw;
    }
    __syncwarp();

    if (!write_esc) {
        uint8_t* dst = w12_data + (size_t)su * 1536;
        uint8_t c0[16], c1[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            c0[i] = sm_bytes[0][i]; c0[8 + i] = sm_bytes[1][i];
            c1[i] = sm_bytes[2][i]; c1[8 + i] = sm_bytes[3][i];
        }
        *reinterpret_cast<uint4*>(dst + 0    + lane * 16) = *reinterpret_cast<const uint4*>(c0);
        *reinterpret_cast<uint4*>(dst + 512  + lane * 16) = *reinterpret_cast<const uint4*>(c1);
        *reinterpret_cast<uint4*>(dst + 1024 + lane * 16) = make_uint4(nibs[0], nibs[1], nibs[2], nibs[3]);
        if (lane == 0) unit_hdr[su] = sh_cnt;
    }
}

// ---- Fast SWAR Register-Only W12 Decode for 1 tile (8 BF16 values -> uint4 {a0,a1,a2,a3}) ----
// Input: 8 sign|mantissa bytes in (lo4, hi4), nibble word nw, pre-packed row bases:
//   base_lo = (e0_lo << 7) | (e0_lo << 23), base_hi = (e0_hi << 7) | (e0_hi << 23).
// Reconstructs 100% bit-identical BF16 pairs in 6 instructions/pair (zero carry across bit 15 since e0+off <= 255).
__device__ __forceinline__ uint32_t w12_unpack_pair_fast(uint32_t b2, uint32_t offs_0_16, uint32_t base_pair) {
    uint32_t sm   = __byte_perm(b2, 0u, 0x4140u);
    uint32_t s_m  = ((sm & 0x00800080u) << 8) | (sm & 0x007F007Fu);
    uint32_t exps = base_pair + (offs_0_16 << 7);
    return s_m | exps;
}

__device__ __forceinline__ uint4 w12_decode_tile(uint2 sm8, uint32_t nw, uint32_t base_lo, uint32_t base_hi) {
    uint4 out;
    out.x = w12_unpack_pair_fast(sm8.x,       nw & 0x000F000Fu,         base_lo);
    out.y = w12_unpack_pair_fast(sm8.x >> 16, (nw >> 4) & 0x000F000Fu,  base_hi);
    out.z = w12_unpack_pair_fast(sm8.y,       (nw >> 8) & 0x000F000Fu,  base_lo);
    out.w = w12_unpack_pair_fast(sm8.y >> 16, (nw >> 12) & 0x000F000Fu, base_hi);
    return out;
}

// Patch rare escapes (99%+ of units have hdr & 0xFF == 0 so this branch is uniformly skipped!).
__device__ __forceinline__ void w12_patch_escapes(
    uint4 tiles[4], uint32_t hdr, const uint32_t* esc, int lane
) {
    uint32_t cnt = hdr & 0xFFu;
    if (__builtin_expect(cnt == 0u, 1)) return;
    uint32_t off = hdr >> 8;
    for (uint32_t k = 0; k < cnt; k++) {
        uint32_t ent = __ldg(esc + off + k);
        if ((int)(ent >> 27) == lane) {
            uint32_t reg16 = (ent >> 23) & 15u;
            uint32_t hf    = (ent >> 22) & 1u;
            uint32_t val   = ent & 0xFFFFu;
            uint32_t* rp   = &tiles[reg16 >> 2].x + (reg16 & 3u);
            if (hf == 0) *rp = (*rp & 0xFFFF0000u) | val;
            else         *rp = (*rp & 0x0000FFFFu) | (val << 16);
        }
    }
}

} // namespace inkmk

#pragma once
// Common constants, data structures, and SM120 (Blackwell RTX 5090) PTX intrinsics for inkmk.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        abort(); \
    } \
} while (0)

#define CU_CK(x) do { \
    CUresult _r = (x); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; cuGetErrorString(_r, &_s); \
        fprintf(stderr, "CUDA driver error %s (%d) at %s:%d\n", _s ? _s : "?", (int)_r, __FILE__, __LINE__); \
        abort(); \
    } \
} while (0)

namespace inkmk {

using bf16 = __nv_bfloat16;

// ---- Model geometry: Inkling 2 Mini ----
static constexpr int D        = 2304;   // hidden_size
static constexpr int NL       = 24;     // stored layers
static constexpr int NVIS     = 48;     // layer visits (6 prelude + 12*3 core + 6 coda)
static constexpr int CORE0    = 6;
static constexpr int CORE1    = 18;
static constexpr int NCORE    = 12;
static constexpr int H        = 24;     // query heads
static constexpr int HKV      = 8;      // kv heads (GQA ratio = 3)
static constexpr int GQA      = 3;
static constexpr int DH       = 128;    // head_dim
static constexpr int DR       = 16;     // d_rel
static constexpr int EXT      = 1024;   // rel_extent / sliding_window
static constexpr int NE       = 128;    // routed experts
static constexpr int TOPK     = 8;      // experts per token
static constexpr int I2       = 1152;   // expert intermediate_size
static constexpr int V_PAD    = 201024; // padded vocab_size
static constexpr int V0       = 200058; // unpadded vocab_size
static constexpr int V_STRIPS = (V0 + 15) / 16; // 12504 strips (200064 rows)
static constexpr int RING     = 1152;   // local KV ring (1024 window + headroom)
static constexpr int CR       = 40;     // sconv history ring slots (supports rewind up to 37)
static constexpr int MAX_T    = 16;     // max rows in persistent megakernel verify step (K=1..16 or 8/16-node tree)
static constexpr int MAX_TASKS = 128;   // max distinct expert tasks for T<=16 (at most 128 experts, or split >8 cols)

// Fused QKVR projection padded to 16-row tile boundaries (never straddles x_q / x_k / x_v):
//   x_q: q [0..3072), r [3072..3456), gate [3456..6528), sink [6528..6552) padded to 6560 (410 strips)
//   x_k: k [6560..7584), dk [7584..7616) (64 local / 66 global strips)
//   x_v: v [7616..8640), dv [8640..8672) (64 local / 66 global strips)
static constexpr int R_Q      = 0;
static constexpr int R_R      = 3072;
static constexpr int R_GATE   = 3456;
static constexpr int R_SINK   = 6528;
static constexpr int R_K      = 6560;
static constexpr int R_DK     = 7584;
static constexpr int R_V      = 7616;
static constexpr int R_DV     = 8640;
static constexpr int QKVR_PAD = 8672;
static constexpr int Q_STRIPS = 410;    // 6560 / 16
static constexpr int KV_STRIPS_LOC = 64; // 1024 / 16
static constexpr int KV_STRIPS_GLB = 66; // 1056 / 16

static constexpr float EPS      = 1e-6f;
static constexpr float QK_CLIP  = 22.627416997969522f; // sqrt(512)
static constexpr float REL_CLIP = 8.0f;
static constexpr float INV_SQRT5 = 0.44721359549995793928f;
static constexpr float INV_SQRT128 = 0.08838834764831844055f;

// Persistent megakernel launch geometry for RTX 5090 (170 SMs, 100 KB max SMEM, 65536 regs/SM)
static constexpr int MK_GRID  = 170;
static constexpr int MK_TH    = 512;    // 16 warps/SM -> 128 regs/thread budget -> zero register spills
static constexpr int MK_WARPS = MK_TH / 32;

// Per-row descriptor supporting linear decode/verify AND arbitrary speculation trees!
// lag1, lag2, lag3: if >= 0, index of ancestor row in current batch (0..t-1);
//                   if < 0, read from conv history ring at absolute position -(lag + 1) (or 0 if pos < 0 -> -999999).
struct StepRow {
    int pos;                // absolute token position in sequence
    int tok;                // token id
    int kv_slot;            // logical KV slot (linear: pos; tree: base_pos + t)
    int lag1, lag2, lag3;   // sconv lag sources (>=0 batch idx, <0 ring pos -(lag+1); INT_MIN = zero pad)
    uint32_t anc_mask;      // bitmask of in-batch rows visible to row t (bit t always set)
    int ctx_before;         // committed KV positions [0 .. ctx_before - 1] visible before this batch
    float temp;             // sampling temperature (<=0 greedy)
    uint32_t seed;          // sampling seed
};

// Visit schedule metadata (48 visits)
struct VisitMeta {
    int layer;          // 0..23
    int pass;           // 0, 1, 2
    int is_global;      // 1 if layer in {5, 11, 17, 23}
    int is_first;       // 1 if layer % 6 == 0
    int is_fp8;         // 1 if layer >= 20
    int kv_idx;         // index into local (0..39) or global (0..7) KV pool
    int tap_idx;        // 0, 1, 2 if visit in {5, 23, 41}, else -1
    int nb_before;      // completed blocks before this visit (0..4)
    int bank_base;      // slot index of previous pass bank (2 or 4), -1 if pass==0
    int cur_base;       // slot index for current pass blocks (2 or 4) when core
    int next_layer;     // next visit's layer (or -1 if visit == 47)
    int next_looped;    // 1 if next visit has pass > 0
    int next_global;    // 1 if next visit is global
    int next_restart;   // 1 if next visit restarts core at layer 6 (discard next mix)
};

// ---- Scalar / BF16 helpers ----
__device__ __forceinline__ float bf16_to_f(uint16_t w) {
    return __uint_as_float((uint32_t)w << 16);
}
__device__ __forceinline__ uint16_t f_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bf16r(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    return (uint32_t)f_to_bf16_bits(lo) | ((uint32_t)f_to_bf16_bits(hi) << 16);
}
__device__ __forceinline__ float bf2_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf2_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ float sigmoidf_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- SM120 Streaming Memory Loads (L1::no_allocate + L2::256B prefetch = 2x faster GEMV on RTX 5090!) ----
__device__ __forceinline__ uint4 ldg_stream16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ldg_stream8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t ldg_stream4(const void* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ uint8_t ldg_stream1(const uint8_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(r) : "l"(p));
    return (uint8_t)r;
}

// ---- SM120 Tensor Core MMAs ----
// BF16: D[16x8] += A[16x16] * B[16x8]
__device__ __forceinline__ void mma_bf16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Native SM120 NVFP4 block-scaled: D[16x8] += A[16x64] * B[64x8], UE4M3 scale per 16 K
__device__ __forceinline__ void mma_nvfp4(
    float* d,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

// Native SM120 MXFP8 block-scaled: D[16x8] += A[16x32] * B[32x8], UE8M0 scale per 32 K
__device__ __forceinline__ void mma_mxfp8(
    float* d,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

// ---- Blackwell Native Quantization Conversions (first arg -> HIGH nibble/byte!) ----
__device__ __forceinline__ uint32_t cvt_e4m3x2_f32(float hi, float lo) {
    uint32_t r;
    asm volatile("{\n .reg .b16 t;\n cvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\n cvt.u32.u16 %0, t;\n}"
                 : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float hi, float lo) {
    uint32_t r;
    asm volatile("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u32.u8 %0, t;\n}"
                 : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// ---- GPU-Wide Cooperative Synchronization & 64-Bit Tagged Dataflow ----
__device__ __forceinline__ unsigned ld_relaxed_gpu_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned ld_acquire_gpu_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned atom_acqrel_gpu_add_u32(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void st_release_gpu_u32(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_gpu_u32(unsigned* p, unsigned v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acqrel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void st_tag64(uint2* p, uint32_t val, uint32_t tag) {
    unsigned long long w = ((unsigned long long)tag << 32) | (unsigned long long)val;
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ uint32_t poll_tag64(const uint2* p, uint32_t tag) {
    unsigned long long w;
    do {
        asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
    } while ((uint32_t)(w >> 32) != tag);
    return (uint32_t)w;
}

// Two-cache-line sense-reversing cooperative grid barrier (bar[0]=arrive counter, bar[32]=sense word on separate 128B line!).
// Eliminates L2 atomic-vs-spin cache-line thrashing AND removes redundant __threadfence() + fence.acq_rel.gpu!
__device__ __forceinline__ void grid_bar(unsigned* bar_ptr, unsigned& gen) {
    __syncthreads();
    gen += 1u;
    if (threadIdx.x == 0) {
        unsigned target = gen * (unsigned)gridDim.x;
        unsigned old = atom_acqrel_gpu_add_u32(&bar_ptr[0], 1u);
        if (old + 1u == target) {
            st_release_gpu_u32(&bar_ptr[32], gen);
        } else {
            while (ld_relaxed_gpu_u32(&bar_ptr[32]) != gen) {}
            (void)ld_acquire_gpu_u32(&bar_ptr[32]);
        }
    }
    __syncthreads();
}

// Named warp-group barrier (ids 1..15)
__device__ __forceinline__ void grp_sync(int id, int nthreads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}

// Warp-level sum / max
__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

// KV 16x16 MMA tile element offset (512 bytes per 16x16 bf16 tile)
__device__ __forceinline__ size_t kv_tile_elem_bf16(int r, int c) {
    return (size_t)(((r & 7) * 4 + ((c & 7) >> 1)) * 16 + ((r >> 3) + 2 * (c >> 3)) * 4 + (c & 1) * 2);
}
__device__ __forceinline__ size_t ktile_off(size_t slot, int kv_h, int d) {
    return (((slot >> 4) * HKV + kv_h) * 8 + (d >> 4)) * 512 + kv_tile_elem_bf16((int)(slot & 15), d & 15);
}
__device__ __forceinline__ size_t vtile_off(size_t slot, int kv_h, int d) {
    return (((slot >> 4) * HKV + kv_h) * 8 + (d >> 4)) * 512 + kv_tile_elem_bf16(d & 15, (int)(slot & 15));
}

// Exact Philox4x32-10 keyed Gumbel-Max noise for reproducible sampling independent of speculation!
__device__ __forceinline__ float philox_gumbel(uint32_t seed, uint32_t pos, uint32_t tok_id) {
    uint32_t c0 = tok_id, c1 = pos, c2 = 0x9E3779B9u, c3 = 0xBB67AE85u;
    uint32_t k0 = seed, k1 = seed ^ 0xA5A5A5A5u;
    #pragma unroll
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    // u in (0, 1) avoiding 0 and 1 exactly
    float u = ((float)(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

} // namespace inkmk

#pragma once
// Lightweight in-megakernel phase profiler (tracks per-phase nanoseconds via %globaltimer on block 0).
#include "common.cuh"

namespace inkmk {

enum ProfPhase : int {
    PROF_EMBED     = 0,
    PROF_PROLOGUE  = 1, // combine + mlp_sconv + stack + AttnRes + loop blend
    PROF_MSGZ      = 2, // hoisted pass-level loop messages (passes 1 & 2)
    PROF_QKVR      = 3, // QKVR GEMV (BF16 or W12)
    PROF_ATTN_PREP = 4, // q/r clip + K/V sconv + K clip + V norm + KV write + rel bias
    PROF_ATTN_CORE = 5, // tensor-core split-KV scores + softmax + PV + sink/gate
    PROF_OPROJ     = 6, // O-proj GEMV + fused attn_sconv
    PROF_MID       = 7, // AttnRes_mlp + loop blend + Router + Top-8 + Tasks + Act Quant
    PROF_W13       = 8, // Expert W13 + fused SwiGLU
    PROF_Q4A       = 9, // SwiGLU activation quant (NVFP4)
    PROF_W2        = 10, // Expert W2
    PROF_HEAD      = 11, // Final norm + output head + sampling
    PROF_NUM       = 12
};

static const char* PROF_NAMES[PROF_NUM] = {
    "embed", "prologue", "msgz", "qkvr", "attn_prep", "attn_core",
    "o_proj", "mid_route_q", "w13_swiglu", "q4_a", "w2", "head_samp"
};

__device__ __forceinline__ uint64_t gtimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

#ifdef INKMK_PROF
#define PROF_START(t0) uint64_t t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? gtimer_ns() : 0ull
#define PROF_END(prof_arr, phase, t0) do { \
    if (blockIdx.x == 0 && threadIdx.x == 0 && (prof_arr)) { \
        uint64_t _t1 = gtimer_ns(); \
        (prof_arr)[phase] += (_t1 - (t0)); \
        (t0) = _t1; \
    } \
} while (0)
#else
#define PROF_START(t0) ((void)0)
#define PROF_END(prof_arr, phase, t0) ((void)0)
#endif

} // namespace inkmk

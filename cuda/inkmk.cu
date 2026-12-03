// inkmk host-side CUDA management, weight loader/repacker, W12 builder, NVFP4 DSpark drafter, and C ABI.
#include "common.cuh"
#include "dspark.cuh"
#include "layout.cuh"
#include "megakernel.cuh"
#include "mkprof.cuh"
#include "quant.cuh"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkmk {

static inline bool is_global_layer(int l) { return l == 5 || l == 11 || l == 17 || l == 23; }

// Helper: swizzle a sub-matrix [R_src, C_slice] starting at column col_off of row-major [R_src, C_total]
__global__ void k_swizzle_bf16_colslice(
    const uint16_t* src, uint16_t* dst, int R_src, int C_total, int col_off, int C_slice
) {
    int s = blockIdx.y;
    int kb = blockIdx.x;
    int lane = threadIdx.x;
    int g = lane >> 2, q = lane & 3;
    int r0 = s * 16 + g, r1 = r0 + 8;
    int k0 = col_off + kb * 16 + 2 * q;
    int k1 = k0 + 8;

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (r0 < R_src) {
        a0 = (uint32_t)src[(size_t)r0 * C_total + k0] | ((uint32_t)src[(size_t)r0 * C_total + k0 + 1] << 16);
        a2 = (uint32_t)src[(size_t)r0 * C_total + k1] | ((uint32_t)src[(size_t)r0 * C_total + k1 + 1] << 16);
    }
    if (r1 < R_src) {
        a1 = (uint32_t)src[(size_t)r1 * C_total + k0] | ((uint32_t)src[(size_t)r1 * C_total + k0 + 1] << 16);
        a3 = (uint32_t)src[(size_t)r1 * C_total + k1] | ((uint32_t)src[(size_t)r1 * C_total + k1 + 1] << 16);
    }
    int KB = C_slice >> 4;
    uint4* out = reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(dst) + ((size_t)s * KB + kb) * 512 + lane * 16
    );
    *out = make_uint4(a0, a1, a2, a3);
}

// Build lossless W12 representation directly from swizzled BF16 tiles [S, U*4, 32, 16B]
static W12Mat build_w12_from_bf16(const uint16_t* bf16_tiles, int S, int C, cudaStream_t stream) {
    W12Mat m{};
    int KB = C >> 4;
    int U  = C >> 6;
    m.S = S; m.U = U;
    CK(cudaMalloc(&m.e0_base, (size_t)S * 16));
    CK(cudaMalloc(&m.data, (size_t)S * U * 1536));
    CK(cudaMalloc(&m.hdr, (size_t)S * U * sizeof(uint32_t)));

    k_w12_find_base_from_tiles<<<S, 512, 0, stream>>>(bf16_tiles, m.e0_base, KB);
    k_w12_pack_from_bf16_tiles<<<dim3(U, S), 32, 0, stream>>>(
        bf16_tiles, m.e0_base, m.data, m.hdr, nullptr, S, U, 0
    );

    std::vector<uint32_t> h_hdr((size_t)S * U);
    CK(cudaMemcpyAsync(h_hdr.data(), m.hdr, h_hdr.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));

    uint32_t total_esc = 0;
    for (size_t i = 0; i < h_hdr.size(); i++) {
        uint32_t cnt = h_hdr[i];
        if (cnt > 255u) {
            fprintf(stderr, "W12 unit %zu exceeded 255 escapes (%u)\n", i, cnt);
            abort();
        }
        h_hdr[i] = (cnt & 0xFFu) | (total_esc << 8);
        total_esc += cnt;
    }
    m.n_esc = (int)total_esc;
    CK(cudaMemcpyAsync(m.hdr, h_hdr.data(), h_hdr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    if (total_esc > 0) {
        CK(cudaMalloc(&m.esc, (size_t)total_esc * sizeof(uint32_t)));
        k_w12_pack_from_bf16_tiles<<<dim3(U, S), 32, 0, stream>>>(
            bf16_tiles, m.e0_base, m.data, m.hdr, m.esc, S, U, 1
        );
    }
    return m;
}

// Temporary staging for raw expert weights/scales/amaxes before swizzling
struct LayerStage {
    uint8_t* w13_raw = nullptr; uint8_t* w13_s_raw = nullptr;
    uint8_t* w2_raw  = nullptr; uint8_t* w2_s_raw  = nullptr;
    std::vector<float> w13_amax, w2_amax;
    float w13_den = 2688.0f, w2_den = 2688.0f;
    uint16_t* qkvr_dst = nullptr;
};

struct EngineState {
    EngineCtx ctx{};
    DraftCtx  dctx{};
    VisitMeta* d_V = nullptr; // GPU copy of ctx.V for k_compact_tree_state
    cudaStream_t stream = nullptr;
    LayerStage stage[NL];

    // Staging device buffer for swizzling BF16 matrices
    void* tmp_buf = nullptr;
    size_t tmp_cap = 0;

    // Temporary staging for DSpark mtp.* tensors + row-major unembed[V0, D] (freed at finalize!)
    uint16_t* unembed_rm_dev = nullptr;
    std::unordered_map<std::string, std::vector<uint8_t>> mtp_raw;

    // Pinned host transfer buffers (zero pageable bounce overhead!)
    int*      h_out_greedy = nullptr;
    int*      h_out_sample = nullptr;
    DraftOut* h_draft_out  = nullptr;
    float*    h_logits     = nullptr;

    // Track all cudaMalloc allocations for clean teardown
    std::vector<void*> allocs;

    int max_ctx = 4096;
    int use_w12 = 1;
    int head_mode_default = 2; // 2 = certified exact two-stage, 1 = full FP32
    int finalized = 0;

    template <typename T>
    T* dalloc(size_t count, bool zero = false) {
        void* p = nullptr;
        size_t bytes = count * sizeof(T);
        CK(cudaMalloc(&p, bytes));
        if (zero) CK(cudaMemset(p, 0, bytes));
        allocs.push_back(p);
        return reinterpret_cast<T*>(p);
    }

    void* get_tmp(size_t bytes) {
        if (bytes > tmp_cap) {
            if (tmp_buf) CK(cudaFree(tmp_buf));
            CK(cudaMalloc(&tmp_buf, bytes));
            tmp_cap = bytes;
        }
        return tmp_buf;
    }
};

// Build swizzled SM120 NVFP4 matrix directly from row-major BF16 [R, C] on GPU!
static Nvfp4Mat build_nvfp4_from_bf16_dev(
    EngineState* e, const uint16_t* rm_dev, int R, int C, int interleave_gu = 0
) {
    Nvfp4Mat m{};
    m.R = R; m.C = C;
    int R_pad = (R + 15) & ~15;
    int S = R_pad >> 4;
    int KB = C >> 6;

    uint32_t* d_amax = nullptr;
    CK(cudaMalloc(&d_amax, sizeof(uint32_t)));
    CK(cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), e->stream));
    k_bf16_absmax<<<170, 256, 0, e->stream>>>(rm_dev, (size_t)R * C, d_amax);
    uint32_t h_amax_u = 0;
    CK(cudaMemcpyAsync(&h_amax_u, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));
    CK(cudaFree(d_amax));
    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_u, sizeof(float));
    if (amax < 1e-8f) amax = 1.0f;
    m.outer = amax * (1.0f / 2688.0f);

    uint8_t *raw_c = nullptr, *raw_s = nullptr;
    CK(cudaMalloc(&raw_c, (size_t)R_pad * (C >> 1)));
    CK(cudaMalloc(&raw_s, (size_t)R_pad * (C >> 4)));
    int nq = C >> 2;
    k_quant_bf16_to_nvfp4_raw<<<dim3(R_pad, (nq + 255) / 256), 256, 0, e->stream>>>(
        rm_dev, raw_c, raw_s, R, C, amax, interleave_gu
    );
    CK(cudaGetLastError());

    m.w = e->dalloc<uint8_t>((size_t)S * KB * 512);
    m.s = e->dalloc<uint8_t>((size_t)S * KB * 64);
    k_swizzle_nvfp4<<<dim3(KB, S, 1), 32, 0, e->stream>>>(raw_c, raw_s, m.w, m.s, R_pad, C);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(e->stream));
    CK(cudaFree(raw_c));
    CK(cudaFree(raw_s));
    return m;
}

static void init_visit_schedule(EngineCtx& ctx) {
    int loc_i = 0, glb_i = 0;
    int idx = 0;
    auto push = [&](int layer, int pass) {
        VisitMeta& vm = ctx.V[idx];
        vm.layer     = layer;
        vm.pass      = pass;
        vm.is_global = is_global_layer(layer) ? 1 : 0;
        vm.is_first  = (layer % 6 == 0) ? 1 : 0;
        vm.is_fp8    = (layer >= 20) ? 1 : 0;
        vm.kv_idx    = vm.is_global ? glb_i++ : loc_i++;
        vm.tap_idx   = (idx == 5) ? 0 : ((idx == 23) ? 1 : ((idx == 41) ? 2 : -1));
        vm.bank_base = (pass == 1) ? 2 : ((pass == 2) ? 4 : -1);
        vm.cur_base  = (pass == 1) ? 4 : 2;
        vm.nb_before = layer / 6;
        idx++;
    };
    for (int l = 0; l < 6; l++) push(l, 0);
    for (int p = 0; p < 3; p++)
        for (int l = 6; l < 18; l++) push(l, p);
    for (int l = 18; l < 24; l++) push(l, 0);

    for (int v = 0; v < NVIS; v++) {
        VisitMeta& vm = ctx.V[v];
        if (v == NVIS - 1) {
            vm.next_layer   = -1;
            vm.next_looped  = 0;
            vm.next_global  = 0;
            vm.next_restart = 0;
        } else {
            const VisitMeta& nv = ctx.V[v + 1];
            vm.next_layer   = nv.layer;
            vm.next_looped  = (nv.pass > 0) ? 1 : 0;
            vm.next_global  = nv.is_global;
            vm.next_restart = (nv.layer == CORE0 && nv.pass > 0) ? 1 : 0;
        }
    }
}

static bool parse_layer_prefix(const std::string& name, int& layer_out, std::string& rest_out) {
    const std::string pfx = "model.llm.layers.";
    if (name.rfind(pfx, 0) != 0) return false;
    size_t dot = name.find('.', pfx.size());
    if (dot == std::string::npos) return false;
    layer_out = std::stoi(name.substr(pfx.size(), dot - pfx.size()));
    rest_out = name.substr(dot + 1);
    return layer_out >= 0 && layer_out < NL;
}

} // namespace inkmk

using namespace inkmk;

extern "C" {

void* inkmk_new(int max_ctx) {
    auto* e = new EngineState();
    e->max_ctx = ((max_ctx + 15) / 16) * 16;
    if (e->max_ctx < 2048) e->max_ctx = 2048;
    e->ctx.max_ctx = e->max_ctx;

    // Verify cooperative launch support & SM count on this GPU
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    fprintf(stderr, "inkmk: GPU=%s SMs=%d maxSmem=%zuKB CC=%d.%d\n",
            prop.name, prop.multiProcessorCount, prop.sharedMemPerBlockOptin / 1024, prop.major, prop.minor);
    if (prop.multiProcessorCount < MK_GRID) {
        fprintf(stderr, "inkmk: expected >= %d SMs (RTX 5090), got %d\n", MK_GRID, prop.multiProcessorCount);
        abort();
    }

    // Opt-in 64 KB dynamic SMEM for all 6 target megakernel templates + persistent DSpark megakernel!
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<false,  1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<false,  8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<false, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<true,   1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<true,   8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_inkling2_megakernel<true,  16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MkSmem)));
    CK(cudaFuncSetAttribute(k_dspark_megakernel,              cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(DSparkSmem)));

    CK(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking));
    init_visit_schedule(e->ctx);
    e->d_V = e->dalloc<VisitMeta>(NVIS);
    CK(cudaMemcpy(e->d_V, e->ctx.V, NVIS * sizeof(VisitMeta), cudaMemcpyHostToDevice));

    // Pre-allocate fused qkvr swizzled buffers per layer
    for (int l = 0; l < NL; l++) {
        LayerWeights& lw = e->ctx.L[l];
        lw.is_global = is_global_layer(l) ? 1 : 0;
        lw.is_fp8    = (l >= 20) ? 1 : 0;
        lw.kv_strips = lw.is_global ? KV_STRIPS_GLB : KV_STRIPS_LOC;
        lw.qkvr_strips = Q_STRIPS + 2 * lw.kv_strips;
        uint16_t* qbuf = e->dalloc<uint16_t>((size_t)lw.qkvr_strips * (D / 16) * 256, true);
        lw.qkvr_bf16 = qbuf;
        e->stage[l].qkvr_dst = qbuf;
    }

    // Allocate KV caches (16x16 BF16 tiled)
    e->ctx.kv_loc_stride = (size_t)(RING / 16) * HKV * 8 * 512;
    e->ctx.kv_glb_stride = (size_t)(e->max_ctx / 16) * HKV * 8 * 512;
    e->ctx.kv_loc_k = e->dalloc<uint8_t>(40 * e->ctx.kv_loc_stride, true);
    e->ctx.kv_loc_v = e->dalloc<uint8_t>(40 * e->ctx.kv_loc_stride, true);
    e->ctx.kv_glb_k = e->dalloc<uint8_t>(8  * e->ctx.kv_glb_stride, true);
    e->ctx.kv_glb_v = e->dalloc<uint8_t>(8  * e->ctx.kv_glb_stride, true);

    // Conv history rings (all BF16!)
    e->ctx.ring_k = e->dalloc<uint16_t>((size_t)NVIS * CR * 1024, true);
    e->ctx.ring_v = e->dalloc<uint16_t>((size_t)NVIS * CR * 1024, true);
    e->ctx.ring_a = e->dalloc<uint16_t>((size_t)NVIS * CR * D, true);
    e->ctx.ring_m = e->dalloc<uint16_t>((size_t)NVIS * CR * D, true);

    // Persistent activation scratch (FP32 residual stack + tiny L2-resident 170-SM controller/router scratch)
    e->ctx.stack             = e->dalloc<float>((size_t)6 * MAX_T * D, true);
    e->ctx.prelude_dest      = e->dalloc<float>((size_t)MAX_T * D, true);
    e->ctx.prelude_dest_bf16 = e->dalloc<uint16_t>((size_t)MAX_T * D, true);
    e->ctx.mix_fp32          = e->dalloc<float>((size_t)3 * MAX_T * D, true);
    e->ctx.ctl_dest_bf16     = e->dalloc<uint16_t>((size_t)3 * MAX_T * D, true);
    e->ctx.msg_fp32          = e->dalloc<float>((size_t)NCORE * 4 * MAX_T * D, true);
    e->ctx.h_msg_fp32        = e->dalloc<float>((size_t)NCORE * 4 * MAX_T * 64, true);
    e->ctx.ctl_h_part        = e->dalloc<float>((size_t)3 * 4 * 9 * MAX_T * 16, true);
    e->ctx.ctl_x_fp32        = e->dalloc<float>((size_t)3 * MAX_T * D, true);
    e->ctx.ctl_ss_part       = e->dalloc<float>((size_t)3 * MAX_T * (D / 16), true);
    e->ctx.ctl_h             = e->dalloc<uint16_t>((size_t)3 * MAX_T * 64, true);
    e->ctx.x_in              = e->dalloc<uint16_t>((size_t)3 * MAX_T * D, true);
    e->ctx.proj              = e->dalloc<uint16_t>((size_t)MAX_T * QKVR_PAD, true);
    e->ctx.q_clip            = e->dalloc<uint16_t>((size_t)MAX_T * H * DH, true);
    e->ctx.rel_bias          = e->dalloc<uint16_t>((size_t)MAX_T * H * EXT, true);
    e->ctx.attn_part_o       = e->dalloc<float>((size_t)MAX_T * H * 8 * DH, true);
    e->ctx.attn_part_ml      = e->dalloc<float>((size_t)MAX_T * H * 8 * 2, true);
    e->ctx.att_y             = e->dalloc<uint16_t>((size_t)MAX_T * H * DH, true);
    e->ctx.attn_raw          = e->dalloc<uint16_t>((size_t)MAX_T * D, true);
    e->ctx.attn_out          = e->dalloc<uint16_t>((size_t)MAX_T * D, true);

    // MoE scratch
    e->ctx.rlog        = e->dalloc<float>((size_t)MAX_T * NE, true);
    e->ctx.rlog_part   = e->dalloc<float>((size_t)8 * 16 * MAX_T * 16, true);
    e->ctx.route_ids   = e->dalloc<int>((size_t)MAX_T * TOPK, true);
    e->ctx.route_gamma = e->dalloc<float>((size_t)MAX_T * TOPK, true);
    e->ctx.tasks       = e->dalloc<ExpertTask>(MAX_TASKS, true);
    e->ctx.ntasks      = e->dalloc<int>(1, true);
    e->ctx.xq_code     = e->dalloc<uint8_t>((size_t)MAX_T * D, true);
    e->ctx.xq_scale    = e->dalloc<uint8_t>((size_t)MAX_T * (D / 16), true);
    e->ctx.xq_amax     = e->dalloc<float>(MAX_T, true);
    e->ctx.gu_a        = e->dalloc<uint16_t>((size_t)MAX_T * TOPK * I2, true);
    e->ctx.a_amax_u32  = e->dalloc<uint32_t>((size_t)MAX_T * TOPK, true);
    e->ctx.aq_code     = e->dalloc<uint8_t>((size_t)MAX_T * TOPK * I2, true);
    e->ctx.aq_scale    = e->dalloc<uint8_t>((size_t)MAX_T * TOPK * (I2 / 16), true);
    e->ctx.down        = e->dalloc<uint16_t>((size_t)MAX_T * TOPK * D, true);
    e->ctx.moe_comb    = e->dalloc<uint16_t>((size_t)MAX_T * D, true);
    e->ctx.aux_taps    = e->dalloc<uint16_t>((size_t)4 * MAX_T * D, true);

    // Head & sampling buffers
    e->ctx.logits_buf  = e->dalloc<float>((size_t)MAX_T * V0, true);
    e->ctx.head_part_v = e->dalloc<float>((size_t)MAX_T * MK_GRID, true);
    e->ctx.head_part_i = e->dalloc<int>((size_t)MAX_T * MK_GRID, true);
    e->ctx.head_samp_v = e->dalloc<float>((size_t)MAX_T * MK_GRID, true);
    e->ctx.head_samp_i = e->dalloc<int>((size_t)MAX_T * MK_GRID, true);
    e->ctx.head_hnorm  = e->dalloc<float>((size_t)MAX_T * 2, true);
    e->ctx.head_thr    = e->dalloc<float>((size_t)MAX_T * 2, true);
    e->ctx.head_cand   = e->dalloc<int>(4096, true);
    e->ctx.head_ncand  = e->dalloc<int>(1, true);
    e->ctx.out_greedy  = e->dalloc<int>(MAX_T, true);
    e->ctx.out_sample  = e->dalloc<int>(MAX_T, true);

    e->ctx.bar  = e->dalloc<unsigned>(64, true); // 256 B: bar[0]=arrive, bar[32]=sense (separate 128B L2 lines!), bar[1]=persisted gen
    e->ctx.prof = e->dalloc<uint64_t>(PROF_NUM, true);

    CK(cudaHostAlloc(&e->h_out_greedy, MAX_T * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&e->h_out_sample, MAX_T * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&e->h_draft_out,  sizeof(DraftOut),    cudaHostAllocDefault));

    return e;
}

void inkmk_upload(void* ptr, const char* cname, const void* data, size_t bytes) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    std::string name(cname);
    if (name.rfind("mtp.", 0) == 0) {
        std::vector<uint8_t> v(bytes);
        std::memcpy(v.data(), data, bytes);
        e->mtp_raw.emplace(name.substr(4), std::move(v));
        return;
    }
    auto copy_raw_bf16 = [&](const uint16_t*& field) {
        uint16_t* d = e->dalloc<uint16_t>(bytes / 2);
        CK(cudaMemcpyAsync(d, data, bytes, cudaMemcpyHostToDevice, e->stream));
        field = d;
    };
    auto copy_scaled_f32 = [&](const float*& field, float scale) {
        size_t n = bytes / sizeof(float);
        std::vector<float> tmp(n);
        std::memcpy(tmp.data(), data, bytes);
        for (size_t i = 0; i < n; i++) tmp[i] *= scale;
        float* d = e->dalloc<float>(n);
        CK(cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice));
        field = d;
    };
    auto swizzle_to = [&](uint16_t* dst, int R_src, int C, int strip_off) {
        void* tmp = e->get_tmp(bytes);
        CK(cudaMemcpyAsync(tmp, data, bytes, cudaMemcpyHostToDevice, e->stream));
        int S = (R_src + 15) / 16, KB = C / 16;
        k_swizzle_bf16<<<dim3(KB, S), 32, 0, e->stream>>>(
            reinterpret_cast<const uint16_t*>(tmp), dst, R_src, C, strip_off
        );
        CK(cudaStreamSynchronize(e->stream));
    };

    constexpr float INV_48 = 1.0f / 48.0f;

    // Global tensors
    if (name == "model.llm.embed.weight") { copy_raw_bf16(e->ctx.embed); return; }
    if (name == "model.llm.embed_norm.weight") { copy_raw_bf16(e->ctx.embed_norm); return; }
    if (name == "model.llm.norm.weight") { copy_raw_bf16(e->ctx.final_norm); return; }
    if (name == "model.llm.attn_res.output_query") { copy_scaled_f32(e->ctx.output_q, INV_48); return; }

    if (name == "model.llm.unembed.weight") {
        // Upload full raw [V_PAD, D] into tmp, swizzle first V0 rows -> unembed AND build certified MXFP8 head sketch!
        void* tmp = e->get_tmp(bytes);
        CK(cudaMemcpyAsync(tmp, data, bytes, cudaMemcpyHostToDevice, e->stream));
        uint16_t* un = e->dalloc<uint16_t>((size_t)V_STRIPS * (D / 16) * 256, true);
        k_swizzle_bf16<<<dim3(D / 16, V_STRIPS), 32, 0, e->stream>>>(
            reinterpret_cast<const uint16_t*>(tmp), un, V0, D, 0
        );
        e->ctx.unembed = un;

        e->ctx.head_sk.w_fp8   = e->dalloc<uint8_t>((size_t)V_STRIPS * (D / 32) * 512, true);
        e->ctx.head_sk.s_fp8   = e->dalloc<uint8_t>((size_t)V_STRIPS * (D / 32) * 16, true);
        e->ctx.head_sk.row_err = e->dalloc<float>(V0, true);
        e->ctx.head_sk.row_nrm = e->dalloc<float>(V0, true);
        k_quant_bf16_to_mxfp8_err<<<V_STRIPS, 512, 0, e->stream>>>(
            reinterpret_cast<const uint16_t*>(tmp),
            e->ctx.head_sk.w_fp8, e->ctx.head_sk.s_fp8,
            e->ctx.head_sk.row_err, e->ctx.head_sk.row_nrm,
            V0, D
        );
        // Save temporary row-major unembed[V0, D] for DSpark NVFP4 unembed quantization & M folding (freed at finalize!)
        CK(cudaMalloc(&e->unembed_rm_dev, (size_t)V0 * D * sizeof(uint16_t)));
        CK(cudaMemcpyAsync(e->unembed_rm_dev, tmp, (size_t)V0 * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, e->stream));
        CK(cudaStreamSynchronize(e->stream));
        return;
    }

    if (name.rfind("model.llm.attn_res.attn_queries.", 0) == 0) {
        int m = std::stoi(name.substr(strlen("model.llm.attn_res.attn_queries.")));
        if (m >= 0 && m + 1 < NL) copy_scaled_f32(e->ctx.L[m + 1].attn_q, INV_48);
        return;
    }
    if (name.rfind("model.llm.attn_res.mlp_queries.", 0) == 0) {
        int n = std::stoi(name.substr(strlen("model.llm.attn_res.mlp_queries.")));
        if (n >= 0 && n < NL) copy_scaled_f32(e->ctx.L[n].mlp_q, INV_48);
        return;
    }
    if (name == "model.llm.middle_cycle_cross_pass_queries") {
        const float* buf = nullptr;
        copy_scaled_f32(buf, INV_48);
        for (int j = 0; j < NCORE; j++) {
            e->ctx.L[CORE0 + j].msg_q[0] = buf + (size_t)(2 * j + 0) * D;
            e->ctx.L[CORE0 + j].msg_q[3] = buf + (size_t)(2 * j + 1) * D;
        }
        return;
    }
    if (name == "model.llm.middle_cycle_cross_pass_kv_queries") {
        const float* buf = nullptr;
        copy_scaled_f32(buf, INV_48);
        for (int j = 0; j < NCORE; j++) {
            e->ctx.L[CORE0 + j].msg_q[1] = buf + (size_t)(2 * j + 0) * D;
            e->ctx.L[CORE0 + j].msg_q[2] = buf + (size_t)(2 * j + 1) * D;
        }
        return;
    }

    int l = -1;
    std::string rest;
    if (!parse_layer_prefix(name, l, rest)) return;
    LayerWeights& L = e->ctx.L[l];
    LayerStage& st  = e->stage[l];

    // QKVR projections
    if (rest == "attn.wq_du.weight")          { swizzle_to(st.qkvr_dst, 3072, D, R_Q / 16); return; }
    if (rest == "attn.wr_du.weight")          { swizzle_to(st.qkvr_dst,  384, D, R_R / 16); return; }
    if (rest == "attn.gate_attn.weight")      { swizzle_to(st.qkvr_dst, 3072, D, R_GATE / 16); return; }
    if (rest == "attn.attn_sink_proj.weight") { swizzle_to(st.qkvr_dst,   24, D, R_SINK / 16); return; }
    if (rest == "attn.wk_dv.weight")          { swizzle_to(st.qkvr_dst, 1024, D, Q_STRIPS); return; }
    if (rest == "attn.k_sconv.weight_proj")   { swizzle_to(st.qkvr_dst,   32, D, Q_STRIPS + 64); return; }
    if (rest == "attn.wv_dv.weight")          { swizzle_to(st.qkvr_dst, 1024, D, Q_STRIPS + L.kv_strips); return; }
    if (rest == "attn.v_sconv.weight_proj")   { swizzle_to(st.qkvr_dst,   32, D, Q_STRIPS + L.kv_strips + 64); return; }

    if (rest == "attn.wo_ud.weight") {
        uint16_t* wo = e->dalloc<uint16_t>((size_t)(D / 16) * (3072 / 16) * 256);
        swizzle_to(wo, D, 3072, 0);
        L.wo_bf16 = wo;
        return;
    }

    // Small attention tensors & norms
    if (rest == "attn.q_l2_clip.scale")       { copy_raw_bf16(L.q_scale); return; }
    if (rest == "attn.rel_l2_clip.scale")     { copy_raw_bf16(L.r_scale); return; }
    if (rest == "attn.rel_logits_proj.proj")  { copy_raw_bf16(L.rel_proj); return; }
    if (rest == "attn.k_sconv.weight" || rest == "attn.k_sconv.static_w") { copy_raw_bf16(L.k_sconv_w); return; }
    if (rest == "attn.v_sconv.weight" || rest == "attn.v_sconv.static_w") { copy_raw_bf16(L.v_sconv_w); return; }
    if (rest == "attn_sconv.weight")          { copy_raw_bf16(L.attn_sconv_w); return; }
    if (rest == "mlp_sconv.weight")           { copy_raw_bf16(L.mlp_sconv_w); return; }
    if (rest == "mlp_norm.weight")            { copy_raw_bf16(L.mlp_norm); return; }
    if (rest == "attn_norm.weight") {
        copy_raw_bf16(L.attn_norm[0]);
        L.attn_norm[1] = L.attn_norm[0];
        L.attn_norm[2] = L.attn_norm[0];
        return;
    }
    if (rest == "q_input_norm.weight") { copy_raw_bf16(L.attn_norm[0]); return; }
    if (rest == "k_input_norm.weight") { copy_raw_bf16(L.attn_norm[1]); return; }
    if (rest == "v_input_norm.weight") { copy_raw_bf16(L.attn_norm[2]); return; }

    // Loop controllers (layers 6..17)
    if (rest.rfind("controllers.", 0) == 0) {
        int s = -1;
        std::string sub;
        if (rest.rfind("controllers.attn.", 0) == 0) { s = 0; sub = rest.substr(strlen("controllers.attn.")); }
        else if (rest.rfind("controllers.k.", 0) == 0) { s = 1; sub = rest.substr(strlen("controllers.k.")); }
        else if (rest.rfind("controllers.v.", 0) == 0) { s = 2; sub = rest.substr(strlen("controllers.v.")); }
        else if (rest.rfind("controllers.mlp.", 0) == 0) { s = 3; sub = rest.substr(strlen("controllers.mlp.")); }
        if (s < 0) return;

        if (sub == "down_weight") {
            void* tmp = e->get_tmp(bytes);
            CK(cudaMemcpyAsync(tmp, data, bytes, cudaMemcpyHostToDevice, e->stream));
            uint16_t* dlo = e->dalloc<uint16_t>((size_t)4 * (D / 16) * 256);
            uint16_t* dhi = e->dalloc<uint16_t>((size_t)4 * (D / 16) * 256);
            k_swizzle_bf16_colslice<<<dim3(D / 16, 4), 32, 0, e->stream>>>(
                reinterpret_cast<const uint16_t*>(tmp), dlo, 64, 2 * D, 0, D
            );
            k_swizzle_bf16_colslice<<<dim3(D / 16, 4), 32, 0, e->stream>>>(
                reinterpret_cast<const uint16_t*>(tmp), dhi, 64, 2 * D, D, D
            );
            CK(cudaStreamSynchronize(e->stream));
            L.ctl_down_lo[s] = dlo;
            L.ctl_down_hi[s] = dhi;
            return;
        }
        if (sub == "gain_weight") {
            uint16_t* dst = e->dalloc<uint16_t>((size_t)(D / 16) * 4 * 256);
            swizzle_to(dst, D, 64, 0);
            L.ctl_gain[s] = dst;
            return;
        }
        if (sub == "forget_weight") {
            uint16_t* dst = e->dalloc<uint16_t>((size_t)(D / 16) * 4 * 256);
            swizzle_to(dst, D, 64, 0);
            L.ctl_forget[s] = dst;
            return;
        }
    }

    // Router
    if (rest == "mlp.gate.weight") {
        uint16_t* dst = e->dalloc<uint16_t>((size_t)(NE / 16) * (D / 16) * 256);
        swizzle_to(dst, NE, D, 0);
        L.router_w = dst;
        return;
    }
    if (rest == "mlp.gate.bias") {
        float* d = e->dalloc<float>(NE);
        CK(cudaMemcpy(d, data, bytes, cudaMemcpyHostToDevice));
        L.router_b = d;
        return;
    }

    // Experts: stage raw weight + scale, then swizzle as soon as BOTH arrive so peak VRAM stays low!
    auto try_swizzle_expert = [&](bool is_w2) {
        uint8_t*& rw = is_w2 ? st.w2_raw   : st.w13_raw;
        uint8_t*& rs = is_w2 ? st.w2_s_raw : st.w13_s_raw;
        if (!rw || !rs) return;
        int C = is_w2 ? I2 : D;
        if (!L.is_fp8) {
            int KB = C / 64;
            uint8_t* dw = e->dalloc<uint8_t>((size_t)NE * (D / 16) * KB * 512);
            uint8_t* ds = e->dalloc<uint8_t>((size_t)NE * (D / 16) * KB * 64);
            k_swizzle_nvfp4<<<dim3(KB, D / 16, NE), 32, 0, e->stream>>>(rw, rs, dw, ds, D, C);
            CK(cudaStreamSynchronize(e->stream));
            if (is_w2) { L.w2_w = dw; L.w2_s = ds; } else { L.w13_w = dw; L.w13_s = ds; }
        } else {
            int KB = C / 32;
            uint8_t* dw = e->dalloc<uint8_t>((size_t)NE * (D / 16) * KB * 512);
            uint8_t* ds = e->dalloc<uint8_t>((size_t)NE * (D / 16) * KB * 16);
            k_swizzle_mxfp8<<<dim3(KB, D / 16, NE), 32, 0, e->stream>>>(rw, rs, dw, ds, D, C);
            CK(cudaStreamSynchronize(e->stream));
            if (is_w2) { L.w2_w = dw; L.w2_s = ds; } else { L.w13_w = dw; L.w13_s = ds; }
        }
        CK(cudaFree(rw)); rw = nullptr;
        CK(cudaFree(rs)); rs = nullptr;
    };

    if (rest == "mlp.experts.w13_weight") {
        CK(cudaMalloc(&st.w13_raw, bytes));
        CK(cudaMemcpy(st.w13_raw, data, bytes, cudaMemcpyHostToDevice));
        try_swizzle_expert(false);
        return;
    }
    if (rest == "mlp.experts.w13_weight_scale") {
        CK(cudaMalloc(&st.w13_s_raw, bytes));
        CK(cudaMemcpy(st.w13_s_raw, data, bytes, cudaMemcpyHostToDevice));
        try_swizzle_expert(false);
        return;
    }
    if (rest == "mlp.experts.w2_weight") {
        CK(cudaMalloc(&st.w2_raw, bytes));
        CK(cudaMemcpy(st.w2_raw, data, bytes, cudaMemcpyHostToDevice));
        try_swizzle_expert(true);
        return;
    }
    if (rest == "mlp.experts.w2_weight_scale") {
        CK(cudaMalloc(&st.w2_s_raw, bytes));
        CK(cudaMemcpy(st.w2_s_raw, data, bytes, cudaMemcpyHostToDevice));
        try_swizzle_expert(true);
        return;
    }
    if (rest == "mlp.experts.w13_weight_amax") {
        st.w13_amax.resize(NE);
        std::memcpy(st.w13_amax.data(), data, NE * sizeof(float));
        return;
    }
    if (rest == "mlp.experts.w13_weight_outer_scale_denominator") {
        std::memcpy(&st.w13_den, data, sizeof(float));
        return;
    }
    if (rest == "mlp.experts.w2_weight_amax") {
        st.w2_amax.resize(NE);
        std::memcpy(st.w2_amax.data(), data, NE * sizeof(float));
        return;
    }
    if (rest == "mlp.experts.w2_weight_outer_scale_denominator") {
        std::memcpy(&st.w2_den, data, sizeof(float));
        return;
    }
}

void inkmk_finalize(void* ptr, int build_w12) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    if (e->tmp_buf) { CK(cudaFree(e->tmp_buf)); e->tmp_buf = nullptr; e->tmp_cap = 0; }

    // Upload pre-multiplied NVFP4 outer scales: amax[e] / (1536.0f * den)
    for (int l = 0; l < NL; l++) {
        LayerWeights& L = e->ctx.L[l];
        LayerStage& st  = e->stage[l];
        if (!L.is_fp8) {
            std::vector<float> s13(NE), s2(NE);
            float inv13 = 1.0f / (1536.0f * st.w13_den);
            float inv2  = 1.0f / (1536.0f * st.w2_den);
            for (int i = 0; i < NE; i++) {
                s13[i] = st.w13_amax[i] * inv13;
                s2[i]  = st.w2_amax[i] * inv2;
            }
            float* d13 = e->dalloc<float>(NE);
            float* d2  = e->dalloc<float>(NE);
            CK(cudaMemcpy(d13, s13.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d2,  s2.data(),  NE * sizeof(float), cudaMemcpyHostToDevice));
            L.w13_scale = d13;
            L.w2_scale  = d2;
        }
    }

    // Build lossless W12 (12-bit BF16) for all 24 layers' qkvr & wo!
    if (build_w12) {
        size_t total_esc = 0;
        for (int l = 0; l < NL; l++) {
            LayerWeights& L = e->ctx.L[l];
            L.qkvr_w12 = build_w12_from_bf16(L.qkvr_bf16, L.qkvr_strips, D, e->stream);
            L.wo_w12   = build_w12_from_bf16(L.wo_bf16, D / 16, 3072, e->stream);
            total_esc += (size_t)L.qkvr_w12.n_esc + (size_t)L.wo_w12.n_esc;
            e->allocs.push_back(L.qkvr_w12.data);
            e->allocs.push_back(L.qkvr_w12.e0_base);
            e->allocs.push_back(L.qkvr_w12.hdr);
            if (L.qkvr_w12.esc) e->allocs.push_back(L.qkvr_w12.esc);
            e->allocs.push_back(L.wo_w12.data);
            e->allocs.push_back(L.wo_w12.e0_base);
            e->allocs.push_back(L.wo_w12.hdr);
            if (L.wo_w12.esc) e->allocs.push_back(L.wo_w12.esc);
        }
        fprintf(stderr, "inkmk: built lossless W12 for 24 layers (total escapes=%zu, saves 0.65 GB/pass)\n", total_esc);
    }

    // ---- Finalize NVFP4 DSpark Drafter (if mtp.safetensors was uploaded!) ----
    if (e->mtp_raw.count("fuse_weight")) {
        DraftCtx& d = e->dctx;
        d.enabled    = 1;
        d.max_ctx    = e->max_ctx;
        d.embed      = e->ctx.embed;
        d.embed_norm = e->ctx.embed_norm;
        d.aux_taps   = e->ctx.aux_taps;

        auto get_mtp = [&](const std::string& k) -> const std::vector<uint8_t>& {
            auto it = e->mtp_raw.find(k);
            if (it == e->mtp_raw.end()) {
                fprintf(stderr, "inkmk: missing mtp tensor %s\n", k.c_str());
                abort();
            }
            return it->second;
        };
        auto copy_mtp_bf16 = [&](const std::string& k) -> const uint16_t* {
            const auto& v = get_mtp(k);
            uint16_t* dst = e->dalloc<uint16_t>(v.size() / 2);
            CK(cudaMemcpy(dst, v.data(), v.size(), cudaMemcpyHostToDevice));
            return dst;
        };
        auto cat_nvfp4 = [&](const std::vector<std::string>& keys, int R, int C, int interleave_gu = 0) -> Nvfp4Mat {
            size_t tot = 0;
            for (const auto& k : keys) tot += get_mtp(k).size();
            uint16_t* dtmp = nullptr;
            CK(cudaMalloc(&dtmp, tot));
            size_t off = 0;
            for (const auto& k : keys) {
                const auto& v = get_mtp(k);
                CK(cudaMemcpyAsync((uint8_t*)dtmp + off, v.data(), v.size(), cudaMemcpyHostToDevice, e->stream));
                off += v.size();
            }
            Nvfp4Mat m = build_nvfp4_from_bf16_dev(e, dtmp, R, C, interleave_gu);
            CK(cudaFree(dtmp));
            return m;
        };
        auto L_ = [](int i, const char* n) { return "layers." + std::to_string(i) + "." + n; };

        // alpha = bf16(softmax(fuse_weight, dim=-1))
        {
            const auto& fw_b = get_mtp("fuse_weight");
            const uint16_t* fw_u = reinterpret_cast<const uint16_t*>(fw_b.data());
            float fw[16], al[16];
            for (int i = 0; i < 16; i++) { uint32_t u = (uint32_t)fw_u[i] << 16; std::memcpy(&fw[i], &u, 4); }
            for (int r = 0; r < 4; r++) {
                float mx = fw[r * 4], sm = 0.0f;
                for (int k = 1; k < 4; k++) mx = std::max(mx, fw[r * 4 + k]);
                for (int k = 0; k < 4; k++) sm += std::exp(fw[r * 4 + k] - mx);
                for (int k = 0; k < 4; k++) {
                    float v = std::exp(fw[r * 4 + k] - mx) / sm;
                    uint32_t u; std::memcpy(&u, &v, 4);
                    u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u;
                    std::memcpy(&al[r * 4 + k], &u, 4);
                }
            }
            float* da = e->dalloc<float>(16);
            CK(cudaMemcpy(da, al, 16 * sizeof(float), cudaMemcpyHostToDevice));
            d.alpha = da;
        }

        // ctx_norm[4][D] & kcn[3][DH]
        {
            std::vector<uint16_t> cn(4 * D), kcn_v(3 * DH);
            for (int i = 0; i < 3; i++) {
                std::memcpy(cn.data() + i * D, get_mtp(L_(i, "dflare_norm.weight")).data(), D * 2);
                std::memcpy(kcn_v.data() + i * DH, get_mtp(L_(i, "self_attn.k_norm_ctx.weight")).data(), DH * 2);
            }
            std::memcpy(cn.data() + 3 * D, get_mtp("markov_head.dflare_norm.weight").data(), D * 2);
            uint16_t* dcn = e->dalloc<uint16_t>(4 * D);
            uint16_t* dkcn = e->dalloc<uint16_t>(3 * DH);
            CK(cudaMemcpy(dcn, cn.data(), cn.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dkcn, kcn_v.data(), kcn_v.size() * 2, cudaMemcpyHostToDevice));
            d.ctx_norm = dcn;
            d.kcn = dkcn;
        }

        // kvctx [6144, D] NVFP4
        d.kvctx = cat_nvfp4({
            L_(0, "self_attn.k_proj_ctx.weight"), L_(0, "self_attn.v_proj_ctx.weight"),
            L_(1, "self_attn.k_proj_ctx.weight"), L_(1, "self_attn.v_proj_ctx.weight"),
            L_(2, "self_attn.k_proj_ctx.weight"), L_(2, "self_attn.v_proj_ctx.weight")
        }, 6144, D, 0);

        // 3 dense layers -> ALL native SM120 NVFP4 (with interleaved gate/up for fused register SiLU!)
        for (int i = 0; i < 3; i++) {
            d.qkv[i]  = cat_nvfp4({L_(i, "self_attn.q_proj.weight"), L_(i, "self_attn.k_proj.weight"), L_(i, "self_attn.v_proj.weight")}, DQ + 2 * DKV, D, 0);
            d.o[i]    = cat_nvfp4({L_(i, "self_attn.o_proj.weight")}, D, DQ, 0);
            d.gu[i]   = cat_nvfp4({L_(i, "mlp.gate_proj.weight"), L_(i, "mlp.up_proj.weight")}, 2 * DI, D, 1); // INTERLEAVED!
            d.down[i] = cat_nvfp4({L_(i, "mlp.down_proj.weight")}, D, DI, 0);
            d.in_norm[i]   = copy_mtp_bf16(L_(i, "input_layernorm.weight"));
            d.post_norm[i] = copy_mtp_bf16(L_(i, "post_attention_layernorm.weight"));
            d.qn[i]        = copy_mtp_bf16(L_(i, "self_attn.q_norm.weight"));
            d.kn[i]        = copy_mtp_bf16(L_(i, "self_attn.k_norm.weight"));
        }

        d.mask_embed = copy_mtp_bf16("mask_embed");
        d.norm       = copy_mtp_bf16("norm.weight");
        d.rnn_b      = copy_mtp_bf16("markov_head.rnn_proj.bias");
        d.w1         = copy_mtp_bf16("markov_head.markov_w1.weight");

        // Split & swizzle rnn_proj.weight [768, 5120] -> rnn_sw [768, 512] + rnn_hf [768, 4608]
        {
            const auto& r = get_mtp("markov_head.rnn_proj.weight");
            uint16_t* dtmp = nullptr;
            CK(cudaMalloc(&dtmp, r.size()));
            CK(cudaMemcpyAsync(dtmp, r.data(), r.size(), cudaMemcpyHostToDevice, e->stream));
            uint16_t* dsw = e->dalloc<uint16_t>((size_t)(768 / 16) * (512 / 16) * 256);
            uint16_t* dhf = e->dalloc<uint16_t>((size_t)(768 / 16) * (4608 / 16) * 256);
            k_swizzle_bf16_colslice<<<dim3(512 / 16, 768 / 16), 32, 0, e->stream>>>(dtmp, dsw, 768, 5120, 0, 512);
            k_swizzle_bf16_colslice<<<dim3(4608 / 16, 768 / 16), 32, 0, e->stream>>>(dtmp, dhf, 768, 5120, 512, 4608);
            CK(cudaStreamSynchronize(e->stream));
            CK(cudaFree(dtmp));
            d.rnn_sw = dsw;
            d.rnn_hf = dhf;
        }

        // Fold M = unembed @ hidden_out.weight [V0, 256] & bvec = unembed @ hidden_out.bias [V0], then quantize un_fp4 & M_fp4!
        {
            const auto& how_b = get_mtp("markov_head.hidden_out.weight"); // [D, 256] bf16
            const auto& hob_b = get_mtp("markov_head.hidden_out.bias");   // [D] bf16
            const uint16_t* how_u = reinterpret_cast<const uint16_t*>(how_b.data());
            std::vector<uint16_t> how_t((size_t)MR * D);
            for (int c = 0; c < D; c++)
                for (int j = 0; j < MR; j++)
                    how_t[(size_t)j * D + c] = how_u[(size_t)c * MR + j];

            uint16_t *d_how_t = nullptr, *d_hob = nullptr, *d_M_rm = nullptr;
            CK(cudaMalloc(&d_how_t, how_t.size() * 2));
            CK(cudaMalloc(&d_hob,   D * 2));
            CK(cudaMalloc(&d_M_rm,  (size_t)V0 * MR * 2));
            float* d_bvec = e->dalloc<float>(V0);
            CK(cudaMemcpyAsync(d_how_t, how_t.data(), how_t.size() * 2, cudaMemcpyHostToDevice, e->stream));
            CK(cudaMemcpyAsync(d_hob,   hob_b.data(), D * 2,            cudaMemcpyHostToDevice, e->stream));

            k_fold_unembed_bf16<<<V_STRIPS, MK_TH, 0, e->stream>>>(e->ctx.unembed, d_how_t, d_M_rm, nullptr, MR);
            k_fold_unembed_bf16<<<V_STRIPS, MK_TH, 0, e->stream>>>(e->ctx.unembed, d_hob,   nullptr, d_bvec, 1);
            CK(cudaStreamSynchronize(e->stream));
            CK(cudaFree(d_how_t));
            CK(cudaFree(d_hob));

            d.bvec   = d_bvec;
            d.M_fp4  = build_nvfp4_from_bf16_dev(e, d_M_rm, V0, MR, 0);
            CK(cudaFree(d_M_rm));
            d.un_fp4 = build_nvfp4_from_bf16_dev(e, e->unembed_rm_dev, V0, D, 0);
        }

        // Allocate tiled BF16 draft KV caches (layers 0 & 2: RING=1152, layer 1: max_ctx)
        size_t loc_kv_b = (size_t)(RING / 16) * HKV * 8 * 512;
        size_t glb_kv_b = (size_t)(e->max_ctx / 16) * HKV * 8 * 512;
        for (int i = 0; i < 3; i++) {
            size_t sz = (i == 1) ? glb_kv_b : loc_kv_b;
            d.kd[i] = e->dalloc<uint8_t>(sz, true);
            d.vd[i] = e->dalloc<uint8_t>(sz, true);
        }

        // Allocate compact draft scratch buffers (NVFP4!)
        d.dctx         = e->dalloc<uint16_t>((size_t)MAX_T * 4 * D, true);
        d.frnn         = e->dalloc<uint16_t>(D, true);
        d.dkv          = e->dalloc<uint16_t>((size_t)MAX_T * 6144, true);
        d.resid        = e->dalloc<float>((size_t)DB * D, true);
        d.h            = e->dalloc<uint16_t>((size_t)DB * D, true);
        d.qkvo         = e->dalloc<uint16_t>((size_t)DB * (DQ + 2 * DKV), true);
        d.qd           = e->dalloc<uint16_t>((size_t)DB * H * DH, true);
        d.att          = e->dalloc<uint16_t>((size_t)DB * DQ, true);
        d.hp           = e->dalloc<uint16_t>((size_t)DB * D, true);
        d.act          = e->dalloc<uint16_t>((size_t)DB * DI, true);
        d.act_amax_u32 = e->dalloc<uint32_t>(DB, true);
        d.q_code       = e->dalloc<uint8_t>((size_t)DB * (DI / 2), true);
        d.q_scale      = e->dalloc<uint8_t>((size_t)DB * (DI / 16), true);
        d.q_amax       = e->dalloc<float>(DB, true);
        d.cin          = e->dalloc<uint16_t>((size_t)(DB - 1) * 2 * D, true);
        d.C            = e->dalloc<float>((size_t)(DB - 1) * 768, true);
        d.base         = e->dalloc<uint16_t>((size_t)(DB - 1) * V0, true);
        d.mk_state     = e->dalloc<float>(2 * MR, true);
        d.mk_sw        = e->dalloc<float>(2 * 768, true);
        d.mk_lat_c     = e->dalloc<uint8_t>(2 * (MR / 2), true);
        d.mk_lat_s     = e->dalloc<uint8_t>(2 * (MR / 16), true);
        d.mk_lat_amax  = e->dalloc<float>(2, true);
        d.mk_prev      = e->dalloc<int>(2, true);
        d.part_v1      = e->dalloc<float>(2 * MK_GRID, true);
        d.part_i1      = e->dalloc<int>(2 * MK_GRID, true);
        d.part_v2      = e->dalloc<float>(2 * MK_GRID, true);
        d.part_i2      = e->dalloc<int>(2 * MK_GRID, true);
        d.part_sum     = e->dalloc<float>(2 * MK_GRID, true);
        d.out_buf      = e->dalloc<int>((sizeof(DraftOut) + 3) / 4, true);
        d.bar          = e->dalloc<unsigned>(64, true);

        e->mtp_raw.clear();
        fprintf(stderr, "inkmk: built NVFP4 DSpark drafter (3 layers=139MB, unembed=259MB, L2-resident M=28.8MB)\n");
    }
    if (e->unembed_rm_dev) { CK(cudaFree(e->unembed_rm_dev)); e->unembed_rm_dev = nullptr; }

    CK(cudaStreamSynchronize(e->stream));
    e->use_w12 = build_w12;
    e->finalized = 1;

    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr, "inkmk: ready — %.2f GiB used, %.2f GiB free\n",
            (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0));
}

int inkmk_has_draft(void* ptr) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    return e->dctx.enabled;
}

void inkmk_reset(void* ptr) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    CK(cudaMemsetAsync(e->ctx.ring_k, 0, (size_t)NVIS * CR * 1024 * sizeof(uint16_t), e->stream));
    CK(cudaMemsetAsync(e->ctx.ring_v, 0, (size_t)NVIS * CR * 1024 * sizeof(uint16_t), e->stream));
    CK(cudaMemsetAsync(e->ctx.ring_a, 0, (size_t)NVIS * CR * D * sizeof(uint16_t), e->stream));
    CK(cudaMemsetAsync(e->ctx.ring_m, 0, (size_t)NVIS * CR * D * sizeof(uint16_t), e->stream));
    CK(cudaMemsetAsync(e->ctx.bar,    0, 64 * sizeof(unsigned), e->stream));
    if (e->dctx.enabled) {
        CK(cudaMemsetAsync(e->dctx.bar, 0, 64 * sizeof(unsigned), e->stream));
    }
    CK(cudaStreamSynchronize(e->stream));
}

// Launch one persistent megakernel step for an arbitrary tree/linear StepRow array (T = 1..16).
void inkmk_step_tree(
    void* ptr,
    const StepRow* rows, int T,
    int head_mode, int use_w12,
    int* out_greedy, int* out_sample
) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    if (T <= 0 || T > MAX_T) { fprintf(stderr, "inkmk_step_tree: invalid T=%d\n", T); abort(); }

    StepDesc sd{};
    sd.T = T;
    sd.head_mode = head_mode;
    sd.use_w12 = (use_w12 && e->use_w12) ? 1 : 0;
    sd.write_logits = 0;
    sd.trace_on = 0;
    std::memcpy(sd.rows, rows, (size_t)T * sizeof(StepRow));

    EngineCtx ctx_copy = e->ctx;
    void* args[2] = { &ctx_copy, &sd };
    const void* fn = nullptr;
    if (sd.use_w12) {
        fn = (T == 1) ? (const void*)k_inkling2_megakernel<true,  1>
           : (T <= 8) ? (const void*)k_inkling2_megakernel<true,  8>
                      : (const void*)k_inkling2_megakernel<true, 16>;
    } else {
        fn = (T == 1) ? (const void*)k_inkling2_megakernel<false,  1>
           : (T <= 8) ? (const void*)k_inkling2_megakernel<false,  8>
                      : (const void*)k_inkling2_megakernel<false, 16>;
    }
    CK(cudaLaunchCooperativeKernel(fn, dim3(MK_GRID), dim3(MK_TH), args, sizeof(MkSmem), e->stream));

    if (head_mode > 0) {
        CK(cudaMemcpyAsync(e->h_out_greedy, e->ctx.out_greedy, T * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaMemcpyAsync(e->h_out_sample, e->ctx.out_sample, T * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
    }
    CK(cudaStreamSynchronize(e->stream));

    if (head_mode > 0) {
        if (out_greedy) std::memcpy(out_greedy, e->h_out_greedy, T * sizeof(int));
        if (out_sample) std::memcpy(out_sample, e->h_out_sample, T * sizeof(int));
    }
}

// Asynchronous GPU compaction of accepted off-branch tree nodes (src_idx[m] > dst_idx[m], strictly increasing).
void inkmk_compact_tree(
    void* ptr, int pos0, const int* src_idx, const int* dst_idx, int n_moves
) {
    if (n_moves <= 0) return;
    auto* e = reinterpret_cast<EngineState*>(ptr);
    int s[7] = {0,0,0,0,0,0,0}, d[7] = {0,0,0,0,0,0,0};
    int nm = std::min(7, n_moves);
    for (int i = 0; i < nm; i++) { s[i] = src_idx[i]; d[i] = dst_idx[i]; }
    k_compact_tree_state<<<NVIS, 256, 0, e->stream>>>(
        e->ctx.kv_loc_k, e->ctx.kv_loc_v, e->ctx.kv_loc_stride,
        e->ctx.kv_glb_k, e->ctx.kv_glb_v, e->ctx.kv_glb_stride,
        e->ctx.ring_k, e->ctx.ring_v, e->ctx.ring_a, e->ctx.ring_m,
        e->d_V, pos0, nm,
        s[0], d[0], s[1], d[1], s[2], d[2], s[3], d[3], s[4], d[4], s[5], d[5], s[6], d[6]
    );
}

// Run persistent NVFP4 DSpark commit + draft megakernel (1 single cooperative launch!).
void inkmk_dspark_run(void* ptr, const DraftArgs* args_in, DraftOut* out) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    if (!e->dctx.enabled) return;
    DraftCtx d_copy = e->dctx;
    DraftArgs da = *args_in;
    void* kargs[2] = { &d_copy, &da };
    CK(cudaLaunchCooperativeKernel(
        (const void*)k_dspark_megakernel,
        dim3(MK_GRID), dim3(MK_TH), kargs, sizeof(DSparkSmem), e->stream
    ));
    if (da.do_draft && out) {
        CK(cudaMemcpyAsync(e->h_draft_out, e->dctx.out_buf, sizeof(DraftOut), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaStreamSynchronize(e->stream));
        *out = *e->h_draft_out;
    }
}

// Launch one persistent megakernel step for T (1..16) linear tokens starting at pos0.
// head_mode: 0 = skip head, 1 = full FP32 head, 2 = certified exact two-stage head.
// use_w12:   0 = BF16 tiles, 1 = lossless W12 12-bit tiles.
void inkmk_step_linear(
    void* ptr,
    const int* tokens, int T, int pos0,
    int head_mode, int use_w12,
    float temp, uint32_t seed,
    int* out_greedy, int* out_sample,
    float* out_logits // optional [T * V0] (forces head_mode = 1)
) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    if (T <= 0 || T > MAX_T) { fprintf(stderr, "inkmk_step_linear: invalid T=%d\n", T); abort(); }
    if (out_logits) head_mode = 1;

    StepDesc sd{};
    sd.T = T;
    sd.head_mode = head_mode;
    sd.use_w12 = (use_w12 && e->use_w12) ? 1 : 0;
    sd.write_logits = out_logits ? 1 : 0;
    sd.trace_on = 0;

    for (int t = 0; t < T; t++) {
        int p = pos0 + t;
        StepRow& r = sd.rows[t];
        r.pos = p;
        r.tok = tokens[t];
        r.kv_slot = p;
        r.lag1 = (t >= 1) ? (t - 1) : ((p - 1 >= 0) ? (-(p - 1) - 1) : -999999);
        r.lag2 = (t >= 2) ? (t - 2) : ((p - 2 >= 0) ? (-(p - 2) - 1) : -999999);
        r.lag3 = (t >= 3) ? (t - 3) : ((p - 3 >= 0) ? (-(p - 3) - 1) : -999999);
        r.anc_mask = (1u << (t + 1)) - 1u;
        r.ctx_before = pos0;
        r.temp = temp;
        r.seed = seed;
    }

    EngineCtx ctx_copy = e->ctx;
    void* args[2] = { &ctx_copy, &sd };
    const void* fn = nullptr;
    if (sd.use_w12) {
        fn = (T == 1) ? (const void*)k_inkling2_megakernel<true,  1>
           : (T <= 8) ? (const void*)k_inkling2_megakernel<true,  8>
                      : (const void*)k_inkling2_megakernel<true, 16>;
    } else {
        fn = (T == 1) ? (const void*)k_inkling2_megakernel<false,  1>
           : (T <= 8) ? (const void*)k_inkling2_megakernel<false,  8>
                      : (const void*)k_inkling2_megakernel<false, 16>;
    }
    CK(cudaLaunchCooperativeKernel(fn, dim3(MK_GRID), dim3(MK_TH), args, sizeof(MkSmem), e->stream));

    if (head_mode > 0) {
        CK(cudaMemcpyAsync(e->h_out_greedy, e->ctx.out_greedy, T * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaMemcpyAsync(e->h_out_sample, e->ctx.out_sample, T * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
    }
    if (out_logits) {
        CK(cudaMemcpyAsync(out_logits, e->ctx.logits_buf, (size_t)T * V0 * sizeof(float), cudaMemcpyDeviceToHost, e->stream));
    }
    CK(cudaStreamSynchronize(e->stream));

    if (head_mode > 0) {
        if (out_greedy) std::memcpy(out_greedy, e->h_out_greedy, T * sizeof(int));
        if (out_sample) std::memcpy(out_sample, e->h_out_sample, T * sizeof(int));
    }
}

void inkmk_prof_reset(void* ptr) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    CK(cudaMemsetAsync(e->ctx.prof, 0, PROF_NUM * sizeof(uint64_t), e->stream));
    CK(cudaStreamSynchronize(e->stream));
}

void inkmk_prof_report(void* ptr, int steps) {
    auto* e = reinterpret_cast<EngineState*>(ptr);
    uint64_t h[PROF_NUM];
    CK(cudaMemcpy(h, e->ctx.prof, PROF_NUM * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    double tot_us = 0.0;
    for (int i = 0; i < PROF_NUM; i++) tot_us += (double)h[i] / (1000.0 * steps);
    fprintf(stderr, "\n=== inkmk phase profile (avg over %d steps, total=%.1f us) ===\n", steps, tot_us);
    for (int i = 0; i < PROF_NUM; i++) {
        double us = (double)h[i] / (1000.0 * steps);
        fprintf(stderr, "  %-14s %8.1f us  (%5.1f%%)\n", PROF_NAMES[i], us, tot_us > 0 ? 100.0 * us / tot_us : 0.0);
    }
}

void inkmk_free(void* ptr) {
    if (!ptr) return;
    auto* e = reinterpret_cast<EngineState*>(ptr);
    CK(cudaDeviceSynchronize());
    for (void* p : e->allocs) cudaFree(p);
    if (e->tmp_buf) cudaFree(e->tmp_buf);
    if (e->h_out_greedy) cudaFreeHost(e->h_out_greedy);
    if (e->h_out_sample) cudaFreeHost(e->h_out_sample);
    if (e->h_draft_out)  cudaFreeHost(e->h_draft_out);
    if (e->stream) cudaStreamDestroy(e->stream);
    delete e;
}

} // extern "C"

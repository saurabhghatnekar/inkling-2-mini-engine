# `inkmk` — Single-Stream Rust + SM120 Persistent Megakernel Engine for Inkling 2 Mini

`inkmk` is a clean-slate, single-binary **Rust + Blackwell SM120 CUDA** inference engine purpose-built for **Thinking Machines' Inkling 2 Mini** (26.4B total / 3.4B active MoE, 24 physical layers with layers 6–17 looped 3× for 48 layer visits per token, native NVFP4 layers 0–19 & MXFP8 layers 20–23, plus the bundled DSpark MTP drafter).

Zero Python at runtime: `build.rs` compiles the SM120 CUDA kernels with `--fmad=false` (never `--use_fast_math`) and links them directly into one static Rust binary (`target/release/inkmk`).

## Headline Results (1× NVIDIA RTX 5090, single stream, 512 tokens, `--effort high`)

All head-to-head measurements ran back-to-back on the same RTX 5090 (`Driver 595.112.07`, 32 GiB GDDR7, 170 SMs; full raw log in [`bench/rtx5090_final_bench.log`](bench/rtx5090_final_bench.log)).

| Workload (512 tokens, `--effort high`) | `inkmk` (median of 5) | Kuroshio (same card, median of 3) | Speedup vs Kuroshio | vs Published SOTA |
|---|---:|---:|---:|---:|
| **Code (no-spec, `temp=0`)** | **213.6 tok/s** (`4.68 ms/tok`) | 163.6 tok/s (`6.11 ms/tok`) | **+30.6%** | +32.7% vs 161 / +27.9% vs vLLM 167 |
| **Code (`spec`, `temp=0`)** | **344.9 tok/s** (`2.90 ms/tok`) | 300.1 tok/s (`3.33 ms/tok`) | **+14.9%** | **+38.0% vs 250 / +56.8% vs vLLM 220** |
| **Code (`spec`, `temp=0.6`, `seed=42`)** | **320.4 tok/s** (`3.12 ms/tok`) | 251.5 tok/s (`3.98 ms/tok`) | **+27.4%** | — |
| **Prose Essay (`spec`, `temp=0`)** | **263.9 tok/s** (`3.79 ms/tok`) | 204.9 tok/s (`4.88 ms/tok`) | **+28.8%** | — |
| **Prose Essay (`spec`, `temp=0.6`, `seed=42`)** | **248.5 tok/s** (`4.02 ms/tok`) | 207.9 tok/s (`4.81 ms/tok`) | **+19.5%** | — |
| **Math Proof (`spec`, `temp=0`)** | **322.1 tok/s** (`3.10 ms/tok`) | 254.2 tok/s (`3.93 ms/tok`) | **+26.7%** | — |
| **Code Refactor / Edit (`spec`, `temp=0`, 569-tok prompt)** | **405.1 tok/s** (`2.47 ms/tok`) | 351.4 tok/s (`2.85 ms/tok`) | **+15.3%** | — |

### Microbenchmarks (`ctx=512`, RTX 5090)

- **Persistent Target Megakernel (`steptime`, `w12=true`, `head_mode=2`):**
  - `T=1`: **4.868 ms** (vs Kuroshio `6.10 ms`, **-20.2%**)
  - `T=2`: **5.850 ms** (vs Kuroshio `6.91 ms`, **-15.3%**)
  - `T=4`: **6.588 ms** (vs Kuroshio `8.24 ms`, **-20.0%**)
  - `T=8`: **7.874 ms** (vs Kuroshio `10.41 ms`, **-24.4%**)
  - `T=16`: **9.894 ms** (vs Kuroshio `13.98 ms`, **-29.2%**)
- **Persistent NVFP4 DSpark Drafter (`draftbench`):**
  - 4 drafts (`temp=0.0`): **0.480 ms** (vs Kuroshio `0.73 ms`, **-34.2%**)
  - 7 drafts (`temp=0.0`): **0.516–0.525 ms** (vs Kuroshio `0.80 ms`, **-35.5%**)
  - 7 drafts (`temp=0.0`, fused 3-row KV/frnn commit): **0.549 ms**
  - 7 drafts (`temp=0.6`, Coupled Philox Gumbel-Max): **0.535 ms**

## Correctness & Bit-Exact Identity Certification

Every optimization in `inkmk` is certified against an exact baseline on the live RTX 5090 (`bench/rtx5090_final_bench.log`):

- **`check golden.json` (236 steps vs vLLM oracle):** `11/236` argmax mismatches (`arith 1/44`, `code 4/64`, `prose 3/64`, `think 3/64`).
- **`w12check` (BF16 vs lossless W12 compression):** **0 bit differences (`max_abs = 0e0`)** across `200,058` logits (`T=1`) and `1,600,464` logits (`T=8`).
- **`headcheck` (exact FP32 vs certified two-stage MXFP8→FP32 head):** **0 greedy diffs, 0 sample diffs** across `T=[1,2,4,8,16]` × `temps=[0.0, 0.6, 1.0, 2.0]`.
- **`batchcheck` (`T=2,4,8,16` vs `T=1`, 48 tokens each):** **0 greedy diffs, 0 sample diffs** across all batch sizes.
- **`speccheck` (`--spec 7` vs `--spec 0`, 256 tokens each, BOTH `temp=0.0` AND `temp=0.6`, `seed=42`):**
  - **Code:** `0/256` diffs (`temp=0.0`), `0/256` diffs (`temp=0.6`)
  - **Prose:** `0/256` diffs (`temp=0.0`), `0/256` diffs (`temp=0.6`)
  - **Math:** `0/256` diffs (`temp=0.0`), `0/256` diffs (`temp=0.6`)
  - **Code Refactor / Edit (569-tok prompt, with 6-gram copy):** `0/256` diffs (`temp=0.0`), `0/256` diffs (`temp=0.6`)
  - **Total: 2,048 / 2,048 tokens 100% bit-identical to `--spec 0`.**

## Key Architectural Innovations

1. **Single-Launch 170-SM Persistent Cooperative Megakernel (`cuda/megakernel.cuh`):**
   - Executes all **48 layer visits + output head + keyed Philox sampling** in a single cooperative launch (`170 blocks × 512 threads`), using templated batch specializations (`TB=1, 8, 16`) with zero register spills at `TB=1`.
   - **Hoisted Loop-Boundary MSGZ:** Exploits Inkling's 3× core-layer loop by computing all 12 core layers × 4 control streams once at the start of Pass 1 and Pass 2 across all 170 SMs (`phase_msgz_hoist`), paired with 170-SM parallel `ctl_down_lo`/`ctl_gain`/`ctl_forget` blending (`phase_loop_blend`).
   - **Lossless 12-bit Exponent-Window Compression (W12) (`cuda/quant.cuh`):** Compresses all 24 layers of BF16 `qkvr` and `wo` projections by 25% (`0.65 GB/pass` saved) with a 2-unit software-pipelined SWAR decoder + sparse escape patching — mathematically bit-identical (`max_abs = 0e0`).
   - **8-Warp-Group SM120 Native NVFP4 & MXFP8 MoE (`phase_expert_w13` / `phase_expert_w2`):** Uses native Blackwell `mma.sync.aligned.kind::mxf4nvf4.block_scale.m16n8k64` and `kind::mxf8f6f4.m16n8k32` with 1,360 parallel warp-groups (1 single wave at `T=1`), fused SwiGLU + warp-reduced `atomicMax`, and union-batched expert routing for `T>1`.
   - **`T`-Invariant Split-KV Tensor-Core Attention (`phase_attn_split_kv`):** `nsplits=1` for all 40 local-attention visits (`EXT=1024`) and global visits up to `ctx=1024`, switching to fixed 64-group splits above `ctx=1024` — eliminating 48 grid barriers while guaranteeing bit-identical softmax reductions across all `T=1..16`.
   - **Certified Exact Two-Stage Unembed Head (`phase_output_head`):** Streams MXFP8 unembed (half the bandwidth of BF16) with per-token Cauchy–Schwarz error bounds (`||h~||`, `||h - h~||`), re-evaluating only certified candidate logits in exact BF16→FP32.

2. **Single-Launch 170-SM Persistent NVFP4 DSpark Drafter (`cuda/dspark.cuh`):**
   - Runs fused multi-row KV/frnn commit + 3-layer NVFP4 transformer (`qkv`, `gu`, `unembed`) + tensor-core BF16 grouped draft attention + 7-step Markov rollout in **0.52 ms** inside one cooperative launch (`20.69 GiB` total VRAM including target model).
   - **L2-Resident 1-Warp-per-Strip NVFP4 Transition Matrix `M_fp4` (`28.8 MB`):** Fits inside RTX 5090's 96 MB L2 cache with 2,720 parallel strips (zero SMEM reduction / zero named barriers -> `~13 µs`/Markov step).
   - **Coupled Philox Gumbel-Max Sampling:** Shares the exact `(seed, pos, vocab_id)` Philox-4x32 noise stream with the target verifier at `temp>0`, giving zero `qlog` DRAM traffic and 100% exact equivalence to `--spec 0` without rejection-sampling divergence.

3. **Online-Calibrated Bayes-Optimal Speculator + Exact 6-Gram Copy (`src/spec.rs`):**
   - Uses a 10-bin non-uniform empirical probability calibrator (fine resolution in `0.85..1.0`) and the live RTX 5090 latency curve (accounting for sunk `t_draft`) to pick the throughput-optimal draft length `K ∈ 0..7` per step.
   - Pairs DSpark with a high-precision 6-gram copy drafter (`copy_max=12`) that adds zero slowdown on prose/code while boosting code refactoring/editing to **405+ tok/s**.

## Project Layout

- [`Cargo.toml`](Cargo.toml) & [`build.rs`](build.rs) — Rust crate and SM120 `nvcc` build pipeline (`--fmad=false`).
- [`src/main.rs`](src/main.rs) — CLI (`run`, `check`, `w12check`, `headcheck`, `batchcheck`, `speccheck`, `draftbench`, `steptime`).
- [`src/engine.rs`](src/engine.rs) — Safe Rust FFI wrapper, safetensors weight ingestion, prefill, and decode driver.
- [`src/spec.rs`](src/spec.rs) — Online-calibrated dynamic `K` controller, 6-gram copy drafter, and exact verification loop.
- [`src/chat.rs`](src/chat.rs) & [`src/safetensors.rs`](src/safetensors.rs) — Chat template (`--effort high`), zero-copy safetensors mmap reader.
- [`cuda/megakernel.cuh`](cuda/megakernel.cuh) — Persistent 170-SM target megakernel.
- [`cuda/dspark.cuh`](cuda/dspark.cuh) — Persistent 170-SM NVFP4 DSpark drafter + Coupled Philox Gumbel-Max.
- [`cuda/quant.cuh`](cuda/quant.cuh), [`cuda/layout.cuh`](cuda/layout.cuh), [`cuda/common.cuh`](cuda/common.cuh), [`cuda/inkmk.cu`](cuda/inkmk.cu) — W12/NVFP4/MXFP8 primitives, MMA wrappers, memory layout, and C ABI entrypoints.
- [`bench/run_final_bench.sh`](bench/run_final_bench.sh) & [`bench/rtx5090_final_bench.log`](bench/rtx5090_final_bench.log) — Reproducible certification & benchmark suite and captured RTX 5090 results.

## Building & Running (SM120 / CUDA 13.x + Rust)

```bash
export CUDA_HOME=/path/to/cuda-13
export INKLING_WEIGHTS=/path/to/Inkling-2-Mini

# Build release binary (Rust + SM120 PTX, 0 warnings)
cargo build --release

# Run single-stream generation with NVFP4 DSpark + 6-gram copy speculation
./target/release/inkmk run "Write a lock-free SPSC ring buffer in Rust." --max-tokens 512

# Run full correctness certification suite
./target/release/inkmk w12check
./target/release/inkmk headcheck
./target/release/inkmk batchcheck
./target/release/inkmk speccheck "Write a lock-free SPSC ring buffer in Rust." --max-tokens 256

# Run microbenchmarks
./target/release/inkmk draftbench
./target/release/inkmk steptime --ts 1,2,3,4,5,6,7,8,16 --iters 30
```

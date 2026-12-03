#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:/workspace/.cu13/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH"
export CUDA_HOME=/workspace/.cu13/lib/python3.12/site-packages/nvidia/cu13
export INKLING_WEIGHTS=/workspace/models/Inkling-2-Mini

echo "=== 0. HARDWARE & BUILD ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
cd /workspace/inkmk
tar --no-same-owner -xzf /workspace/inkmk_src.tar.gz
cargo build --release

INK=/workspace/inkmk/target/release/inkmk
KUR=/workspace/kuroshio/target/release/kuroshio

P_CODE="Write a lock-free SPSC ring buffer in Rust."
P_PROSE="Write a short essay explaining what the Kuroshio Current is and how it shapes the climate and marine life of East Asia."
P_MATH="Prove that there are infinitely many primes congruent to 3 modulo 4, and then find the smallest prime p > 100 congruent to 3 modulo 4."
P_EDIT='Here is a Rust ring buffer implementation:
```rust
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct RingBuf<T> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    cap: usize,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl<T> RingBuf<T> {
    pub fn with_capacity(cap: usize) -> Self {
        assert!(cap.is_power_of_two());
        let buf = (0..cap).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect::<Vec<_>>().into_boxed_slice();
        Self { buf, cap, mask: cap - 1, head: AtomicUsize::new(0), tail: AtomicUsize::new(0) }
    }
    pub fn push(&self, val: T) -> Result<(), T> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) == self.cap { return Err(val); }
        unsafe { (*self.buf[head & self.mask].get()).write(val); }
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if head == tail { return None; }
        let val = unsafe { (*self.buf[tail & self.mask].get()).assume_init_read() };
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}
```
Output the complete refactored implementation unchanged except rename RingBuf to SpscQueue and add len(&self) -> usize and is_empty(&self) -> bool methods.'

echo ""
echo "=== 1. CORRECTNESS CERTIFICATION SUITE ==="
$INK check /workspace/kuroshio/tests/oracle/golden.json
$INK w12check
$INK headcheck
$INK batchcheck
echo "--- speccheck CODE ---"
$INK speccheck "$P_CODE" --max-tokens 256
echo "--- speccheck PROSE ---"
$INK speccheck "$P_PROSE" --max-tokens 256
echo "--- speccheck MATH ---"
$INK speccheck "$P_MATH" --max-tokens 256
echo "--- speccheck EDIT ---"
$INK speccheck "$P_EDIT" --max-tokens 256

echo ""
echo "=== 2. MICROBENCHMARKS (draftbench + steptime) ==="
$INK draftbench
$INK steptime --ts 1,2,3,4,5,6,7,8,16 --iters 30 | grep -A 12 "w12=true head_mode=2"

echo ""
echo "=== 3. HEAD-TO-HEAD BENCHMARKS (512 tokens, --effort high, same RTX 5090) ==="

echo "--- [A] CODE (NO-SPEC, temp=0) ---"
$INK run "$P_CODE" --max-tokens 512 --spec 0 --quiet --repeats 5
for r in 1 2 3; do
  echo -n "[kuroshio no-spec run $r/3] "
  $KUR run --effort high --max-tokens 512 --temp 0 --spec 0 "$P_CODE" 2>&1 >/dev/null | grep -E "decoded at"
done

echo "--- [B] CODE (SPEC, temp=0) ---"
$INK run "$P_CODE" --max-tokens 512 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio spec temp=0 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0 --spec 7 --tau auto "$P_CODE" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo "--- [C] CODE (SPEC, temp=0.6, seed=42) ---"
$INK run "$P_CODE" --max-tokens 512 --temp 0.6 --seed 42 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio spec temp=0.6 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0.6 --seed 42 --spec 7 --tau auto "$P_CODE" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo "--- [D] PROSE / KUROSHIO ESSAY (SPEC, temp=0) ---"
$INK run "$P_PROSE" --max-tokens 512 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio prose temp=0 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0 --spec 7 --tau auto "$P_PROSE" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo "--- [E] PROSE / KUROSHIO ESSAY (SPEC, temp=0.6, seed=42) ---"
$INK run "$P_PROSE" --max-tokens 512 --temp 0.6 --seed 42 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio prose temp=0.6 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0.6 --seed 42 --spec 7 --tau auto "$P_PROSE" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo "--- [F] MATH / PROOF (SPEC, temp=0) ---"
$INK run "$P_MATH" --max-tokens 512 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio math temp=0 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0 --spec 7 --tau auto "$P_MATH" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo "--- [G] CODE EDIT / REFACTOR (SPEC, temp=0) ---"
$INK run "$P_EDIT" --max-tokens 512 --quiet --repeats 5
for r in 1 2 3; do
  echo "[kuroshio edit temp=0 run $r/3]"
  $KUR run --effort high --max-tokens 512 --temp 0 --spec 7 --tau auto "$P_EDIT" 2>&1 >/dev/null | grep -E "decoded at|speculation:"
done

echo ""
echo "=== ALL BENCHMARKS & CERTIFICATIONS COMPLETE ==="

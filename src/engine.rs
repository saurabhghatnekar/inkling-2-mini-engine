//! Safe Rust wrapper around the `inkmk` persistent CUDA megakernel & NVFP4 DSpark drafter (sm_120a).
use crate::safetensors::SafeTensors;
use anyhow::{bail, Context, Result};
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::time::Instant;

pub const VOCAB: usize = 200_058;
pub const MAX_T: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StepRow {
    pub pos: c_int,
    pub tok: c_int,
    pub kv_slot: c_int,
    pub lag1: c_int,
    pub lag2: c_int,
    pub lag3: c_int,
    pub anc_mask: u32,
    pub ctx_before: c_int,
    pub temp: f32,
    pub seed: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DraftArgs {
    pub n_valid: c_int,
    pub valid_rows: [c_int; MAX_T],
    pub commit_pos0: c_int,
    pub do_draft: c_int,
    pub anchor: c_int,
    pub l_pos: c_int,
    pub ndraft: c_int,
    pub tree_mode: c_int,
    pub tau_branch: f32,
    pub tau_early: f32,
    pub temp: f32,
    pub seed: u32,
}

impl Default for DraftArgs {
    fn default() -> Self {
        Self {
            n_valid: 0,
            valid_rows: [0; MAX_T],
            commit_pos0: 0,
            do_draft: 0,
            anchor: 0,
            l_pos: 0,
            ndraft: 7,
            tree_mode: 1,
            tau_branch: 0.08,
            tau_early: 0.0,
            temp: 0.0,
            seed: 42,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DraftOut {
    pub n_a: c_int,
    pub has_b: c_int,
    pub n_b: c_int,
    pub tok_a: [c_int; 7],
    pub prob_a: [f32; 7],
    pub tok_a_alt: [c_int; 7],
    pub prob_a_alt: [f32; 7],
    pub tok_b: [c_int; 5],
    pub prob_b: [f32; 5],
}

extern "C" {
    fn inkmk_new(max_ctx: c_int) -> *mut c_void;
    fn inkmk_upload(ptr: *mut c_void, cname: *const c_char, data: *const c_void, bytes: usize);
    fn inkmk_finalize(ptr: *mut c_void, build_w12: c_int);
    fn inkmk_has_draft(ptr: *mut c_void) -> c_int;
    fn inkmk_reset(ptr: *mut c_void);
    fn inkmk_step_linear(
        ptr: *mut c_void,
        tokens: *const c_int,
        t: c_int,
        pos0: c_int,
        head_mode: c_int,
        use_w12: c_int,
        temp: f32,
        seed: u32,
        out_greedy: *mut c_int,
        out_sample: *mut c_int,
        out_logits: *mut f32,
    );
    fn inkmk_step_tree(
        ptr: *mut c_void,
        rows: *const StepRow,
        t: c_int,
        head_mode: c_int,
        use_w12: c_int,
        out_greedy: *mut c_int,
        out_sample: *mut c_int,
    );
    fn inkmk_compact_tree(
        ptr: *mut c_void,
        pos0: c_int,
        src_idx: *const c_int,
        dst_idx: *const c_int,
        n_moves: c_int,
    );
    fn inkmk_dspark_run(ptr: *mut c_void, args: *const DraftArgs, out: *mut DraftOut);
    fn inkmk_prof_reset(ptr: *mut c_void);
    fn inkmk_prof_report(ptr: *mut c_void, steps: c_int);
    fn inkmk_free(ptr: *mut c_void);
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StepOut {
    pub greedy: u32,
    pub sample: u32,
}

pub struct Engine {
    raw: *mut c_void,
    pub pos: usize,
    pub max_ctx: usize,
    pub has_w12: bool,
    pub has_draft: bool,
}

impl Engine {
    pub fn load(model_dir: &Path, max_ctx: usize, build_w12: bool, load_draft: bool) -> Result<Self> {
        let t0 = Instant::now();
        let raw = unsafe { inkmk_new(max_ctx as c_int) };
        if raw.is_null() {
            bail!("inkmk_new returned null");
        }

        let mut shard_paths = Vec::new();
        let single1 = model_dir.join("model-00001-of-00001.safetensors");
        let single2 = model_dir.join("model.safetensors");
        let index_path = model_dir.join("model.safetensors.index.json");
        if single1.exists() {
            shard_paths.push(single1);
        } else if index_path.exists() {
            let idx: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&index_path).with_context(|| format!("read {}", index_path.display()))?,
            )?;
            let mut seen = std::collections::BTreeSet::new();
            if let Some(map) = idx["weight_map"].as_object() {
                for v in map.values() {
                    if let Some(f) = v.as_str() {
                        seen.insert(f.to_string());
                    }
                }
            }
            for f in seen {
                shard_paths.push(model_dir.join(f));
            }
        } else if single2.exists() {
            shard_paths.push(single2);
        } else {
            bail!("no model safetensors found in {}", model_dir.display());
        }

        let mut total_bytes = 0usize;
        let mut tensor_count = 0usize;
        for shard in &shard_paths {
            let st = SafeTensors::open(shard)?;
            for name in st.tensors.keys() {
                if name.starts_with("model.visual.") {
                    continue;
                }
                let data = st.bytes(name)?;
                total_bytes += data.len();
                tensor_count += 1;
                let cname = CString::new(name.as_str())?;
                unsafe {
                    inkmk_upload(raw, cname.as_ptr(), data.as_ptr() as *const c_void, data.len());
                }
            }
        }

        // Load bundled DSpark drafter (mtp.safetensors) if present and requested
        let mtp_path = model_dir.join("mtp.safetensors");
        if load_draft && mtp_path.exists() {
            let mtp = SafeTensors::open(&mtp_path)?;
            for name in mtp.tensors.keys() {
                let data = mtp.bytes(name)?;
                total_bytes += data.len();
                tensor_count += 1;
                let cname = CString::new(format!("mtp.{name}"))?;
                unsafe {
                    inkmk_upload(raw, cname.as_ptr(), data.as_ptr() as *const c_void, data.len());
                }
            }
        }

        unsafe {
            inkmk_finalize(raw, if build_w12 { 1 } else { 0 });
        }
        let has_draft = unsafe { inkmk_has_draft(raw) != 0 };
        eprintln!(
            "inkmk: loaded {tensor_count} tensors ({:.2} GB) in {:.2}s (w12={build_w12}, draft={has_draft})",
            total_bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            raw,
            pos: 0,
            max_ctx,
            has_w12: build_w12,
            has_draft,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        unsafe { inkmk_reset(self.raw) };
    }

    pub fn room(&self) -> usize {
        self.max_ctx.saturating_sub(self.pos)
    }

    /// Run one linear megakernel step of 1..=16 tokens starting at `self.pos` and advance `self.pos`.
    pub fn step_linear(
        &mut self,
        tokens: &[u32],
        head_mode: i32,
        use_w12: bool,
        temp: f32,
        seed: u32,
        mut out_logits: Option<&mut Vec<f32>>,
    ) -> Vec<StepOut> {
        let mut out = Vec::with_capacity(tokens.len());
        if let Some(lg) = out_logits.as_deref_mut() {
            lg.clear();
        }
        for chunk in tokens.chunks(MAX_T) {
            let t = chunk.len();
            let c_toks: Vec<c_int> = chunk.iter().map(|&x| x as c_int).collect();
            let mut g = vec![0 as c_int; t];
            let mut s = vec![0 as c_int; t];
            let mut lg_chunk = if out_logits.is_some() {
                vec![0.0f32; t * VOCAB]
            } else {
                Vec::new()
            };
            let lp = if out_logits.is_some() {
                lg_chunk.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let hm = if out_logits.is_some() { 1 } else { head_mode };
            let w12 = if use_w12 && self.has_w12 { 1 } else { 0 };
            unsafe {
                inkmk_step_linear(
                    self.raw,
                    c_toks.as_ptr(),
                    t as c_int,
                    self.pos as c_int,
                    hm as c_int,
                    w12 as c_int,
                    temp,
                    seed,
                    g.as_mut_ptr(),
                    s.as_mut_ptr(),
                    lp,
                );
            }
            self.pos += t;
            for i in 0..t {
                out.push(StepOut {
                    greedy: g[i] as u32,
                    sample: s[i] as u32,
                });
            }
            if let Some(lg) = out_logits.as_deref_mut() {
                lg.extend_from_slice(&lg_chunk);
            }
        }
        out
    }

    /// Run one arbitrary tree/linear megakernel step (does NOT mutate `self.pos`; caller commits accepted length!).
    pub fn step_tree(&mut self, rows: &[StepRow], head_mode: i32, use_w12: bool) -> Vec<StepOut> {
        let t = rows.len();
        assert!(t >= 1 && t <= MAX_T);
        let mut g = vec![0 as c_int; t];
        let mut s = vec![0 as c_int; t];
        let w12 = if use_w12 && self.has_w12 { 1 } else { 0 };
        unsafe {
            inkmk_step_tree(
                self.raw,
                rows.as_ptr(),
                t as c_int,
                head_mode as c_int,
                w12 as c_int,
                g.as_mut_ptr(),
                s.as_mut_ptr(),
            );
        }
        (0..t)
            .map(|i| StepOut {
                greedy: g[i] as u32,
                sample: s[i] as u32,
            })
            .collect()
    }

    /// Asynchronously compact accepted off-primary tree nodes into contiguous slots `[pos0 .. pos0 + n)`.
    pub fn compact_tree(&mut self, pos0: usize, moves: &[(usize, usize)]) {
        if moves.is_empty() {
            return;
        }
        let srcs: Vec<c_int> = moves.iter().map(|&(s, _)| s as c_int).collect();
        let dsts: Vec<c_int> = moves.iter().map(|&(_, d)| d as c_int).collect();
        unsafe {
            inkmk_compact_tree(
                self.raw,
                pos0 as c_int,
                srcs.as_ptr(),
                dsts.as_ptr(),
                moves.len() as c_int,
            );
        }
    }

    /// Commit `valid_rows` from the last target step into DSpark's KV cache (no draft forward).
    pub fn dspark_commit_only(&mut self, valid_rows: &[usize], commit_pos0: usize) {
        if !self.has_draft || valid_rows.is_empty() {
            return;
        }
        let mut args = DraftArgs::default();
        args.n_valid = valid_rows.len() as c_int;
        for (i, &r) in valid_rows.iter().enumerate() {
            args.valid_rows[i] = r as c_int;
        }
        args.commit_pos0 = commit_pos0 as c_int;
        args.do_draft = 0;
        unsafe { inkmk_dspark_run(self.raw, &args, std::ptr::null_mut()) };
    }

    /// Fused commit of `valid_rows` + persistent NVFP4 DSpark draft forward + parallel-branch tree Markov head!
    pub fn dspark_commit_and_draft(
        &mut self,
        valid_rows: &[usize],
        commit_pos0: usize,
        anchor: u32,
        pos_anchor: usize,
        ndraft: usize,
        tree_mode: bool,
        tau_branch: f32,
        tau_early: f32,
        temp: f32,
        seed: u32,
    ) -> DraftOut {
        let mut args = DraftArgs::default();
        args.n_valid = valid_rows.len() as c_int;
        for (i, &r) in valid_rows.iter().enumerate() {
            args.valid_rows[i] = r as c_int;
        }
        args.commit_pos0 = commit_pos0 as c_int;
        args.do_draft = 1;
        args.anchor = anchor as c_int;
        args.l_pos = pos_anchor as c_int;
        args.ndraft = ndraft.clamp(1, 7) as c_int;
        args.tree_mode = if tree_mode { 1 } else { 0 };
        args.tau_branch = tau_branch;
        args.tau_early = tau_early;
        args.temp = temp;
        args.seed = seed;
        let mut out = DraftOut::default();
        unsafe { inkmk_dspark_run(self.raw, &args, &mut out) };
        out
    }

    /// Prefill a prompt in chunks of MAX_T, optionally updating DSpark's KV cache on every chunk!
    /// Returns the first generated token (`StepOut`) after the final prompt token.
    pub fn prefill(
        &mut self,
        prompt: &[u32],
        head_mode: i32,
        use_w12: bool,
        temp: f32,
        seed: u32,
        update_draft: bool,
    ) -> StepOut {
        assert!(!prompt.is_empty());
        let n = prompt.len();
        let mut done = 0;
        let mut last = StepOut::default();
        let linear_idx: [usize; MAX_T] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        while done < n {
            let pos0 = self.pos;
            let end = (done + MAX_T).min(n);
            let hm = if end == n { head_mode } else { 0 };
            let res = self.step_linear(&prompt[done..end], hm, use_w12, temp, seed, None);
            if update_draft && self.has_draft {
                self.dspark_commit_only(&linear_idx[..(end - done)], pos0);
            }
            if end == n {
                last = *res.last().unwrap();
            }
            done = end;
        }
        last
    }

    pub fn prof_reset(&mut self) {
        unsafe { inkmk_prof_reset(self.raw) };
    }

    pub fn prof_report(&self, steps: usize) {
        unsafe { inkmk_prof_report(self.raw, steps as c_int) };
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { inkmk_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

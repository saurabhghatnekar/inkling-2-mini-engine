//! inkmk — Persistent CUDA megakernel inference engine in Rust for Inkling 2 Mini on RTX 5090.
mod chat;
mod engine;
mod safetensors;
mod spec;

use anyhow::{bail, Result};
use engine::{Engine, VOCAB};
use spec::{SpecConfig, SpecController};
use std::path::PathBuf;
use std::time::Instant;

fn model_dir(args: &[String]) -> PathBuf {
    for i in 0..args.len() {
        if args[i] == "--model" {
            if let Some(v) = args.get(i + 1) {
                return PathBuf::from(v);
            }
        }
    }
    if let Ok(v) = std::env::var("INKLING_WEIGHTS") {
        return PathBuf::from(v);
    }
    PathBuf::from("/workspace/models/Inkling-2-Mini")
}

fn flag_str<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == key {
            return args.get(i + 1).map(String::as_str);
        }
    }
    None
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    (v[n / 2], mean, v[n / 10], v[n * 9 / 10])
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str);
    let mdir = model_dir(&args);
    let max_ctx: usize = flag_str(&args, "--ctx")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let use_w12: bool = flag_str(&args, "--w12")
        .map(|s| s != "0" && s != "false")
        .unwrap_or(true);
    let head_mode: i32 = flag_str(&args, "--head")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);

    match cmd {
        Some("check") => {
            let golden_path = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("/workspace/kuroshio/tests/oracle/golden.json");
            let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(golden_path)?)?;
            let mut eng = Engine::load(&mdir, max_ctx, use_w12, false)?;
            let mut total_steps = 0usize;
            let mut total_mism = 0usize;
            for case in golden["cases"].as_array().unwrap() {
                eng.reset();
                let prompt: Vec<u32> = case["prompt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                if prompt.len() > 1 {
                    eng.step_linear(&prompt[..prompt.len() - 1], 0, use_w12, 0.0, 1, None);
                }
                let mut cur = *prompt.last().unwrap();
                let mut mism = 0usize;
                let mut worst = 0.0f64;
                let mut n = 0usize;
                let mut first_diff = String::new();
                let mut logits = Vec::with_capacity(VOCAB);
                for (si, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                    let out = eng.step_linear(&[cur], 1, use_w12, 0.0, 1, Some(&mut logits))[0];
                    let mx = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
                    let lse = mx
                        + logits
                            .iter()
                            .map(|&l| ((l as f64) - mx).exp())
                            .sum::<f64>()
                            .ln();
                    for pair in step["top"].as_array().unwrap() {
                        let id = pair[0].as_u64().unwrap() as usize;
                        let lp = pair[1].as_f64().unwrap();
                        if lp > -12.0 {
                            worst = worst.max(((logits[id] as f64 - lse) - lp).abs());
                        }
                    }
                    let tok = step["token"].as_u64().unwrap() as u32;
                    if out.greedy != tok {
                        mism += 1;
                        if first_diff.is_empty() {
                            first_diff = format!(
                                " [first diff step {si}: got {} (lp={:.3}) vs golden {} (lp={:.3})]",
                                out.greedy,
                                logits[out.greedy as usize] as f64 - lse,
                                tok,
                                logits[tok as usize] as f64 - lse,
                            );
                        }
                    }
                    n += 1;
                    cur = tok;
                }
                total_steps += n;
                total_mism += mism;
                println!(
                    "{:6} {n:2} steps: argmax mismatches {mism:2}, max |dlogprob| (top, > -12) = {worst:.3}{first_diff}",
                    case["name"].as_str().unwrap()
                );
            }
            println!("TOTAL  {total_steps} steps: argmax mismatches {total_mism}/{total_steps}");
        }

        Some("w12check") => {
            let golden_path = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("/workspace/kuroshio/tests/oracle/golden.json");
            let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(golden_path)?)?;
            let prompt: Vec<u32> = golden["cases"][0]["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let mut eng = Engine::load(&mdir, max_ctx, true, false)?;

            for &(label, chunk_t) in &[("T=1", 1usize), ("T=8", 8usize)] {
                let mut l_bf16 = Vec::new();
                eng.reset();
                eng.step_linear(&prompt[..prompt.len() - chunk_t], 0, false, 0.0, 1, None);
                eng.step_linear(&prompt[prompt.len() - chunk_t..], 1, false, 0.0, 1, Some(&mut l_bf16));

                let mut l_w12 = Vec::new();
                eng.reset();
                eng.step_linear(&prompt[..prompt.len() - chunk_t], 0, true, 0.0, 1, None);
                eng.step_linear(&prompt[prompt.len() - chunk_t..], 1, true, 0.0, 1, Some(&mut l_w12));

                let mut bit_diffs = 0usize;
                let mut max_abs = 0.0f32;
                for (&a, &b) in l_bf16.iter().zip(&l_w12) {
                    if a.to_bits() != b.to_bits() {
                        bit_diffs += 1;
                        max_abs = max_abs.max((a - b).abs());
                    }
                }
                println!(
                    "w12check {label}: {} logits compared, {bit_diffs} bit differences, max_abs={max_abs:e}",
                    l_bf16.len()
                );
                anyhow::ensure!(bit_diffs == 0, "W12 is not bit-identical to BF16!");
            }
            println!("W12 BIT-IDENTICAL");
        }

        Some("headcheck") => {
            let golden_path = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("/workspace/kuroshio/tests/oracle/golden.json");
            let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(golden_path)?)?;
            let mut eng = Engine::load(&mdir, max_ctx, use_w12, false)?;
            let mut checked_rows = 0usize;
            let mut g_diff = 0usize;
            let mut s_diff = 0usize;
            let temps = [0.0f32, 0.6, 1.0, 2.0];
            let ts = [1usize, 2, 4, 8, 16];
            for (ci, case) in golden["cases"].as_array().unwrap().iter().enumerate() {
                let mut seq: Vec<u32> = case["prompt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                for s in case["steps"].as_array().unwrap() {
                    seq.push(s["token"].as_u64().unwrap() as u32);
                }
                let t = ts[ci % ts.len()].min(seq.len());
                let temp = temps[ci % temps.len()];
                let seed = 1337u32 + ci as u32;

                eng.reset();
                if seq.len() > t {
                    eng.step_linear(&seq[..seq.len() - t], 0, use_w12, temp, seed, None);
                }
                let r_full = eng.step_linear(&seq[seq.len() - t..], 1, use_w12, temp, seed, None);

                eng.reset();
                if seq.len() > t {
                    eng.step_linear(&seq[..seq.len() - t], 0, use_w12, temp, seed, None);
                }
                let r_2stg = eng.step_linear(&seq[seq.len() - t..], 2, use_w12, temp, seed, None);

                for i in 0..t {
                    checked_rows += 1;
                    if r_full[i].greedy != r_2stg[i].greedy {
                        g_diff += 1;
                        eprintln!(
                            "headcheck GREEDY DIFF case={ci} T={t} row={i}: full={} 2stg={}",
                            r_full[i].greedy, r_2stg[i].greedy
                        );
                    }
                    if r_full[i].sample != r_2stg[i].sample {
                        s_diff += 1;
                        eprintln!(
                            "headcheck SAMPLE DIFF case={ci} T={t} temp={temp} row={i}: full={} 2stg={}",
                            r_full[i].sample, r_2stg[i].sample
                        );
                    }
                }
            }
            println!(
                "headcheck: {checked_rows} rows across T={ts:?} temps={temps:?}: greedy_diff={g_diff}, sample_diff={s_diff}"
            );
            anyhow::ensure!(g_diff == 0 && s_diff == 0, "two-stage head disagreed with full head!");
            println!("TWO-STAGE HEAD IDENTICAL");
        }

        Some("batchcheck") => {
            let golden_path = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("/workspace/kuroshio/tests/oracle/golden.json");
            let golden: serde_json::Value = serde_json::from_slice(&std::fs::read(golden_path)?)?;
            let mut seq: Vec<u32> = golden["cases"][1]["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            for s in golden["cases"][1]["steps"].as_array().unwrap() {
                seq.push(s["token"].as_u64().unwrap() as u32);
            }
            let seq = &seq[..48.min(seq.len())];
            let mut eng = Engine::load(&mdir, max_ctx, use_w12, false)?;

            eng.reset();
            let mut ref_g = Vec::new();
            let mut ref_s = Vec::new();
            for &tok in seq {
                let r = eng.step_linear(&[tok], head_mode, use_w12, 0.6, 42, None)[0];
                ref_g.push(r.greedy);
                ref_s.push(r.sample);
            }

            for t in [2usize, 4, 8, 16] {
                eng.reset();
                let mut bg = Vec::new();
                let mut bs = Vec::new();
                for ch in seq.chunks(t) {
                    let rs = eng.step_linear(ch, head_mode, use_w12, 0.6, 42, None);
                    bg.extend(rs.iter().map(|r| r.greedy));
                    bs.extend(rs.iter().map(|r| r.sample));
                }
                let gd = ref_g.iter().zip(&bg).filter(|(a, b)| a != b).count();
                let sd = ref_s.iter().zip(&bs).filter(|(a, b)| a != b).count();
                println!(
                    "batchcheck T={t:2} vs T=1 ({} toks): greedy_diff={gd}, sample_diff={sd}",
                    seq.len()
                );
            }
        }

        Some("draftbench") => {
            let ctx: usize = flag_str(&args, "--prefill")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let iters: usize = flag_str(&args, "--iters")
                .and_then(|s| s.parse().ok())
                .unwrap_or(50);

            let chat = chat::Chat::load(&mdir)?;
            let msgs = serde_json::json!([{ "role": "user", "content": "Write a lock-free SPSC ring buffer in Rust." }]);
            let rendered = chat.render(&msgs, None, Some(&serde_json::json!("high")))?;
            let mut prompt_ids = chat.encode(&rendered)?;
            while prompt_ids.len() < ctx {
                let ext = prompt_ids.clone();
                prompt_ids.extend_from_slice(&ext);
            }
            prompt_ids.truncate(ctx);

            let mut eng = Engine::load(&mdir, max_ctx, use_w12, true)?;
            anyhow::ensure!(eng.has_draft, "mtp.safetensors not found!");

            eng.reset();
            let first = eng.prefill(&prompt_ids, head_mode, use_w12, 0.0, 42, true);
            let anchor = first.greedy;
            let pos_anchor = eng.pos;

            println!("--- draftbench (ctx={ctx}, anchor={anchor}, iters={iters}) ---");
            for &(ndraft, tree, temp, commit_nv) in &[
                (4usize, false, 0.0f32, 0usize),
                (7, false, 0.0, 0),
                (7, true, 0.0, 0),
                (7, true, 0.0, 3),
                (7, true, 0.6, 0),
            ] {
                let valid_rows: Vec<usize> = (0..commit_nv).collect();
                let mut sample_out = engine::DraftOut::default();
                for _ in 0..8 {
                    sample_out = eng.dspark_commit_and_draft(
                        &valid_rows,
                        pos_anchor.saturating_sub(commit_nv),
                        anchor,
                        pos_anchor,
                        ndraft,
                        tree,
                        0.08,
                        0.0,
                        temp,
                        42,
                    );
                }
                let mut times = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    sample_out = eng.dspark_commit_and_draft(
                        &valid_rows,
                        pos_anchor.saturating_sub(commit_nv),
                        anchor,
                        pos_anchor,
                        ndraft,
                        tree,
                        0.08,
                        0.0,
                        temp,
                        42,
                    );
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let (med, mean, p10, p90) = median(times);
                println!(
                    "  nd={ndraft} tree={tree:<5} temp={temp:.1} commit={commit_nv}: median {med:6.3} ms | mean {mean:6.3} p10 {p10:6.3} p90 {p90:6.3} | n_a={} has_b={} n_b={} a0=({},{:.2}) alt0=({},{:.2})",
                    sample_out.n_a,
                    sample_out.has_b,
                    sample_out.n_b,
                    sample_out.tok_a[0],
                    sample_out.prob_a[0],
                    sample_out.tok_a_alt[0],
                    sample_out.prob_a_alt[0],
                );
            }
        }

        Some("speccheck") => {
            let prompt_text = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .cloned()
                .unwrap_or_else(|| "Write a lock-free SPSC ring buffer in Rust.".into());
            let max_tokens: usize = flag_str(&args, "--max-tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(256);
            let spec_k: usize = flag_str(&args, "--spec")
                .and_then(|s| s.parse().ok())
                .unwrap_or(7);
            let tree: bool = flag_str(&args, "--tree")
                .map(|s| s != "0" && s != "false")
                .unwrap_or(false);
            let copy_max: usize = flag_str(&args, "--copy")
                .and_then(|s| s.parse().ok())
                .unwrap_or(12);

            let chat = chat::Chat::load(&mdir)?;
            let msgs = serde_json::json!([{ "role": "user", "content": prompt_text }]);
            let rendered = chat.render(&msgs, None, Some(&serde_json::json!("high")))?;
            let prompt_ids = chat.encode(&rendered)?;

            let mut eng = Engine::load(&mdir, max_ctx, use_w12, true)?;
            anyhow::ensure!(eng.has_draft, "mtp.safetensors not found!");

            for &(temp, seed) in &[(0.0f32, 42u32), (0.6f32, 42u32)] {
                // 1. Reference: pure T=1 --spec 0
                eng.reset();
                let first0 = eng.prefill(&prompt_ids, head_mode, use_w12, temp, seed, false);
                let mut next = if temp > 0.0 { first0.sample } else { first0.greedy };
                let mut ref_ids = vec![next];
                let t0 = Instant::now();
                while ref_ids.len() < max_tokens && next != chat::EOS_TOKEN {
                    let out = eng.step_linear(&[next], head_mode, use_w12, temp, seed, None)[0];
                    next = if temp > 0.0 { out.sample } else { out.greedy };
                    ref_ids.push(next);
                }
                let ref_s = t0.elapsed().as_secs_f64();

                // 2. Speculative: DSpark + Dynamic Tree + N-gram Copy
                eng.reset();
                let first1 = eng.prefill(&prompt_ids, head_mode, use_w12, temp, seed, true);
                let first_tok = if temp > 0.0 { first1.sample } else { first1.greedy };
                let cfg = SpecConfig {
                    k_max: spec_k,
                    fixed_k: 0,
                    tree,
                    copy_max,
                    tau_branch: 0.08,
                    tau_early: 0.04,
                    use_w12,
                    head_mode,
                };
                let mut ctrl = SpecController::new();
                let ts0 = Instant::now();
                let (spec_ids, st) = ctrl.generate(
                    &mut eng,
                    &prompt_ids,
                    first_tok,
                    chat::EOS_TOKEN,
                    max_tokens,
                    temp,
                    seed,
                    &cfg,
                );
                let spec_s = ts0.elapsed().as_secs_f64();

                let mut diffs = 0usize;
                let mut first_diff = None;
                let ncmp = ref_ids.len().min(spec_ids.len());
                for i in 0..ncmp {
                    if ref_ids[i] != spec_ids[i] {
                        diffs += 1;
                        if first_diff.is_none() {
                            first_diff = Some((i, ref_ids[i], spec_ids[i]));
                        }
                    }
                }
                if ref_ids.len() != spec_ids.len() {
                    diffs += ref_ids.len().abs_diff(spec_ids.len());
                }
                let ref_toks = ref_ids.len().saturating_sub(1);
                let spec_toks = st.tokens_emitted;
                println!(
                    "speccheck temp={temp:.1} seed={seed}: len=({},{}) diffs={diffs} {:?} | no-spec={:.1} tok/s vs spec={:.1} tok/s ({:.2}x) | {:.2} tok/step ({} steps, draft={:.2}ms/step verify={:.2}ms/step, acc={}/{}, tree_steps={}, alt_hits={}, compactions={}, copy_steps={} copy_acc={})",
                    ref_ids.len(),
                    spec_ids.len(),
                    first_diff,
                    ref_toks as f64 / ref_s,
                    spec_toks as f64 / spec_s,
                    (spec_toks as f64 / spec_s) / (ref_toks as f64 / ref_s),
                    spec_toks as f64 / st.steps.max(1) as f64,
                    st.steps,
                    st.draft_time_ms / st.steps.max(1) as f64,
                    st.verify_time_ms / st.steps.max(1) as f64,
                    st.drafts_accepted,
                    st.drafts_proposed,
                    st.tree_steps,
                    st.alt_branch_hits,
                    st.compactions,
                    st.copy_steps,
                    st.copy_accepted,
                );
                anyhow::ensure!(diffs == 0, "Speculative output differed from --spec 0 at temp={temp}!");
            }
            println!("SPECULATIVE OUTPUT 100% BIT-IDENTICAL");
        }

        Some("steptime") => {
            let ctx: usize = flag_str(&args, "--prefill")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let iters: usize = flag_str(&args, "--iters")
                .and_then(|s| s.parse().ok())
                .unwrap_or(40);
            let prof = has_flag(&args, "--prof");
            let ts: Vec<usize> = flag_str(&args, "--ts")
                .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
                .unwrap_or_else(|| vec![1, 2, 3, 4, 5, 6, 7, 8, 16]);

            let mut eng = Engine::load(&mdir, max_ctx, true, false)?;
            let dummy: Vec<u32> = (0..(ctx + 128)).map(|i| 1000 + (i as u32 % 50000)).collect();

            for &w12 in &[false, true] {
                for &hm in &[2i32, 1i32] {
                    if !w12 && hm == 1 {
                        continue;
                    }
                    println!("\n--- steptime: w12={w12} head_mode={hm} ctx={ctx} ---");
                    for &t in &ts {
                        eng.reset();
                        eng.prefill(&dummy[..ctx], 0, w12, 0.0, 1, false);
                        for w in 0..8 {
                            eng.pos = ctx;
                            let _ = eng.step_linear(&dummy[ctx + w..ctx + w + t], hm, w12, 0.0, 1, None);
                        }
                        if prof && w12 && hm == 2 && (t == 1 || t == 8) {
                            eng.prof_reset();
                        }
                        let mut times = Vec::with_capacity(iters);
                        for i in 0..iters {
                            eng.pos = ctx;
                            let t0 = Instant::now();
                            let _ = eng.step_linear(&dummy[ctx + (i % 64)..ctx + (i % 64) + t], hm, w12, 0.0, 1, None);
                            times.push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                        let (med, mean, p10, p90) = median(times);
                        println!(
                            "  T={t:2}: median {:6.3} ms ({:6.1} tok/s @1, {:6.1} tok/s @T) | mean {:6.3} p10 {:6.3} p90 {:6.3}",
                            med,
                            1e3 / med,
                            t as f64 * 1e3 / med,
                            mean,
                            p10,
                            p90
                        );
                        if prof && w12 && hm == 2 && (t == 1 || t == 8) {
                            eng.prof_report(iters);
                        }
                    }
                }
            }
        }

        Some("run") => {
            let prompt_text = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .cloned()
                .unwrap_or_else(|| "Write a lock-free SPSC ring buffer in Rust.".into());
            let effort = flag_str(&args, "--effort").unwrap_or("high");
            let max_tokens: usize = flag_str(&args, "--max-tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let temp: f32 = flag_str(&args, "--temp")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let seed: u32 = flag_str(&args, "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(42);
            let spec_k: usize = flag_str(&args, "--spec")
                .and_then(|s| s.parse().ok())
                .unwrap_or(7);
            let fixed_k: usize = flag_str(&args, "--fixed-k")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let tree: bool = flag_str(&args, "--tree")
                .map(|s| s != "0" && s != "false")
                .unwrap_or(false);
            let copy_max: usize = flag_str(&args, "--copy")
                .and_then(|s| s.parse().ok())
                .unwrap_or(12);
            let tau_branch: f32 = flag_str(&args, "--tau-branch")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.08);
            let tau_early: f32 = flag_str(&args, "--tau-early")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.04);
            let repeats: usize = flag_str(&args, "--repeats")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let quiet = has_flag(&args, "--quiet");
            let prof = has_flag(&args, "--prof");

            let chat = chat::Chat::load(&mdir)?;
            let msgs = serde_json::json!([{ "role": "user", "content": prompt_text }]);
            let rendered = chat.render(&msgs, None, Some(&serde_json::json!(effort)))?;
            let prompt_ids = chat.encode(&rendered)?;

            let want_draft = spec_k > 0;
            let mut eng = Engine::load(&mdir, max_ctx, use_w12, want_draft)?;
            let use_spec = (spec_k > 0 && eng.has_draft) || copy_max > 0 && spec_k > 0;

            let mut tps_runs = Vec::with_capacity(repeats);
            let mut last_ids = Vec::new();
            for rep in 0..repeats {
                eng.reset();
                let tp0 = Instant::now();
                let first = eng.prefill(&prompt_ids, head_mode, use_w12, temp, seed, use_spec && eng.has_draft);
                let prefill_ms = tp0.elapsed().as_secs_f64() * 1e3;
                let first_tok = if temp > 0.0 { first.sample } else { first.greedy };

                if prof && rep == repeats - 1 {
                    eng.prof_reset();
                }

                if use_spec {
                    let cfg = SpecConfig {
                        k_max: spec_k,
                        fixed_k,
                        tree,
                        copy_max,
                        tau_branch,
                        tau_early,
                        use_w12,
                        head_mode,
                    };
                    let mut ctrl = SpecController::new();
                    let td0 = Instant::now();
                    let (gen_ids, st) = ctrl.generate(
                        &mut eng,
                        &prompt_ids,
                        first_tok,
                        chat::EOS_TOKEN,
                        max_tokens,
                        temp,
                        seed,
                        &cfg,
                    );
                    let decode_s = td0.elapsed().as_secs_f64();
                    let tps = st.tokens_emitted as f64 / decode_s;
                    tps_runs.push(tps);
                    last_ids = gen_ids;
                    eprintln!(
                        "[inkmk] run {}/{repeats}: prompt={} toks ({:.1}ms) | gen={} toks in {:.3}s = {:.1} tok/s ({:.2} ms/tok) | {:.2} tok/step ({} steps, draft={:.2}ms verify={:.2}ms, acc={}/{}, tree={}, alt={}, comp={}, copy={}/{})",
                        rep + 1,
                        prompt_ids.len(),
                        prefill_ms,
                        st.tokens_emitted,
                        decode_s,
                        tps,
                        decode_s * 1e3 / st.tokens_emitted.max(1) as f64,
                        st.tokens_emitted as f64 / st.steps.max(1) as f64,
                        st.steps,
                        st.draft_time_ms / st.steps.max(1) as f64,
                        st.verify_time_ms / st.steps.max(1) as f64,
                        st.drafts_accepted,
                        st.drafts_proposed,
                        st.tree_steps,
                        st.alt_branch_hits,
                        st.compactions,
                        st.copy_accepted,
                        st.copy_steps,
                    );
                    if prof && rep == repeats - 1 && st.steps > 0 {
                        eng.prof_report(st.steps);
                    }
                } else {
                    let mut next = first_tok;
                    let mut gen_ids = vec![next];
                    let td0 = Instant::now();
                    let mut decode_steps = 0usize;
                    while gen_ids.len() < max_tokens && next != chat::EOS_TOKEN {
                        let out = eng.step_linear(&[next], head_mode, use_w12, temp, seed, None)[0];
                        decode_steps += 1;
                        next = if temp > 0.0 { out.sample } else { out.greedy };
                        gen_ids.push(next);
                    }
                    let decode_s = td0.elapsed().as_secs_f64();
                    let tps = decode_steps as f64 / decode_s;
                    tps_runs.push(tps);
                    last_ids = gen_ids;
                    eprintln!(
                        "[inkmk] run {}/{repeats}: prompt={} toks ({:.1}ms) | gen={} toks in {:.3}s = {:.1} tok/s ({:.2} ms/tok) [no-spec w12={use_w12} head={head_mode} temp={temp}]",
                        rep + 1,
                        prompt_ids.len(),
                        prefill_ms,
                        decode_steps,
                        decode_s,
                        tps,
                        decode_s * 1e3 / decode_steps.max(1) as f64,
                    );
                    if prof && rep == repeats - 1 && decode_steps > 0 {
                        eng.prof_report(decode_steps);
                    }
                }
            }
            if repeats > 1 {
                let (med, mean, p10, p90) = median(tps_runs);
                eprintln!("[inkmk] SUMMARY ({repeats} runs): median={med:.1} tok/s | mean={mean:.1} p10={p10:.1} p90={p90:.1}");
            }
            if !quiet {
                let text = chat.decode(&last_ids)?;
                println!("{text}");
            }
        }

        _ => {
            eprintln!("Usage: inkmk <check|w12check|headcheck|batchcheck|steptime|draftbench|speccheck|run> [args...]");
            bail!("unknown or missing subcommand");
        }
    }

    Ok(())
}

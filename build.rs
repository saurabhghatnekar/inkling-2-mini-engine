use std::{env, path::PathBuf, process::Command};

fn cuda_home() -> String {
    if let Ok(c) = env::var("CUDA_HOME") {
        if PathBuf::from(&c).join("bin/nvcc").exists() {
            return c;
        }
    }
    for base in ["/workspace/.cu13/lib", ".cu13/lib"] {
        if let Ok(dirs) = std::fs::read_dir(base) {
            for d in dirs.flatten() {
                let c = d.path().join("site-packages/nvidia/cu13");
                if c.join("bin/nvcc").exists() {
                    return c.canonicalize().unwrap().display().to_string();
                }
            }
        }
    }
    if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
        return "/usr/local/cuda".into();
    }
    panic!("CUDA toolkit not found: set CUDA_HOME to CUDA 12.8+ / 13.x");
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=INKMK_PROF");
    println!("cargo:rerun-if-env-changed=INKMK_W12");
    println!("cargo:rerun-if-changed=cuda");

    // Emit rerun directives for every header/source inside cuda/
    if let Ok(entries) = std::fs::read_dir("cuda") {
        for e in entries.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let cuda = cuda_home();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("inkmk.o");

    let mut cmd = Command::new(format!("{cuda}/bin/nvcc"));
    cmd.args([
        "-O3",
        "--fmad=false",
        "-std=c++17",
        "-lineinfo",
        "-gencode",
        "arch=compute_120a,code=sm_120a",
        "-Xcompiler",
        "-fPIC",
        "-I",
        "cuda",
    ]);
    if env::var("INKMK_PROF").is_ok() {
        cmd.arg("-DINKMK_PROF=1");
    }
    cmd.args(["-c", "cuda/inkmk.cu", "-o"]).arg(&obj);

    let ok = cmd.status().expect("failed to invoke nvcc").success();
    assert!(ok, "nvcc compilation of cuda/inkmk.cu failed");

    let lib = out.join("libinkmk.a");
    let _ = std::fs::remove_file(&lib);
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to run ar")
            .success(),
        "ar failed"
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=inkmk");

    let libdir = ["lib", "lib64"]
        .iter()
        .map(|l| PathBuf::from(&cuda).join(l))
        .find(|d| d.exists())
        .expect("CUDA lib directory not found");

    let mut rt: Vec<String> = std::fs::read_dir(&libdir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("libcudart.so.") && n.matches('.').count() == 2)
        .collect();
    rt.sort();
    let rt = rt
        .pop()
        .expect("libcudart.so.<major> not found in CUDA lib directory");

    println!("cargo:rustc-link-search=native={}", libdir.display());
    println!("cargo:rustc-link-arg=-l:{rt}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libdir.display());
    println!("cargo:rustc-link-arg=-l:libcuda.so.1");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

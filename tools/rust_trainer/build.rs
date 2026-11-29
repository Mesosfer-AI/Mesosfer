use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        // Allow `cargo check` on non-Linux hosts if explicitly checking Rust syntax only.
        println!("cargo:warning=tools/rust_trainer CUDA kernels compile on Linux with nvcc");
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    let obj_path = out_dir.join("kernels.o");
    let lib_path = out_dir.join("libmesosfer_cuda.a");
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = format!("{cuda_home}/bin/nvcc");

    let status = Command::new(&nvcc)
        .args([
            "-arch=sm_89",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "cuda/kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("Failed to launch {nvcc}: {e}"));
    assert!(status.success(), "nvcc failed with status {status}");

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to run ar");
    assert!(ar_status.success(), "ar failed with status {ar_status}");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mesosfer_cuda");
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=stdc++");
}

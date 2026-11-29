//! Offline Stage 1 Pre-Tokenizer CLI for Mesosfer Pattern C.
//! Converts Parquet shards into `.tok.bin` + `.tok.idx` using pure Rust (`u16` or `u32`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mesosfer_fastdata::pretok::{pretokenize_parquet_dir, pretokenize_parquet_files};

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<T>().ok())
        .unwrap_or(default)
}

fn find_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let input_dir = find_arg(&args, "--input-dir");
    let file_list = find_arg(&args, "--file-list");
    let output_dir = parse_arg::<String>(&args, "--output-dir", "data/pretok_shards".to_string());
    let tok_blob_path = find_arg(&args, "--tok-blob")
        .ok_or_else(|| "Missing required --tok-blob <path>".to_string())?;
    let threads = parse_arg::<usize>(&args, "--threads", 2);

    let tok_blob = fs::read(&tok_blob_path)
        .map_err(|e| format!("Failed to read tokenizer blob {tok_blob_path}: {e}"))?;

    let t0 = Instant::now();
    let stats = if let Some(list_path) = file_list {
        let raw = fs::read_to_string(&list_path)
            .map_err(|e| format!("Failed to read --file-list {list_path}: {e}"))?;
        let paths: Vec<PathBuf> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .collect();
        pretokenize_parquet_files(&paths, Path::new(&output_dir), &tok_blob, threads)?
    } else if let Some(dir) = input_dir {
        pretokenize_parquet_dir(Path::new(&dir), Path::new(&output_dir), &tok_blob, threads)?
    } else {
        return Err("Provide either --file-list <path> or --input-dir <dir>".to_string());
    };

    let elapsed = t0.elapsed().as_secs_f64();
    let tok_per_sec = (stats.total_tokens as f64) / elapsed.max(1e-9);
    println!(
        "{{\"stage\":\"pretokenize\",\"shards\":{},\"total_docs\":{},\"total_tokens\":{},\"dtype_bytes\":{},\"input_mb\":{:.2},\"output_mb\":{:.2},\"elapsed_s\":{:.4},\"tok_per_sec\":{:.2}}}",
        stats.num_shards,
        stats.total_docs,
        stats.total_tokens,
        stats.dtype_bytes,
        (stats.input_bytes as f64) / (1024.0 * 1024.0),
        (stats.output_bytes as f64) / (1024.0 * 1024.0),
        elapsed,
        tok_per_sec
    );
    Ok(())
}

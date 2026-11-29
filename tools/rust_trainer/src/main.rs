//! Standalone Pure-Rust + CUDA Mesosfer Pretrainer (`mesosfer_train`).
//! Zero Python, zero PyTorch: loads Pattern C `.tok.bin` shards directly via
//! `mesosfer_fastdata` and trains Mesosfer GPT on NVIDIA GPU with custom kernels + cuBLAS.

use mesosfer_fastdata::pretok::PretokDataLoader;
use std::fs::File;
use std::io::{Read, Write};
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

mod cuda;
mod model;
mod optim;

use cuda::{device_sync, mem_info_mib, CublasHandle, CudaStream, DeviceBuf};
use model::{build_doc_ids, GptConfig, GptModel, OptimHyperparams};

const B_REF: f64 = 524_288.0; // 2^19 reference batch size
const L4_PEAK_BF16_FLOPS: f64 = 121e12;

struct Args {
    pretok_dir: Option<PathBuf>,
    tok_bytes_bin: Option<PathBuf>,
    depth: usize,
    aspect_ratio: usize,
    head_dim: usize,
    n_kv_head: i32,
    ve_layers: i32,
    window_pattern: String,
    max_seq_len: usize,
    device_batch_size: usize,
    total_batch_size: usize,
    num_iterations: usize,
    warmup_steps: usize,
    warmdown_ratio: f32,
    final_lr_frac: f32,
    eval_every: isize,
    eval_tokens: usize,
    buffer_size: usize,
    shuffle_seed: i64,
    doc_mask: bool,
    zero_drop: bool,
    sparse_emb: bool,
    grad_clip: f32,
    weight_decay: f32,
    embedding_lr: f32,
    unembedding_lr: f32,
    matrix_lr: f32,
    scalar_lr: f32,
    target_param_data_ratio: f64,
    vocab_size: Option<usize>,
    bos_id: u32,
    init_seed: u64,
    parity_check: Option<PathBuf>,
    eval_parity: Option<PathBuf>,
    json_out: Option<PathBuf>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            pretok_dir: None,
            tok_bytes_bin: None,
            depth: 12,
            aspect_ratio: 64,
            head_dim: 128,
            n_kv_head: 2,
            ve_layers: 2,
            window_pattern: "SSL".to_string(),
            max_seq_len: 2048,
            device_batch_size: 8,
            total_batch_size: 65536,
            num_iterations: 150,
            warmup_steps: 20,
            warmdown_ratio: 0.65,
            final_lr_frac: 0.05,
            eval_every: 50,
            eval_tokens: 131072,
            buffer_size: 5000,
            shuffle_seed: 42,
            doc_mask: false,
            zero_drop: false,
            sparse_emb: false,
            grad_clip: 1.0,
            weight_decay: 0.28,
            embedding_lr: 0.3,
            unembedding_lr: 0.008,
            matrix_lr: 0.02,
            scalar_lr: 0.2,
            target_param_data_ratio: 15.0,
            vocab_size: None,
            bos_id: 0,
            init_seed: 42,
            parity_check: None,
            eval_parity: None,
            json_out: None,
        }
    }
}

fn parse_bool_flag(val: &str) -> bool {
    matches!(val, "1" | "true" | "True" | "yes")
}

fn parse_args() -> Args {
    let mut args = Args::default();
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "--help" || arg == "-h" {
            println!(
                "mesosfer_train - Pure-Rust + CUDA Mesosfer Pretrainer\n\
                 Flags: --pretok-dir --tok-bytes-bin --depth --aspect-ratio --head-dim \
                 --n-kv-head --ve-layers --window-pattern --max-seq-len --device-batch-size \
                 --total-batch-size --num-iterations --warmup-steps --warmdown-ratio \
                 --final-lr-frac --eval-every --eval-tokens --buffer-size --shuffle-seed \
                 --doc-mask <0|1> --zero-drop <0|1> --sparse-emb <0|1> --grad-clip \
                 --weight-decay --embedding-lr --unembedding-lr --matrix-lr --scalar-lr \
                 --target-param-data-ratio --vocab-size --bos-id --init-seed \
                 --parity-check <file> --eval-parity <file> --json-out <file>"
            );
            std::process::exit(0);
        }
        let (key, val) = if let Some((k, v)) = arg.split_once('=') {
            (k.to_string(), v.to_string())
        } else {
            i += 1;
            let v = argv
                .get(i)
                .unwrap_or_else(|| panic!("Missing value for flag {}", arg))
                .clone();
            (arg.clone(), v)
        };
        match key.as_str() {
            "--pretok-dir" => args.pretok_dir = Some(PathBuf::from(val)),
            "--tok-bytes-bin" => args.tok_bytes_bin = Some(PathBuf::from(val)),
            "--depth" => args.depth = val.parse().unwrap(),
            "--aspect-ratio" => args.aspect_ratio = val.parse().unwrap(),
            "--head-dim" => args.head_dim = val.parse().unwrap(),
            "--n-kv-head" => args.n_kv_head = val.parse().unwrap(),
            "--ve-layers" => args.ve_layers = val.parse().unwrap(),
            "--window-pattern" => args.window_pattern = val,
            "--max-seq-len" => args.max_seq_len = val.parse().unwrap(),
            "--device-batch-size" => args.device_batch_size = val.parse().unwrap(),
            "--total-batch-size" => args.total_batch_size = val.parse().unwrap(),
            "--num-iterations" => args.num_iterations = val.parse().unwrap(),
            "--warmup-steps" => args.warmup_steps = val.parse().unwrap(),
            "--warmdown-ratio" => args.warmdown_ratio = val.parse().unwrap(),
            "--final-lr-frac" => args.final_lr_frac = val.parse().unwrap(),
            "--eval-every" => args.eval_every = val.parse().unwrap(),
            "--eval-tokens" => args.eval_tokens = val.parse().unwrap(),
            "--buffer-size" => args.buffer_size = val.parse().unwrap(),
            "--shuffle-seed" => args.shuffle_seed = val.parse().unwrap(),
            "--doc-mask" => args.doc_mask = parse_bool_flag(&val),
            "--zero-drop" => args.zero_drop = parse_bool_flag(&val),
            "--sparse-emb" => args.sparse_emb = parse_bool_flag(&val),
            "--grad-clip" => args.grad_clip = val.parse().unwrap(),
            "--weight-decay" => args.weight_decay = val.parse().unwrap(),
            "--embedding-lr" => args.embedding_lr = val.parse().unwrap(),
            "--unembedding-lr" => args.unembedding_lr = val.parse().unwrap(),
            "--matrix-lr" => args.matrix_lr = val.parse().unwrap(),
            "--scalar-lr" => args.scalar_lr = val.parse().unwrap(),
            "--target-param-data-ratio" => args.target_param_data_ratio = val.parse().unwrap(),
            "--vocab-size" => args.vocab_size = Some(val.parse().unwrap()),
            "--bos-id" => args.bos_id = val.parse().unwrap(),
            "--init-seed" => args.init_seed = val.parse().unwrap(),
            "--parity-check" => args.parity_check = Some(PathBuf::from(val)),
            "--eval-parity" => args.eval_parity = Some(PathBuf::from(val)),
            "--json-out" => args.json_out = Some(PathBuf::from(val)),
            other => panic!("Unknown flag: {}", other),
        }
        i += 1;
    }
    args
}

fn get_lr_multiplier(
    it: usize,
    num_iterations: usize,
    warmup_steps: usize,
    warmdown_ratio: f32,
    final_lr_frac: f32,
) -> f32 {
    let warmdown_iters = ((warmdown_ratio * (num_iterations as f32)).round() as usize).max(1);
    if it < warmup_steps {
        ((it + 1) as f32) / (warmup_steps.max(1) as f32)
    } else if it <= num_iterations.saturating_sub(warmdown_iters) {
        1.0
    } else {
        let progress = (num_iterations.saturating_sub(it) as f32) / (warmdown_iters as f32);
        progress + (1.0 - progress) * final_lr_frac
    }
}

fn get_muon_momentum(it: usize, num_iterations: usize, warmdown_ratio: f32) -> f32 {
    let warmdown_iters = ((warmdown_ratio * (num_iterations as f32)).round() as usize).max(1);
    let warmdown_start = num_iterations.saturating_sub(warmdown_iters);
    if it < 400 {
        let frac = (it as f32) / 400.0;
        (1.0 - frac) * 0.85 + frac * 0.97
    } else if it >= warmdown_start {
        let progress = ((it - warmdown_start) as f32) / (warmdown_iters as f32);
        0.97 * (1.0 - progress) + 0.90 * progress
    } else {
        0.97
    }
}

fn get_weight_decay(it: usize, num_iterations: usize, weight_decay_scaled: f32) -> f32 {
    let cos_term = (std::f32::consts::PI * (it as f32) / (num_iterations.max(1) as f32)).cos();
    weight_decay_scaled * 0.5 * (1.0 + cos_term)
}

fn read_tok_bytes_bin(path: &Path, vocab_real: usize) -> Vec<i32> {
    let mut f = File::open(path).expect("open token_bytes.bin");
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).expect("read token_bytes.bin");
    assert_eq!(
        bytes.len(),
        vocab_real * 4,
        "token_bytes.bin byte length {} != vocab_real*4 ({})",
        bytes.len(),
        vocab_real * 4
    );
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn evaluate_bpb(
    model: &mut GptModel,
    pretok_dir: &Path,
    tok_bytes_dev: &DeviceBuf<i32>,
    eval_tokens: usize,
    b: usize,
    t: usize,
    buffer_size: usize,
    cublas: &CublasHandle,
    stream: &CudaStream,
) -> f64 {
    let eval_steps = (eval_tokens / (b * t)).max(1);
    let mut val_loader = PretokDataLoader::new(
        pretok_dir,
        true,
        b,
        t,
        0,
        1,
        0,
        1,
        4,
        buffer_size,
        42,
    )
    .expect("create validation PretokDataLoader");
    let mut raw = vec![0i32; b * (t + 1)];
    let mut idx = vec![0i32; b * t];
    let mut tgt = vec![0i32; b * t];
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0i64;
    for _ in 0..eval_steps {
        val_loader
            .fill_next_batch_i32(&mut raw)
            .expect("fill validation batch");
        split_inputs_targets(&raw, b, t, &mut idx, &mut tgt);
        let (n, by) = model.eval_forward_bpb_batch(&idx, &tgt, tok_bytes_dev, None, cublas, stream);
        total_nats += n;
        total_bytes += by;
    }
    if total_bytes == 0 {
        f64::INFINITY
    } else {
        total_nats / (std::f64::consts::LN_2 * (total_bytes as f64))
    }
}

#[inline]
fn split_inputs_targets(raw: &[i32], b: usize, t: usize, idx: &mut [i32], tgt: &mut [i32]) {
    let stride = t + 1;
    for bi in 0..b {
        let src = &raw[bi * stride..(bi + 1) * stride];
        idx[bi * t..(bi + 1) * t].copy_from_slice(&src[0..t]);
        tgt[bi * t..(bi + 1) * t].copy_from_slice(&src[1..t + 1]);
    }
}

struct EvalPoint {
    step: usize,
    val_bpb: f64,
    total_training_time_s: f64,
}

struct StepLog {
    step: usize,
    loss: f32,
    dt_s: f64,
    tok_per_s: f64,
    mfu_pct: f64,
}

fn main() {
    let args = parse_args();
    let stream = CudaStream::new(false);
    let cublas = CublasHandle::new(&stream);

    // Resolve vocabulary size from Pattern C pretok metadata or explicit CLI flag
    let (vocab_real, bos_token_id) = if let Some(ref pdir) = args.pretok_dir {
        let probe = PretokDataLoader::new(
            pdir,
            false,
            args.device_batch_size,
            args.max_seq_len,
            0,
            1,
            0,
            1,
            16,
            args.buffer_size,
            args.shuffle_seed,
        )
        .expect("probe train PretokDataLoader");
        let v = args.vocab_size.unwrap_or_else(|| probe.vocab_size() as usize);
        let b = if args.bos_id != 0 {
            args.bos_id
        } else {
            probe.bos_token_id()
        };
        (v, b)
    } else {
        (
            args.vocab_size
                .expect("--vocab-size required when --pretok-dir is omitted"),
            args.bos_id,
        )
    };

    let cfg = GptConfig::from_args(
        args.depth,
        args.aspect_ratio,
        args.head_dim,
        args.n_kv_head,
        args.ve_layers,
        args.max_seq_len,
        vocab_real,
        &args.window_pattern,
    );
    let d12_ref = GptConfig::from_args(
        12,
        args.aspect_ratio,
        args.head_dim,
        args.n_kv_head,
        args.ve_layers,
        args.max_seq_len,
        vocab_real,
        &args.window_pattern,
    );

    let batch_lr_scale = ((args.total_batch_size as f64) / B_REF).sqrt() as f32;
    let d_ref = args.target_param_data_ratio * (d12_ref.num_scaling_params() as f64);
    let target_tokens = args.target_param_data_ratio * (cfg.num_scaling_params() as f64);
    let weight_decay_scaled = ((args.weight_decay as f64)
        * ((args.total_batch_size as f64) / B_REF).sqrt()
        * (d_ref / target_tokens)) as f32;

    let hp = OptimHyperparams {
        unembedding_lr: args.unembedding_lr,
        embedding_lr: args.embedding_lr,
        scalar_lr: args.scalar_lr,
        matrix_lr: args.matrix_lr,
        weight_decay: weight_decay_scaled,
        batch_lr_scale,
    };

    let mut model = GptModel::new(cfg.clone(), args.device_batch_size, &hp, &stream);

    if let Some(ref ppath) = args.parity_check {
        println!(
            "Running Golden Oracle Parity Check ({:?}, doc_mask={})",
            ppath, args.doc_mask
        );
        model.run_parity_check(ppath, args.doc_mask, bos_token_id, &cublas, &stream);
        if args.eval_parity.is_none() {
            return;
        }
    }

    let tok_bytes_dev = if let Some(ref tb_path) = args.tok_bytes_bin {
        let host_tb = read_tok_bytes_bin(tb_path, vocab_real);
        let mut dev = DeviceBuf::alloc(host_tb.len());
        dev.copy_from_slice_sync(&host_tb);
        Some(dev)
    } else {
        None
    };

    if let Some(ref epath) = args.eval_parity {
        let tb = tok_bytes_dev
            .as_ref()
            .expect("--tok-bytes-bin required for --eval-parity");
        model.run_eval_bpb_parity(epath, tb, &cublas, &stream);
        return;
    }

    let pretok_dir = args
        .pretok_dir
        .clone()
        .expect("--pretok-dir required for training");
    let tokens_per_micro = args.device_batch_size * args.max_seq_len;
    assert_eq!(
        args.total_batch_size % tokens_per_micro,
        0,
        "total_batch_size must be divisible by device_batch_size * max_seq_len"
    );
    let grad_accum_steps = args.total_batch_size / tokens_per_micro;
    let total_params = cfg.total_params();
    let scaling_params = cfg.num_scaling_params();
    let flops_per_token = cfg.estimate_flops_per_token();

    println!(
        "[MESOSFER RUST+CUDA] depth={} n_embd={} n_head={} n_kv_head={} ve_layers={} window={} \
         vocab={}({}) params={:.2}M scaling={:.2}M flops/tok={:.3e} accum={} doc_mask={} zero_drop={} sparse_emb={}",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.ve_layers,
        cfg.window_pattern,
        cfg.vocab_real,
        cfg.vocab_pad,
        total_params as f64 / 1e6,
        scaling_params as f64 / 1e6,
        flops_per_token,
        grad_accum_steps,
        args.doc_mask,
        args.zero_drop,
        args.sparse_emb,
    );

    model.init_weights(args.init_seed, &stream);
    let mut peak_vram_mib = mem_info_mib().0;

    // Spawn overlapped Rust CPU PretokDataLoader prefetch thread
    let total_micro_batches = args.num_iterations * grad_accum_steps;
    let (tx, rx) = mpsc::sync_channel::<(Vec<i32>, Vec<i32>, Option<Vec<u16>>)>(2);
    let loader_dir = pretok_dir.clone();
    let b_sz = args.device_batch_size;
    let t_sz = args.max_seq_len;
    let buf_sz = args.buffer_size;
    let shuf_seed = args.shuffle_seed;
    let zero_drop = args.zero_drop;
    let doc_mask = args.doc_mask;
    let loader_handle = thread::spawn(move || {
        let mut loader = PretokDataLoader::new(
            &loader_dir,
            false,
            b_sz,
            t_sz,
            0,
            1,
            0,
            1,
            32,
            buf_sz,
            shuf_seed,
        )
        .expect("spawn train PretokDataLoader");
        let mut raw = vec![0i32; b_sz * (t_sz + 1)];
        for _ in 0..total_micro_batches {
            if zero_drop {
                loader
                    .fill_next_batch_zero_drop_i32(&mut raw)
                    .expect("fill_next_batch_zero_drop_i32");
            } else {
                loader
                    .fill_next_batch_i32(&mut raw)
                    .expect("fill_next_batch_i32");
            }
            let mut idx = vec![0i32; b_sz * t_sz];
            let mut tgt = vec![0i32; b_sz * t_sz];
            split_inputs_targets(&raw, b_sz, t_sz, &mut idx, &mut tgt);
            let docs = if doc_mask {
                Some(build_doc_ids(&idx, b_sz, t_sz, bos_token_id))
            } else {
                None
            };
            if tx.send((idx, tgt, docs)).is_err() {
                break;
            }
        }
    });

    let mut total_training_time = 0.0f64;
    let mut wall_train_s = 0.0f64;
    let mut steady_times = Vec::new();
    let mut val_bpb_history: Vec<EvalPoint> = Vec::new();
    let mut step_logs: Vec<StepLog> = Vec::with_capacity(args.num_iterations);
    let mut min_val_bpb = f64::INFINITY;
    let mut final_val_bpb = f64::INFINITY;
    let mut smooth_loss = 0.0f64;
    let ema_beta = 0.9f64;

    for step in 0..=args.num_iterations {
        let last_step = step == args.num_iterations;
        if args.eval_every > 0
            && tok_bytes_dev.is_some()
            && (last_step || (step as isize) % args.eval_every == 0)
        {
            let tb_dev = tok_bytes_dev.as_ref().unwrap();
            device_sync("pre_eval");
            let val_bpb = evaluate_bpb(
                &mut model,
                &pretok_dir,
                tb_dev,
                args.eval_tokens,
                args.device_batch_size,
                args.max_seq_len,
                args.buffer_size,
                &cublas,
                &stream,
            );
            device_sync("post_eval");
            if val_bpb < min_val_bpb {
                min_val_bpb = val_bpb;
            }
            final_val_bpb = val_bpb;
            val_bpb_history.push(EvalPoint {
                step,
                val_bpb,
                total_training_time_s: total_training_time,
            });
            println!(
                "Step {:05} | Validation bpb: {:.6} | min_val_bpb: {:.6}",
                step, val_bpb, min_val_bpb
            );
        }

        if last_step {
            break;
        }

        device_sync("step_start");
        let t0 = Instant::now();
        model.opt.zero_grads(args.sparse_emb, &stream);

        let mut step_loss = 0.0f32;
        for _micro in 0..grad_accum_steps {
            let (idx, tgt, doc_ids) = rx.recv().expect("receive batch from PretokDataLoader");
            let micro_loss = model.forward_backward_micro(
                &idx,
                &tgt,
                doc_ids.as_deref(),
                grad_accum_steps,
                &cublas,
                &stream,
            );
            step_loss += micro_loss / (grad_accum_steps as f32);
        }

        let lrm = get_lr_multiplier(
            step,
            args.num_iterations,
            args.warmup_steps,
            args.warmdown_ratio,
            args.final_lr_frac,
        );
        let muon_mom = get_muon_momentum(step, args.num_iterations, args.warmdown_ratio);
        let muon_wd = get_weight_decay(step, args.num_iterations, weight_decay_scaled);

        let (_gnorm, ok) = model.opt.clip_grads(args.grad_clip, &stream);
        if ok && step_loss.is_finite() {
            model
                .opt
                .step(lrm, muon_mom, muon_wd, args.sparse_emb, &cublas, &stream);
            model.sync_scalars_to_host();
        } else {
            println!("WARNING Step {:05}: non-finite gradient or loss, skipping step", step);
            model.opt.zero_grads(args.sparse_emb, &stream);
        }

        device_sync("step_end");
        let dt = t0.elapsed().as_secs_f64();
        let used_mib = mem_info_mib().0;
        if used_mib > peak_vram_mib {
            peak_vram_mib = used_mib;
        }

        wall_train_s += dt;
        if step > 10 {
            total_training_time += dt;
        }
        if step >= 10 {
            steady_times.push(dt);
        }

        smooth_loss = ema_beta * smooth_loss + (1.0 - ema_beta) * (step_loss as f64);
        let debias_loss = smooth_loss / (1.0 - ema_beta.powi((step + 1) as i32));
        let tok_per_s = (args.total_batch_size as f64) / dt;
        let flops_per_sec = flops_per_token * tok_per_s;
        let mfu_pct = 100.0 * flops_per_sec / L4_PEAK_BF16_FLOPS;

        if step % 10 == 0 || step + 1 == args.num_iterations {
            println!(
                "step {:05}/{} ({:.2}%) | loss: {:.6} | lrm: {:.2} | dt: {:.2}ms | tok/sec: {:.0} | mfu: {:.2}% | total time: {:.2}m",
                step,
                args.num_iterations,
                100.0 * ((step + 1) as f64) / (args.num_iterations as f64),
                debias_loss,
                lrm,
                dt * 1000.0,
                tok_per_s,
                mfu_pct,
                total_training_time / 60.0
            );
        }
        step_logs.push(StepLog {
            step,
            loss: step_loss,
            dt_s: dt,
            tok_per_s,
            mfu_pct,
        });
    }

    let _ = loader_handle.join();

    let steady_mean_dt = if steady_times.is_empty() {
        wall_train_s / (args.num_iterations.max(1) as f64)
    } else {
        steady_times.iter().sum::<f64>() / (steady_times.len() as f64)
    };
    let steady_tok_per_s = (args.total_batch_size as f64) / steady_mean_dt;
    let steady_step_ms = steady_mean_dt * 1000.0;
    let steady_mfu_pct = 100.0 * (flops_per_token * steady_tok_per_s) / L4_PEAK_BF16_FLOPS;

    println!("Peak memory usage: {:.2}MiB", peak_vram_mib);
    println!("Minimum validation bpb: {:.6}", min_val_bpb);
    println!("Total training time: {:.2}m", total_training_time / 60.0);
    println!(
        "[SUMMARY] steady_step_ms={:.2} steady_tok/s={:.1} steady_mfu={:.2}% min_val_bpb={:.6}",
        steady_step_ms, steady_tok_per_s, steady_mfu_pct, min_val_bpb
    );

    if let Some(ref jpath) = args.json_out {
        write_json_summary(
            jpath,
            &args,
            &cfg,
            flops_per_token,
            grad_accum_steps,
            steady_tok_per_s,
            steady_step_ms,
            steady_mfu_pct,
            total_training_time,
            wall_train_s,
            peak_vram_mib,
            min_val_bpb,
            final_val_bpb,
            smooth_loss / (1.0 - ema_beta.powi(args.num_iterations.max(1) as i32)),
            &val_bpb_history,
            &step_logs,
        );
    }

    let _ = std::ptr::null::<c_void>();
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{:.6}", v)
    } else {
        "null".to_string()
    }
}

fn write_json_summary(
    path: &Path,
    args: &Args,
    cfg: &GptConfig,
    flops_per_token: f64,
    grad_accum_steps: usize,
    steady_tok_per_s: f64,
    steady_step_ms: f64,
    mfu_pct: f64,
    total_training_time: f64,
    wall_train_s: f64,
    peak_vram_mib: f64,
    min_val_bpb: f64,
    final_val_bpb: f64,
    final_smooth_loss: f64,
    val_hist: &[EvalPoint],
    step_logs: &[StepLog],
) {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"trainer\": \"mesosfer_train_rust_cuda\",\n");
    s.push_str(&format!(
        "  \"config\": {{\n    \"depth\": {}, \"aspect_ratio\": {}, \"n_embd\": {}, \"n_head\": {}, \"n_kv_head\": {}, \
         \"ve_layers\": {}, \"window_pattern\": \"{}\", \"vocab_real\": {}, \"vocab_pad\": {}, \
         \"total_params\": {}, \"scaling_params\": {}, \"flops_per_token\": {:.2}, \
         \"max_seq_len\": {}, \"device_batch_size\": {}, \"total_batch_size\": {}, \"grad_accum_steps\": {}, \
         \"num_iterations\": {}, \"warmup_steps\": {}, \"doc_mask\": {}, \"zero_drop\": {}, \"sparse_emb\": {}\n  }},\n",
        cfg.n_layer,
        args.aspect_ratio,
        cfg.n_embd,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.ve_layers,
        cfg.window_pattern,
        cfg.vocab_real,
        cfg.vocab_pad,
        cfg.total_params(),
        cfg.num_scaling_params(),
        flops_per_token,
        args.max_seq_len,
        args.device_batch_size,
        args.total_batch_size,
        grad_accum_steps,
        args.num_iterations,
        args.warmup_steps,
        args.doc_mask,
        args.zero_drop,
        args.sparse_emb,
    ));
    s.push_str(&format!("  \"steady_tok_per_s\": {},\n", fmt_f64_json(steady_tok_per_s)));
    s.push_str(&format!("  \"steady_step_ms\": {},\n", fmt_f64_json(steady_step_ms)));
    s.push_str(&format!("  \"mfu_pct\": {},\n", fmt_f64_json(mfu_pct)));
    s.push_str(&format!(
        "  \"total_training_time_after_step10_s\": {},\n",
        fmt_f64_json(total_training_time)
    ));
    s.push_str(&format!("  \"wall_train_s\": {},\n", fmt_f64_json(wall_train_s)));
    s.push_str(&format!("  \"peak_vram_mib\": {},\n", fmt_f64_json(peak_vram_mib)));
    s.push_str(&format!("  \"min_val_bpb\": {},\n", fmt_f64_json(min_val_bpb)));
    s.push_str(&format!("  \"final_val_bpb\": {},\n", fmt_f64_json(final_val_bpb)));
    s.push_str(&format!("  \"final_smooth_loss\": {},\n", fmt_f64_json(final_smooth_loss)));

    s.push_str("  \"val_bpb_history\": [\n");
    for (idx, p) in val_hist.iter().enumerate() {
        let comma = if idx + 1 == val_hist.len() { "" } else { "," };
        s.push_str(&format!(
            "    {{\"step\": {}, \"val_bpb\": {}, \"total_training_time_s\": {}}}{}\n",
            p.step,
            fmt_f64_json(p.val_bpb),
            fmt_f64_json(p.total_training_time_s),
            comma
        ));
    }
    s.push_str("  ],\n");

    s.push_str("  \"step_losses\": [\n");
    for (idx, l) in step_logs.iter().enumerate() {
        let comma = if idx + 1 == step_logs.len() { "" } else { "," };
        s.push_str(&format!(
            "    {{\"step\": {}, \"loss\": {}, \"dt_s\": {}, \"tok_per_s\": {}, \"mfu_pct\": {}}}{}\n",
            l.step,
            fmt_f64_json(l.loss as f64),
            fmt_f64_json(l.dt_s),
            fmt_f64_json(l.tok_per_s),
            fmt_f64_json(l.mfu_pct),
            comma
        ));
    }
    s.push_str("  ]\n}\n");

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let mut f = File::create(path).expect("create json_out");
    f.write_all(s.as_bytes()).expect("write json_out");
}

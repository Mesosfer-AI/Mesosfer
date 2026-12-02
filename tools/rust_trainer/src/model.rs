//! Standalone Pure-Rust + CUDA Mesosfer GPT model: exact architecture,
//! forward/backward pass, BPB evaluation, and Golden Oracle parity verification.

#![allow(dead_code)]

use crate::cuda::{
    launch_absmax_bf16, launch_add_bf16, launch_attn_delta_f32, launch_backout_bwd,
    launch_backout_fwd, launch_emb_gather_bf16, launch_emb_scatter_add_f32, launch_f32_to_bf16,
    launch_flash_attn_bwd_fa25, launch_flash_attn_bwd_wmma, launch_flash_attn_fwd_fa25,
    launch_flash_attn_fwd_wmma, launch_quant_fp8_2d_t, launch_quant_fp8_row,
    launch_relu_sq_bwd_bf16, launch_relu_sq_fwd_bf16, launch_resid_x0_blend_bwd,
    launch_resid_x0_blend_fwd, launch_rmsnorm_bwd_bf16, launch_rmsnorm_fwd_bf16,
    launch_rope_qknorm_bwd, launch_rope_qknorm_fwd, launch_smear_bwd, launch_smear_fwd,
    launch_softcap_ce_chunk_bf16, launch_softcap_ce_eval_chunk_bf16, launch_transpose_u8_2d,
    launch_ve_gate_add_fwd, launch_ve_gate_bwd, CublasHandle, CublasLtHandle, CudaStream,
    DeviceBuf, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2,
};
use crate::optim::{AdamWGroup, MuonAdamW, MuonGroup};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::raw::c_int;
use std::path::Path;

const PAD_VOCAB_TO: usize = 64;
const QK_SCALE: f32 = 1.2;
const CE_CHUNK_SIZE: usize = 2048;

#[derive(Clone, Debug)]
pub struct GptConfig {
    pub sequence_len: usize,
    pub vocab_real: usize,
    pub vocab_pad: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub head_dim: usize,
    pub window_pattern: String,
    pub ve_layers: i32,
}

impl GptConfig {
    pub fn from_args(
        depth: usize,
        aspect_ratio: usize,
        head_dim: usize,
        n_kv_head_arg: i32,
        ve_layers: i32,
        sequence_len: usize,
        vocab_real: usize,
        window_pattern: &str,
    ) -> Self {
        let base_dim = depth * aspect_ratio;
        let model_dim = ((base_dim + head_dim - 1) / head_dim) * head_dim;
        let n_head = model_dim / head_dim;
        let n_kv_head = if n_kv_head_arg == -1 {
            if n_head >= 8 && n_head % 4 == 0 {
                n_head / 4
            } else {
                n_head
            }
        } else if n_kv_head_arg == 0 {
            n_head
        } else {
            n_kv_head_arg as usize
        };
        assert_eq!(n_head % n_kv_head, 0, "n_head must be divisible by n_kv_head");
        let vocab_pad = ((vocab_real + PAD_VOCAB_TO - 1) / PAD_VOCAB_TO) * PAD_VOCAB_TO;
        Self {
            sequence_len,
            vocab_real,
            vocab_pad,
            n_layer: depth,
            n_head,
            n_kv_head,
            n_embd: model_dim,
            head_dim,
            window_pattern: window_pattern.to_uppercase(),
            ve_layers,
        }
    }

    pub fn has_ve(&self, layer_idx: usize) -> bool {
        if self.ve_layers < 0 {
            layer_idx % 2 == (self.n_layer - 1) % 2
        } else {
            (layer_idx as i32) < self.ve_layers || layer_idx == self.n_layer - 1
        }
    }

    pub fn window_sizes(&self) -> Vec<i32> {
        let short_window = (((self.sequence_len / 4) + 127) / 128) * 128;
        let pat: Vec<char> = self.window_pattern.chars().collect();
        let mut out = Vec::with_capacity(self.n_layer);
        for i in 0..self.n_layer {
            let ch = pat[i % pat.len()];
            out.push(if ch == 'L' { -1 } else { short_window as i32 });
        }
        if let Some(last) = out.last_mut() {
            *last = -1;
        }
        out
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    pub fn num_scaling_params(&self) -> usize {
        let c = self.n_embd;
        let qkvo = (self.n_head * self.head_dim * c)
            + 2 * (self.kv_dim() * c)
            + (c * self.n_head * self.head_dim);
        let mlp = 2 * (4 * c * c);
        let ve_gates = (0..self.n_layer).filter(|&i| self.has_ve(i)).count() * (self.n_kv_head * 12);
        let transformer_matrices = self.n_layer * (qkvo + mlp) + ve_gates;
        let lm_head = self.vocab_pad * c;
        transformer_matrices + lm_head
    }

    pub fn total_params(&self) -> usize {
        let n_ve = (0..self.n_layer).filter(|&i| self.has_ve(i)).count();
        let wte = self.vocab_pad * self.n_embd;
        let ve_tables = n_ve * self.vocab_pad * self.kv_dim();
        let scalars = 2 * self.n_layer + 26;
        self.num_scaling_params() + wte + ve_tables + scalars
    }

    pub fn estimate_flops_per_token(&self) -> f64 {
        let n_ve = (0..self.n_layer).filter(|&i| self.has_ve(i)).count();
        let wte = self.vocab_pad * self.n_embd;
        let ve_tables = n_ve * self.vocab_pad * self.kv_dim();
        let scalars = 2 * self.n_layer + 26;
        let nparams_matmul = self.total_params() - wte - ve_tables - scalars;
        let mut attn_flops = 0usize;
        for w in self.window_sizes() {
            let eff = if w < 0 {
                self.sequence_len
            } else {
                (w as usize).min(self.sequence_len)
            };
            attn_flops += 12 * self.n_head * self.head_dim * eff;
        }
        6.0 * (nparams_matmul as f64) + (attn_flops as f64)
    }
}

#[derive(Clone, Copy)]
struct MatrixRef {
    group_idx: usize,
    elem_offset: usize,
    rows: usize,
    cols: usize,
}

struct LayerParamLocs {
    c_q: MatrixRef,
    c_k: MatrixRef,
    c_v: MatrixRef,
    attn_proj: MatrixRef,
    ve_gate: Option<MatrixRef>,
    c_fc: MatrixRef,
    mlp_proj: MatrixRef,
    ve_adamw_idx: Option<usize>,
}

struct LayerActivations {
    x_in: DeviceBuf<u16>,
    x_norm1: DeviceBuf<u16>,
    inv_rms1: DeviceBuf<f32>,
    ve: Option<DeviceBuf<u16>>,
    ve_sig: Option<DeviceBuf<f32>>,
    q_rope: DeviceBuf<u16>,
    k_rope: DeviceBuf<u16>,
    v_ve: DeviceBuf<u16>,
    attn_o: DeviceBuf<u16>,
    q_inv_rms: DeviceBuf<f32>,
    k_inv_rms: DeviceBuf<f32>,
    lse: DeviceBuf<f32>,
    x_norm2: DeviceBuf<u16>,
    inv_rms2: DeviceBuf<f32>,
    mlp_pre: DeviceBuf<u16>,
    mlp_act: DeviceBuf<u16>,
}

impl LayerActivations {
    fn new(bt: usize, b: usize, t: usize, cfg: &GptConfig, has_ve: bool) -> Self {
        let c = cfg.n_embd;
        let hq = cfg.n_head;
        let hkv = cfg.n_kv_head;
        let d = cfg.head_dim;
        let kv = cfg.kv_dim();
        Self {
            x_in: DeviceBuf::alloc(bt * c),
            x_norm1: DeviceBuf::alloc(bt * c),
            inv_rms1: DeviceBuf::alloc(bt),
            ve: if has_ve { Some(DeviceBuf::alloc(bt * kv)) } else { None },
            ve_sig: if has_ve { Some(DeviceBuf::alloc(bt * hkv)) } else { None },
            q_rope: DeviceBuf::alloc(b * hq * t * d),
            k_rope: DeviceBuf::alloc(b * hkv * t * d),
            v_ve: DeviceBuf::alloc(b * hkv * t * d),
            attn_o: DeviceBuf::alloc(b * hq * t * d),
            q_inv_rms: DeviceBuf::alloc(b * hq * t),
            k_inv_rms: DeviceBuf::alloc(b * hkv * t),
            lse: DeviceBuf::alloc(b * hq * t),
            x_norm2: DeviceBuf::alloc(bt * c),
            inv_rms2: DeviceBuf::alloc(bt),
            mlp_pre: DeviceBuf::alloc(bt * 4 * c),
            mlp_act: DeviceBuf::alloc(bt * 4 * c),
        }
    }
}

struct Workspace {
    b: usize,
    t: usize,
    idx_dev: DeviceBuf<i32>,
    tgt_dev: DeviceBuf<i32>,
    doc_ids_dev: DeviceBuf<u16>,
    x_emb_raw: DeviceBuf<u16>,
    x_emb_norm: DeviceBuf<u16>,
    emb_inv_rms: DeviceBuf<f32>,
    smear_sig: DeviceBuf<f32>,
    x0: DeviceBuf<u16>,
    x_cur: DeviceBuf<u16>,
    x_blend: DeviceBuf<u16>,
    qkv_bthd_q: DeviceBuf<u16>,
    qkv_bthd_k: DeviceBuf<u16>,
    attn_proj_out: DeviceBuf<u16>,
    mlp_out: DeviceBuf<u16>,
    x_final_norm: DeviceBuf<u16>,
    final_inv_rms: DeviceBuf<f32>,
    logits_bf16: DeviceBuf<u16>,
    dlogits_bf16: DeviceBuf<u16>,
    loss_sum: DeviceBuf<f32>,
    eval_nats: DeviceBuf<f32>,
    eval_bytes: DeviceBuf<i64>,
    dx_cur: DeviceBuf<u16>,
    dx_tmp: DeviceBuf<u16>,
    dx0_acc: DeviceBuf<u16>,
    dx_backout: DeviceBuf<u16>,
    dx_norm: DeviceBuf<u16>,
    d_mlp_act: DeviceBuf<u16>,
    d_mlp_pre: DeviceBuf<u16>,
    delta_f32: DeviceBuf<f32>,
    dq_f32: DeviceBuf<f32>,
    dk_kv_f32: DeviceBuf<f32>,
    dv_kv_f32: DeviceBuf<f32>,
    dq_bhtd: DeviceBuf<u16>,
    dk_kv_bhtd: DeviceBuf<u16>,
    dq_bthd: DeviceBuf<u16>,
    dk_bthd: DeviceBuf<u16>,
    dv_bthd: DeviceBuf<u16>,
    dve: DeviceBuf<u16>,
}

impl Workspace {
    fn new(b: usize, t: usize, cfg: &GptConfig) -> Self {
        let bt = b * t;
        let c = cfg.n_embd;
        let hq = cfg.n_head;
        let hkv = cfg.n_kv_head;
        let d = cfg.head_dim;
        let kv = cfg.kv_dim();
        let max_chunk = CE_CHUNK_SIZE.min(bt);
        Self {
            b,
            t,
            idx_dev: DeviceBuf::alloc(bt),
            tgt_dev: DeviceBuf::alloc(bt),
            doc_ids_dev: DeviceBuf::alloc(bt),
            x_emb_raw: DeviceBuf::alloc(bt * c),
            x_emb_norm: DeviceBuf::alloc(bt * c),
            emb_inv_rms: DeviceBuf::alloc(bt),
            smear_sig: DeviceBuf::alloc(b * (t - 1).max(1)),
            x0: DeviceBuf::alloc(bt * c),
            x_cur: DeviceBuf::alloc(bt * c),
            x_blend: DeviceBuf::alloc(bt * c),
            qkv_bthd_q: DeviceBuf::alloc(bt * hq * d),
            qkv_bthd_k: DeviceBuf::alloc(bt * kv),
            attn_proj_out: DeviceBuf::alloc(bt * c),
            mlp_out: DeviceBuf::alloc(bt * c),
            x_final_norm: DeviceBuf::alloc(bt * c),
            final_inv_rms: DeviceBuf::alloc(bt),
            logits_bf16: DeviceBuf::alloc(max_chunk * cfg.vocab_pad),
            dlogits_bf16: DeviceBuf::alloc(max_chunk * cfg.vocab_pad),
            loss_sum: DeviceBuf::alloc(1),
            eval_nats: DeviceBuf::alloc(1),
            eval_bytes: DeviceBuf::alloc(1),
            dx_cur: DeviceBuf::alloc(bt * c),
            dx_tmp: DeviceBuf::alloc(bt * c),
            dx0_acc: DeviceBuf::alloc(bt * c),
            dx_backout: DeviceBuf::alloc(bt * c),
            dx_norm: DeviceBuf::alloc(bt * c),
            d_mlp_act: DeviceBuf::alloc(bt * 4 * c),
            d_mlp_pre: DeviceBuf::alloc(bt * 4 * c),
            delta_f32: DeviceBuf::alloc(b * hq * t),
            dq_f32: DeviceBuf::alloc(b * hq * t * d),
            dk_kv_f32: DeviceBuf::alloc(b * hkv * t * d),
            dv_kv_f32: DeviceBuf::alloc(b * hkv * t * d),
            dq_bhtd: DeviceBuf::alloc(b * hq * t * d),
            dk_kv_bhtd: DeviceBuf::alloc(b * hkv * t * d),
            dq_bthd: DeviceBuf::alloc(bt * hq * d),
            dk_bthd: DeviceBuf::alloc(bt * kv),
            dv_bthd: DeviceBuf::alloc(bt * kv),
            dve: DeviceBuf::alloc(bt * kv),
        }
    }
}

pub struct SplitMixRng {
    state: u64,
}

impl SplitMixRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_f64_01(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-12, 1.0 - 1e-12)
    }

    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f64_01() as f32) * (hi - lo)
    }

    pub fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f64_01();
        let u2 = self.next_f64_01();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        (z as f32) * std
    }
}

pub struct OptimHyperparams {
    pub unembedding_lr: f32,
    pub embedding_lr: f32,
    pub scalar_lr: f32,
    pub matrix_lr: f32,
    pub weight_decay: f32,
    pub batch_lr_scale: f32,
    pub sft_mode: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainRuntimeOpts {
    pub use_fa25: bool,
    pub use_fp8: bool,
    pub use_fp8_head: bool,
    pub fp8_fast_accum: bool,
}

impl Default for TrainRuntimeOpts {
    fn default() -> Self {
        Self {
            use_fa25: true,
            use_fp8: false,
            use_fp8_head: true,
            fp8_fast_accum: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CkptMeta {
    pub step: usize,
    pub min_val_bpb: f64,
    pub total_training_time: f64,
    pub wall_train_s: f64,
    pub smooth_loss: f64,
}

struct Fp8Weight {
    w: DeviceBuf<u8>,
    wt: DeviceBuf<u8>,
    scale: DeviceBuf<f32>,
    rows: usize,
    cols: usize,
}

impl Fp8Weight {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            w: DeviceBuf::alloc(rows * cols),
            wt: DeviceBuf::alloc(rows * cols),
            scale: DeviceBuf::alloc(1),
            rows,
            cols,
        }
    }

    fn quantize_from_bf16(&mut self, src_bf16: *const u16, amax_tmp: &mut DeviceBuf<f32>, stream: &CudaStream) {
        unsafe {
            launch_absmax_bf16(src_bf16, amax_tmp.as_mut_ptr(), self.rows * self.cols, stream.raw);
            launch_quant_fp8_2d_t(
                src_bf16,
                self.w.as_mut_ptr(),
                self.wt.as_mut_ptr(),
                amax_tmp.as_ptr(),
                self.scale.as_mut_ptr(),
                self.rows as c_int,
                self.cols as c_int,
                0,
                stream.raw,
            );
        }
    }
}

struct Fp8LayerWeights {
    c_q: Fp8Weight,
    c_k: Fp8Weight,
    c_v: Fp8Weight,
    attn_proj: Fp8Weight,
    c_fc: Fp8Weight,
    mlp_proj: Fp8Weight,
}

struct Fp8State {
    layers: Vec<Fp8LayerWeights>,
    lm_head: Option<Fp8Weight>,
    a_fp8: DeviceBuf<u8>,
    a_t_fp8: DeviceBuf<u8>,
    b_fp8: DeviceBuf<u8>,
    b_t_fp8: DeviceBuf<u8>,
    amax_tmp: DeviceBuf<f32>,
    scale_a: DeviceBuf<f32>,
    scale_b: DeviceBuf<f32>,
    dlogits_e5m2: Option<DeviceBuf<u8>>,
    dlogits_t_e5m2: Option<DeviceBuf<u8>>,
    dlogits_scale: Option<DeviceBuf<f32>>,
}

impl Fp8State {
    fn new(cfg: &GptConfig, layers: &[LayerParamLocs], bt: usize, use_head: bool) -> Self {
        let c = cfg.n_embd;
        let max_chunk = CE_CHUNK_SIZE.min(bt);
        let scratch = bt * 4 * c;
        let lws = layers
            .iter()
            .map(|l| Fp8LayerWeights {
                c_q: Fp8Weight::new(l.c_q.rows, l.c_q.cols),
                c_k: Fp8Weight::new(l.c_k.rows, l.c_k.cols),
                c_v: Fp8Weight::new(l.c_v.rows, l.c_v.cols),
                attn_proj: Fp8Weight::new(l.attn_proj.rows, l.attn_proj.cols),
                c_fc: Fp8Weight::new(l.c_fc.rows, l.c_fc.cols),
                mlp_proj: Fp8Weight::new(l.mlp_proj.rows, l.mlp_proj.cols),
            })
            .collect();
        let lm_head = if use_head {
            Some(Fp8Weight::new(cfg.vocab_pad, c))
        } else {
            None
        };
        Self {
            layers: lws,
            lm_head,
            a_fp8: DeviceBuf::alloc(scratch),
            a_t_fp8: DeviceBuf::alloc(scratch),
            b_fp8: DeviceBuf::alloc(scratch),
            b_t_fp8: DeviceBuf::alloc(scratch),
            amax_tmp: DeviceBuf::alloc(1),
            scale_a: DeviceBuf::alloc(1),
            scale_b: DeviceBuf::alloc(1),
            dlogits_e5m2: if use_head { Some(DeviceBuf::alloc(max_chunk * cfg.vocab_pad)) } else { None },
            dlogits_t_e5m2: if use_head { Some(DeviceBuf::alloc(max_chunk * cfg.vocab_pad)) } else { None },
            dlogits_scale: if use_head { Some(DeviceBuf::alloc(1)) } else { None },
        }
    }
}

pub struct GptModel {
    pub cfg: GptConfig,
    pub rt: TrainRuntimeOpts,
    pub opt: MuonAdamW,
    layers: Vec<LayerParamLocs>,
    activations: Vec<LayerActivations>,
    ws: Workspace,
    fp8: Option<Fp8State>,
    lm_head_idx: usize,
    wte_idx: usize,
    resid_idx: usize,
    x0_idx: usize,
    smear_idx: usize,
    cos_dev: DeviceBuf<u16>,
    sin_dev: DeviceBuf<u16>,
    window_sizes: Vec<i32>,
    // Host-mirrored small scalars for zero-sync kernel launch args
    resid_host: Vec<f32>,
    x0_host: Vec<f32>,
    smear_lambda_host: f32,
    backout_lambda_host: f32,
}

impl GptModel {
    pub fn new(
        cfg: GptConfig,
        batch_size: usize,
        hp: &OptimHyperparams,
        rt: TrainRuntimeOpts,
        stream: &CudaStream,
    ) -> Self {
        let c = cfg.n_embd;
        let hq = cfg.n_head;
        let hkv = cfg.n_kv_head;
        let d = cfg.head_dim;
        let kv = cfg.kv_dim();
        let v_pad = cfg.vocab_pad;
        let dmodel_lr_scale = ((c as f32) / 768.0).powf(-0.5);

        let zero_adamw_wd = hp.sft_mode || hp.weight_decay == 0.0;
        let wd_lm = if zero_adamw_wd { 0.0 } else { 0.01 };
        let wd_wte = if zero_adamw_wd { 0.0 } else { 0.001 };
        let wd_ve = if zero_adamw_wd { 0.0 } else { 0.01 };
        let wd_resid = if zero_adamw_wd { 0.0 } else { 0.05 };
        let smear_lr = if hp.sft_mode {
            hp.scalar_lr * hp.batch_lr_scale
        } else {
            0.2
        };

        let mut adamw_groups = Vec::new();
        let lm_head_idx = adamw_groups.len();
        adamw_groups.push(AdamWGroup::new_dense(
            "lm_head",
            v_pad * c,
            true,
            hp.unembedding_lr * hp.batch_lr_scale * dmodel_lr_scale,
            0.8,
            0.96,
            1e-10,
            wd_lm,
            stream,
        ));
        let wte_idx = adamw_groups.len();
        adamw_groups.push(AdamWGroup::new_embedding(
            "wte",
            v_pad,
            c,
            hp.embedding_lr * hp.batch_lr_scale * dmodel_lr_scale,
            0.8,
            0.995,
            1e-10,
            wd_wte,
            stream,
        ));

        let mut ve_adamw_per_layer = vec![None; cfg.n_layer];
        for i in 0..cfg.n_layer {
            if cfg.has_ve(i) {
                let gidx = adamw_groups.len();
                adamw_groups.push(AdamWGroup::new_embedding(
                    format!("ve_{}", i),
                    v_pad,
                    kv,
                    hp.embedding_lr * hp.batch_lr_scale * dmodel_lr_scale * 0.5,
                    0.8,
                    0.995,
                    1e-10,
                    wd_ve,
                    stream,
                ));
                ve_adamw_per_layer[i] = Some(gidx);
            }
        }

        let resid_idx = adamw_groups.len();
        adamw_groups.push(AdamWGroup::new_dense(
            "resid_lambdas",
            cfg.n_layer,
            false,
            hp.scalar_lr * hp.batch_lr_scale * 0.01,
            0.8,
            0.95,
            1e-10,
            wd_resid,
            stream,
        ));
        let x0_idx = adamw_groups.len();
        adamw_groups.push(AdamWGroup::new_dense(
            "x0_lambdas",
            cfg.n_layer,
            false,
            hp.scalar_lr * hp.batch_lr_scale,
            0.96,
            0.95,
            1e-10,
            0.0,
            stream,
        ));
        // Layout inside smear group: [smear_gate(24), smear_lambda(1), backout_lambda(1)]
        let smear_idx = adamw_groups.len();
        adamw_groups.push(AdamWGroup::new_dense(
            "smear_backout",
            26,
            false,
            smear_lr,
            0.8,
            0.95,
            1e-10,
            0.0,
            stream,
        ));

        // Build shape-grouped Muon descriptors matching gpt.py parameter ordering
        #[derive(Clone, Copy)]
        enum MatKind {
            Cq,
            Ck,
            Cv,
            AttnProj,
            VeGate,
            Cfc,
            MlpProj,
        }
        let mut by_shape: BTreeMap<(usize, usize), Vec<(usize, MatKind)>> = BTreeMap::new();
        for i in 0..cfg.n_layer {
            by_shape.entry((hq * d, c)).or_default().push((i, MatKind::Cq));
            by_shape.entry((kv, c)).or_default().push((i, MatKind::Ck));
            by_shape.entry((kv, c)).or_default().push((i, MatKind::Cv));
            by_shape.entry((c, hq * d)).or_default().push((i, MatKind::AttnProj));
            if cfg.has_ve(i) {
                by_shape.entry((hkv, 12)).or_default().push((i, MatKind::VeGate));
            }
            by_shape.entry((4 * c, c)).or_default().push((i, MatKind::Cfc));
            by_shape.entry((c, 4 * c)).or_default().push((i, MatKind::MlpProj));
        }

        let mut muon_groups = Vec::new();
        let placeholder = MatrixRef {
            group_idx: 0,
            elem_offset: 0,
            rows: 0,
            cols: 0,
        };
        let mut layers: Vec<LayerParamLocs> = (0..cfg.n_layer)
            .map(|i| LayerParamLocs {
                c_q: placeholder,
                c_k: placeholder,
                c_v: placeholder,
                attn_proj: placeholder,
                ve_gate: None,
                c_fc: placeholder,
                mlp_proj: placeholder,
                ve_adamw_idx: ve_adamw_per_layer[i],
            })
            .collect();

        for ((rows, cols), items) in by_shape {
            let gidx = muon_groups.len();
            let k = items.len();
            muon_groups.push(MuonGroup::new(
                k,
                rows,
                cols,
                hp.matrix_lr * hp.batch_lr_scale,
                0.9,
                hp.weight_decay,
                stream,
            ));
            for (slot, (layer_i, kind)) in items.into_iter().enumerate() {
                let mref = MatrixRef {
                    group_idx: gidx,
                    elem_offset: slot * rows * cols,
                    rows,
                    cols,
                };
                match kind {
                    MatKind::Cq => layers[layer_i].c_q = mref,
                    MatKind::Ck => layers[layer_i].c_k = mref,
                    MatKind::Cv => layers[layer_i].c_v = mref,
                    MatKind::AttnProj => layers[layer_i].attn_proj = mref,
                    MatKind::VeGate => layers[layer_i].ve_gate = Some(mref),
                    MatKind::Cfc => layers[layer_i].c_fc = mref,
                    MatKind::MlpProj => layers[layer_i].mlp_proj = mref,
                }
            }
        }

        let opt = MuonAdamW::new(adamw_groups, muon_groups, stream);
        let bt = batch_size * cfg.sequence_len;
        let activations: Vec<LayerActivations> = (0..cfg.n_layer)
            .map(|i| LayerActivations::new(bt, batch_size, cfg.sequence_len, &cfg, cfg.has_ve(i)))
            .collect();
        let ws = Workspace::new(batch_size, cfg.sequence_len, &cfg);
        let fp8 = if rt.use_fp8 {
            Some(Fp8State::new(&cfg, &layers, bt, rt.use_fp8_head))
        } else {
            None
        };
        let (cos_dev, sin_dev) = precompute_rotary_bf16(cfg.sequence_len, d, stream);
        let window_sizes = cfg.window_sizes();

        Self {
            resid_host: vec![1.0; cfg.n_layer],
            x0_host: vec![0.0; cfg.n_layer],
            smear_lambda_host: 0.0,
            backout_lambda_host: 0.2,
            cfg,
            rt,
            opt,
            layers,
            activations,
            ws,
            fp8,
            lm_head_idx,
            wte_idx,
            resid_idx,
            x0_idx,
            smear_idx,
            cos_dev,
            sin_dev,
            window_sizes,
        }
    }

    pub fn sync_fp8_weights(&mut self, stream: &CudaStream) {
        let Some(ref mut fp8) = self.fp8 else {
            return;
        };
        for (i, lp) in self.layers.iter().enumerate() {
            let fl = &mut fp8.layers[i];
            fl.c_q.quantize_from_bf16(muon_w_ptr(&self.opt, lp.c_q), &mut fp8.amax_tmp, stream);
            fl.c_k.quantize_from_bf16(muon_w_ptr(&self.opt, lp.c_k), &mut fp8.amax_tmp, stream);
            fl.c_v.quantize_from_bf16(muon_w_ptr(&self.opt, lp.c_v), &mut fp8.amax_tmp, stream);
            fl.attn_proj.quantize_from_bf16(muon_w_ptr(&self.opt, lp.attn_proj), &mut fp8.amax_tmp, stream);
            fl.c_fc.quantize_from_bf16(muon_w_ptr(&self.opt, lp.c_fc), &mut fp8.amax_tmp, stream);
            fl.mlp_proj.quantize_from_bf16(muon_w_ptr(&self.opt, lp.mlp_proj), &mut fp8.amax_tmp, stream);
        }
        if let Some(ref mut lm_fp8) = fp8.lm_head {
            let lm_bf16 = self.opt.adamw_groups[self.lm_head_idx]
                .params_bf16
                .as_ref()
                .expect("lm_head bf16 cache missing")
                .as_ptr();
            lm_fp8.quantize_from_bf16(lm_bf16, &mut fp8.amax_tmp, stream);
        }
    }

    pub fn save_checkpoint(&self, dir: &Path, meta: &CkptMeta, loader_state: Option<&[u8]>) {
        let tmp = dir.with_extension("tmp");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create tmp ckpt dir");
        self.opt.save_weights(&tmp.join("weights.bin"));
        self.opt.save_optim(&tmp.join("optim.bin"));
        if let Some(ls) = loader_state {
            let mut f = BufWriter::new(File::create(tmp.join("loader.bin")).expect("create loader.bin"));
            f.write_all(ls).unwrap();
            f.flush().unwrap();
        }
        let meta_txt = format!(
            "step={}\nmin_val_bpb={:.12}\ntotal_training_time={:.12}\nwall_train_s={:.12}\nsmooth_loss={:.12}\ndepth={}\nvocab_real={}\nn_embd={}\nmax_seq_len={}\n",
            meta.step,
            meta.min_val_bpb,
            meta.total_training_time,
            meta.wall_train_s,
            meta.smooth_loss,
            self.cfg.n_layer,
            self.cfg.vocab_real,
            self.cfg.n_embd,
            self.cfg.sequence_len,
        );
        std::fs::write(tmp.join("meta.txt"), meta_txt).expect("write meta.txt");
        if dir.exists() {
            std::fs::remove_dir_all(dir).expect("remove old ckpt dir");
        }
        std::fs::rename(&tmp, dir).expect("rename ckpt dir");
    }

    pub fn load_weights_only(&mut self, dir: &Path, stream: &CudaStream) {
        self.opt.load_weights(&dir.join("weights.bin"), stream);
        self.sync_scalars_to_host();
        self.sync_fp8_weights(stream);
        stream.sync();
    }

    /// Warm-start SFT from a pretrained checkpoint: loads `weights.bin` plus optimizer
    /// momentum buffers (`optim.bin` if present) while keeping fresh SFT learning rates and step=0.
    pub fn load_weights_and_optim_warmstart(&mut self, dir: &Path, stream: &CudaStream) {
        self.opt.load_weights(&dir.join("weights.bin"), stream);
        let opt_path = dir.join("optim.bin");
        if opt_path.is_file() {
            self.opt.load_optim_warmstart(&opt_path, stream);
            println!("[INIT-FROM] Warm-started optimizer momentum buffers (sparse last_step synced) from {:?}", opt_path);
        } else {
            println!("[INIT-FROM] WARNING: {:?} not found; starting with fresh optimizer", opt_path);
        }
        self.sync_scalars_to_host();
        self.sync_fp8_weights(stream);
        stream.sync();
    }

    pub fn load_checkpoint_resume(&mut self, dir: &Path, stream: &CudaStream) -> (CkptMeta, Option<Vec<u8>>) {
        self.opt.load_weights(&dir.join("weights.bin"), stream);
        self.opt.load_optim(&dir.join("optim.bin"), stream);
        self.sync_scalars_to_host();
        self.sync_fp8_weights(stream);
        stream.sync();

        let meta_str = std::fs::read_to_string(dir.join("meta.txt")).expect("read meta.txt");
        let mut meta = CkptMeta::default();
        meta.min_val_bpb = f64::INFINITY;
        for line in meta_str.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k {
                    "step" => meta.step = v.parse().unwrap(),
                    "min_val_bpb" => meta.min_val_bpb = v.parse().unwrap_or(f64::INFINITY),
                    "total_training_time" => meta.total_training_time = v.parse().unwrap_or(0.0),
                    "wall_train_s" => meta.wall_train_s = v.parse().unwrap_or(0.0),
                    "smooth_loss" => meta.smooth_loss = v.parse().unwrap_or(0.0),
                    _ => {}
                }
            }
        }
        let loader_path = dir.join("loader.bin");
        let loader_bytes = if loader_path.exists() {
            let mut v = Vec::new();
            File::open(loader_path).unwrap().read_to_end(&mut v).unwrap();
            Some(v)
        } else {
            None
        };
        (meta, loader_bytes)
    }

    pub fn sync_scalars_to_host(&mut self) {
        let resid = self.opt.adamw_groups[self.resid_idx].params_f32.copy_to_vec_sync();
        let x0 = self.opt.adamw_groups[self.x0_idx].params_f32.copy_to_vec_sync();
        let sm = self.opt.adamw_groups[self.smear_idx].params_f32.copy_to_vec_sync();
        self.resid_host = resid;
        self.x0_host = x0;
        self.smear_lambda_host = sm[24];
        self.backout_lambda_host = sm[25];
    }

    pub fn init_weights(&mut self, seed: u64, stream: &CudaStream) {
        let mut rng = SplitMixRng::new(seed);
        let c = self.cfg.n_embd;
        let s = (3.0f32 / (c as f32)).sqrt();

        // Embeddings and lm_head
        let mut wte = vec![0.0f32; self.cfg.vocab_pad * c];
        for v in &mut wte {
            *v = rng.normal(0.8);
        }
        self.opt.adamw_groups[self.wte_idx].params_f32.copy_from_slice_sync(&wte);

        let mut lm = vec![0.0f32; self.cfg.vocab_pad * c];
        for v in &mut lm {
            *v = rng.normal(0.001);
        }
        self.opt.adamw_groups[self.lm_head_idx].params_f32.copy_from_slice_sync(&lm);

        // Trunk matrices on host per MuonGroup, then bulk H2D
        let mut muon_host: Vec<Vec<f32>> = self
            .opt
            .muon_groups
            .iter()
            .map(|g| vec![0.0f32; g.k * g.rows * g.cols])
            .collect();

        for i in 0..self.cfg.n_layer {
            let l = &self.layers[i];
            fill_uniform(&mut rng, &mut muon_host[l.c_q.group_idx], l.c_q, -s, s);
            fill_uniform(&mut rng, &mut muon_host[l.c_k.group_idx], l.c_k, -s, s);
            fill_uniform(&mut rng, &mut muon_host[l.c_v.group_idx], l.c_v, -s, s);
            // attn_proj and mlp_proj start at zero (already zeroed)
            if let Some(vg) = l.ve_gate {
                fill_uniform(&mut rng, &mut muon_host[vg.group_idx], vg, 0.0, 0.02);
            }
            fill_uniform(&mut rng, &mut muon_host[l.c_fc.group_idx], l.c_fc, -0.4 * s, 0.4 * s);
            if let Some(ve_idx) = l.ve_adamw_idx {
                let mut ve = vec![0.0f32; self.cfg.vocab_pad * self.cfg.kv_dim()];
                for v in &mut ve {
                    *v = rng.uniform(-s, s);
                }
                self.opt.adamw_groups[ve_idx].params_f32.copy_from_slice_sync(&ve);
            }
        }
        for (g, buf) in self.opt.muon_groups.iter_mut().zip(muon_host.iter()) {
            g.params_f32.copy_from_slice_sync(buf);
        }

        // Scalars & smear_gate
        let nl = self.cfg.n_layer;
        let denom = ((nl as isize - 1).max(1)) as f32;
        let resid: Vec<f32> = (0..nl).map(|i| 1.15 - 0.10 * (i as f32) / denom).collect();
        let x0: Vec<f32> = (0..nl).map(|i| 0.20 - 0.15 * (i as f32) / denom).collect();
        let mut smear = vec![0.0f32; 26];
        for k in 0..24 {
            smear[k] = rng.uniform(0.0, 0.02);
        }
        smear[24] = 0.0;
        smear[25] = 0.2;

        self.opt.adamw_groups[self.resid_idx].params_f32.copy_from_slice_sync(&resid);
        self.opt.adamw_groups[self.x0_idx].params_f32.copy_from_slice_sync(&x0);
        self.opt.adamw_groups[self.smear_idx].params_f32.copy_from_slice_sync(&smear);

        self.opt.sync_all_bf16_caches(stream);
        self.sync_scalars_to_host();
        self.sync_fp8_weights(stream);
        stream.sync();
    }

    pub fn forward_backward_micro(
        &mut self,
        idx_host: &[i32],
        tgt_host: &[i32],
        doc_ids_host: Option<&[u16]>,
        grad_accum_steps: usize,
        cublas: &CublasHandle,
        cublas_lt: &CublasLtHandle,
        stream: &CudaStream,
    ) -> f32 {
        let b = self.ws.b;
        let t = self.ws.t;
        let bt = b * t;
        let c = self.cfg.n_embd;
        let hq = self.cfg.n_head;
        let hkv = self.cfg.n_kv_head;
        let d = self.cfg.head_dim;
        let kv = self.cfg.kv_dim();
        let v_real = self.cfg.vocab_real;
        let v_pad = self.cfg.vocab_pad;

        self.ws.idx_dev.copy_from_slice_async(idx_host, stream);
        self.ws.tgt_dev.copy_from_slice_async(tgt_host, stream);
        let doc_ptr = if let Some(dids) = doc_ids_host {
            self.ws.doc_ids_dev.copy_from_slice_async(dids, stream);
            self.ws.doc_ids_dev.as_ptr()
        } else {
            std::ptr::null()
        };

        let valid_tokens = tgt_host
            .iter()
            .filter(|&&y| y >= 0 && (y as usize) < v_real)
            .count();

        // ---------------- FORWARD ----------------
        unsafe {
            launch_emb_gather_bf16(
                self.opt.adamw_groups[self.wte_idx].params_f32.as_ptr(),
                self.ws.idx_dev.as_ptr(),
                self.ws.x_emb_raw.as_mut_ptr(),
                bt as i64,
                c as i64,
                stream.raw,
            );
            launch_rmsnorm_fwd_bf16(
                self.ws.x_emb_raw.as_ptr(),
                self.ws.x_emb_norm.as_mut_ptr(),
                self.ws.emb_inv_rms.as_mut_ptr(),
                bt as i64,
                c as i64,
                stream.raw,
            );
            launch_smear_fwd(
                self.ws.x_emb_norm.as_ptr(),
                self.ws.x0.as_mut_ptr(),
                self.opt.adamw_groups[self.smear_idx].params_f32.as_ptr(),
                self.smear_lambda_host,
                self.ws.smear_sig.as_mut_ptr(),
                doc_ptr,
                b as c_int,
                t as c_int,
                c as c_int,
                stream.raw,
            );
        }
        self.ws.x_cur.copy_from_device_async(&self.ws.x0, stream);

        let backout_layer = self.cfg.n_layer / 2;
        for i in 0..self.cfg.n_layer {
            let act = &mut self.activations[i];
            let lp = &self.layers[i];
            let rl = self.resid_host[i];
            let x0l = self.x0_host[i];
            let win = self.window_sizes[i];

            act.x_in.copy_from_device_async(&self.ws.x_cur, stream);
            unsafe {
                launch_resid_x0_blend_fwd(
                    act.x_in.as_ptr(),
                    self.ws.x0.as_ptr(),
                    self.ws.x_blend.as_mut_ptr(),
                    rl,
                    x0l,
                    bt * c,
                    stream.raw,
                );
                launch_rmsnorm_fwd_bf16(
                    self.ws.x_blend.as_ptr(),
                    act.x_norm1.as_mut_ptr(),
                    act.inv_rms1.as_mut_ptr(),
                    bt as i64,
                    c as i64,
                    stream.raw,
                );
            }

            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, false,
                act.x_norm1.as_ptr(), lp.c_q, |fw| &fw.c_q, i,
                self.ws.qkv_bthd_q.as_mut_ptr(), bt, hq * d, c, cublas, cublas_lt, stream,
            );
            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, true,
                act.x_norm1.as_ptr(), lp.c_k, |fw| &fw.c_k, i,
                self.ws.qkv_bthd_k.as_mut_ptr(), bt, kv, c, cublas, cublas_lt, stream,
            );
            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, true,
                act.x_norm1.as_ptr(), lp.c_v, |fw| &fw.c_v, i,
                act.v_ve.as_mut_ptr(), bt, kv, c, cublas, cublas_lt, stream,
            );

            if let (Some(ve_idx), Some(vg_ref), Some(ve_act), Some(ve_sig)) = (
                lp.ve_adamw_idx,
                lp.ve_gate,
                act.ve.as_mut(),
                act.ve_sig.as_mut(),
            ) {
                let vg_f32 = self.opt.muon_groups[vg_ref.group_idx]
                    .params_f32
                    .as_ptr()
                    .wrapping_add(vg_ref.elem_offset);
                unsafe {
                    launch_emb_gather_bf16(
                        self.opt.adamw_groups[ve_idx].params_f32.as_ptr(),
                        self.ws.idx_dev.as_ptr(),
                        ve_act.as_mut_ptr(),
                        bt as i64,
                        kv as i64,
                        stream.raw,
                    );
                    launch_ve_gate_add_fwd(
                        act.v_ve.as_mut_ptr(),
                        ve_act.as_ptr(),
                        act.x_norm1.as_ptr(),
                        vg_f32,
                        ve_sig.as_mut_ptr(),
                        bt as c_int,
                        c as c_int,
                        hkv as c_int,
                        d as c_int,
                        stream.raw,
                    );
                }
            }

            let scale = 1.0f32 / (d as f32).sqrt();
            unsafe {
                launch_rope_qknorm_fwd(
                    self.ws.qkv_bthd_q.as_ptr(),
                    self.cos_dev.as_ptr(),
                    self.sin_dev.as_ptr(),
                    act.q_rope.as_mut_ptr(),
                    act.q_inv_rms.as_mut_ptr(),
                    b as c_int, t as c_int, hq as c_int, d as c_int, QK_SCALE, stream.raw,
                );
                launch_rope_qknorm_fwd(
                    self.ws.qkv_bthd_k.as_ptr(),
                    self.cos_dev.as_ptr(),
                    self.sin_dev.as_ptr(),
                    act.k_rope.as_mut_ptr(),
                    act.k_inv_rms.as_mut_ptr(),
                    b as c_int, t as c_int, hkv as c_int, d as c_int, QK_SCALE, stream.raw,
                );
                if self.rt.use_fa25 {
                    launch_flash_attn_fwd_fa25(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        doc_ptr,
                        act.attn_o.as_mut_ptr(),
                        act.lse.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                } else {
                    launch_flash_attn_fwd_wmma(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        doc_ptr,
                        act.attn_o.as_mut_ptr(),
                        act.lse.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                }
            }
            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, false,
                act.attn_o.as_ptr(), lp.attn_proj, |fw| &fw.attn_proj, i,
                self.ws.attn_proj_out.as_mut_ptr(), bt, c, hq * d, cublas, cublas_lt, stream,
            );
            unsafe {
                // x_cur = x_blend + attn_proj_out (note we keep x_cur for next block mid)
                launch_add_bf16(
                    self.ws.x_blend.as_ptr(), self.ws.attn_proj_out.as_ptr(),
                    self.ws.x_cur.as_mut_ptr(), bt * c, stream.raw,
                );
                launch_rmsnorm_fwd_bf16(
                    self.ws.x_cur.as_ptr(), act.x_norm2.as_mut_ptr(), act.inv_rms2.as_mut_ptr(),
                    bt as i64, c as i64, stream.raw,
                );
            }
            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, false,
                act.x_norm2.as_ptr(), lp.c_fc, |fw| &fw.c_fc, i,
                act.mlp_pre.as_mut_ptr(), bt, 4 * c, c, cublas, cublas_lt, stream,
            );
            unsafe {
                launch_relu_sq_fwd_bf16(
                    act.mlp_pre.as_ptr(), act.mlp_act.as_mut_ptr(), bt * 4 * c, stream.raw,
                );
            }
            linear_fwd_helper(
                &self.opt, self.rt, &mut self.fp8, false,
                act.mlp_act.as_ptr(), lp.mlp_proj, |fw| &fw.mlp_proj, i,
                self.ws.mlp_out.as_mut_ptr(), bt, c, 4 * c, cublas, cublas_lt, stream,
            );
            unsafe {
                launch_add_bf16(
                    self.ws.x_cur.as_ptr(), self.ws.mlp_out.as_ptr(),
                    self.ws.x_cur.as_mut_ptr(), bt * c, stream.raw,
                );
            }
        }

        // Backout subtraction: x_cur -= backout_lambda * x_mid (layer backout_layer output = layer[backout_layer+1].x_in OR x_cur if last)
        let x_mid_ptr = if backout_layer + 1 < self.cfg.n_layer {
            self.activations[backout_layer + 1].x_in.as_ptr()
        } else {
            self.ws.x_cur.as_ptr()
        };
        if backout_layer + 1 < self.cfg.n_layer {
            unsafe {
                launch_backout_fwd(
                    self.ws.x_cur.as_mut_ptr(),
                    x_mid_ptr,
                    self.backout_lambda_host,
                    bt * c,
                    stream.raw,
                );
            }
        } else {
            // Special case n_layer == 2: save pre-backout copy in ws.x_blend temporarily
            self.ws.x_blend.copy_from_device_async(&self.ws.x_cur, stream);
            unsafe {
                launch_backout_fwd(
                    self.ws.x_cur.as_mut_ptr(),
                    self.ws.x_blend.as_ptr(),
                    self.backout_lambda_host,
                    bt * c,
                    stream.raw,
                );
            }
        }

        unsafe {
            launch_rmsnorm_fwd_bf16(
                self.ws.x_cur.as_ptr(),
                self.ws.x_final_norm.as_mut_ptr(),
                self.ws.final_inv_rms.as_mut_ptr(),
                bt as i64,
                c as i64,
                stream.raw,
            );
        }

        // ---------------- ZERO-RECOMPUTE CHUNKED CROSS-ENTROPY + LM_HEAD BACKWARD ----------------
        self.ws.loss_sum.zero_async(stream);
        self.ws.dx_tmp.zero_async(stream);
        let grad_scale = if valid_tokens > 0 {
            1.0f32 / ((valid_tokens * grad_accum_steps) as f32)
        } else {
            0.0f32
        };

        let mut offset = 0usize;
        while offset < bt {
            let m_c = CE_CHUNK_SIZE.min(bt - offset);
            unsafe {
                let x_c = self.ws.x_final_norm.as_ptr().add(offset * c);
                let tgt_c = self.ws.tgt_dev.as_ptr().add(offset);
                let dx_c = self.ws.dx_tmp.as_mut_ptr().add(offset * c);
                let lm_bf16 = self.opt.adamw_groups[self.lm_head_idx]
                    .params_bf16
                    .as_ref()
                    .unwrap()
                    .as_ptr();
                let lm_dw = self.opt.adamw_groups[self.lm_head_idx].grads_f32.as_mut_ptr();

                if let (Some(ref mut fp8), true) = (&mut self.fp8, self.rt.use_fp8_head) {
                    let dl_e5m2 = fp8.dlogits_e5m2.as_mut().unwrap();
                    let dl_t_e5m2 = fp8.dlogits_t_e5m2.as_mut().unwrap();
                    let dl_scale = fp8.dlogits_scale.as_mut().unwrap();
                    let lm_fp8 = fp8.lm_head.as_ref().expect("lm_head fp8 missing");
                    fp8_quant_2d(
                        x_c,
                        fp8.a_fp8.as_mut_ptr(),
                        fp8.a_t_fp8.as_mut_ptr(),
                        fp8.amax_tmp.as_mut_ptr(),
                        fp8.scale_a.as_mut_ptr(),
                        m_c,
                        c,
                        false,
                        stream,
                    );
                    cublas_lt.gemm_row_fp8_tn(
                        m_c, v_pad, c, 1.0,
                        fp8.a_fp8.as_ptr(), CUDA_R_8F_E4M3, fp8.scale_a.as_ptr(),
                        lm_fp8.w.as_ptr(), CUDA_R_8F_E4M3, lm_fp8.scale.as_ptr(),
                        0.0, self.ws.logits_bf16.as_mut_ptr() as *mut c_void, false, self.rt.fp8_fast_accum, stream,
                    );
                    launch_softcap_ce_chunk_bf16(
                        self.ws.logits_bf16.as_ptr(),
                        tgt_c,
                        std::ptr::null_mut(),
                        dl_e5m2.as_mut_ptr(),
                        dl_scale.as_mut_ptr(),
                        self.ws.loss_sum.as_mut_ptr(),
                        m_c as c_int,
                        v_real as c_int,
                        v_pad as c_int,
                        grad_scale,
                        stream.raw,
                    );
                    cublas_lt.gemm_row_fp8_tn(
                        m_c, c, v_pad, 1.0,
                        dl_e5m2.as_ptr(), CUDA_R_8F_E5M2, dl_scale.as_ptr(),
                        lm_fp8.wt.as_ptr(), CUDA_R_8F_E4M3, lm_fp8.scale.as_ptr(),
                        0.0, dx_c as *mut c_void, false, self.rt.fp8_fast_accum, stream,
                    );
                    launch_transpose_u8_2d(
                        dl_e5m2.as_ptr(),
                        dl_t_e5m2.as_mut_ptr(),
                        m_c as c_int,
                        v_pad as c_int,
                        stream.raw,
                    );
                    cublas_lt.gemm_row_fp8_tn(
                        v_pad, c, m_c, 1.0,
                        dl_t_e5m2.as_ptr(), CUDA_R_8F_E5M2, dl_scale.as_ptr(),
                        fp8.a_t_fp8.as_ptr(), CUDA_R_8F_E4M3, fp8.scale_a.as_ptr(),
                        1.0, lm_dw as *mut c_void, true, self.rt.fp8_fast_accum, stream,
                    );
                } else {
                    cublas.gemm_row_bf16(
                        false, true, m_c, v_pad, c, 1.0,
                        x_c, c, lm_bf16, c, 0.0,
                        self.ws.logits_bf16.as_mut_ptr() as *mut c_void, false, v_pad,
                    );
                    launch_softcap_ce_chunk_bf16(
                        self.ws.logits_bf16.as_ptr(),
                        tgt_c,
                        self.ws.dlogits_bf16.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        self.ws.loss_sum.as_mut_ptr(),
                        m_c as c_int,
                        v_real as c_int,
                        v_pad as c_int,
                        grad_scale,
                        stream.raw,
                    );
                    cublas.gemm_row_bf16(
                        false, false, m_c, c, v_pad, 1.0,
                        self.ws.dlogits_bf16.as_ptr(), v_pad, lm_bf16, c, 0.0,
                        dx_c as *mut c_void, false, c,
                    );
                    cublas.gemm_row_bf16(
                        true, false, v_pad, c, m_c, 1.0,
                        self.ws.dlogits_bf16.as_ptr(), v_pad, x_c, c, 1.0,
                        lm_dw as *mut c_void, true, c,
                    );
                }
            }
            offset += m_c;
        }

        let loss_host = self.ws.loss_sum.copy_to_vec_sync();
        let avg_loss = if valid_tokens > 0 {
            loss_host[0] / (valid_tokens as f32)
        } else {
            0.0
        };

        // ---------------- BACKWARD ----------------
        unsafe {
            launch_rmsnorm_bwd_bf16(
                self.ws.dx_tmp.as_ptr(),
                self.ws.x_final_norm.as_ptr(),
                self.ws.final_inv_rms.as_ptr(),
                self.ws.dx_cur.as_mut_ptr(),
                0,
                bt as i64,
                c as i64,
                stream.raw,
            );
        }

        // Backout backward
        self.ws.dx_backout.zero_async(stream);
        let x_mid_bwd_ptr = if backout_layer + 1 < self.cfg.n_layer {
            self.activations[backout_layer + 1].x_in.as_ptr()
        } else {
            self.ws.x_blend.as_ptr()
        };
        unsafe {
            let d_bo = self.opt.adamw_groups[self.smear_idx].grads_f32.as_mut_ptr().add(25);
            launch_backout_bwd(
                self.ws.dx_cur.as_ptr(),
                x_mid_bwd_ptr,
                self.ws.dx_backout.as_mut_ptr(),
                self.backout_lambda_host,
                d_bo,
                bt * c,
                stream.raw,
            );
        }

        self.ws.dx0_acc.zero_async(stream);
        for i in (0..self.cfg.n_layer).rev() {
            if i == backout_layer {
                unsafe {
                    launch_add_bf16(
                        self.ws.dx_cur.as_ptr(),
                        self.ws.dx_backout.as_ptr(),
                        self.ws.dx_cur.as_mut_ptr(),
                        bt * c,
                        stream.raw,
                    );
                }
            }

            let act = &self.activations[i];
            let lp = &self.layers[i];
            let rl = self.resid_host[i];
            let x0l = self.x0_host[i];
            let win = self.window_sizes[i];

            // MLP backward (uses cached act.mlp_act directly — zero recompute)
            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, false,
                self.ws.dx_cur.as_ptr(), act.mlp_act.as_ptr(),
                lp.mlp_proj, |fw| &fw.mlp_proj, i,
                self.ws.d_mlp_act.as_mut_ptr(), std::ptr::null_mut(), false,
                bt, c, 4 * c, cublas, cublas_lt, stream,
            );
            unsafe {
                launch_relu_sq_bwd_bf16(
                    self.ws.d_mlp_act.as_ptr(),
                    act.mlp_pre.as_ptr(),
                    self.ws.d_mlp_pre.as_mut_ptr(),
                    bt * 4 * c,
                    stream.raw,
                );
            }
            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, false,
                self.ws.d_mlp_pre.as_ptr(), act.x_norm2.as_ptr(),
                lp.c_fc, |fw| &fw.c_fc, i,
                self.ws.dx_norm.as_mut_ptr(), std::ptr::null_mut(), false,
                bt, 4 * c, c, cublas, cublas_lt, stream,
            );
            unsafe {
                launch_rmsnorm_bwd_bf16(
                    self.ws.dx_norm.as_ptr(),
                    act.x_norm2.as_ptr(),
                    act.inv_rms2.as_ptr(),
                    self.ws.dx_cur.as_mut_ptr(),
                    1,
                    bt as i64,
                    c as i64,
                    stream.raw,
                );
            }

            // Attention backward (dx_cur now equals dL / d(x_mid))
            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, false,
                self.ws.dx_cur.as_ptr(), act.attn_o.as_ptr(),
                lp.attn_proj, |fw| &fw.attn_proj, i,
                self.ws.attn_proj_out.as_mut_ptr(), std::ptr::null_mut(), false,
                bt, c, hq * d, cublas, cublas_lt, stream,
            );

            self.ws.dq_f32.zero_async(stream);
            self.ws.dk_kv_f32.zero_async(stream);
            self.ws.dv_kv_f32.zero_async(stream);
            let scale = 1.0f32 / (d as f32).sqrt();
            unsafe {
                launch_attn_delta_f32(
                    self.ws.attn_proj_out.as_ptr(),
                    act.attn_o.as_ptr(),
                    self.ws.delta_f32.as_mut_ptr(),
                    (b * t * hq) as c_int,
                    d as c_int,
                    stream.raw,
                );
                if self.rt.use_fa25 {
                    launch_flash_attn_bwd_fa25(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        self.ws.attn_proj_out.as_ptr(),
                        act.lse.as_ptr(),
                        self.ws.delta_f32.as_ptr(),
                        doc_ptr,
                        self.ws.dq_f32.as_mut_ptr(),
                        self.ws.dk_kv_f32.as_mut_ptr(),
                        self.ws.dv_kv_f32.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                } else {
                    launch_flash_attn_bwd_wmma(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        self.ws.attn_proj_out.as_ptr(),
                        act.lse.as_ptr(),
                        self.ws.delta_f32.as_ptr(),
                        doc_ptr,
                        self.ws.dq_f32.as_mut_ptr(),
                        self.ws.dk_kv_f32.as_mut_ptr(),
                        self.ws.dv_kv_f32.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                }
                launch_f32_to_bf16(
                    self.ws.dq_f32.as_ptr(), self.ws.dq_bhtd.as_mut_ptr(), b * hq * t * d, stream.raw,
                );
                launch_f32_to_bf16(
                    self.ws.dk_kv_f32.as_ptr(), self.ws.dk_kv_bhtd.as_mut_ptr(), b * hkv * t * d, stream.raw,
                );
                launch_f32_to_bf16(
                    self.ws.dv_kv_f32.as_ptr(), self.ws.dv_bthd.as_mut_ptr(), b * t * hkv * d, stream.raw,
                );
                launch_rope_qknorm_bwd(
                    self.ws.dq_bhtd.as_ptr(), act.q_rope.as_ptr(), act.q_inv_rms.as_ptr(),
                    self.cos_dev.as_ptr(), self.sin_dev.as_ptr(), self.ws.dq_bthd.as_mut_ptr(),
                    b as c_int, t as c_int, hq as c_int, d as c_int, QK_SCALE, stream.raw,
                );
                launch_rope_qknorm_bwd(
                    self.ws.dk_kv_bhtd.as_ptr(), act.k_rope.as_ptr(), act.k_inv_rms.as_ptr(),
                    self.cos_dev.as_ptr(), self.sin_dev.as_ptr(), self.ws.dk_bthd.as_mut_ptr(),
                    b as c_int, t as c_int, hkv as c_int, d as c_int, QK_SCALE, stream.raw,
                );
            }

            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, false,
                self.ws.dq_bthd.as_ptr(), act.x_norm1.as_ptr(),
                lp.c_q, |fw| &fw.c_q, i,
                self.ws.dx_norm.as_mut_ptr(), std::ptr::null_mut(), false,
                bt, hq * d, c, cublas, cublas_lt, stream,
            );
            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, true,
                self.ws.dk_bthd.as_ptr(), act.x_norm1.as_ptr(),
                lp.c_k, |fw| &fw.c_k, i,
                self.ws.dx_norm.as_mut_ptr(), self.ws.dx_tmp.as_mut_ptr(), true,
                bt, kv, c, cublas, cublas_lt, stream,
            );
            linear_bwd_helper(
                &mut self.opt, self.rt, &mut self.fp8, true,
                self.ws.dv_bthd.as_ptr(), act.x_norm1.as_ptr(),
                lp.c_v, |fw| &fw.c_v, i,
                self.ws.dx_norm.as_mut_ptr(), self.ws.dx_tmp.as_mut_ptr(), true,
                bt, kv, c, cublas, cublas_lt, stream,
            );

            if let (Some(ve_idx), Some(vg_ref), Some(ve_act), Some(ve_sig)) = (
                lp.ve_adamw_idx,
                lp.ve_gate,
                act.ve.as_ref(),
                act.ve_sig.as_ref(),
            ) {
                let vg_f32 = self.opt.muon_groups[vg_ref.group_idx]
                    .params_f32
                    .as_ptr()
                    .wrapping_add(vg_ref.elem_offset);
                let dvg_f32 = self.opt.muon_groups[vg_ref.group_idx]
                    .grads_f32
                    .as_mut_ptr()
                    .wrapping_add(vg_ref.elem_offset);
                let ve_grp = &mut self.opt.adamw_groups[ve_idx];
                let mask_ptr = ve_grp
                    .active_mask
                    .as_mut()
                    .map(|m| m.as_mut_ptr())
                    .unwrap_or(std::ptr::null_mut());
                unsafe {
                    launch_ve_gate_bwd(
                        self.ws.dv_bthd.as_ptr(),
                        ve_act.as_ptr(),
                        act.x_norm1.as_ptr(),
                        vg_f32,
                        ve_sig.as_ptr(),
                        self.ws.dve.as_mut_ptr(),
                        self.ws.dx_norm.as_mut_ptr(),
                        dvg_f32,
                        bt as c_int,
                        c as c_int,
                        hkv as c_int,
                        d as c_int,
                        stream.raw,
                    );
                    launch_emb_scatter_add_f32(
                        self.ws.dve.as_ptr(),
                        self.ws.idx_dev.as_ptr(),
                        ve_grp.grads_f32.as_mut_ptr(),
                        mask_ptr,
                        bt as i64,
                        kv as i64,
                        stream.raw,
                    );
                }
            }

            unsafe {
                launch_rmsnorm_bwd_bf16(
                    self.ws.dx_norm.as_ptr(),
                    act.x_norm1.as_ptr(),
                    act.inv_rms1.as_ptr(),
                    self.ws.dx_cur.as_mut_ptr(),
                    1,
                    bt as i64,
                    c as i64,
                    stream.raw,
                );
                let drl = self.opt.adamw_groups[self.resid_idx]
                    .grads_f32
                    .as_mut_ptr()
                    .add(i);
                let dx0l = self.opt.adamw_groups[self.x0_idx]
                    .grads_f32
                    .as_mut_ptr()
                    .add(i);
                launch_resid_x0_blend_bwd(
                    self.ws.dx_cur.as_ptr(),
                    act.x_in.as_ptr(),
                    self.ws.x0.as_ptr(),
                    self.ws.dx_tmp.as_mut_ptr(),
                    self.ws.dx0_acc.as_mut_ptr(),
                    rl,
                    x0l,
                    drl,
                    dx0l,
                    bt * c,
                    stream.raw,
                );
            }
            self.ws.dx_cur.copy_from_device_async(&self.ws.dx_tmp, stream);
        }

        // Add accumulated x0 skips, smear bwd, emb RMSNorm bwd, emb scatter-add
        unsafe {
            launch_add_bf16(
                self.ws.dx_cur.as_ptr(),
                self.ws.dx0_acc.as_ptr(),
                self.ws.dx_cur.as_mut_ptr(),
                bt * c,
                stream.raw,
            );
            let sm_w = self.opt.adamw_groups[self.smear_idx].params_f32.as_ptr();
            let sm_dw = self.opt.adamw_groups[self.smear_idx].grads_f32.as_mut_ptr();
            launch_smear_bwd(
                self.ws.dx_cur.as_ptr(),
                self.ws.x_emb_norm.as_ptr(),
                sm_w,
                self.smear_lambda_host,
                self.ws.smear_sig.as_ptr(),
                doc_ptr,
                self.ws.dx_norm.as_mut_ptr(),
                sm_dw,
                sm_dw.add(24),
                b as c_int,
                t as c_int,
                c as c_int,
                stream.raw,
            );
            launch_rmsnorm_bwd_bf16(
                self.ws.dx_norm.as_ptr(),
                self.ws.x_emb_norm.as_ptr(),
                self.ws.emb_inv_rms.as_ptr(),
                self.ws.dx_cur.as_mut_ptr(),
                0,
                bt as i64,
                c as i64,
                stream.raw,
            );
            let wte_grp = &mut self.opt.adamw_groups[self.wte_idx];
            let mask_ptr = wte_grp
                .active_mask
                .as_mut()
                .map(|m| m.as_mut_ptr())
                .unwrap_or(std::ptr::null_mut());
            launch_emb_scatter_add_f32(
                self.ws.dx_cur.as_ptr(),
                self.ws.idx_dev.as_ptr(),
                wte_grp.grads_f32.as_mut_ptr(),
                mask_ptr,
                bt as i64,
                c as i64,
                stream.raw,
            );
        }

        avg_loss
    }

    pub fn eval_forward_bpb_batch(
        &mut self,
        idx_host: &[i32],
        tgt_host: &[i32],
        tok_bytes_dev: &DeviceBuf<i32>,
        doc_ids_host: Option<&[u16]>,
        cublas: &CublasHandle,
        stream: &CudaStream,
    ) -> (f64, i64) {
        let b = self.ws.b;
        let t = self.ws.t;
        let bt = b * t;
        let c = self.cfg.n_embd;
        let hq = self.cfg.n_head;
        let hkv = self.cfg.n_kv_head;
        let d = self.cfg.head_dim;
        let kv = self.cfg.kv_dim();
        let v_real = self.cfg.vocab_real;
        let v_pad = self.cfg.vocab_pad;

        self.ws.idx_dev.copy_from_slice_async(idx_host, stream);
        self.ws.tgt_dev.copy_from_slice_async(tgt_host, stream);
        let doc_ptr = if let Some(dids) = doc_ids_host {
            self.ws.doc_ids_dev.copy_from_slice_async(dids, stream);
            self.ws.doc_ids_dev.as_ptr()
        } else {
            std::ptr::null()
        };

        unsafe {
            launch_emb_gather_bf16(
                self.opt.adamw_groups[self.wte_idx].params_f32.as_ptr(),
                self.ws.idx_dev.as_ptr(),
                self.ws.x_emb_raw.as_mut_ptr(),
                bt as i64,
                c as i64,
                stream.raw,
            );
            launch_rmsnorm_fwd_bf16(
                self.ws.x_emb_raw.as_ptr(),
                self.ws.x_emb_norm.as_mut_ptr(),
                self.ws.emb_inv_rms.as_mut_ptr(),
                bt as i64,
                c as i64,
                stream.raw,
            );
            launch_smear_fwd(
                self.ws.x_emb_norm.as_ptr(),
                self.ws.x0.as_mut_ptr(),
                self.opt.adamw_groups[self.smear_idx].params_f32.as_ptr(),
                self.smear_lambda_host,
                self.ws.smear_sig.as_mut_ptr(),
                doc_ptr,
                b as c_int, t as c_int, c as c_int, stream.raw,
            );
        }
        self.ws.x_cur.copy_from_device_async(&self.ws.x0, stream);

        let backout_layer = self.cfg.n_layer / 2;
        for i in 0..self.cfg.n_layer {
            let act = &mut self.activations[i];
            let lp = &self.layers[i];
            let rl = self.resid_host[i];
            let x0l = self.x0_host[i];
            let win = self.window_sizes[i];

            unsafe {
                launch_resid_x0_blend_fwd(
                    self.ws.x_cur.as_ptr(), self.ws.x0.as_ptr(), self.ws.x_blend.as_mut_ptr(),
                    rl, x0l, bt * c, stream.raw,
                );
                launch_rmsnorm_fwd_bf16(
                    self.ws.x_blend.as_ptr(), act.x_norm1.as_mut_ptr(), act.inv_rms1.as_mut_ptr(),
                    bt as i64, c as i64, stream.raw,
                );
            }
            cublas.gemm_row_bf16(
                false, true, bt, hq * d, c, 1.0,
                act.x_norm1.as_ptr(), c, muon_w_ptr(&self.opt, lp.c_q), c, 0.0,
                self.ws.qkv_bthd_q.as_mut_ptr() as *mut c_void, false, hq * d,
            );
            cublas.gemm_row_bf16(
                false, true, bt, kv, c, 1.0,
                act.x_norm1.as_ptr(), c, muon_w_ptr(&self.opt, lp.c_k), c, 0.0,
                self.ws.qkv_bthd_k.as_mut_ptr() as *mut c_void, false, kv,
            );
            cublas.gemm_row_bf16(
                false, true, bt, kv, c, 1.0,
                act.x_norm1.as_ptr(), c, muon_w_ptr(&self.opt, lp.c_v), c, 0.0,
                act.v_ve.as_mut_ptr() as *mut c_void, false, kv,
            );
            if let (Some(ve_idx), Some(vg_ref), Some(ve_act), Some(ve_sig)) = (
                lp.ve_adamw_idx, lp.ve_gate, act.ve.as_mut(), act.ve_sig.as_mut(),
            ) {
                let vg_f32 = self.opt.muon_groups[vg_ref.group_idx]
                    .params_f32.as_ptr().wrapping_add(vg_ref.elem_offset);
                unsafe {
                    launch_emb_gather_bf16(
                        self.opt.adamw_groups[ve_idx].params_f32.as_ptr(),
                        self.ws.idx_dev.as_ptr(), ve_act.as_mut_ptr(), bt as i64, kv as i64, stream.raw,
                    );
                    launch_ve_gate_add_fwd(
                        act.v_ve.as_mut_ptr(), ve_act.as_ptr(), act.x_norm1.as_ptr(),
                        vg_f32, ve_sig.as_mut_ptr(), bt as c_int, c as c_int, hkv as c_int, d as c_int, stream.raw,
                    );
                }
            }
            let scale = 1.0f32 / (d as f32).sqrt();
            unsafe {
                launch_rope_qknorm_fwd(
                    self.ws.qkv_bthd_q.as_ptr(), self.cos_dev.as_ptr(), self.sin_dev.as_ptr(),
                    act.q_rope.as_mut_ptr(), act.q_inv_rms.as_mut_ptr(),
                    b as c_int, t as c_int, hq as c_int, d as c_int, QK_SCALE, stream.raw,
                );
                launch_rope_qknorm_fwd(
                    self.ws.qkv_bthd_k.as_ptr(), self.cos_dev.as_ptr(), self.sin_dev.as_ptr(),
                    act.k_rope.as_mut_ptr(), act.k_inv_rms.as_mut_ptr(),
                    b as c_int, t as c_int, hkv as c_int, d as c_int, QK_SCALE, stream.raw,
                );
                if self.rt.use_fa25 {
                    launch_flash_attn_fwd_fa25(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        doc_ptr,
                        act.attn_o.as_mut_ptr(),
                        act.lse.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                } else {
                    launch_flash_attn_fwd_wmma(
                        act.q_rope.as_ptr(),
                        act.k_rope.as_ptr(),
                        act.v_ve.as_ptr(),
                        doc_ptr,
                        act.attn_o.as_mut_ptr(),
                        act.lse.as_mut_ptr(),
                        b as c_int, hq as c_int, hkv as c_int, t as c_int, d as c_int,
                        win, scale, stream.raw,
                    );
                }
            }
            cublas.gemm_row_bf16(
                false, true, bt, c, hq * d, 1.0,
                act.attn_o.as_ptr(), hq * d, muon_w_ptr(&self.opt, lp.attn_proj), hq * d, 0.0,
                self.ws.attn_proj_out.as_mut_ptr() as *mut c_void, false, c,
            );
            unsafe {
                launch_add_bf16(
                    self.ws.x_blend.as_ptr(), self.ws.attn_proj_out.as_ptr(),
                    self.ws.x_cur.as_mut_ptr(), bt * c, stream.raw,
                );
                launch_rmsnorm_fwd_bf16(
                    self.ws.x_cur.as_ptr(), act.x_norm2.as_mut_ptr(), act.inv_rms2.as_mut_ptr(),
                    bt as i64, c as i64, stream.raw,
                );
            }
            cublas.gemm_row_bf16(
                false, true, bt, 4 * c, c, 1.0,
                act.x_norm2.as_ptr(), c, muon_w_ptr(&self.opt, lp.c_fc), c, 0.0,
                act.mlp_pre.as_mut_ptr() as *mut c_void, false, 4 * c,
            );
            unsafe {
                launch_relu_sq_fwd_bf16(
                    act.mlp_pre.as_ptr(), act.mlp_act.as_mut_ptr(), bt * 4 * c, stream.raw,
                );
            }
            cublas.gemm_row_bf16(
                false, true, bt, c, 4 * c, 1.0,
                act.mlp_act.as_ptr(), 4 * c, muon_w_ptr(&self.opt, lp.mlp_proj), 4 * c, 0.0,
                self.ws.mlp_out.as_mut_ptr() as *mut c_void, false, c,
            );
            unsafe {
                launch_add_bf16(
                    self.ws.x_cur.as_ptr(), self.ws.mlp_out.as_ptr(),
                    self.ws.x_cur.as_mut_ptr(), bt * c, stream.raw,
                );
            }
            if i == backout_layer {
                self.ws.x_norm1_save_backout_eval(stream, bt * c);
            }
        }

        // Apply backout using ws.dx_tmp as eval-time x_mid cache
        unsafe {
            launch_backout_fwd(
                self.ws.x_cur.as_mut_ptr(),
                self.ws.dx_tmp.as_ptr(),
                self.backout_lambda_host,
                bt * c,
                stream.raw,
            );
            launch_rmsnorm_fwd_bf16(
                self.ws.x_cur.as_ptr(),
                self.ws.x_final_norm.as_mut_ptr(),
                self.ws.final_inv_rms.as_mut_ptr(),
                bt as i64, c as i64, stream.raw,
            );
        }

        self.ws.eval_nats.zero_async(stream);
        self.ws.eval_bytes.zero_async(stream);
        let mut offset = 0usize;
        while offset < bt {
            let m_c = CE_CHUNK_SIZE.min(bt - offset);
            unsafe {
                let x_c = self.ws.x_final_norm.as_ptr().add(offset * c);
                let tgt_c = self.ws.tgt_dev.as_ptr().add(offset);
                let lm_bf16 = self.opt.adamw_groups[self.lm_head_idx]
                    .params_bf16
                    .as_ref()
                    .unwrap()
                    .as_ptr();
                cublas.gemm_row_bf16(
                    false, true, m_c, v_pad, c, 1.0,
                    x_c, c, lm_bf16, c, 0.0,
                    self.ws.logits_bf16.as_mut_ptr() as *mut c_void, false, v_pad,
                );
                launch_softcap_ce_eval_chunk_bf16(
                    self.ws.logits_bf16.as_ptr(),
                    tgt_c,
                    tok_bytes_dev.as_ptr(),
                    self.ws.eval_nats.as_mut_ptr(),
                    self.ws.eval_bytes.as_mut_ptr(),
                    m_c as c_int,
                    v_real as c_int,
                    v_pad as c_int,
                    stream.raw,
                );
            }
            offset += m_c;
        }
        let nats = self.ws.eval_nats.copy_to_vec_sync()[0] as f64;
        let bytes = self.ws.eval_bytes.copy_to_vec_sync()[0];
        (nats, bytes)
    }

    pub fn run_parity_check(
        &mut self,
        path: &Path,
        use_doc_mask: bool,
        bos_token_id: u32,
        cublas: &CublasHandle,
        cublas_lt: &CublasLtHandle,
        stream: &CudaStream,
    ) {
        let mut r = BufReader::new(File::open(path).expect("open parity_ref.bin"));
        let hdr = read_u32_vec(&mut r, 8);
        assert_eq!(hdr[0], 0x4D45534F, "invalid parity_ref magic");
        assert_eq!(hdr[1] as usize, self.cfg.n_layer);
        assert_eq!(hdr[2] as usize, self.cfg.vocab_pad);
        assert_eq!(hdr[3] as usize, self.cfg.n_embd);
        assert_eq!(hdr[4] as usize, self.cfg.n_head);
        assert_eq!(hdr[5] as usize, self.cfg.n_kv_head);
        assert_eq!(hdr[6] as usize, self.ws.b);
        assert_eq!(hdr[7] as usize, self.ws.t);

        let hp_vec = read_f32_vec(&mut r, 5);
        let grad_clip = hp_vec[0];
        let lrm = hp_vec[1];
        let muon_mom = hp_vec[2];
        let muon_wd = hp_vec[3];
        let loss_ref = hp_vec[4];

        let init_weights = self.read_param_snapshot(&mut r);
        self.load_param_snapshot(&init_weights, stream);

        let bt = self.ws.b * self.ws.t;
        let idx_host = read_i32_vec(&mut r, bt);
        let tgt_host = read_i32_vec(&mut r, bt);
        let doc_ids = maybe_build_doc_ids(use_doc_mask, &idx_host, self.ws.b, self.ws.t, bos_token_id);

        let grads_ref = self.read_param_snapshot(&mut r);
        let post_step_ref = self.read_param_snapshot(&mut r);

        self.opt.zero_grads(false, stream);
        let loss_rust = self.forward_backward_micro(
            &idx_host,
            &tgt_host,
            doc_ids.as_deref(),
            1,
            cublas,
            cublas_lt,
            stream,
        );
        stream.sync();

        let max_loss_diff = if self.rt.use_fp8 { 5e-2 } else { 5e-3 };
        let min_grad_cos = if self.rt.use_fp8 { 0.95 } else { 0.999 };
        let min_step_cos = if self.rt.use_fp8 { 0.99 } else { 0.9999 };
        let loss_diff = (loss_rust - loss_ref).abs();
        println!(
            "[PARITY] loss_ref={:.6} loss_rust={:.6} |diff|={:.6e} (fp8={})",
            loss_ref, loss_rust, loss_diff, self.rt.use_fp8
        );
        assert!(loss_diff < max_loss_diff, "loss diff exceeded {}: {}", max_loss_diff, loss_diff);

        let mut grad_fail = Vec::new();
        let grads_rust = self.dump_grad_snapshot();
        for (name, gr, go) in grads_rust.iter().zip(grads_ref.iter()).map(|((n, a), (_, b))| (n, a, b)) {
            let cos = cosine_sim(gr, go);
            let nr = l2_norm(gr);
            let no = l2_norm(go);
            println!(
                "  [GRAD] {:22} len={:7} cos={:.6} nr={:.3e} no={:.3e}",
                name, gr.len(), cos, nr, no
            );
            if gr.len() <= 4 {
                println!("         rust={:?} ref={:?}", gr, go);
            }
            if cos <= min_grad_cos {
                grad_fail.push(format!("{}: cos={:.6}", name, cos));
            }
        }

        let (_gnorm, ok) = self.opt.clip_grads(grad_clip, stream);
        assert!(ok, "NaN grad norm in parity check");
        self.opt.step(lrm, muon_mom, muon_wd, false, cublas, stream);
        self.sync_fp8_weights(stream);
        stream.sync();

        let mut step_fail = Vec::new();
        let post_step_rust = self.dump_param_snapshot();
        for (name, pr, po) in post_step_rust
            .iter()
            .zip(post_step_ref.iter())
            .map(|((n, a), (_, b))| (n, a, b))
        {
            let cos = cosine_sim(pr, po);
            println!("  [STEP] {:22} len={:7} cos={:.6}", name, pr.len(), cos);
            if cos <= min_step_cos {
                step_fail.push(format!("{}: cos={:.6}", name, cos));
            }
        }
        assert!(grad_fail.is_empty(), "grad parity failures: {:?}", grad_fail);
        assert!(step_fail.is_empty(), "step parity failures: {:?}", step_fail);
        println!("[PARITY] ALL GATES PASSED!");
    }

    pub fn run_eval_bpb_parity(
        &mut self,
        path: &Path,
        tok_bytes_dev: &DeviceBuf<i32>,
        use_doc_mask: bool,
        bos_token_id: u32,
        cublas: &CublasHandle,
        stream: &CudaStream,
    ) {
        let mut r = BufReader::new(File::open(path).expect("open eval_parity.bin"));
        let hdr = read_u32_vec(&mut r, 9);
        assert_eq!(hdr[0], 0x4556414C, "invalid eval parity magic");
        assert_eq!(hdr[1] as usize, self.cfg.n_layer);
        assert_eq!(hdr[2] as usize, self.cfg.vocab_pad);
        assert_eq!(hdr[3] as usize, self.cfg.n_embd);
        assert_eq!(hdr[4] as usize, self.cfg.n_head);
        assert_eq!(hdr[5] as usize, self.cfg.n_kv_head);
        assert_eq!(hdr[6] as usize, self.ws.b);
        assert_eq!(hdr[7] as usize, self.ws.t);
        let steps = hdr[8] as usize;

        let bpb_ref = read_f32_vec(&mut r, 1)[0] as f64;
        let weights = self.read_param_snapshot(&mut r);
        self.load_param_snapshot(&weights, stream);

        let bt = self.ws.b * self.ws.t;
        let mut total_nats = 0.0f64;
        let mut total_bytes = 0i64;
        for _ in 0..steps {
            let idx_h = read_i32_vec(&mut r, bt);
            let tgt_h = read_i32_vec(&mut r, bt);
            let doc_ids = maybe_build_doc_ids(use_doc_mask, &idx_h, self.ws.b, self.ws.t, bos_token_id);
            let (n, b) = self.eval_forward_bpb_batch(
                &idx_h,
                &tgt_h,
                tok_bytes_dev,
                doc_ids.as_deref(),
                cublas,
                stream,
            );
            total_nats += n;
            total_bytes += b;
        }
        let bpb_rust = total_nats / (std::f64::consts::LN_2 * (total_bytes as f64));
        let diff = (bpb_rust - bpb_ref).abs();
        println!(
            "[EVAL PARITY] steps={} bytes={} doc_mask={} bpb_ref={:.6} bpb_rust={:.6} |diff|={:.6e}",
            steps, total_bytes, use_doc_mask, bpb_ref, bpb_rust, diff
        );
        assert!(diff < 5e-3, "eval val_bpb diff exceeded 5e-3: {}", diff);
    }

    fn read_param_snapshot(&self, r: &mut BufReader<File>) -> Vec<(String, Vec<f32>)> {
        let c = self.cfg.n_embd;
        let v_pad = self.cfg.vocab_pad;
        let kv = self.cfg.kv_dim();
        let hq = self.cfg.n_head;
        let hkv = self.cfg.n_kv_head;
        let d = self.cfg.head_dim;

        let mut out = Vec::new();
        out.push(("wte".into(), read_f32_vec(r, v_pad * c)));
        out.push(("lm_head".into(), read_f32_vec(r, v_pad * c)));
        out.push(("resid_lambdas".into(), read_f32_vec(r, self.cfg.n_layer)));
        out.push(("x0_lambdas".into(), read_f32_vec(r, self.cfg.n_layer)));
        out.push(("smear_gate".into(), read_f32_vec(r, 24)));
        out.push(("smear_lambda".into(), read_f32_vec(r, 1)));
        out.push(("backout_lambda".into(), read_f32_vec(r, 1)));
        for i in 0..self.cfg.n_layer {
            out.push((format!("h.{}.c_q", i), read_f32_vec(r, hq * d * c)));
            out.push((format!("h.{}.c_k", i), read_f32_vec(r, kv * c)));
            out.push((format!("h.{}.c_v", i), read_f32_vec(r, kv * c)));
            out.push((format!("h.{}.attn_proj", i), read_f32_vec(r, c * hq * d)));
            if self.cfg.has_ve(i) {
                out.push((format!("h.{}.ve_gate", i), read_f32_vec(r, hkv * 12)));
            }
            out.push((format!("h.{}.c_fc", i), read_f32_vec(r, 4 * c * c)));
            out.push((format!("h.{}.mlp_proj", i), read_f32_vec(r, c * 4 * c)));
            if self.cfg.has_ve(i) {
                out.push((format!("ve.{}", i), read_f32_vec(r, v_pad * kv)));
            }
        }
        out
    }

    fn load_param_snapshot(&mut self, snap: &[(String, Vec<f32>)], stream: &CudaStream) {
        let mut map: std::collections::HashMap<&str, &Vec<f32>> =
            snap.iter().map(|(k, v)| (k.as_str(), v)).collect();
        self.opt.adamw_groups[self.wte_idx]
            .params_f32
            .copy_from_slice_sync(map.remove("wte").unwrap());
        self.opt.adamw_groups[self.lm_head_idx]
            .params_f32
            .copy_from_slice_sync(map.remove("lm_head").unwrap());
        self.opt.adamw_groups[self.resid_idx]
            .params_f32
            .copy_from_slice_sync(map.remove("resid_lambdas").unwrap());
        self.opt.adamw_groups[self.x0_idx]
            .params_f32
            .copy_from_slice_sync(map.remove("x0_lambdas").unwrap());
        let mut sm = Vec::with_capacity(26);
        sm.extend_from_slice(map.remove("smear_gate").unwrap());
        sm.extend_from_slice(map.remove("smear_lambda").unwrap());
        sm.extend_from_slice(map.remove("backout_lambda").unwrap());
        self.opt.adamw_groups[self.smear_idx].params_f32.copy_from_slice_sync(&sm);

        let mut muon_host: Vec<Vec<f32>> = self
            .opt
            .muon_groups
            .iter()
            .map(|g| vec![0.0f32; g.k * g.rows * g.cols])
            .collect();

        for i in 0..self.cfg.n_layer {
            let l = &self.layers[i];
            copy_into_muon(&mut muon_host, l.c_q, map.remove(format!("h.{}.c_q", i).as_str()).unwrap());
            copy_into_muon(&mut muon_host, l.c_k, map.remove(format!("h.{}.c_k", i).as_str()).unwrap());
            copy_into_muon(&mut muon_host, l.c_v, map.remove(format!("h.{}.c_v", i).as_str()).unwrap());
            copy_into_muon(
                &mut muon_host,
                l.attn_proj,
                map.remove(format!("h.{}.attn_proj", i).as_str()).unwrap(),
            );
            if let Some(vg) = l.ve_gate {
                copy_into_muon(&mut muon_host, vg, map.remove(format!("h.{}.ve_gate", i).as_str()).unwrap());
            }
            copy_into_muon(&mut muon_host, l.c_fc, map.remove(format!("h.{}.c_fc", i).as_str()).unwrap());
            copy_into_muon(
                &mut muon_host,
                l.mlp_proj,
                map.remove(format!("h.{}.mlp_proj", i).as_str()).unwrap(),
            );
            if let Some(ve_idx) = l.ve_adamw_idx {
                self.opt.adamw_groups[ve_idx]
                    .params_f32
                    .copy_from_slice_sync(map.remove(format!("ve.{}", i).as_str()).unwrap());
            }
        }
        for (g, buf) in self.opt.muon_groups.iter_mut().zip(muon_host.iter()) {
            g.params_f32.copy_from_slice_sync(buf);
        }
        self.opt.sync_all_bf16_caches(stream);
        self.sync_scalars_to_host();
        self.sync_fp8_weights(stream);
        stream.sync();
    }

    fn dump_grad_snapshot(&self) -> Vec<(String, Vec<f32>)> {
        self.dump_group_snapshot(true)
    }

    fn dump_param_snapshot(&self) -> Vec<(String, Vec<f32>)> {
        self.dump_group_snapshot(false)
    }

    fn dump_group_snapshot(&self, grads: bool) -> Vec<(String, Vec<f32>)> {
        let pick_adam = |idx: usize| {
            if grads {
                self.opt.adamw_groups[idx].grads_f32.copy_to_vec_sync()
            } else {
                self.opt.adamw_groups[idx].params_f32.copy_to_vec_sync()
            }
        };
        let muon_vecs: Vec<Vec<f32>> = self
            .opt
            .muon_groups
            .iter()
            .map(|g| {
                if grads {
                    g.grads_f32.copy_to_vec_sync()
                } else {
                    g.params_f32.copy_to_vec_sync()
                }
            })
            .collect();

        let mut out = Vec::new();
        out.push(("wte".into(), pick_adam(self.wte_idx)));
        out.push(("lm_head".into(), pick_adam(self.lm_head_idx)));
        out.push(("resid_lambdas".into(), pick_adam(self.resid_idx)));
        out.push(("x0_lambdas".into(), pick_adam(self.x0_idx)));
        let sm = pick_adam(self.smear_idx);
        out.push(("smear_gate".into(), sm[0..24].to_vec()));
        out.push(("smear_lambda".into(), vec![sm[24]]));
        out.push(("backout_lambda".into(), vec![sm[25]]));

        for i in 0..self.cfg.n_layer {
            let l = &self.layers[i];
            out.push((format!("h.{}.c_q", i), slice_muon(&muon_vecs, l.c_q)));
            out.push((format!("h.{}.c_k", i), slice_muon(&muon_vecs, l.c_k)));
            out.push((format!("h.{}.c_v", i), slice_muon(&muon_vecs, l.c_v)));
            out.push((format!("h.{}.attn_proj", i), slice_muon(&muon_vecs, l.attn_proj)));
            if let Some(vg) = l.ve_gate {
                out.push((format!("h.{}.ve_gate", i), slice_muon(&muon_vecs, vg)));
            }
            out.push((format!("h.{}.c_fc", i), slice_muon(&muon_vecs, l.c_fc)));
            out.push((format!("h.{}.mlp_proj", i), slice_muon(&muon_vecs, l.mlp_proj)));
            if let Some(ve_idx) = l.ve_adamw_idx {
                out.push((format!("ve.{}", i), pick_adam(ve_idx)));
            }
        }
        out
    }
}

impl Workspace {
    fn x_norm1_save_backout_eval(&mut self, stream: &CudaStream, n: usize) {
        self.dx_tmp.copy_from_device_offset_async(&self.x_cur, n, stream);
    }
}

impl<T> DeviceBuf<T> {
    pub fn copy_from_device_offset_async(&mut self, src: &DeviceBuf<T>, n: usize, stream: &CudaStream) {
        let slice_buf = src.as_ptr();
        let bytes = n * std::mem::size_of::<T>();
        if bytes > 0 {
            unsafe {
                extern "C" {
                    fn cudaMemcpyAsync(
                        dst: *mut c_void,
                        src: *const c_void,
                        count: usize,
                        kind: c_int,
                        stream: *mut c_void,
                    ) -> c_int;
                }
                let code = cudaMemcpyAsync(
                    self.ptr as *mut c_void,
                    slice_buf as *const c_void,
                    bytes,
                    crate::cuda::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw,
                );
                crate::cuda::check_cuda(code, "cudaMemcpyAsync subset D2D");
            }
        }
    }
}

pub fn build_doc_ids(inputs: &[i32], b: usize, t: usize, bos_id: u32) -> Vec<u16> {
    let bos = bos_id as i32;
    let mut out = vec![0u16; b * t];
    for bi in 0..b {
        let base = bi * t;
        let mut doc = 0u16;
        for ti in 0..t {
            if ti > 0 && inputs[base + ti] == bos {
                doc = doc.saturating_add(1);
            }
            out[base + ti] = doc;
        }
    }
    out
}

#[inline]
pub fn maybe_build_doc_ids(
    use_doc_mask: bool,
    inputs: &[i32],
    b: usize,
    t: usize,
    bos_id: u32,
) -> Option<Vec<u16>> {
    use_doc_mask.then(|| build_doc_ids(inputs, b, t, bos_id))
}

#[inline]
fn muon_w_ptr(opt: &MuonAdamW, m: MatrixRef) -> *const u16 {
    unsafe { opt.muon_groups[m.group_idx].params_bf16.as_ptr().add(m.elem_offset) }
}

#[inline]
fn muon_dw_ptr(opt: &mut MuonAdamW, m: MatrixRef) -> *mut f32 {
    unsafe { opt.muon_groups[m.group_idx].grads_f32.as_mut_ptr().add(m.elem_offset) }
}

fn fill_uniform(rng: &mut SplitMixRng, dst: &mut [f32], m: MatrixRef, lo: f32, hi: f32) {
    let len = m.rows * m.cols;
    for v in &mut dst[m.elem_offset..m.elem_offset + len] {
        *v = rng.uniform(lo, hi);
    }
}

fn copy_into_muon(groups: &mut [Vec<f32>], m: MatrixRef, src: &[f32]) {
    let len = m.rows * m.cols;
    assert_eq!(src.len(), len);
    groups[m.group_idx][m.elem_offset..m.elem_offset + len].copy_from_slice(src);
}

fn slice_muon(groups: &[Vec<f32>], m: MatrixRef) -> Vec<f32> {
    let len = m.rows * m.cols;
    groups[m.group_idx][m.elem_offset..m.elem_offset + len].to_vec()
}

fn precompute_rotary_bf16(seq_len: usize, head_dim: usize, stream: &CudaStream) -> (DeviceBuf<u16>, DeviceBuf<u16>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / 100000.0f64.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos_f = Vec::with_capacity(seq_len * half);
    let mut sin_f = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        for &w in &inv_freq {
            let ang = (t as f64) * w;
            cos_f.push(ang.cos() as f32);
            sin_f.push(ang.sin() as f32);
        }
    }
    let mut cos_dev_f32 = DeviceBuf::alloc(cos_f.len());
    let mut sin_dev_f32 = DeviceBuf::alloc(sin_f.len());
    cos_dev_f32.copy_from_slice_sync(&cos_f);
    sin_dev_f32.copy_from_slice_sync(&sin_f);
    let mut cos_bf = DeviceBuf::alloc(cos_f.len());
    let mut sin_bf = DeviceBuf::alloc(sin_f.len());
    unsafe {
        launch_f32_to_bf16(cos_dev_f32.as_ptr(), cos_bf.as_mut_ptr(), cos_f.len(), stream.raw);
        launch_f32_to_bf16(sin_dev_f32.as_ptr(), sin_bf.as_mut_ptr(), sin_f.len(), stream.raw);
    }
    stream.sync();
    (cos_bf, sin_bf)
}

fn read_u32_vec(r: &mut BufReader<File>, n: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).expect("read u32");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32_vec(r: &mut BufReader<File>, n: usize) -> Vec<i32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).expect("read i32");
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_f32_vec(r: &mut BufReader<File>, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).expect("read f32");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn l2_norm(a: &[f32]) -> f64 {
    a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn fp8_quant_row(
    src: *const u16,
    dst: *mut u8,
    amax_tmp: *mut f32,
    scale_out: *mut f32,
    elems: usize,
    is_e5m2: bool,
    stream: &CudaStream,
) {
    unsafe {
        launch_absmax_bf16(src, amax_tmp, elems, stream.raw);
        launch_quant_fp8_row(src, dst, amax_tmp, scale_out, elems, if is_e5m2 { 1 } else { 0 }, stream.raw);
    }
}

fn fp8_quant_2d(
    src: *const u16,
    dst_row: *mut u8,
    dst_t: *mut u8,
    amax_tmp: *mut f32,
    scale_out: *mut f32,
    rows: usize,
    cols: usize,
    is_e5m2: bool,
    stream: &CudaStream,
) {
    unsafe {
        launch_absmax_bf16(src, amax_tmp, rows * cols, stream.raw);
        launch_quant_fp8_2d_t(
            src,
            dst_row,
            dst_t,
            amax_tmp,
            scale_out,
            rows as c_int,
            cols as c_int,
            if is_e5m2 { 1 } else { 0 },
            stream.raw,
        );
    }
}

fn linear_fwd_helper(
    opt: &MuonAdamW,
    rt: TrainRuntimeOpts,
    fp8_opt: &mut Option<Fp8State>,
    use_cached_a: bool,
    x_bf16: *const u16,
    m_ref: MatrixRef,
    fw_fn: fn(&Fp8LayerWeights) -> &Fp8Weight,
    layer_idx: usize,
    out_bf16: *mut u16,
    m: usize,
    n: usize,
    k: usize,
    cublas: &CublasHandle,
    cublas_lt: &CublasLtHandle,
    stream: &CudaStream,
) {
    if let Some(ref mut fp8) = *fp8_opt {
        if !use_cached_a {
            fp8_quant_row(
                x_bf16,
                fp8.a_fp8.as_mut_ptr(),
                fp8.amax_tmp.as_mut_ptr(),
                fp8.scale_a.as_mut_ptr(),
                m * k,
                false,
                stream,
            );
        }
        let fw = fw_fn(&fp8.layers[layer_idx]);
        cublas_lt.gemm_row_fp8_tn(
            m,
            n,
            k,
            1.0,
            fp8.a_fp8.as_ptr(),
            CUDA_R_8F_E4M3,
            fp8.scale_a.as_ptr(),
            fw.w.as_ptr(),
            CUDA_R_8F_E4M3,
            fw.scale.as_ptr(),
            0.0,
            out_bf16 as *mut c_void,
            false,
            rt.fp8_fast_accum,
            stream,
        );
    } else {
        cublas.gemm_row_bf16(
            false,
            true,
            m,
            n,
            k,
            1.0,
            x_bf16,
            k,
            muon_w_ptr(opt, m_ref),
            k,
            0.0,
            out_bf16 as *mut c_void,
            false,
            n,
        );
    }
}

fn linear_bwd_helper(
    opt: &mut MuonAdamW,
    rt: TrainRuntimeOpts,
    fp8_opt: &mut Option<Fp8State>,
    use_cached_xt: bool,
    dy_bf16: *const u16,
    x_bf16: *const u16,
    m_ref: MatrixRef,
    fw_fn: fn(&Fp8LayerWeights) -> &Fp8Weight,
    layer_idx: usize,
    dx_out_bf16: *mut u16,
    dx_scratch_bf16: *mut u16,
    accum_dx: bool,
    m_bt: usize,
    n_out: usize,
    k_in: usize,
    cublas: &CublasHandle,
    cublas_lt: &CublasLtHandle,
    stream: &CudaStream,
) {
    if let Some(ref mut fp8) = *fp8_opt {
        fp8_quant_2d(
            dy_bf16,
            fp8.b_fp8.as_mut_ptr(),
            fp8.b_t_fp8.as_mut_ptr(),
            fp8.amax_tmp.as_mut_ptr(),
            fp8.scale_b.as_mut_ptr(),
            m_bt,
            n_out,
            true,
            stream,
        );
        let dx_dst = if accum_dx { dx_scratch_bf16 } else { dx_out_bf16 };
        {
            let fw = fw_fn(&fp8.layers[layer_idx]);
            cublas_lt.gemm_row_fp8_tn(
                m_bt,
                k_in,
                n_out,
                1.0,
                fp8.b_fp8.as_ptr(),
                CUDA_R_8F_E5M2,
                fp8.scale_b.as_ptr(),
                fw.wt.as_ptr(),
                CUDA_R_8F_E4M3,
                fw.scale.as_ptr(),
                0.0,
                dx_dst as *mut c_void,
                false,
                rt.fp8_fast_accum,
                stream,
            );
        }
        if accum_dx {
            unsafe {
                launch_add_bf16(dx_out_bf16, dx_scratch_bf16, dx_out_bf16, m_bt * k_in, stream.raw);
            }
        }
        if !use_cached_xt {
            fp8_quant_2d(
                x_bf16,
                std::ptr::null_mut(),
                fp8.a_t_fp8.as_mut_ptr(),
                fp8.amax_tmp.as_mut_ptr(),
                fp8.scale_a.as_mut_ptr(),
                m_bt,
                k_in,
                false,
                stream,
            );
        }
        let dw = muon_dw_ptr(opt, m_ref);
        cublas_lt.gemm_row_fp8_tn(
            n_out,
            k_in,
            m_bt,
            1.0,
            fp8.b_t_fp8.as_ptr(),
            CUDA_R_8F_E5M2,
            fp8.scale_b.as_ptr(),
            fp8.a_t_fp8.as_ptr(),
            CUDA_R_8F_E4M3,
            fp8.scale_a.as_ptr(),
            1.0,
            dw as *mut c_void,
            true,
            rt.fp8_fast_accum,
            stream,
        );
    } else {
        let w = muon_w_ptr(opt, m_ref);
        cublas.gemm_row_bf16(
            false,
            false,
            m_bt,
            k_in,
            n_out,
            1.0,
            dy_bf16,
            n_out,
            w,
            k_in,
            if accum_dx { 1.0 } else { 0.0 },
            dx_out_bf16 as *mut c_void,
            false,
            k_in,
        );
        let dw = muon_dw_ptr(opt, m_ref);
        cublas.gemm_row_bf16(
            true,
            false,
            n_out,
            k_in,
            m_bt,
            1.0,
            dy_bf16,
            n_out,
            x_bf16,
            k_in,
            1.0,
            dw as *mut c_void,
            true,
            k_in,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::maybe_build_doc_ids;

    #[test]
    fn test_maybe_build_doc_ids() {
        let inputs = [99, 10, 11, 99, 20, 99, 30, 31];
        assert_eq!(maybe_build_doc_ids(false, &inputs, 2, 4, 99), None);
        assert_eq!(
            maybe_build_doc_ids(true, &inputs, 2, 4, 99),
            Some(vec![0, 0, 0, 1, 0, 1, 1, 1])
        );
    }
}

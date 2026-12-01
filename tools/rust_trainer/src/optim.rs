//! Combined MuonAdamW GPU optimizer matching mesosfer/model/optim.py,
//! extended with active-row sparse AdamW for massive vocabularies.

#![allow(dead_code)]

use crate::cuda::{
    launch_adamw_step_f32, launch_f32_to_bf16, launch_muon_cautious_update,
    launch_muon_nesterov_prep, launch_muon_normalize_bf16, launch_muon_normuon_pass1,
    launch_muon_polar_lincomb, launch_muon_polar_update_x, launch_scale_f32,
    launch_sparse_emb_adamw_step_f32, launch_sum_sq_f32, launch_zero_active_rows_f32, CublasHandle,
    CudaStream, DeviceBuf,
};
use std::os::raw::c_int;

const POLAR_EXPRESS_COEFFS: [(f32, f32, f32); 5] = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
];

pub struct AdamWGroup {
    pub name: String,
    pub len: usize,
    pub rows: usize,
    pub cols: usize,
    pub is_embedding: bool,
    pub params_f32: DeviceBuf<f32>,
    pub params_bf16: Option<DeviceBuf<u16>>,
    pub grads_f32: DeviceBuf<f32>,
    pub m_f32: DeviceBuf<f32>,
    pub v_f32: DeviceBuf<f32>,
    pub active_mask: Option<DeviceBuf<u8>>,
    pub last_step: Option<DeviceBuf<i32>>,
    pub step_count: i32,
    pub initial_lr: f32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
}

impl AdamWGroup {
    pub fn new_dense(
        name: impl Into<String>,
        len: usize,
        keep_bf16_copy: bool,
        initial_lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        stream: &CudaStream,
    ) -> Self {
        Self {
            name: name.into(),
            len,
            rows: len,
            cols: 1,
            is_embedding: false,
            params_f32: DeviceBuf::alloc_zeroed(len, stream),
            params_bf16: if keep_bf16_copy {
                Some(DeviceBuf::alloc_zeroed(len, stream))
            } else {
                None
            },
            grads_f32: DeviceBuf::alloc_zeroed(len, stream),
            m_f32: DeviceBuf::alloc_zeroed(len, stream),
            v_f32: DeviceBuf::alloc_zeroed(len, stream),
            active_mask: None,
            last_step: None,
            step_count: 0,
            initial_lr,
            lr: initial_lr,
            beta1,
            beta2,
            eps,
            wd,
        }
    }

    pub fn new_embedding(
        name: impl Into<String>,
        vocab: usize,
        dim: usize,
        initial_lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        stream: &CudaStream,
    ) -> Self {
        let len = vocab * dim;
        Self {
            name: name.into(),
            len,
            rows: vocab,
            cols: dim,
            is_embedding: true,
            params_f32: DeviceBuf::alloc_zeroed(len, stream),
            params_bf16: None,
            grads_f32: DeviceBuf::alloc_zeroed(len, stream),
            m_f32: DeviceBuf::alloc_zeroed(len, stream),
            v_f32: DeviceBuf::alloc_zeroed(len, stream),
            active_mask: Some(DeviceBuf::alloc_zeroed(vocab, stream)),
            last_step: Some(DeviceBuf::alloc_zeroed(vocab, stream)),
            step_count: 0,
            initial_lr,
            lr: initial_lr,
            beta1,
            beta2,
            eps,
            wd,
        }
    }

    pub fn sync_bf16_cache(&mut self, stream: &CudaStream) {
        if let Some(ref mut bf) = self.params_bf16 {
            unsafe {
                launch_f32_to_bf16(self.params_f32.as_ptr(), bf.as_mut_ptr(), self.len, stream.raw);
            }
        }
    }

    pub fn zero_grad(&mut self, sparse_emb: bool, stream: &CudaStream) {
        if self.is_embedding && sparse_emb {
            if let Some(ref mut mask) = self.active_mask {
                unsafe {
                    launch_zero_active_rows_f32(
                        self.grads_f32.as_mut_ptr(),
                        mask.as_ptr(),
                        self.rows as i64,
                        self.cols as i64,
                        stream.raw,
                    );
                }
                mask.zero_async(stream);
            }
        } else {
            self.grads_f32.zero_async(stream);
            if let Some(ref mask) = self.active_mask {
                mask.zero_async(stream);
            }
        }
    }

    pub fn step(&mut self, sparse_emb: bool, stream: &CudaStream) {
        if self.len == 0 {
            return;
        }
        self.step_count += 1;
        if self.is_embedding && sparse_emb {
            let mask = self.active_mask.as_mut().expect("active_mask missing");
            let last = self.last_step.as_mut().expect("last_step missing");
            unsafe {
                launch_sparse_emb_adamw_step_f32(
                    self.params_f32.as_mut_ptr(),
                    self.grads_f32.as_mut_ptr(),
                    self.m_f32.as_mut_ptr(),
                    self.v_f32.as_mut_ptr(),
                    mask.as_ptr(),
                    last.as_mut_ptr(),
                    self.rows as i64,
                    self.cols as i64,
                    self.step_count,
                    self.lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    self.wd,
                    stream.raw,
                );
            }
            // Active gradient rows were cleared inside k_sparse_emb_adamw_step_f32; reset mask now.
            mask.zero_async(stream);
        } else {
            let bias1 = 1.0f32 - self.beta1.powi(self.step_count);
            let bias2 = 1.0f32 - self.beta2.powi(self.step_count);
            unsafe {
                launch_adamw_step_f32(
                    self.params_f32.as_mut_ptr(),
                    self.grads_f32.as_ptr(),
                    self.m_f32.as_mut_ptr(),
                    self.v_f32.as_mut_ptr(),
                    self.len,
                    self.lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    self.wd,
                    bias1,
                    bias2,
                    stream.raw,
                );
            }
            self.sync_bf16_cache(stream);
        }
    }
}

pub struct MuonGroup {
    pub k: usize,
    pub rows: usize,
    pub cols: usize,
    pub params_f32: DeviceBuf<f32>,
    pub params_bf16: DeviceBuf<u16>,
    pub grads_f32: DeviceBuf<f32>,
    pub mom_f32: DeviceBuf<f32>,
    pub sec_mom_f32: DeviceBuf<f32>,
    pub x_a: DeviceBuf<u16>,
    pub x_b: DeviceBuf<u16>,
    pub x_prod: DeviceBuf<u16>,
    pub a_mat: DeviceBuf<u16>,
    pub aa_mat: DeviceBuf<u16>,
    pub b_mat: DeviceBuf<u16>,
    pub v_mean: DeviceBuf<f32>,
    pub mat_sq_norms: DeviceBuf<f32>,
    pub v_norm_sq: DeviceBuf<f32>,
    pub v_norm_new_sq: DeviceBuf<f32>,
    pub initial_lr: f32,
    pub lr: f32,
    pub momentum: f32,
    pub beta2: f32,
    pub wd: f32,
}

impl MuonGroup {
    pub fn new(
        k: usize,
        rows: usize,
        cols: usize,
        initial_lr: f32,
        beta2: f32,
        wd: f32,
        stream: &CudaStream,
    ) -> Self {
        let total = k * rows * cols;
        let s = rows.min(cols);
        let n_slices = if rows >= cols { rows } else { cols };
        Self {
            k,
            rows,
            cols,
            params_f32: DeviceBuf::alloc_zeroed(total, stream),
            params_bf16: DeviceBuf::alloc_zeroed(total, stream),
            grads_f32: DeviceBuf::alloc_zeroed(total, stream),
            mom_f32: DeviceBuf::alloc_zeroed(total, stream),
            sec_mom_f32: DeviceBuf::alloc_zeroed(k * n_slices, stream),
            x_a: DeviceBuf::alloc(total),
            x_b: DeviceBuf::alloc(total),
            x_prod: DeviceBuf::alloc(total),
            a_mat: DeviceBuf::alloc(k * s * s),
            aa_mat: DeviceBuf::alloc(k * s * s),
            b_mat: DeviceBuf::alloc(k * s * s),
            v_mean: DeviceBuf::alloc(k * n_slices),
            mat_sq_norms: DeviceBuf::alloc_zeroed(k, stream),
            v_norm_sq: DeviceBuf::alloc_zeroed(k, stream),
            v_norm_new_sq: DeviceBuf::alloc_zeroed(k, stream),
            initial_lr,
            lr: initial_lr,
            momentum: 0.95,
            beta2,
            wd,
        }
    }

    pub fn sync_bf16_cache(&mut self, stream: &CudaStream) {
        unsafe {
            launch_f32_to_bf16(
                self.params_f32.as_ptr(),
                self.params_bf16.as_mut_ptr(),
                self.k * self.rows * self.cols,
                stream.raw,
            );
        }
    }

    pub fn mat_offset_elems(&self, idx: usize) -> usize {
        idx * self.rows * self.cols
    }

    pub fn step(&mut self, cublas: &CublasHandle, stream: &CudaStream) {
        if self.k == 0 {
            return;
        }
        let k = self.k;
        let r = self.rows;
        let c = self.cols;
        let mat_elems = r * c;
        let total = k * mat_elems;
        let tall = r > c;
        let s = if tall { c } else { r };
        let s2 = s * s;

        self.mat_sq_norms.zero_async(stream);
        unsafe {
            launch_muon_nesterov_prep(
                self.grads_f32.as_ptr(),
                self.mom_f32.as_mut_ptr(),
                self.x_a.as_mut_ptr(),
                self.mat_sq_norms.as_mut_ptr(),
                k as c_int,
                mat_elems as c_int,
                self.momentum,
                stream.raw,
            );
            launch_muon_normalize_bf16(
                self.x_a.as_mut_ptr(),
                self.mat_sq_norms.as_ptr(),
                k as c_int,
                mat_elems as c_int,
                stream.raw,
            );
        }

        let mut x_in = self.x_a.as_mut_ptr();
        let mut x_out = self.x_b.as_mut_ptr();
        for &(a_c, b_c, c_c) in &POLAR_EXPRESS_COEFFS {
            if tall {
                cublas.gemm_strided_batched_row_bf16(
                    true,
                    false,
                    c,
                    c,
                    r,
                    1.0,
                    x_in,
                    c,
                    mat_elems,
                    x_in,
                    c,
                    mat_elems,
                    0.0,
                    self.a_mat.as_mut_ptr() as *mut _,
                    false,
                    c,
                    s2,
                    k,
                );
            } else {
                cublas.gemm_strided_batched_row_bf16(
                    false,
                    true,
                    r,
                    r,
                    c,
                    1.0,
                    x_in,
                    c,
                    mat_elems,
                    x_in,
                    c,
                    mat_elems,
                    0.0,
                    self.a_mat.as_mut_ptr() as *mut _,
                    false,
                    r,
                    s2,
                    k,
                );
            }
            cublas.gemm_strided_batched_row_bf16(
                false,
                false,
                s,
                s,
                s,
                1.0,
                self.a_mat.as_ptr(),
                s,
                s2,
                self.a_mat.as_ptr(),
                s,
                s2,
                0.0,
                self.aa_mat.as_mut_ptr() as *mut _,
                false,
                s,
                s2,
                k,
            );
            unsafe {
                launch_muon_polar_lincomb(
                    self.a_mat.as_ptr(),
                    self.aa_mat.as_ptr(),
                    self.b_mat.as_mut_ptr(),
                    k * s2,
                    b_c,
                    c_c,
                    stream.raw,
                );
            }
            if tall {
                cublas.gemm_strided_batched_row_bf16(
                    false,
                    false,
                    r,
                    c,
                    c,
                    1.0,
                    x_in,
                    c,
                    mat_elems,
                    self.b_mat.as_ptr(),
                    c,
                    s2,
                    0.0,
                    self.x_prod.as_mut_ptr() as *mut _,
                    false,
                    c,
                    mat_elems,
                    k,
                );
            } else {
                cublas.gemm_strided_batched_row_bf16(
                    false,
                    false,
                    r,
                    c,
                    r,
                    1.0,
                    self.b_mat.as_ptr(),
                    r,
                    s2,
                    x_in,
                    c,
                    mat_elems,
                    0.0,
                    self.x_prod.as_mut_ptr() as *mut _,
                    false,
                    c,
                    mat_elems,
                    k,
                );
            }
            unsafe {
                launch_muon_polar_update_x(
                    x_in,
                    self.x_prod.as_ptr(),
                    x_out,
                    total,
                    a_c,
                    stream.raw,
                );
            }
            std::mem::swap(&mut x_in, &mut x_out);
        }

        self.v_norm_sq.zero_async(stream);
        self.v_norm_new_sq.zero_async(stream);
        let lr_eff = self.lr * ((r as f32 / c as f32).max(1.0)).sqrt();
        unsafe {
            launch_muon_normuon_pass1(
                x_in,
                self.v_mean.as_mut_ptr(),
                self.sec_mom_f32.as_mut_ptr(),
                self.v_norm_sq.as_mut_ptr(),
                self.v_norm_new_sq.as_mut_ptr(),
                k as c_int,
                r as c_int,
                c as c_int,
                self.beta2,
                stream.raw,
            );
            launch_muon_cautious_update(
                self.params_f32.as_mut_ptr(),
                x_in,
                self.sec_mom_f32.as_ptr(),
                self.v_norm_sq.as_ptr(),
                self.v_norm_new_sq.as_ptr(),
                k as c_int,
                r as c_int,
                c as c_int,
                lr_eff,
                self.wd,
                stream.raw,
            );
        }
        self.sync_bf16_cache(stream);
    }
}

pub struct MuonAdamW {
    pub adamw_groups: Vec<AdamWGroup>,
    pub muon_groups: Vec<MuonGroup>,
    pub grad_sq_scratch: DeviceBuf<f32>,
}

impl MuonAdamW {
    pub fn new(adamw_groups: Vec<AdamWGroup>, muon_groups: Vec<MuonGroup>, stream: &CudaStream) -> Self {
        Self {
            adamw_groups,
            muon_groups,
            grad_sq_scratch: DeviceBuf::alloc_zeroed(1, stream),
        }
    }

    pub fn sync_all_bf16_caches(&mut self, stream: &CudaStream) {
        for g in &mut self.adamw_groups {
            g.sync_bf16_cache(stream);
        }
        for g in &mut self.muon_groups {
            g.sync_bf16_cache(stream);
        }
    }

    pub fn zero_grads(&mut self, sparse_emb: bool, stream: &CudaStream) {
        for g in &mut self.adamw_groups {
            g.zero_grad(sparse_emb, stream);
        }
        for g in &mut self.muon_groups {
            g.grads_f32.zero_async(stream);
        }
    }

    pub fn global_grad_norm(&mut self, stream: &CudaStream) -> f32 {
        self.grad_sq_scratch.zero_async(stream);
        let out_ptr = self.grad_sq_scratch.as_mut_ptr();
        for g in &self.adamw_groups {
            if g.len > 0 {
                unsafe {
                    launch_sum_sq_f32(g.grads_f32.as_ptr(), out_ptr, g.len, stream.raw);
                }
            }
        }
        for g in &self.muon_groups {
            let n = g.k * g.rows * g.cols;
            if n > 0 {
                unsafe {
                    launch_sum_sq_f32(g.grads_f32.as_ptr(), out_ptr, n, stream.raw);
                }
            }
        }
        let host = self.grad_sq_scratch.copy_to_vec_sync();
        host[0].sqrt()
    }

    pub fn clip_grads(&mut self, max_norm: f32, stream: &CudaStream) -> (f32, bool) {
        if max_norm <= 0.0 {
            return (0.0, true);
        }
        let norm = self.global_grad_norm(stream);
        if !norm.is_finite() {
            return (norm, false);
        }
        if norm > max_norm {
            let scale = max_norm / (norm + 1e-6);
            for g in &mut self.adamw_groups {
                if g.len > 0 {
                    unsafe {
                        launch_scale_f32(g.grads_f32.as_mut_ptr(), scale, g.len, stream.raw);
                    }
                }
            }
            for g in &mut self.muon_groups {
                let n = g.k * g.rows * g.cols;
                if n > 0 {
                    unsafe {
                        launch_scale_f32(g.grads_f32.as_mut_ptr(), scale, n, stream.raw);
                    }
                }
            }
        }
        (norm, true)
    }

    pub fn step(
        &mut self,
        lrm: f32,
        muon_momentum: f32,
        muon_weight_decay: f32,
        sparse_emb: bool,
        cublas: &CublasHandle,
        stream: &CudaStream,
    ) {
        for g in &mut self.adamw_groups {
            g.lr = g.initial_lr * lrm;
            g.step(sparse_emb, stream);
        }
        for g in &mut self.muon_groups {
            g.lr = g.initial_lr * lrm;
            g.momentum = muon_momentum;
            g.wd = muon_weight_decay;
            g.step(cublas, stream);
        }
    }

    pub fn save_weights(&self, path: &std::path::Path) {
        use std::io::{BufWriter, Write};
        let mut w = BufWriter::new(std::fs::File::create(path).expect("create weights.bin"));
        w.write_all(b"MSFW0001").unwrap();
        w.write_all(&(self.adamw_groups.len() as u32).to_le_bytes()).unwrap();
        w.write_all(&(self.muon_groups.len() as u32).to_le_bytes()).unwrap();
        for g in &self.adamw_groups {
            let v = g.params_f32.copy_to_vec_sync();
            w.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            w.write_all(bytes).unwrap();
        }
        for g in &self.muon_groups {
            let v = g.params_f32.copy_to_vec_sync();
            w.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            w.write_all(bytes).unwrap();
        }
        w.flush().unwrap();
    }

    pub fn load_weights(&mut self, path: &std::path::Path, stream: &CudaStream) {
        use std::io::{BufReader, Read};
        let mut r = BufReader::new(std::fs::File::open(path).expect("open weights.bin"));
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"MSFW0001", "invalid weights.bin magic");
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).unwrap();
        let n_adam = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let n_muon = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        assert_eq!(n_adam, self.adamw_groups.len(), "adamw group count mismatch");
        assert_eq!(n_muon, self.muon_groups.len(), "muon group count mismatch");
        for g in &mut self.adamw_groups {
            let mut lbuf = [0u8; 8];
            r.read_exact(&mut lbuf).unwrap();
            let n = u64::from_le_bytes(lbuf) as usize;
            assert_eq!(n, g.len, "adamw group {} len mismatch", g.name);
            let mut v = vec![0.0f32; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes).unwrap();
            g.params_f32.copy_from_slice_sync(&v);
        }
        for g in &mut self.muon_groups {
            let mut lbuf = [0u8; 8];
            r.read_exact(&mut lbuf).unwrap();
            let n = u64::from_le_bytes(lbuf) as usize;
            assert_eq!(n, g.k * g.rows * g.cols, "muon group len mismatch");
            let mut v = vec![0.0f32; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes).unwrap();
            g.params_f32.copy_from_slice_sync(&v);
        }
        self.sync_all_bf16_caches(stream);
        stream.sync();
    }

    pub fn save_optim(&self, path: &std::path::Path) {
        use std::io::{BufWriter, Write};
        let mut w = BufWriter::new(std::fs::File::create(path).expect("create optim.bin"));
        w.write_all(b"MSFO0001").unwrap();
        w.write_all(&(self.adamw_groups.len() as u32).to_le_bytes()).unwrap();
        w.write_all(&(self.muon_groups.len() as u32).to_le_bytes()).unwrap();
        for g in &self.adamw_groups {
            w.write_all(&g.step_count.to_le_bytes()).unwrap();
            let m = g.m_f32.copy_to_vec_sync();
            let v = g.v_f32.copy_to_vec_sync();
            w.write_all(&(m.len() as u64).to_le_bytes()).unwrap();
            let mb = unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u8, m.len() * 4) };
            let vb = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            w.write_all(mb).unwrap();
            w.write_all(vb).unwrap();
            if let Some(ref ls) = g.last_step {
                let lv = ls.copy_to_vec_sync();
                w.write_all(&(lv.len() as u64).to_le_bytes()).unwrap();
                let lb = unsafe { std::slice::from_raw_parts(lv.as_ptr() as *const u8, lv.len() * 4) };
                w.write_all(lb).unwrap();
            } else {
                w.write_all(&0u64.to_le_bytes()).unwrap();
            }
        }
        for g in &self.muon_groups {
            let mom = g.mom_f32.copy_to_vec_sync();
            let sm = g.sec_mom_f32.copy_to_vec_sync();
            w.write_all(&(mom.len() as u64).to_le_bytes()).unwrap();
            w.write_all(&(sm.len() as u64).to_le_bytes()).unwrap();
            let mb = unsafe { std::slice::from_raw_parts(mom.as_ptr() as *const u8, mom.len() * 4) };
            let sb = unsafe { std::slice::from_raw_parts(sm.as_ptr() as *const u8, sm.len() * 4) };
            w.write_all(mb).unwrap();
            w.write_all(sb).unwrap();
        }
        w.flush().unwrap();
    }

    pub fn load_optim(&mut self, path: &std::path::Path, stream: &CudaStream) {
        self.load_optim_impl(path, false, stream);
    }

    /// Warm-start load of optimizer momentum buffers (`MSFO0001`): synchronizes sparse embedding
    /// `last_step` to `step_count` (decaying stale sparse moments) so unseen SFT special tokens
    /// never suffer retroactive `step_count`-step weight decay on step 1.
    pub fn load_optim_warmstart(&mut self, path: &std::path::Path, stream: &CudaStream) {
        self.load_optim_impl(path, true, stream);
    }

    fn load_optim_impl(&mut self, path: &std::path::Path, warmstart_sync_sparse: bool, stream: &CudaStream) {
        use std::io::{BufReader, Read};
        let mut r = BufReader::new(std::fs::File::open(path).expect("open optim.bin"));
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"MSFO0001", "invalid optim.bin magic");
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).unwrap();
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize, self.adamw_groups.len());
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize, self.muon_groups.len());
        for g in &mut self.adamw_groups {
            let mut sc = [0u8; 4];
            let mut lbuf = [0u8; 8];
            r.read_exact(&mut sc).unwrap();
            g.step_count = i32::from_le_bytes(sc);
            r.read_exact(&mut lbuf).unwrap();
            let n = u64::from_le_bytes(lbuf) as usize;
            assert_eq!(n, g.len);
            let mut m = vec![0.0f32; n];
            let mut v = vec![0.0f32; n];
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(m.as_mut_ptr() as *mut u8, n * 4) }).unwrap();
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) }).unwrap();
            r.read_exact(&mut lbuf).unwrap();
            let ls_len = u64::from_le_bytes(lbuf) as usize;
            let mut lv = if ls_len > 0 {
                let mut v_ls = vec![0i32; ls_len];
                r.read_exact(unsafe { std::slice::from_raw_parts_mut(v_ls.as_mut_ptr() as *mut u8, ls_len * 4) }).unwrap();
                Some(v_ls)
            } else {
                None
            };
            if warmstart_sync_sparse && g.is_embedding {
                if let Some(ref mut v_ls) = lv {
                    sync_sparse_emb_moments_for_warmstart(
                        &mut m,
                        &mut v,
                        v_ls,
                        g.step_count,
                        g.rows,
                        g.cols,
                        g.beta1,
                        g.beta2,
                    );
                }
            }
            g.m_f32.copy_from_slice_sync(&m);
            g.v_f32.copy_from_slice_sync(&v);
            if let Some(v_ls) = lv {
                g.last_step.as_mut().expect("last_step missing").copy_from_slice_sync(&v_ls);
            }
            if let Some(ref mask) = g.active_mask {
                mask.zero_async(stream);
            }
        }
        for g in &mut self.muon_groups {
            let mut b1 = [0u8; 8];
            let mut b2 = [0u8; 8];
            r.read_exact(&mut b1).unwrap();
            r.read_exact(&mut b2).unwrap();
            let n1 = u64::from_le_bytes(b1) as usize;
            let n2 = u64::from_le_bytes(b2) as usize;
            let mut mom = vec![0.0f32; n1];
            let mut sm = vec![0.0f32; n2];
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(mom.as_mut_ptr() as *mut u8, n1 * 4) }).unwrap();
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(sm.as_mut_ptr() as *mut u8, n2 * 4) }).unwrap();
            g.mom_f32.copy_from_slice_sync(&mom);
            g.sec_mom_f32.copy_from_slice_sync(&sm);
        }
        stream.sync();
    }
}

pub fn sync_sparse_emb_moments_for_warmstart(
    m: &mut [f32],
    v: &mut [f32],
    last_step: &mut [i32],
    step_count: i32,
    rows: usize,
    cols: usize,
    beta1: f32,
    beta2: f32,
) {
    assert_eq!(last_step.len(), rows);
    assert_eq!(m.len(), rows * cols);
    assert_eq!(v.len(), rows * cols);
    let was_sparse = last_step.iter().any(|&s| s > 0);
    for r in 0..rows {
        let prev = last_step[r];
        if was_sparse {
            let start = r * cols;
            let end = start + cols;
            if prev <= 0 {
                // Unseen token (e.g., SFT special tokens): clean zero moments, no stale decay
                m[start..end].fill(0.0);
                v[start..end].fill(0.0);
            } else if prev < step_count {
                let dt = step_count - prev;
                let b1 = beta1.powi(dt);
                let b2 = beta2.powi(dt);
                for x in &mut m[start..end] {
                    *x *= b1;
                }
                for x in &mut v[start..end] {
                    *x *= b2;
                }
            }
        }
        // Align every row to step_count so step 1 of SFT always has dt = 1 (zero retroactive WD!)
        last_step[r] = step_count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sync_sparse_emb_moments_for_warmstart() {
        // 3 rows x 2 cols from a sparse pretrain checkpoint at step 46080:
        // row 0: unseen SFT special token (last_step = 0)
        // row 1: stale rare token (last_step = 46070, dt = 10)
        // row 2: active token on last step (last_step = 46080, dt = 0)
        let mut m = vec![1.0, 2.0, 4.0, 8.0, 3.0, 5.0];
        let mut v = vec![1.0, 2.0, 4.0, 8.0, 3.0, 5.0];
        let mut ls = vec![0, 46070, 46080];
        sync_sparse_emb_moments_for_warmstart(&mut m, &mut v, &mut ls, 46080, 3, 2, 0.8, 0.995);
        assert_eq!(ls, vec![46080, 46080, 46080]);
        assert_eq!(&m[0..2], &[0.0, 0.0]);
        assert_eq!(&v[0..2], &[0.0, 0.0]);
        assert!((m[2] - 4.0 * 0.8f32.powi(10)).abs() < 1e-5);
        assert!((v[2] - 4.0 * 0.995f32.powi(10)).abs() < 1e-5);
        assert_eq!(&m[4..6], &[3.0, 5.0]);

        // Dense pretrain checkpoint (all last_step == 0): keep m/v intact, set last_step = step_count
        let mut md = vec![1.0, 2.0, 3.0, 4.0];
        let mut vd = vec![5.0, 6.0, 7.0, 8.0];
        let mut lsd = vec![0, 0];
        sync_sparse_emb_moments_for_warmstart(&mut md, &mut vd, &mut lsd, 1000, 2, 2, 0.8, 0.995);
        assert_eq!(lsd, vec![1000, 1000]);
        assert_eq!(md, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(vd, vec![5.0, 6.0, 7.0, 8.0]);
    }
}

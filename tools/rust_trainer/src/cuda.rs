//! Raw CUDA runtime, cuBLAS Tensor Core GEMM, and custom kernel FFI wrappers.

#![allow(dead_code, non_camel_case_types, clippy::too_many_arguments)]

use std::ffi::CStr;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_int, c_longlong, c_void};
use std::ptr;

pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;
pub type cublasHandle_t = *mut c_void;

// Verified against CUDA 13.0 (/usr/local/cuda/include/{driver_types.h,library_types.h,cublas_api.h})
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_HOST_ALLOC_DEFAULT: u32 = 0x00;
pub const CUDA_STREAM_DEFAULT: u32 = 0x00;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_COMPUTE_32F: c_int = 68;

extern "C" {
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> c_int;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    fn cudaMemsetAsync(dev_ptr: *mut c_void, value: c_int, count: usize, stream: cudaStream_t) -> c_int;
    fn cudaStreamCreateWithFlags(p_stream: *mut cudaStream_t, flags: u32) -> c_int;
    fn cudaStreamDestroy(stream: cudaStream_t) -> c_int;
    fn cudaStreamSynchronize(stream: cudaStream_t) -> c_int;
    fn cudaDeviceSynchronize() -> c_int;
    fn cudaGetLastError() -> c_int;
    fn cudaGetErrorString(error: c_int) -> *const c_char;
    fn cudaEventCreate(event: *mut cudaEvent_t) -> c_int;
    fn cudaEventDestroy(event: cudaEvent_t) -> c_int;
    fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> c_int;
    fn cudaEventSynchronize(event: cudaEvent_t) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;

    fn cublasCreate_v2(handle: *mut cublasHandle_t) -> c_int;
    fn cublasDestroy_v2(handle: cublasHandle_t) -> c_int;
    fn cublasSetStream_v2(handle: cublasHandle_t, stream: cudaStream_t) -> c_int;
    fn cublasGemmEx(
        handle: cublasHandle_t,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        A: *const c_void,
        Atype: c_int,
        lda: c_int,
        B: *const c_void,
        Btype: c_int,
        ldb: c_int,
        beta: *const c_void,
        C: *mut c_void,
        Ctype: c_int,
        ldc: c_int,
        computeType: c_int,
        algo: c_int,
    ) -> c_int;
    fn cublasGemmStridedBatchedEx(
        handle: cublasHandle_t,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        A: *const c_void,
        Atype: c_int,
        lda: c_int,
        strideA: c_longlong,
        B: *const c_void,
        Btype: c_int,
        ldb: c_int,
        strideB: c_longlong,
        beta: *const c_void,
        C: *mut c_void,
        Ctype: c_int,
        ldc: c_int,
        strideC: c_longlong,
        batchCount: c_int,
        computeType: c_int,
        algo: c_int,
    ) -> c_int;

    // Custom sm_89 CUDA kernel launchers from cuda/kernels.cu
    pub fn launch_f32_to_bf16(src: *const f32, dst: *mut u16, n: usize, s: cudaStream_t);
    pub fn launch_bf16_to_f32(src: *const u16, dst: *mut f32, n: usize, s: cudaStream_t);
    pub fn launch_add_bf16(a: *const u16, b: *const u16, out: *mut u16, n: usize, s: cudaStream_t);
    pub fn launch_scale_bf16(x: *mut u16, scale: f32, n: usize, s: cudaStream_t);
    pub fn launch_emb_gather_bf16(
        w: *const f32,
        idx: *const i32,
        out: *mut u16,
        n_tok: i64,
        dim: i64,
        s: cudaStream_t,
    );
    pub fn launch_emb_scatter_add_f32(
        dout: *const u16,
        idx: *const i32,
        dw: *mut f32,
        active_mask: *mut u8,
        n_tok: i64,
        dim: i64,
        s: cudaStream_t,
    );
    pub fn launch_zero_active_rows_f32(
        dw: *mut f32,
        active_mask: *const u8,
        vocab: i64,
        dim: i64,
        s: cudaStream_t,
    );
    pub fn launch_rmsnorm_fwd_bf16(
        x: *const u16,
        y: *mut u16,
        inv_rms: *mut f32,
        n_rows: i64,
        dim: i64,
        s: cudaStream_t,
    );
    pub fn launch_rmsnorm_bwd_bf16(
        dy: *const u16,
        y: *const u16,
        inv_rms: *const f32,
        dx: *mut u16,
        accumulate_dx: c_int,
        n_rows: i64,
        dim: i64,
        s: cudaStream_t,
    );
    pub fn launch_smear_fwd(
        x: *const u16,
        y: *mut u16,
        w_gate: *const f32,
        smear_lambda: f32,
        sig_cache: *mut f32,
        B: c_int,
        T: c_int,
        C: c_int,
        s: cudaStream_t,
    );
    pub fn launch_smear_bwd(
        dy: *const u16,
        x: *const u16,
        w_gate: *const f32,
        smear_lambda: f32,
        sig_cache: *const f32,
        dx: *mut u16,
        dw_gate: *mut f32,
        d_lambda: *mut f32,
        B: c_int,
        T: c_int,
        C: c_int,
        s: cudaStream_t,
    );
    pub fn launch_resid_x0_blend_fwd(
        x: *const u16,
        x0: *const u16,
        out: *mut u16,
        rl: f32,
        x0l: f32,
        n: usize,
        s: cudaStream_t,
    );
    pub fn launch_resid_x0_blend_bwd(
        dout: *const u16,
        x: *const u16,
        x0: *const u16,
        dx: *mut u16,
        dx0_acc: *mut u16,
        rl: f32,
        x0l: f32,
        d_rl: *mut f32,
        d_x0l: *mut f32,
        n: usize,
        s: cudaStream_t,
    );
    pub fn launch_backout_fwd(
        x: *mut u16,
        x_mid: *const u16,
        backout_lambda: f32,
        n: usize,
        s: cudaStream_t,
    );
    pub fn launch_backout_bwd(
        dx_out: *const u16,
        x_mid: *const u16,
        dx_mid_acc: *mut u16,
        backout_lambda: f32,
        d_backout_lambda: *mut f32,
        n: usize,
        s: cudaStream_t,
    );
    pub fn launch_ve_gate_add_fwd(
        v: *mut u16,
        ve: *const u16,
        x_norm: *const u16,
        w_gate: *const f32,
        sig_cache: *mut f32,
        BT: c_int,
        C: c_int,
        Hkv: c_int,
        D: c_int,
        s: cudaStream_t,
    );
    pub fn launch_ve_gate_bwd(
        dv: *const u16,
        ve: *const u16,
        x_norm: *const u16,
        w_gate: *const f32,
        sig_cache: *const f32,
        dve: *mut u16,
        dx_norm: *mut u16,
        dw_gate: *mut f32,
        BT: c_int,
        C: c_int,
        Hkv: c_int,
        D: c_int,
        s: cudaStream_t,
    );
    pub fn launch_rope_qknorm_fwd(
        inp: *const u16,
        cos_t: *const u16,
        sin_t: *const u16,
        out: *mut u16,
        inv_rms: *mut f32,
        B: c_int,
        T: c_int,
        H: c_int,
        D: c_int,
        qk_scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_rope_qknorm_bwd(
        dy: *const u16,
        y_scaled: *const u16,
        inv_rms: *const f32,
        cos_t: *const u16,
        sin_t: *const u16,
        dinp: *mut u16,
        B: c_int,
        T: c_int,
        H: c_int,
        D: c_int,
        qk_scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_gqa_expand_bf16(
        src_kv: *const u16,
        dst_q: *mut u16,
        B: c_int,
        Hq: c_int,
        Hkv: c_int,
        T: c_int,
        D: c_int,
        s: cudaStream_t,
    );
    pub fn launch_gqa_reduce_f32_to_bf16(
        src_hq_f32: *const f32,
        dst_kv: *mut u16,
        B: c_int,
        Hq: c_int,
        Hkv: c_int,
        T: c_int,
        D: c_int,
        s: cudaStream_t,
    );
    pub fn launch_transpose_bhtd_bthd_bf16(
        src: *const u16,
        dst: *mut u16,
        B: c_int,
        H: c_int,
        T: c_int,
        D: c_int,
        to_bthd: c_int,
        s: cudaStream_t,
    );
    pub fn launch_attn_softmax_strip_fwd(
        scores_f32: *const f32,
        p_bf16: *mut u16,
        lse_f32: *mut f32,
        doc_ids: *const u16,
        B: c_int,
        Hq: c_int,
        T: c_int,
        r0: c_int,
        q_len: c_int,
        c0: c_int,
        w_k: c_int,
        window: c_int,
        scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_attn_delta_f32(
        dO: *const u16,
        O: *const u16,
        delta: *mut f32,
        n_rows: c_int,
        D: c_int,
        s: cudaStream_t,
    );
    pub fn launch_attn_softmax_strip_bwd(
        scores_f32: *const f32,
        dp_f32: *const f32,
        lse_f32: *const f32,
        delta_f32: *const f32,
        p_bf16: *mut u16,
        ds_bf16: *mut u16,
        doc_ids: *const u16,
        B: c_int,
        Hq: c_int,
        T: c_int,
        r0: c_int,
        q_len: c_int,
        c0: c_int,
        w_k: c_int,
        window: c_int,
        scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_flash_attn_fwd_wmma(
        q_bthd: *const u16,
        k_bthd: *const u16,
        v_bthd: *const u16,
        doc_ids: *const u16,
        o_bthd: *mut u16,
        lse_bth: *mut f32,
        B: c_int,
        Hq: c_int,
        Hkv: c_int,
        T: c_int,
        D: c_int,
        window: c_int,
        scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_flash_attn_bwd_wmma(
        q_bthd: *const u16,
        k_bthd: *const u16,
        v_bthd: *const u16,
        do_bthd: *const u16,
        lse_bth: *const f32,
        delta_bth: *const f32,
        doc_ids: *const u16,
        dq_f32: *mut f32,
        dk_kv_f32: *mut f32,
        dv_kv_f32: *mut f32,
        B: c_int,
        Hq: c_int,
        Hkv: c_int,
        T: c_int,
        D: c_int,
        window: c_int,
        scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_relu_sq_fwd_bf16(x: *const u16, y: *mut u16, n: usize, s: cudaStream_t);
    pub fn launch_relu_sq_bwd_bf16(
        dy: *const u16,
        x_pre: *const u16,
        dx: *mut u16,
        n: usize,
        s: cudaStream_t,
    );
    pub fn launch_softcap_ce_chunk(
        logits_f32: *mut f32,
        targets: *const i32,
        dlogits_bf: *mut u16,
        loss_sum_out: *mut f32,
        M_c: c_int,
        V_real: c_int,
        V_pad: c_int,
        grad_scale: f32,
        s: cudaStream_t,
    );
    pub fn launch_softcap_ce_eval_chunk(
        logits_f32: *const f32,
        targets: *const i32,
        tok_bytes: *const i32,
        nats_sum_out: *mut f32,
        bytes_sum_out: *mut i64,
        M_c: c_int,
        V_real: c_int,
        V_pad: c_int,
        s: cudaStream_t,
    );
    pub fn launch_sum_sq_f32(x: *const f32, out: *mut f32, n: usize, s: cudaStream_t);
    pub fn launch_scale_f32(x: *mut f32, scale: f32, n: usize, s: cudaStream_t);
    pub fn launch_adamw_step_f32(
        p: *mut f32,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        bias1: f32,
        bias2: f32,
        s: cudaStream_t,
    );
    pub fn launch_sparse_emb_adamw_step_f32(
        p: *mut f32,
        g: *mut f32,
        m: *mut f32,
        v: *mut f32,
        active_mask: *const u8,
        last_step: *mut i32,
        vocab: i64,
        dim: i64,
        cur_step: i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        s: cudaStream_t,
    );
    pub fn launch_muon_nesterov_prep(
        grads_f32: *const f32,
        mom_f32: *mut f32,
        x_bf16: *mut u16,
        mat_sq_norms: *mut f32,
        K: c_int,
        mat_elems: c_int,
        momentum: f32,
        s: cudaStream_t,
    );
    pub fn launch_muon_normalize_bf16(
        x_bf16: *mut u16,
        mat_sq_norms: *const f32,
        K: c_int,
        mat_elems: c_int,
        s: cudaStream_t,
    );
    pub fn launch_muon_polar_lincomb(
        A: *const u16,
        AA: *const u16,
        B: *mut u16,
        total: usize,
        b_coef: f32,
        c_coef: f32,
        s: cudaStream_t,
    );
    pub fn launch_muon_polar_update_x(
        X_prev: *const u16,
        X_prod: *const u16,
        X_next: *mut u16,
        total: usize,
        a_coef: f32,
        s: cudaStream_t,
    );
    pub fn launch_muon_normuon_pass1(
        g_bf16: *const u16,
        v_mean_f32: *mut f32,
        sec_mom_f32: *mut f32,
        v_norm_sq: *mut f32,
        v_norm_new_sq: *mut f32,
        K: c_int,
        R: c_int,
        C: c_int,
        beta2: f32,
        s: cudaStream_t,
    );
    pub fn launch_muon_cautious_update(
        p_f32: *mut f32,
        g_bf16: *const u16,
        sec_mom_f32: *const f32,
        v_norm_sq: *const f32,
        v_norm_new_sq: *const f32,
        K: c_int,
        R: c_int,
        C: c_int,
        lr: f32,
        wd: f32,
        s: cudaStream_t,
    );
}

#[inline]
pub fn check_cuda(code: c_int, ctx: &str) {
    if code != 0 {
        let msg = unsafe {
            let p = cudaGetErrorString(code);
            if p.is_null() {
                "unknown cuda error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        panic!("CUDA error ({}) at {}: {}", code, ctx, msg);
    }
}

#[inline]
pub fn check_cublas(code: c_int, ctx: &str) {
    if code != 0 {
        panic!("cuBLAS error ({}) at {}", code, ctx);
    }
}

#[inline]
pub fn check_last_cuda_error(ctx: &str) {
    let code = unsafe { cudaGetLastError() };
    check_cuda(code, ctx);
}

pub fn device_sync(ctx: &str) {
    let code = unsafe { cudaDeviceSynchronize() };
    check_cuda(code, ctx);
}

pub fn mem_info_mib() -> (f64, f64) {
    let mut free = 0usize;
    let mut total = 0usize;
    check_cuda(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo");
    (
        (total - free) as f64 / (1024.0 * 1024.0),
        total as f64 / (1024.0 * 1024.0),
    )
}

pub struct CudaStream {
    pub raw: cudaStream_t,
}

impl CudaStream {
    pub fn new(non_blocking: bool) -> Self {
        let mut raw = ptr::null_mut();
        let flags = if non_blocking {
            CUDA_STREAM_NON_BLOCKING
        } else {
            CUDA_STREAM_DEFAULT
        };
        check_cuda(
            unsafe { cudaStreamCreateWithFlags(&mut raw, flags) },
            "cudaStreamCreateWithFlags",
        );
        Self { raw }
    }

    pub fn sync(&self) {
        check_cuda(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize");
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaStreamDestroy(self.raw);
            }
        }
    }
}

pub struct CudaEvent {
    pub raw: cudaEvent_t,
}

impl CudaEvent {
    pub fn new() -> Self {
        let mut raw = ptr::null_mut();
        check_cuda(unsafe { cudaEventCreate(&mut raw) }, "cudaEventCreate");
        Self { raw }
    }

    pub fn record(&self, stream: &CudaStream) {
        check_cuda(unsafe { cudaEventRecord(self.raw, stream.raw) }, "cudaEventRecord");
    }

    pub fn sync(&self) {
        check_cuda(unsafe { cudaEventSynchronize(self.raw) }, "cudaEventSynchronize");
    }

    pub fn elapsed_ms(&self, start: &CudaEvent) -> f32 {
        let mut ms = 0.0f32;
        check_cuda(
            unsafe { cudaEventElapsedTime(&mut ms, start.raw, self.raw) },
            "cudaEventElapsedTime",
        );
        ms
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaEventDestroy(self.raw);
            }
        }
    }
}

pub struct DeviceBuf<T> {
    pub ptr: *mut T,
    pub len: usize,
    _marker: PhantomData<T>,
}

impl<T> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<T>();
        let mut raw = ptr::null_mut();
        if bytes > 0 {
            check_cuda(unsafe { cudaMalloc(&mut raw, bytes) }, "cudaMalloc");
        }
        Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        }
    }

    pub fn alloc_zeroed(len: usize, stream: &CudaStream) -> Self {
        let buf = Self::alloc(len);
        buf.zero_async(stream);
        buf
    }

    pub fn zero_async(&self, stream: &CudaStream) {
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            check_cuda(
                unsafe { cudaMemsetAsync(self.ptr as *mut c_void, 0, bytes, stream.raw) },
                "cudaMemsetAsync",
            );
        }
    }

    pub fn copy_from_slice_sync(&mut self, host: &[T]) {
        assert_eq!(host.len(), self.len, "DeviceBuf H2D length mismatch");
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            check_cuda(
                unsafe {
                    cudaMemcpy(
                        self.ptr as *mut c_void,
                        host.as_ptr() as *const c_void,
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "cudaMemcpy H2D",
            );
        }
    }

    pub fn copy_from_slice_async(&mut self, host: &[T], stream: &CudaStream) {
        assert_eq!(host.len(), self.len, "DeviceBuf H2D async length mismatch");
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            check_cuda(
                unsafe {
                    cudaMemcpyAsync(
                        self.ptr as *mut c_void,
                        host.as_ptr() as *const c_void,
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream.raw,
                    )
                },
                "cudaMemcpyAsync H2D",
            );
        }
    }

    pub fn copy_to_vec_sync(&self) -> Vec<T>
    where
        T: Default + Clone,
    {
        let mut out = vec![T::default(); self.len];
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            check_cuda(
                unsafe {
                    cudaMemcpy(
                        out.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "cudaMemcpy D2H",
            );
        }
        out
    }

    pub fn copy_from_device_async(&mut self, src: &DeviceBuf<T>, stream: &CudaStream) {
        assert_eq!(src.len, self.len, "DeviceBuf D2D length mismatch");
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            check_cuda(
                unsafe {
                    cudaMemcpyAsync(
                        self.ptr as *mut c_void,
                        src.ptr as *const c_void,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream.raw,
                    )
                },
                "cudaMemcpyAsync D2D",
            );
        }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct PinnedHostBuf<T> {
    pub ptr: *mut T,
    pub len: usize,
    _marker: PhantomData<T>,
}

impl<T> PinnedHostBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<T>();
        let mut raw = ptr::null_mut();
        if bytes > 0 {
            check_cuda(
                unsafe { cudaHostAlloc(&mut raw, bytes, CUDA_HOST_ALLOC_DEFAULT) },
                "cudaHostAlloc",
            );
        }
        Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct CublasHandle {
    pub raw: cublasHandle_t,
}

impl CublasHandle {
    pub fn new(stream: &CudaStream) -> Self {
        let mut raw = ptr::null_mut();
        check_cublas(unsafe { cublasCreate_v2(&mut raw) }, "cublasCreate_v2");
        check_cublas(
            unsafe { cublasSetStream_v2(raw, stream.raw) },
            "cublasSetStream_v2",
        );
        Self { raw }
    }

    /// Computes row-major C(m, n) = alpha * opA(A) @ opB(B) + beta * C(m, n)
    /// using Tensor Cores (BF16 inputs, FP32 accumulation).
    pub fn gemm_row_bf16(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const u16,
        lda: usize,
        b: *const u16,
        ldb: usize,
        beta: f32,
        c: *mut c_void,
        c_is_f32: bool,
        ldc: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let op_a_cu = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b_cu = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let c_type = if c_is_f32 { CUDA_R_32F } else { CUDA_R_16BF };
        check_cublas(
            unsafe {
                cublasGemmEx(
                    self.raw,
                    op_a_cu,
                    op_b_cu,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b as *const c_void,
                    CUDA_R_16BF,
                    ldb as c_int,
                    a as *const c_void,
                    CUDA_R_16BF,
                    lda as c_int,
                    &beta as *const f32 as *const c_void,
                    c,
                    c_type,
                    ldc as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx",
        );
    }

    /// Computes strided batched row-major C[i](m, n) = alpha * opA(A[i]) @ opB(B[i]) + beta * C[i](m, n).
    pub fn gemm_strided_batched_row_bf16(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const u16,
        lda: usize,
        stride_a: usize,
        b: *const u16,
        ldb: usize,
        stride_b: usize,
        beta: f32,
        c: *mut c_void,
        c_is_f32: bool,
        ldc: usize,
        stride_c: usize,
        batch_count: usize,
    ) {
        if m == 0 || n == 0 || k == 0 || batch_count == 0 {
            return;
        }
        let op_a_cu = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b_cu = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let c_type = if c_is_f32 { CUDA_R_32F } else { CUDA_R_16BF };
        check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    self.raw,
                    op_a_cu,
                    op_b_cu,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b as *const c_void,
                    CUDA_R_16BF,
                    ldb as c_int,
                    stride_b as c_longlong,
                    a as *const c_void,
                    CUDA_R_16BF,
                    lda as c_int,
                    stride_a as c_longlong,
                    &beta as *const f32 as *const c_void,
                    c,
                    c_type,
                    ldc as c_int,
                    stride_c as c_longlong,
                    batch_count as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmStridedBatchedEx",
        );
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cublasDestroy_v2(self.raw);
            }
        }
    }
}

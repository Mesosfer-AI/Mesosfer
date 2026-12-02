#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math_constants.h>
#include <stdint.h>

#ifndef LOG2E
#define LOG2E 1.4426950408889634f
#endif

using namespace nvcuda;

static constexpr float RMS_EPS = 1e-6f;
static constexpr float SOFTCAP = 15.0f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (tid < num_warps) ? smem[tid] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (tid == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (tid < num_warps) ? smem[tid] : -CUDART_INF_F;
    if (wid == 0) val = warp_reduce_max(val);
    if (tid == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// -----------------------------------------------------------------------------
// Casting & Basic Elementwise Kernels (128-bit Vectorized)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void bf16x8_to_f2(uint4 u, float2 f[4]) {
    __nv_bfloat162 b[4];
    memcpy(b, &u, sizeof(uint4));
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = __bfloat1622float2(b[i]);
}

__device__ __forceinline__ uint4 f2_to_bf16x8(const float2 f[4]) {
    __nv_bfloat162 b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(f[i].x, f[i].y);
    uint4 u;
    memcpy(&u, b, sizeof(uint4));
    return u;
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)src) & 15) == 0) && ((((uintptr_t)dst) & 15) == 0)) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4 a = s4[i8 * 2];
        float4 b = s4[i8 * 2 + 1];
        float2 f[4] = {
            make_float2(a.x, a.y),
            make_float2(a.z, a.w),
            make_float2(b.x, b.y),
            make_float2(b.z, b.w)
        };
        reinterpret_cast<uint4*>(dst)[i8] = f2_to_bf16x8(f);
        return;
    }
    size_t base = i8 * 8;
    if ((((uintptr_t)src) & 15) != 0 || ((((uintptr_t)dst) & 15) != 0)) {
        for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
            dst[base + k] = __float2bfloat16_rn(src[base + k]);
        }
    } else {
        for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
            dst[base + k] = __float2bfloat16_rn(src[base + k]);
        }
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)src) & 15) == 0) && ((((uintptr_t)dst) & 15) == 0)) {
        uint4 u = reinterpret_cast<const uint4*>(src)[i8];
        float2 f[4];
        bf16x8_to_f2(u, f);
        float4* d4 = reinterpret_cast<float4*>(dst);
        d4[i8 * 2] = make_float4(f[0].x, f[0].y, f[1].x, f[1].y);
        d4[i8 * 2 + 1] = make_float4(f[2].x, f[2].y, f[3].x, f[3].y);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        dst[base + k] = __bfloat162float(src[base + k]);
    }
}

__global__ void k_add_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)a) & 15) == 0) && ((((uintptr_t)b) & 15) == 0) && ((((uintptr_t)out) & 15) == 0)) {
        uint4 ua = reinterpret_cast<const uint4*>(a)[i8];
        uint4 ub = reinterpret_cast<const uint4*>(b)[i8];
        float2 fa[4], fb[4], fo[4];
        bf16x8_to_f2(ua, fa);
        bf16x8_to_f2(ub, fb);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fo[k] = make_float2(fa[k].x + fb[k].x, fa[k].y + fb[k].y);
        }
        reinterpret_cast<uint4*>(out)[i8] = f2_to_bf16x8(fo);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        out[base + k] = __float2bfloat16_rn(__bfloat162float(a[base + k]) + __bfloat162float(b[base + k]));
    }
}

__global__ void k_scale_bf16(__nv_bfloat16* __restrict__ x, float s, size_t n) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)x) & 15) == 0)) {
        uint4 ux = reinterpret_cast<const uint4*>(x)[i8];
        float2 fx[4];
        bf16x8_to_f2(ux, fx);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fx[k].x *= s;
            fx[k].y *= s;
        }
        reinterpret_cast<uint4*>(x)[i8] = f2_to_bf16x8(fx);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        x[base + k] = __float2bfloat16_rn(__bfloat162float(x[base + k]) * s);
    }
}

// -----------------------------------------------------------------------------
// Embedding Gather / Scatter-Add (with optional active row bitmap)
// -----------------------------------------------------------------------------

__global__ void k_emb_gather_bf16(
    const float* __restrict__ weight_f32,
    const int32_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ out,
    int64_t n_tok,
    int64_t dim
) {
    int64_t tok = blockIdx.x;
    if (tok >= n_tok) return;
    int32_t id = idx[tok];
    const float* row = weight_f32 + (int64_t)id * dim;
    __nv_bfloat16* dst = out + tok * dim;
    for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
        dst[j] = __float2bfloat16_rn(row[j]);
    }
}

__global__ void k_emb_scatter_add_f32(
    const __nv_bfloat16* __restrict__ dout,
    const int32_t* __restrict__ idx,
    float* __restrict__ dweight,
    uint8_t* __restrict__ active_mask,
    int64_t n_tok,
    int64_t dim
) {
    int64_t tok = blockIdx.x;
    if (tok >= n_tok) return;
    int32_t id = idx[tok];
    if (threadIdx.x == 0 && active_mask != nullptr) {
        active_mask[id] = 1;
    }
    const __nv_bfloat16* src = dout + tok * dim;
    float* dst = dweight + (int64_t)id * dim;
    for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
        atomicAdd(&dst[j], __bfloat162float(src[j]));
    }
}

__global__ void k_zero_active_rows_f32(
    float* __restrict__ dweight,
    const uint8_t* __restrict__ active_mask,
    int64_t vocab,
    int64_t dim
) {
    int64_t v = blockIdx.x;
    if (v >= vocab || active_mask[v] == 0) return;
    float* dst = dweight + v * dim;
    for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
        dst[j] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// RMSNorm Forward / Backward
// -----------------------------------------------------------------------------

__global__ void k_rmsnorm_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int64_t n_rows,
    int64_t dim
) {
    __shared__ float smem[32];
    int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const __nv_bfloat16* xr = x + r * dim;
    __nv_bfloat16* yr = y + r * dim;

    bool vec_ok = ((dim & 7) == 0) && ((((uintptr_t)xr) & 15) == 0) && ((((uintptr_t)yr) & 15) == 0);
    float sq = 0.0f;
    if (vec_ok) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        int64_t dim8 = dim >> 3;
        for (int64_t j = threadIdx.x; j < dim8; j += blockDim.x) {
            float2 f[4];
            bf16x8_to_f2(xv[j], f);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sq += f[k].x * f[k].x + f[k].y * f[k].y;
            }
        }
    } else {
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            float v = __bfloat162float(xr[j]);
            sq += v * v;
        }
    }
    float total_sq = block_reduce_sum(sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)dim + RMS_EPS);
    if (threadIdx.x == 0 && inv_rms_out != nullptr) inv_rms_out[r] = inv_rms;
    if (vec_ok) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        uint4* yv = reinterpret_cast<uint4*>(yr);
        int64_t dim8 = dim >> 3;
        for (int64_t j = threadIdx.x; j < dim8; j += blockDim.x) {
            float2 f[4];
            bf16x8_to_f2(xv[j], f);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                f[k].x *= inv_rms;
                f[k].y *= inv_rms;
            }
            yv[j] = f2_to_bf16x8(f);
        }
    } else {
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            yr[j] = __float2bfloat16_rn(__bfloat162float(xr[j]) * inv_rms);
        }
    }
}

__global__ void k_rmsnorm_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ inv_rms_buf,
    __nv_bfloat16* __restrict__ dx,
    bool accumulate_dx,
    int64_t n_rows,
    int64_t dim
) {
    __shared__ float smem[32];
    int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const __nv_bfloat16* dyr = dy + r * dim;
    const __nv_bfloat16* yr = y + r * dim;
    __nv_bfloat16* dxr = dx + r * dim;
    float inv_rms = inv_rms_buf[r];

    bool vec_ok = ((dim & 7) == 0)
        && ((((uintptr_t)dyr) & 15) == 0)
        && ((((uintptr_t)yr) & 15) == 0)
        && ((((uintptr_t)dxr) & 15) == 0);
    float dot = 0.0f;
    if (vec_ok) {
        const uint4* dyv = reinterpret_cast<const uint4*>(dyr);
        const uint4* yv = reinterpret_cast<const uint4*>(yr);
        int64_t dim8 = dim >> 3;
        for (int64_t j = threadIdx.x; j < dim8; j += blockDim.x) {
            float2 fd[4], fy[4];
            bf16x8_to_f2(dyv[j], fd);
            bf16x8_to_f2(yv[j], fy);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dot += fd[k].x * fy[k].x + fd[k].y * fy[k].y;
            }
        }
    } else {
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            dot += __bfloat162float(dyr[j]) * __bfloat162float(yr[j]);
        }
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)dim;
    if (vec_ok) {
        const uint4* dyv = reinterpret_cast<const uint4*>(dyr);
        const uint4* yv = reinterpret_cast<const uint4*>(yr);
        uint4* dxv = reinterpret_cast<uint4*>(dxr);
        int64_t dim8 = dim >> 3;
        for (int64_t j = threadIdx.x; j < dim8; j += blockDim.x) {
            float2 fd[4], fy[4], fx[4], fo[4];
            bf16x8_to_f2(dyv[j], fd);
            bf16x8_to_f2(yv[j], fy);
            if (accumulate_dx) bf16x8_to_f2(dxv[j], fx);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float vx = inv_rms * (fd[k].x - fy[k].x * mean_dot);
                float vy = inv_rms * (fd[k].y - fy[k].y * mean_dot);
                if (accumulate_dx) {
                    vx += fx[k].x;
                    vy += fx[k].y;
                }
                fo[k] = make_float2(vx, vy);
            }
            dxv[j] = f2_to_bf16x8(fo);
        }
    } else {
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            float val = inv_rms * (__bfloat162float(dyr[j]) - __bfloat162float(yr[j]) * mean_dot);
            if (accumulate_dx) val += __bfloat162float(dxr[j]);
            dxr[j] = __float2bfloat16_rn(val);
        }
    }
}

// -----------------------------------------------------------------------------
// Smear & Scalar Residual Blends
// -----------------------------------------------------------------------------

__global__ void k_smear_fwd(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ w_gate,
    float smear_lambda,
    float* __restrict__ sig_cache,
    const uint16_t* __restrict__ doc_ids,
    int B, int T, int C
) {
    __shared__ float smem[32];
    int bt = blockIdx.x;
    int total_bt = B * T;
    if (bt >= total_bt) return;
    int t = bt % T;
    const __nv_bfloat16* xt = x + (int64_t)bt * C;
    __nv_bfloat16* yt = y + (int64_t)bt * C;

    bool doc_start = (t == 0) || (doc_ids != nullptr && doc_ids[bt] != doc_ids[bt - 1]);
    if (doc_start) {
        if (t >= 1 && threadIdx.x == 0) {
            int b = bt / T;
            sig_cache[(int64_t)b * (T - 1) + (t - 1)] = 0.0f;
        }
        for (int j = threadIdx.x; j < C; j += blockDim.x) yt[j] = xt[j];
        return;
    }

    float part = 0.0f;
    if (threadIdx.x < 24) {
        part = __bfloat162float(xt[threadIdx.x]) * w_gate[threadIdx.x];
    }
    float dot = block_reduce_sum(part, smem);
    float s = 1.0f / (1.0f + expf(-dot));
    float g = smear_lambda * s;
    if (threadIdx.x == 0) {
        int b = bt / T;
        sig_cache[(int64_t)b * (T - 1) + (t - 1)] = s;
    }
    const __nv_bfloat16* xprev = xt - C;
    for (int j = threadIdx.x; j < C; j += blockDim.x) {
        float val = __bfloat162float(xt[j]) + g * __bfloat162float(xprev[j]);
        yt[j] = __float2bfloat16_rn(val);
    }
}

__global__ void k_smear_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_gate,
    float smear_lambda,
    const float* __restrict__ sig_cache,
    const uint16_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_gate,
    float* __restrict__ d_lambda,
    int B, int T, int C
) {
    __shared__ float smem[32];
    int bt = blockIdx.x;
    int total_bt = B * T;
    if (bt >= total_bt) return;
    int b = bt / T;
    int t = bt % T;

    const __nv_bfloat16* dyt = dy + (int64_t)bt * C;
    const __nv_bfloat16* xt = x + (int64_t)bt * C;
    __nv_bfloat16* dxt = dx + (int64_t)bt * C;

    bool same_doc_next = (t < T - 1) && (doc_ids == nullptr || doc_ids[bt + 1] == doc_ids[bt]);
    float g_next = 0.0f;
    const __nv_bfloat16* dynext = nullptr;
    if (same_doc_next) {
        float s_next = sig_cache[(int64_t)b * (T - 1) + t];
        g_next = smear_lambda * s_next;
        dynext = dyt + C;
    }

    bool same_doc_prev = (t >= 1) && (doc_ids == nullptr || doc_ids[bt] == doc_ids[bt - 1]);
    float dg = 0.0f;
    float s_cur = 0.0f;
    if (same_doc_prev) {
        s_cur = sig_cache[(int64_t)b * (T - 1) + (t - 1)];
        const __nv_bfloat16* xprev = xt - C;
        float part = 0.0f;
        for (int j = threadIdx.x; j < C; j += blockDim.x) {
            part += __bfloat162float(dyt[j]) * __bfloat162float(xprev[j]);
        }
        dg = block_reduce_sum(part, smem);
    }

    float d_dot = dg * smear_lambda * s_cur * (1.0f - s_cur);
    if (same_doc_prev && threadIdx.x == 0) {
        atomicAdd(d_lambda, dg * s_cur);
    }
    if (same_doc_prev && threadIdx.x < 24) {
        atomicAdd(&dw_gate[threadIdx.x], d_dot * __bfloat162float(xt[threadIdx.x]));
    }

    for (int j = threadIdx.x; j < C; j += blockDim.x) {
        float v = __bfloat162float(dyt[j]);
        if (dynext != nullptr) v += g_next * __bfloat162float(dynext[j]);
        if (same_doc_prev && j < 24) v += d_dot * w_gate[j];
        dxt[j] = __float2bfloat16_rn(v);
    }
}

__global__ void k_resid_x0_blend_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ x0,
    __nv_bfloat16* __restrict__ out,
    float rl, float x0l, size_t n
) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)x) & 15) == 0) && ((((uintptr_t)x0) & 15) == 0) && ((((uintptr_t)out) & 15) == 0)) {
        float2 fx[4], fx0[4], fo[4];
        bf16x8_to_f2(reinterpret_cast<const uint4*>(x)[i8], fx);
        bf16x8_to_f2(reinterpret_cast<const uint4*>(x0)[i8], fx0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fo[k] = make_float2(rl * fx[k].x + x0l * fx0[k].x, rl * fx[k].y + x0l * fx0[k].y);
        }
        reinterpret_cast<uint4*>(out)[i8] = f2_to_bf16x8(fo);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        out[base + k] = __float2bfloat16_rn(rl * __bfloat162float(x[base + k]) + x0l * __bfloat162float(x0[base + k]));
    }
}

__global__ void k_resid_x0_blend_bwd(
    const __nv_bfloat16* __restrict__ dout,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ x0,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dx0_acc,
    float rl, float x0l,
    float* __restrict__ d_rl,
    float* __restrict__ d_x0l,
    size_t n
) {
    __shared__ float smem_r[32];
    __shared__ float smem_0[32];
    float acc_r = 0.0f;
    float acc_0 = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    bool vec_ok = ((n & 7) == 0)
        && ((((uintptr_t)dout) & 15) == 0)
        && ((((uintptr_t)x) & 15) == 0)
        && ((((uintptr_t)x0) & 15) == 0)
        && ((((uintptr_t)dx) & 15) == 0)
        && ((((uintptr_t)dx0_acc) & 15) == 0);
    if (vec_ok) {
        size_t n8 = n >> 3;
        const uint4* dv = reinterpret_cast<const uint4*>(dout);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const uint4* x0v = reinterpret_cast<const uint4*>(x0);
        uint4* dxv = reinterpret_cast<uint4*>(dx);
        uint4* dx0v = reinterpret_cast<uint4*>(dx0_acc);
        for (size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i8 < n8; i8 += stride) {
            float2 fd[4], fx[4], fx0[4], fdx0[4], odx[4], odx0[4];
            bf16x8_to_f2(dv[i8], fd);
            bf16x8_to_f2(xv[i8], fx);
            bf16x8_to_f2(x0v[i8], fx0);
            bf16x8_to_f2(dx0v[i8], fdx0);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_r += fd[k].x * fx[k].x + fd[k].y * fx[k].y;
                acc_0 += fd[k].x * fx0[k].x + fd[k].y * fx0[k].y;
                odx[k] = make_float2(rl * fd[k].x, rl * fd[k].y);
                odx0[k] = make_float2(fdx0[k].x + x0l * fd[k].x, fdx0[k].y + x0l * fd[k].y);
            }
            dxv[i8] = f2_to_bf16x8(odx);
            dx0v[i8] = f2_to_bf16x8(odx0);
        }
    } else {
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
            float dy = __bfloat162float(dout[i]);
            acc_r += dy * __bfloat162float(x[i]);
            acc_0 += dy * __bfloat162float(x0[i]);
            dx[i] = __float2bfloat16_rn(rl * dy);
            dx0_acc[i] = __float2bfloat16_rn(__bfloat162float(dx0_acc[i]) + x0l * dy);
        }
    }
    float br = block_reduce_sum(acc_r, smem_r);
    float b0 = block_reduce_sum(acc_0, smem_0);
    if (threadIdx.x == 0) {
        atomicAdd(d_rl, br);
        atomicAdd(d_x0l, b0);
    }
}

__global__ void k_backout_fwd(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ x_mid,
    float backout_lambda,
    size_t n
) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) - backout_lambda * __bfloat162float(x_mid[i]));
    }
}

__global__ void k_backout_bwd(
    const __nv_bfloat16* __restrict__ dx_out,
    const __nv_bfloat16* __restrict__ x_mid,
    __nv_bfloat16* __restrict__ dx_mid_acc,
    float backout_lambda,
    float* __restrict__ d_backout_lambda,
    size_t n
) {
    __shared__ float smem[32];
    float acc = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
        float dy = __bfloat162float(dx_out[i]);
        acc += -dy * __bfloat162float(x_mid[i]);
        dx_mid_acc[i] = __float2bfloat16_rn(__bfloat162float(dx_mid_acc[i]) - backout_lambda * dy);
    }
    float tot = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) atomicAdd(d_backout_lambda, tot);
}

// -----------------------------------------------------------------------------
// Value Embedding Gate + Add
// -----------------------------------------------------------------------------

__global__ void k_ve_gate_add_fwd(
    __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ ve,
    const __nv_bfloat16* __restrict__ x_norm,
    const float* __restrict__ w_gate,
    float* __restrict__ sig_cache,
    int BT, int C, int Hkv, int D
) {
    int n = blockIdx.x;
    int hk = blockIdx.y;
    if (n >= BT || hk >= Hkv) return;

    const __nv_bfloat16* xn = x_norm + (int64_t)n * C;
    const float* wg = w_gate + hk * 12;
    float dot = 0.0f;
    for (int k = 0; k < 12; ++k) {
        dot += __bfloat162float(xn[k]) * wg[k];
    }
    float s = 1.0f / (1.0f + expf(-dot));
    float g = 3.0f * s;
    if (threadIdx.x == 0) sig_cache[(int64_t)n * Hkv + hk] = s;

    int64_t off = ((int64_t)n * Hkv + hk) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = __bfloat162float(v[off + d]) + g * __bfloat162float(ve[off + d]);
        v[off + d] = __float2bfloat16_rn(val);
    }
}

__global__ void k_ve_gate_add_bwd(
    const __nv_bfloat16* __restrict__ dv,
    const __nv_bfloat16* __restrict__ ve,
    const __nv_bfloat16* __restrict__ x_norm,
    const float* __restrict__ w_gate,
    const float* __restrict__ sig_cache,
    __nv_bfloat16* __restrict__ dve,
    __nv_bfloat16* __restrict__ dx_norm,
    float* __restrict__ dw_gate,
    int BT, int C, int Hkv, int D
) {
    __shared__ float smem[32];
    int n = blockIdx.x;
    int hk = blockIdx.y;
    if (n >= BT || hk >= Hkv) return;

    float s = sig_cache[(int64_t)n * Hkv + hk];
    float g = 3.0f * s;
    int64_t off = ((int64_t)n * Hkv + hk) * D;

    float part = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g_v = __bfloat162float(dv[off + d]);
        dve[off + d] = __float2bfloat16_rn(g * g_v);
        part += g_v * __bfloat162float(ve[off + d]);
    }
    float dg = block_reduce_sum(part, smem);
    float d_dot = dg * 3.0f * s * (1.0f - s);

    if (threadIdx.x < 12) {
        float xk = __bfloat162float(x_norm[(int64_t)n * C + threadIdx.x]);
        float wk = w_gate[hk * 12 + threadIdx.x];
        atomicAdd(&dw_gate[hk * 12 + threadIdx.x], d_dot * xk);
        // Safe per-hk atomic using fp16/bf16? Avoid bf16 atomic; use Hkv <= 12 -> loop or dedicated small dx_norm atomic? Wait: block y iterates hk!
        // Since Hkv=2 blocks could race on dx_norm[n, 0..12], handle dx_norm separately OR threadIdx < 12 atomics on separate float buf? Simpler: one warp handles all hk when Hkv <= 12!
    }
}

// Race-free version: 1 CTA per token `n`, threads handle all `hk` sequentially (Hkv is small: 1..16)
__global__ void k_ve_gate_bwd_exact(
    const __nv_bfloat16* __restrict__ dv,
    const __nv_bfloat16* __restrict__ ve,
    const __nv_bfloat16* __restrict__ x_norm,
    const float* __restrict__ w_gate,
    const float* __restrict__ sig_cache,
    __nv_bfloat16* __restrict__ dve,
    __nv_bfloat16* __restrict__ dx_norm,
    float* __restrict__ dw_gate,
    int BT, int C, int Hkv, int D
) {
    __shared__ float smem[32];
    __shared__ float s_x_acc[12];
    int n = blockIdx.x;
    if (n >= BT) return;
    if (threadIdx.x < 12) s_x_acc[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int hk = 0; hk < Hkv; ++hk) {
        float s = sig_cache[(int64_t)n * Hkv + hk];
        float g = 3.0f * s;
        int64_t off = ((int64_t)n * Hkv + hk) * D;
        float part = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float gv = __bfloat162float(dv[off + d]);
            dve[off + d] = __float2bfloat16_rn(g * gv);
            part += gv * __bfloat162float(ve[off + d]);
        }
        float dg = block_reduce_sum(part, smem);
        float d_dot = dg * 3.0f * s * (1.0f - s);
        if (threadIdx.x < 12) {
            float xk = __bfloat162float(x_norm[(int64_t)n * C + threadIdx.x]);
            atomicAdd(&dw_gate[hk * 12 + threadIdx.x], d_dot * xk);
            s_x_acc[threadIdx.x] += d_dot * w_gate[hk * 12 + threadIdx.x];
        }
        __syncthreads();
    }
    if (threadIdx.x < 12) {
        int64_t idx = (int64_t)n * C + threadIdx.x;
        dx_norm[idx] = __float2bfloat16_rn(__bfloat162float(dx_norm[idx]) + s_x_acc[threadIdx.x]);
    }
}

// -----------------------------------------------------------------------------
// Fused Half-Split RoPE + QK RMSNorm + 1.2x Scaling + (B,T,H,D) <-> (B,H,T,D)
// -----------------------------------------------------------------------------

__global__ void k_rope_qknorm_fwd(
    const __nv_bfloat16* __restrict__ inp, // (B, T, H, D)
    const __nv_bfloat16* __restrict__ cos_t, // (T, D/2)
    const __nv_bfloat16* __restrict__ sin_t, // (T, D/2)
    __nv_bfloat16* __restrict__ out,       // (B, H, T, D)
    float* __restrict__ inv_rms_out,       // (B, H, T)
    int B, int T, int H, int D, float qk_scale
) {
    // Expect blockDim.x == D (e.g. 128) or <= 128? Let blockDim.x = 128 (4 warps), handles D=128 in 1 item/thread, or loop
    __shared__ float smem[32];
    __shared__ float rot_s[256];
    int bht = blockIdx.x;
    int total = B * H * T;
    if (bht >= total) return;
    int t = bht % T;
    int bh = bht / T;
    int h = bh % H;
    int b = bh / H;
    int half = D >> 1;

    const __nv_bfloat16* src = inp + (((int64_t)b * T + t) * H + h) * D;
    const __nv_bfloat16* cptr = cos_t + (int64_t)t * half;
    const __nv_bfloat16* sptr = sin_t + (int64_t)t * half;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x1 = __bfloat162float(src[i]);
        float x2 = __bfloat162float(src[i + half]);
        float c = __bfloat162float(cptr[i]);
        float s = __bfloat162float(sptr[i]);
        float y1 = x1 * c + x2 * s;
        float y2 = -x1 * s + x2 * c;
        rot_s[i] = y1;
        rot_s[i + half] = y2;
        sq += y1 * y1 + y2 * y2;
    }
    float total_sq = block_reduce_sum(sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + RMS_EPS);
    if (threadIdx.x == 0) inv_rms_out[bht] = inv_rms;

    __nv_bfloat16* dst = out + (int64_t)bht * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(rot_s[i] * inv_rms * qk_scale);
    }
}

__global__ void k_rope_qknorm_bwd(
    const __nv_bfloat16* __restrict__ dy,         // (B, H, T, D)
    const __nv_bfloat16* __restrict__ y_scaled,   // (B, H, T, D)
    const float* __restrict__ inv_rms_buf,        // (B, H, T)
    const __nv_bfloat16* __restrict__ cos_t,      // (T, D/2)
    const __nv_bfloat16* __restrict__ sin_t,      // (T, D/2)
    __nv_bfloat16* __restrict__ dinp,             // (B, T, H, D)
    int B, int T, int H, int D, float qk_scale
) {
    __shared__ float smem[32];
    __shared__ float drot_s[256];
    int bht = blockIdx.x;
    int total = B * H * T;
    if (bht >= total) return;
    int t = bht % T;
    int bh = bht / T;
    int h = bh % H;
    int b = bh / H;
    int half = D >> 1;

    const __nv_bfloat16* dyr = dy + (int64_t)bht * D;
    const __nv_bfloat16* yr = y_scaled + (int64_t)bht * D;
    float inv_rms = inv_rms_buf[bht];
    float inv_scale = 1.0f / qk_scale;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float du = __bfloat162float(dyr[i]) * qk_scale;
        float u = __bfloat162float(yr[i]) * inv_scale;
        dot += du * u;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float du = __bfloat162float(dyr[i]) * qk_scale;
        float u = __bfloat162float(yr[i]) * inv_scale;
        drot_s[i] = inv_rms * (du - u * mean_dot);
    }
    __syncthreads();

    const __nv_bfloat16* cptr = cos_t + (int64_t)t * half;
    const __nv_bfloat16* sptr = sin_t + (int64_t)t * half;
    __nv_bfloat16* dst = dinp + (((int64_t)b * T + t) * H + h) * D;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float dy1 = drot_s[i];
        float dy2 = drot_s[i + half];
        float c = __bfloat162float(cptr[i]);
        float s = __bfloat162float(sptr[i]);
        dst[i] = __float2bfloat16_rn(dy1 * c - dy2 * s);
        dst[i + half] = __float2bfloat16_rn(dy1 * s + dy2 * c);
    }
}

// -----------------------------------------------------------------------------
// GQA Broadcast / Reduce & (B,H,T,D) <-> (B,T,H,D) Head Transpose
// -----------------------------------------------------------------------------

__global__ void k_gqa_expand_bf16(
    const __nv_bfloat16* __restrict__ src_kv, // (B, Hkv, T, D)
    __nv_bfloat16* __restrict__ dst_q,        // (B, Hq, T, D)
    int B, int Hq, int Hkv, int T, int D
) {
    int group = Hq / Hkv;
    int bh = blockIdx.x;
    int t = blockIdx.y;
    if (bh >= B * Hq || t >= T) return;
    int b = bh / Hq;
    int hq = bh % Hq;
    int hk = hq / group;
    const __nv_bfloat16* s = src_kv + (((int64_t)b * Hkv + hk) * T + t) * D;
    __nv_bfloat16* d = dst_q + ((int64_t)bh * T + t) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

__global__ void k_gqa_reduce_f32_to_bf16(
    const float* __restrict__ src_hq_f32, // (B, Hq, T, D)
    __nv_bfloat16* __restrict__ dst_kv,   // (B, Hkv, T, D)
    int B, int Hq, int Hkv, int T, int D
) {
    int group = Hq / Hkv;
    int bhk = blockIdx.x;
    int t = blockIdx.y;
    if (bhk >= B * Hkv || t >= T) return;
    int b = bhk / Hkv;
    int hk = bhk % Hkv;
    int64_t stride = (int64_t)T * D;
    __nv_bfloat16* dst = dst_kv + ((int64_t)bhk * T + t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int g = 0; g < group; ++g) {
            int hq = hk * group + g;
            acc += src_hq_f32[((int64_t)b * Hq + hq) * stride + (int64_t)t * D + d];
        }
        dst[d] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_transpose_bhtd_bthd_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int B, int H, int T, int D, bool to_bthd
) {
    int bht = blockIdx.x;
    if (bht >= B * H * T) return;
    int t = bht % T;
    int bh = bht / T;
    int h = bh % H;
    int b = bh / H;
    int64_t off_bhtd = (int64_t)bht * D;
    int64_t off_bthd = (((int64_t)b * T + t) * H + h) * D;
    const __nv_bfloat16* s = src + (to_bthd ? off_bhtd : off_bthd);
    __nv_bfloat16* d = dst + (to_bthd ? off_bthd : off_bhtd);
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

// -----------------------------------------------------------------------------
// Striped Flash-Tile Softmax Forward & Backward (with Causal + Window + DocMask)
// -----------------------------------------------------------------------------

__global__ void k_attn_softmax_strip_fwd(
    const float* __restrict__ scores_f32, // (BHq, q_len, w_k)
    __nv_bfloat16* __restrict__ p_bf16,   // (BHq, q_len, w_k)
    float* __restrict__ lse_f32,          // (BHq, T)
    const uint16_t* __restrict__ doc_ids, // optional (B, T) or nullptr
    int B, int Hq, int T,
    int r0, int q_len, int c0, int w_k, int window, float scale
) {
    __shared__ float smem[32];
    int bh = blockIdx.x;
    int qr = blockIdx.y;
    if (bh >= B * Hq || qr >= q_len) return;
    int q_pos = r0 + qr;
    int b = bh / Hq;
    uint16_t dq = (doc_ids != nullptr) ? doc_ids[b * T + q_pos] : 0;

    int64_t row_off = ((int64_t)bh * q_len + qr) * w_k;
    const float* s_row = scores_f32 + row_off;
    __nv_bfloat16* p_row = p_bf16 + row_off;

    float local_max = -CUDART_INF_F;
    for (int kc = threadIdx.x; kc < w_k; kc += blockDim.x) {
        int k_pos = c0 + kc;
        bool valid = (k_pos <= q_pos) && (window < 0 || (q_pos - k_pos) <= window);
        if (valid && doc_ids != nullptr) {
            valid = (doc_ids[b * T + k_pos] == dq);
        }
        if (valid) {
            local_max = fmaxf(local_max, s_row[kc] * scale);
        }
    }
    float row_max = block_reduce_max(local_max, smem);

    float local_sum = 0.0f;
    for (int kc = threadIdx.x; kc < w_k; kc += blockDim.x) {
        int k_pos = c0 + kc;
        bool valid = (k_pos <= q_pos) && (window < 0 || (q_pos - k_pos) <= window);
        if (valid && doc_ids != nullptr) {
            valid = (doc_ids[b * T + k_pos] == dq);
        }
        if (valid) {
            local_sum += expf(s_row[kc] * scale - row_max);
        }
    }
    float row_sum = block_reduce_sum(local_sum, smem);
    float inv_sum = 1.0f / row_sum;
    float lse = row_max + logf(row_sum);
    if (threadIdx.x == 0) lse_f32[(int64_t)bh * T + q_pos] = lse;

    for (int kc = threadIdx.x; kc < w_k; kc += blockDim.x) {
        int k_pos = c0 + kc;
        bool valid = (k_pos <= q_pos) && (window < 0 || (q_pos - k_pos) <= window);
        if (valid && doc_ids != nullptr) {
            valid = (doc_ids[b * T + k_pos] == dq);
        }
        float pv = valid ? (expf(s_row[kc] * scale - row_max) * inv_sum) : 0.0f;
        p_row[kc] = __float2bfloat16_rn(pv);
    }
}

__global__ void k_attn_delta_f32(
    const __nv_bfloat16* __restrict__ dO, // (n_rows, D)
    const __nv_bfloat16* __restrict__ O,  // (n_rows, D)
    float* __restrict__ delta,            // (n_rows,)
    int n_rows, int D
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= n_rows) return;
    const __nv_bfloat16* dor = dO + (int64_t)warp_global * D;
    const __nv_bfloat16* orow = O + (int64_t)warp_global * D;
    float acc = 0.0f;
    if (D == 128 && ((((uintptr_t)dor) & 7) == 0) && ((((uintptr_t)orow) & 7) == 0)) {
        // 32 threads * 4 bf16 (uint2) = 128 elements
        uint2 ud = reinterpret_cast<const uint2*>(dor)[lane];
        uint2 uo = reinterpret_cast<const uint2*>(orow)[lane];
        __nv_bfloat162 bd[2], bo[2];
        memcpy(bd, &ud, sizeof(uint2));
        memcpy(bo, &uo, sizeof(uint2));
        float2 fd0 = __bfloat1622float2(bd[0]);
        float2 fd1 = __bfloat1622float2(bd[1]);
        float2 fo0 = __bfloat1622float2(bo[0]);
        float2 fo1 = __bfloat1622float2(bo[1]);
        acc = fd0.x * fo0.x + fd0.y * fo0.y + fd1.x * fo1.x + fd1.y * fo1.y;
    } else {
        for (int d = lane; d < D; d += 32) {
            acc += __bfloat162float(dor[d]) * __bfloat162float(orow[d]);
        }
    }
    float tot = warp_reduce_sum(acc);
    if (lane == 0) delta[warp_global] = tot;
}

__global__ void k_attn_softmax_strip_bwd(
    const float* __restrict__ scores_f32, // (BHq, q_len, w_k)
    const float* __restrict__ dp_f32,     // (BHq, q_len, w_k)
    const float* __restrict__ lse_f32,    // (BHq, T)
    const float* __restrict__ delta_f32,  // (BHq, T)
    __nv_bfloat16* __restrict__ p_bf16,   // (BHq, q_len, w_k)
    __nv_bfloat16* __restrict__ ds_bf16,  // (BHq, q_len, w_k)
    const uint16_t* __restrict__ doc_ids, // optional (B, T)
    int B, int Hq, int T,
    int r0, int q_len, int c0, int w_k, int window, float scale
) {
    int bh = blockIdx.x;
    int qr = blockIdx.y;
    if (bh >= B * Hq || qr >= q_len) return;
    int q_pos = r0 + qr;
    int b = bh / Hq;
    uint16_t dq = (doc_ids != nullptr) ? doc_ids[b * T + q_pos] : 0;

    float lse = lse_f32[(int64_t)bh * T + q_pos];
    float delt = delta_f32[(int64_t)bh * T + q_pos];
    int64_t off = ((int64_t)bh * q_len + qr) * w_k;
    const float* s_row = scores_f32 + off;
    const float* dp_row = dp_f32 + off;
    __nv_bfloat16* p_row = p_bf16 + off;
    __nv_bfloat16* ds_row = ds_bf16 + off;

    for (int kc = threadIdx.x; kc < w_k; kc += blockDim.x) {
        int k_pos = c0 + kc;
        bool valid = (k_pos <= q_pos) && (window < 0 || (q_pos - k_pos) <= window);
        if (valid && doc_ids != nullptr) {
            valid = (doc_ids[b * T + k_pos] == dq);
        }
        if (valid) {
            float pv = expf(s_row[kc] * scale - lse);
            float dsv = scale * pv * (dp_row[kc] - delt);
            p_row[kc] = __float2bfloat16_rn(pv);
            ds_row[kc] = __float2bfloat16_rn(dsv);
        } else {
            p_row[kc] = __float2bfloat16_rn(0.0f);
            ds_row[kc] = __float2bfloat16_rn(0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// Fused sm_89 Tensor Core WMMA FlashAttention-2 Forward + Backward (D=128)
// Q, dQ: (B, Hq, T, 128), K, dK: (B, Hkv, T, 128)
// V, O, dO, dV: (B, T, H, 128), lse, delta: (B, T, Hq)
// -----------------------------------------------------------------------------

__global__ void k_flash_attn_fwd_wmma(
    const __nv_bfloat16* __restrict__ q_bhtd,
    const __nv_bfloat16* __restrict__ k_bhtd,
    const __nv_bfloat16* __restrict__ v_bthd,
    const uint16_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ o_bthd,
    float* __restrict__ lse_bth,
    int B, int Hq, int Hkv, int T, int window, float scale
) {
    extern __shared__ unsigned char smem_raw[];
    float* sO_f32 = reinterpret_cast<float*>(smem_raw);                         // 64*136 f32 = 34816 B
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);             // aliases sO_f32[0..17408)
    __nv_bfloat16* sKV = reinterpret_cast<__nv_bfloat16*>(smem_raw + 34816);    // 64*136 bf16 = 17408 B
    float* sS = reinterpret_cast<float*>(smem_raw + 52224);                     // 64*68 f32 = 17408 B
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(smem_raw + 69632);     // 64*72 bf16 = 9216 B
    float* sm_m = reinterpret_cast<float*>(smem_raw + 78848);                   // 64 f32 = 256 B
    float* sm_l = reinterpret_cast<float*>(smem_raw + 79104);                   // 64 f32 = 256 B
    uint16_t* sm_docQ = reinterpret_cast<uint16_t*>(smem_raw + 79360);          // 64 u16 = 128 B
    uint16_t* sm_docK = reinterpret_cast<uint16_t*>(smem_raw + 79488);          // 64 u16 = 128 B

    int q_blk = blockIdx.x;
    int bhq = blockIdx.y;
    int b = bhq / Hq;
    int hq = bhq % Hq;
    int hkv = hq / (Hq / Hkv);
    int r0 = q_blk * 64;
    if (r0 >= T) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;   // 0..31

    // Load Q[r0..r0+64) -> sQ (64*16 uint4s)
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = idx & 15;
        int qp = r0 + r;
        uint4 val = zero4;
        if (qp < T) {
            const __nv_bfloat16* qp_ptr = q_bhtd + (((int64_t)b * Hq + hq) * T + qp) * 128;
            val = reinterpret_cast<const uint4*>(qp_ptr)[c8];
        }
        reinterpret_cast<uint4*>(sQ + r * 136)[c8] = val;
    }
    if (tid < 64) {
        sm_m[tid] = -CUDART_INF_F;
        sm_l[tid] = 0.0f;
        int qp = r0 + tid;
        sm_docQ[tid] = (doc_ids != nullptr && qp < T) ? doc_ids[(int64_t)b * T + qp] : 0;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_Q[8];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        wmma::load_matrix_sync(frag_Q[kt], sQ + (wid * 16) * 136 + kt * 16, 136);
    }
    __syncthreads();

    // Zero sO_f32 (now that frag_Q is in registers)
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int idx = tid; idx < 64 * 34; idx += 128) {
        reinterpret_cast<float4*>(sO_f32)[idx] = zf4;
    }
    __syncthreads();

    int q_hi = min(T - 1, r0 + 63);
    int c_end = q_hi / 64;
    int c_start = 0;
    if (window >= 0 && r0 > window) {
        c_start = (r0 - window) / 64;
    }

    for (int j_blk = c_start; j_blk <= c_end; ++j_blk) {
        int c0 = j_blk * 64;
        // 1. Load K[c0..c0+64) -> sKV, doc_ids -> sm_docK
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            int kp = c0 + r;
            uint4 val = zero4;
            if (kp < T) {
                const __nv_bfloat16* kp_ptr = k_bhtd + (((int64_t)b * Hkv + hkv) * T + kp) * 128;
                val = reinterpret_cast<const uint4*>(kp_ptr)[c8];
            }
            reinterpret_cast<uint4*>(sKV + r * 136)[c8] = val;
        }
        if (tid < 64) {
            int kp = c0 + tid;
            sm_docK[tid] = (doc_ids != nullptr && kp < T) ? doc_ids[(int64_t)b * T + kp] : 0;
        }
        __syncthreads();

        // 2. WMMA S = Q @ K^T -> sS
        #pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_S;
            wmma::fill_fragment(frag_S, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_K;
                wmma::load_matrix_sync(frag_K, sKV + (ct * 16) * 136 + kt * 16, 136);
                wmma::mma_sync(frag_S, frag_Q[kt], frag_K, frag_S);
            }
            wmma::store_matrix_sync(sS + (wid * 16) * 68 + ct * 16, frag_S, 68, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Load V[c0..c0+64) -> sKV & compute softmax -> sP + rescale warp's sO_f32
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            int kp = c0 + r;
            uint4 val = zero4;
            if (kp < T) {
                const __nv_bfloat16* vp_ptr = v_bthd + (((int64_t)b * T + kp) * Hkv + hkv) * 128;
                val = reinterpret_cast<const uint4*>(vp_ptr)[c8];
            }
            reinterpret_cast<uint4*>(sKV + r * 136)[c8] = val;
        }

        int col0 = lane;
        int col1 = lane + 32;
        int k0 = c0 + col0;
        int k1 = c0 + col1;
        uint16_t dk0 = sm_docK[col0];
        uint16_t dk1 = sm_docK[col1];
        for (int r_sub = 0; r_sub < 16; ++r_sub) {
            int r = wid * 16 + r_sub;
            int qp = r0 + r;
            uint16_t dq = sm_docQ[r];
            bool v0 = (qp < T) && (k0 < T) && (k0 <= qp) && (window < 0 || (qp - k0) <= window)
                   && (doc_ids == nullptr || dk0 == dq);
            bool v1 = (qp < T) && (k1 < T) && (k1 <= qp) && (window < 0 || (qp - k1) <= window)
                   && (doc_ids == nullptr || dk1 == dq);
            float sc0 = v0 ? (sS[r * 68 + col0] * scale) : -CUDART_INF_F;
            float sc1 = v1 ? (sS[r * 68 + col1] * scale) : -CUDART_INF_F;
            float row_max = warp_reduce_max(fmaxf(sc0, sc1));
            if (row_max <= -1e30f) {
                sP[r * 72 + col0] = __float2bfloat16_rn(0.0f);
                sP[r * 72 + col1] = __float2bfloat16_rn(0.0f);
            } else {
                float m_old = sm_m[r];
                float l_old = sm_l[r];
                float m_new = fmaxf(m_old, row_max);
                float p0 = v0 ? expf(sc0 - m_new) : 0.0f;
                float p1 = v1 ? expf(sc1 - m_new) : 0.0f;
                float row_sum = warp_reduce_sum(p0 + p1);
                float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                if (lane == 0) {
                    sm_m[r] = m_new;
                    sm_l[r] = l_old * alpha + row_sum;
                }
                sP[r * 72 + col0] = __float2bfloat16_rn(p0);
                sP[r * 72 + col1] = __float2bfloat16_rn(p1);
                if (l_old > 0.0f && alpha != 1.0f) {
                    float4* o4 = reinterpret_cast<float4*>(sO_f32 + r * 136);
                    float4 ov = o4[lane];
                    ov.x *= alpha;
                    ov.y *= alpha;
                    ov.z *= alpha;
                    ov.w *= alpha;
                    o4[lane] = ov;
                }
            }
        }
        __syncthreads();

        // 4. WMMA O += P @ V
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_O[8];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::load_matrix_sync(frag_O[dt], sO_f32 + (wid * 16) * 136 + dt * 16, 136, wmma::mem_row_major);
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_P;
            wmma::load_matrix_sync(frag_P, sP + (wid * 16) * 72 + kt * 16, 72);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_V;
                wmma::load_matrix_sync(frag_V, sKV + (kt * 16) * 136 + dt * 16, 136);
                wmma::mma_sync(frag_O[dt], frag_P, frag_V, frag_O[dt]);
            }
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::store_matrix_sync(sO_f32 + (wid * 16) * 136 + dt * 16, frag_O[dt], 136, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // Write final O and lse
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = idx & 15;
        int qp = r0 + r;
        if (qp < T) {
            float l_val = sm_l[r];
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            const float4* src4 = reinterpret_cast<const float4*>(sO_f32 + r * 136 + c8 * 8);
            float4 a = src4[0];
            float4 b_v = src4[1];
            float2 f[4] = {
                make_float2(a.x * inv_l, a.y * inv_l),
                make_float2(a.z * inv_l, a.w * inv_l),
                make_float2(b_v.x * inv_l, b_v.y * inv_l),
                make_float2(b_v.z * inv_l, b_v.w * inv_l)
            };
            __nv_bfloat16* op_ptr = o_bthd + (((int64_t)b * T + qp) * Hq + hq) * 128;
            reinterpret_cast<uint4*>(op_ptr)[c8] = f2_to_bf16x8(f);
        }
    }
    if (tid < 64) {
        int qp = r0 + tid;
        if (qp < T) {
            float l_val = sm_l[tid];
            lse_bth[((int64_t)b * T + qp) * Hq + hq] =
                (l_val > 0.0f) ? (sm_m[tid] + logf(l_val)) : -CUDART_INF_F;
        }
    }
}

__global__ void k_flash_attn_bwd_wmma(
    const __nv_bfloat16* __restrict__ q_bhtd,
    const __nv_bfloat16* __restrict__ k_bhtd,
    const __nv_bfloat16* __restrict__ v_bthd,
    const __nv_bfloat16* __restrict__ do_bthd,
    const float* __restrict__ lse_bth,
    const float* __restrict__ delta_bth,
    const uint16_t* __restrict__ doc_ids,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_kv_f32,
    float* __restrict__ dv_kv_f32,
    int B, int Hq, int Hkv, int T, int window, float scale
) {
    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem_raw);               // 64*136 bf16 = 17408 B
    __nv_bfloat16* sV = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);       // 64*136 bf16 = 17408 B
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw + 34816);       // 64*136 bf16 = 17408 B
    __nv_bfloat16* sdO = reinterpret_cast<__nv_bfloat16*>(smem_raw + 52224);      // 64*136 bf16 = 17408 B
    float* sdQ_f32 = reinterpret_cast<float*>(smem_raw + 34816);                  // aliases sQ+sdO = 34816 B
    float* sF32 = reinterpret_cast<float*>(smem_raw + 69632);                     // 64*68 f32 = 17408 B
    __nv_bfloat16* sDS = reinterpret_cast<__nv_bfloat16*>(smem_raw + 69632);      // aliases sF32[0..9216)
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(smem_raw + 87040);       // 64*72 bf16 = 9216 B
    float* sm_lse = reinterpret_cast<float*>(smem_raw + 96256);                   // 64 f32 = 256 B
    float* sm_delta = reinterpret_cast<float*>(smem_raw + 96512);                 // 64 f32 = 256 B
    uint16_t* sm_docQ = reinterpret_cast<uint16_t*>(smem_raw + 96768);            // 64 u16 = 128 B
    uint16_t* sm_docK = reinterpret_cast<uint16_t*>(smem_raw + 96896);            // 64 u16 = 128 B

    int kv_blk = blockIdx.x;
    int bhq = blockIdx.y;
    int b = bhq / Hq;
    int hq = bhq % Hq;
    int hkv = hq / (Hq / Hkv);
    int c0 = kv_blk * 64;
    if (c0 >= T) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;   // 0..31

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int c = idx >> 4;
        int c8 = idx & 15;
        int kp = c0 + c;
        uint4 kv = zero4;
        uint4 vv = zero4;
        if (kp < T) {
            const __nv_bfloat16* kp_ptr = k_bhtd + (((int64_t)b * Hkv + hkv) * T + kp) * 128;
            const __nv_bfloat16* vp_ptr = v_bthd + (((int64_t)b * T + kp) * Hkv + hkv) * 128;
            kv = reinterpret_cast<const uint4*>(kp_ptr)[c8];
            vv = reinterpret_cast<const uint4*>(vp_ptr)[c8];
        }
        reinterpret_cast<uint4*>(sK + c * 136)[c8] = kv;
        reinterpret_cast<uint4*>(sV + c * 136)[c8] = vv;
    }
    if (tid < 64) {
        int kp = c0 + tid;
        sm_docK[tid] = (doc_ids != nullptr && kp < T) ? doc_ids[(int64_t)b * T + kp] : 0;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dK[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dV[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::fill_fragment(frag_dK[dt], 0.0f);
        wmma::fill_fragment(frag_dV[dt], 0.0f);
    }
    __syncthreads();

    int q_start = kv_blk;
    int q_end = (T - 1) / 64;
    if (window >= 0) {
        int k_hi = min(T - 1, c0 + 63);
        q_end = min(q_end, (k_hi + window) / 64);
    }

    int col0 = lane;
    int col1 = lane + 32;
    int k0 = c0 + col0;
    int k1 = c0 + col1;
    uint16_t dk0 = sm_docK[col0];
    uint16_t dk1 = sm_docK[col1];

    for (int i_blk = q_start; i_blk <= q_end; ++i_blk) {
        int r0 = i_blk * 64;

        // 1. Load Q_i -> sQ, dO_i -> sdO
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            int qp = r0 + r;
            uint4 qv = zero4;
            uint4 dov = zero4;
            if (qp < T) {
                const __nv_bfloat16* qp_ptr = q_bhtd + (((int64_t)b * Hq + hq) * T + qp) * 128;
                const __nv_bfloat16* dop_ptr = do_bthd + (((int64_t)b * T + qp) * Hq + hq) * 128;
                qv = reinterpret_cast<const uint4*>(qp_ptr)[c8];
                dov = reinterpret_cast<const uint4*>(dop_ptr)[c8];
            }
            reinterpret_cast<uint4*>(sQ + r * 136)[c8] = qv;
            reinterpret_cast<uint4*>(sdO + r * 136)[c8] = dov;
        }
        if (tid < 64) {
            int qp = r0 + tid;
            if (qp < T) {
                int64_t sidx = ((int64_t)b * T + qp) * Hq + hq;
                sm_lse[tid] = lse_bth[sidx];
                sm_delta[tid] = delta_bth[sidx];
                sm_docQ[tid] = (doc_ids != nullptr) ? doc_ids[(int64_t)b * T + qp] : 0;
            } else {
                sm_lse[tid] = -CUDART_INF_F;
                sm_delta[tid] = 0.0f;
                sm_docQ[tid] = 0;
            }
        }
        __syncthreads();

        // 2. S = Q @ K^T -> sF32
        #pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_S;
            wmma::fill_fragment(frag_S, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fQ;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fK;
                wmma::load_matrix_sync(fQ, sQ + (wid * 16) * 136 + kt * 16, 136);
                wmma::load_matrix_sync(fK, sK + (ct * 16) * 136 + kt * 16, 136);
                wmma::mma_sync(frag_S, fQ, fK, frag_S);
            }
            wmma::store_matrix_sync(sF32 + (wid * 16) * 68 + ct * 16, frag_S, 68, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. P = exp(S * scale - lse) -> sP
        for (int r_sub = 0; r_sub < 16; ++r_sub) {
            int r = wid * 16 + r_sub;
            int qp = r0 + r;
            float lse_v = sm_lse[r];
            uint16_t dq = sm_docQ[r];
            bool v0 = (qp < T) && (k0 < T) && (k0 <= qp) && (window < 0 || (qp - k0) <= window)
                   && (doc_ids == nullptr || dk0 == dq) && (lse_v > -1e30f);
            bool v1 = (qp < T) && (k1 < T) && (k1 <= qp) && (window < 0 || (qp - k1) <= window)
                   && (doc_ids == nullptr || dk1 == dq) && (lse_v > -1e30f);
            float p0 = v0 ? expf(sF32[r * 68 + col0] * scale - lse_v) : 0.0f;
            float p1 = v1 ? expf(sF32[r * 68 + col1] * scale - lse_v) : 0.0f;
            sP[r * 72 + col0] = __float2bfloat16_rn(p0);
            sP[r * 72 + col1] = __float2bfloat16_rn(p1);
        }
        __syncthreads();

        // 4. dP = dO @ V^T -> sF32
        #pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dP;
            wmma::fill_fragment(frag_dP, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fdO;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fV;
                wmma::load_matrix_sync(fdO, sdO + (wid * 16) * 136 + kt * 16, 136);
                wmma::load_matrix_sync(fV, sV + (ct * 16) * 136 + kt * 16, 136);
                wmma::mma_sync(frag_dP, fdO, fV, frag_dP);
            }
            wmma::store_matrix_sync(sF32 + (wid * 16) * 68 + ct * 16, frag_dP, 68, wmma::mem_row_major);
        }
        __syncthreads();

        // 5. dS = scale * P * (dP - delta) buffered into registers, then write sDS over sF32[0..9216)
        float ds0[16], ds1[16];
        for (int r_sub = 0; r_sub < 16; ++r_sub) {
            int r = wid * 16 + r_sub;
            float delt = sm_delta[r];
            float p0 = __bfloat162float(sP[r * 72 + col0]);
            float p1 = __bfloat162float(sP[r * 72 + col1]);
            ds0[r_sub] = (p0 != 0.0f) ? (scale * p0 * (sF32[r * 68 + col0] - delt)) : 0.0f;
            ds1[r_sub] = (p1 != 0.0f) ? (scale * p1 * (sF32[r * 68 + col1] - delt)) : 0.0f;
        }
        __syncthreads();
        for (int r_sub = 0; r_sub < 16; ++r_sub) {
            int r = wid * 16 + r_sub;
            sDS[r * 72 + col0] = __float2bfloat16_rn(ds0[r_sub]);
            sDS[r * 72 + col1] = __float2bfloat16_rn(ds1[r_sub]);
        }
        __syncthreads();

        // 6. Accumulate dV += P^T @ dO and dK += dS^T @ Q (warp owns KV rows wid*16..wid*16+15)
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fPt;
            wmma::load_matrix_sync(fPt, sP + (kt * 16) * 72 + (wid * 16), 72);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fdO;
                wmma::load_matrix_sync(fdO, sdO + (kt * 16) * 136 + dt * 16, 136);
                wmma::mma_sync(frag_dV[dt], fPt, fdO, frag_dV[dt]);
            }
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fdSt;
            wmma::load_matrix_sync(fdSt, sDS + (kt * 16) * 72 + (wid * 16), 72);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fQ;
                wmma::load_matrix_sync(fQ, sQ + (kt * 16) * 136 + dt * 16, 136);
                wmma::mma_sync(frag_dK[dt], fdSt, fQ, frag_dK[dt]);
            }
        }
        __syncthreads(); // Done reading sQ + sdO; reuse as sdQ_f32

        // 7. Compute dQ = dS @ K in 2 halves of 4 tiles (64 cols each) -> store to sdQ_f32
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dQ[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) wmma::fill_fragment(frag_dQ[u], 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fdS;
                wmma::load_matrix_sync(fdS, sDS + (wid * 16) * 72 + kt * 16, 72);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fK;
                    wmma::load_matrix_sync(fK, sK + (kt * 16) * 136 + (d_half * 4 + u) * 16, 136);
                    wmma::mma_sync(frag_dQ[u], fdS, fK, frag_dQ[u]);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wmma::store_matrix_sync(sdQ_f32 + (wid * 16) * 136 + (d_half * 4 + u) * 16, frag_dQ[u], 136, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // Coalesced FP32 atomicAdd into dq_f32 (B, Hq, T, 128)
        int d = tid;
        for (int r = 0; r < 64; ++r) {
            int qp = r0 + r;
            if (qp < T) {
                float val = sdQ_f32[r * 136 + d];
                atomicAdd(&dq_f32[(((int64_t)b * Hq + hq) * T + qp) * 128 + d], val);
            }
        }
        __syncthreads();
    }

    // Flush dK -> dk_kv_f32 (B, Hkv, T, 128)
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(sdQ_f32 + (wid * 16) * 136 + dt * 16, frag_dK[dt], 136, wmma::mem_row_major);
    }
    __syncthreads();
    {
        int d = tid;
        for (int c = 0; c < 64; ++c) {
            int kp = c0 + c;
            if (kp < T) {
                float val = sdQ_f32[c * 136 + d];
                atomicAdd(&dk_kv_f32[(((int64_t)b * Hkv + hkv) * T + kp) * 128 + d], val);
            }
        }
    }
    __syncthreads();

    // Flush dV -> dv_kv_f32 (B, T, Hkv, 128)
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(sdQ_f32 + (wid * 16) * 136 + dt * 16, frag_dV[dt], 136, wmma::mem_row_major);
    }
    __syncthreads();
    {
        int d = tid;
        for (int c = 0; c < 64; ++c) {
            int kp = c0 + c;
            if (kp < T) {
                float val = sdQ_f32[c * 136 + d];
                atomicAdd(&dv_kv_f32[(((int64_t)b * T + kp) * Hkv + hkv) * 128 + d], val);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Ada sm_89 FlashAttention-2.5 (cp.async + ldmatrix + mma.sync.m16n8k16)
// Zero shared-memory softmax buffer (4-thread warp shuffle) + 0-bank-conflict swizzle
// -----------------------------------------------------------------------------

__device__ __forceinline__ int fa_swiz(int row, int col) {
    return row * 128 + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ void ptx_cp_async_16_or_zero(
    __nv_bfloat16* sm_ptr, const __nv_bfloat16* gl_ptr, bool valid
) {
    if (valid) {
        uint32_t sm_addr = __cvta_generic_to_shared(sm_ptr);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm_addr), "l"(gl_ptr));
    } else {
        *reinterpret_cast<uint4*>(sm_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void ptx_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* sm_ptr
) {
    uint32_t addr = __cvta_generic_to_shared(sm_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ptx_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* sm_ptr
) {
    uint32_t addr = __cvta_generic_to_shared(sm_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ptx_mma_m16n8k16_f32_bf16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// SMEM layout (dynamic, 33,024 B -> fits 3 CTAs/SM on L4 100 KB):
//   [0 .. 16KB]:   sK[0](8KB) + sV[0](8KB)  [also aliased as sQ(16KB) in prologue]
//   [16KB .. 32KB]: sK[1](8KB) + sV[1](8KB)
//   [32KB .. 32.25KB]: sDocK[2][32] (u16)
__global__ __launch_bounds__(128, 2) void k_flash_attn_fwd_fa25(
    const __nv_bfloat16* __restrict__ Q,   // (B, Hq, T, 128)
    const __nv_bfloat16* __restrict__ K,   // (B, Hkv, T, 128)
    const __nv_bfloat16* __restrict__ V,   // (B, T, Hkv, 128)
    const uint16_t* __restrict__ doc_ids,  // (B, T) or nullptr
    __nv_bfloat16* __restrict__ O,         // (B, T, Hq, 128)
    float* __restrict__ lse_bth,           // (B, T, Hq)
    int B, int Hq, int Hkv, int T, int window, float scale
) {
    extern __shared__ __align__(16) uint8_t fa25_smem[];
    __nv_bfloat16* sKV_buf[2] = {
        reinterpret_cast<__nv_bfloat16*>(fa25_smem),
        reinterpret_cast<__nv_bfloat16*>(fa25_smem + 16384),
    };
    uint16_t* sDocK = reinterpret_cast<uint16_t*>(fa25_smem + 32768); // 2 x 32 u16

    const int row_block = blockIdx.x * 64;
    if (row_block >= T) return;
    const int bhq = blockIdx.y;
    const int b = bhq / Hq;
    const int hq = bhq % Hq;
    const int hkv = hq / (Hq / Hkv);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int l8 = lane & 7;

    const __nv_bfloat16* Q_head = Q + ((int64_t)b * Hq + hq) * T * 128;
    const __nv_bfloat16* K_head = K + ((int64_t)b * Hkv + hkv) * T * 128;
    const __nv_bfloat16* V_head = V + ((int64_t)b * T * Hkv + hkv) * 128;
    __nv_bfloat16* O_head = O + ((int64_t)b * T * Hq + hq) * 128;
    const uint16_t* doc_b = doc_ids ? (doc_ids + (int64_t)b * T) : nullptr;

    // 1. Prologue: async load Q(64x128) into sQ alias (16KB = 1024 uint4s -> 8 per thread), then pin in q_frag regs
    __nv_bfloat16* sQ = sKV_buf[0];
    #pragma unroll
    for (int i = tid; i < 1024; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int qr = row_block + r;
        ptx_cp_async_16_or_zero(&sQ[fa_swiz(r, c)], Q_head + (int64_t)qr * 128 + c, qr < T);
    }
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int k16 = 0; k16 < 8; k16++) {
        int rA = wid * 16 + (lane & 15);
        int cA = k16 * 16 + ((lane >> 4) << 3);
        ptx_ldmatrix_x4(q_frag[k16][0], q_frag[k16][1], q_frag[k16][2], q_frag[k16][3], &sQ[fa_swiz(rA, cA)]);
    }
    __syncthreads();

    const int max_q = min(row_block + 63, T - 1);
    const int k_min = (window >= 0 && row_block > window) ? ((row_block - window) & ~31) : 0;
    const int k_max = min((max_q + 32) & ~31, (T + 31) & ~31);
    const int num_kb = (k_max > k_min) ? ((k_max - k_min) >> 5) : 0;

    auto issue_kv = [&](int buf, int kb) {
        __nv_bfloat16* sK = sKV_buf[buf];
        __nv_bfloat16* sV = sKV_buf[buf] + 4096;
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int kr = kb + r;
            bool ok = kr < T;
            ptx_cp_async_16_or_zero(&sK[fa_swiz(r, c)], K_head + (int64_t)kr * 128 + c, ok);
            ptx_cp_async_16_or_zero(&sV[fa_swiz(r, c)], V_head + (int64_t)kr * Hkv * 128 + c, ok);
        }
        if (tid < 32) {
            int kr = kb + tid;
            sDocK[buf * 32 + tid] = (doc_b && kr < T) ? doc_b[kr] : 0u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int qr0 = row_block + wid * 16 + (lane >> 2);
    const int qr1 = qr0 + 8;
    const uint16_t qd0 = (doc_b && qr0 < T) ? doc_b[qr0] : 0u;
    const uint16_t qd1 = (doc_b && qr1 < T) ? doc_b[qr1] : 0u;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float O_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        O_acc[nt][0] = 0.0f; O_acc[nt][1] = 0.0f; O_acc[nt][2] = 0.0f; O_acc[nt][3] = 0.0f;
    }

    if (num_kb > 0) issue_kv(0, k_min);

    for (int bi = 0; bi < num_kb; bi++) {
        const int cur = bi & 1;
        const int kb = k_min + bi * 32;
        if (bi + 1 < num_kb) {
            issue_kv(cur ^ 1, k_min + (bi + 1) * 32);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const __nv_bfloat16* sK = sKV_buf[cur];
        const __nv_bfloat16* sV = sKV_buf[cur] + 4096;
        const uint16_t* dk_cur = &sDocK[cur * 32];

        // Compute S = Q(16x128) @ K^T(128x32)
        float S[4][4] = {};
        #pragma unroll
        for (int k16 = 0; k16 < 8; k16++) {
            const uint32_t a0 = q_frag[k16][0], a1 = q_frag[k16][1];
            const uint32_t a2 = q_frag[k16][2], a3 = q_frag[k16][3];
            #pragma unroll
            for (int np = 0; np < 2; np++) {
                int n_off = np * 16 + ((g & 2) ? 8 : 0) + l8;
                int k_off = k16 * 16 + ((g & 1) ? 8 : 0);
                uint32_t b0, b1, b2, b3;
                ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swiz(n_off, k_off)]);
                ptx_mma_m16n8k16_f32_bf16(S[np * 2 + 0], a0, a1, a2, a3, b0, b1);
                ptx_mma_m16n8k16_f32_bf16(S[np * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }

        // Mask + register-only online softmax
        float mt0 = -1e30f, mt1 = -1e30f;
        const int c_in_tile = (lane & 3) * 2;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            int kc0 = kb + nt * 8 + c_in_tile;
            int kc1 = kc0 + 1;
            uint16_t kd0 = dk_cur[nt * 8 + c_in_tile];
            uint16_t kd1 = dk_cur[nt * 8 + c_in_tile + 1];
            bool v00 = (qr0 < T) && (kc0 < T) && (kc0 <= qr0) && (window < 0 || (qr0 - kc0) <= window) && (!doc_b || qd0 == kd0);
            bool v01 = (qr0 < T) && (kc1 < T) && (kc1 <= qr0) && (window < 0 || (qr0 - kc1) <= window) && (!doc_b || qd0 == kd1);
            bool v10 = (qr1 < T) && (kc0 < T) && (kc0 <= qr1) && (window < 0 || (qr1 - kc0) <= window) && (!doc_b || qd1 == kd0);
            bool v11 = (qr1 < T) && (kc1 < T) && (kc1 <= qr1) && (window < 0 || (qr1 - kc1) <= window) && (!doc_b || qd1 == kd1);
            S[nt][0] = v00 ? (S[nt][0] * scale) : -1e30f;
            S[nt][1] = v01 ? (S[nt][1] * scale) : -1e30f;
            S[nt][2] = v10 ? (S[nt][2] * scale) : -1e30f;
            S[nt][3] = v11 ? (S[nt][3] * scale) : -1e30f;
            mt0 = fmaxf(mt0, fmaxf(S[nt][0], S[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(S[nt][2], S[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

        float mn0 = fmaxf(m0, mt0);
        float mn1 = fmaxf(m1, mt1);
        float oa0 = (m0 > -1e20f) ? exp2f((m0 - mn0) * LOG2E) : 0.0f;
        float oa1 = (m1 > -1e20f) ? exp2f((m1 - mn1) * LOG2E) : 0.0f;

        if (m0 > -1e20f && oa0 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < 16; dt++) { O_acc[dt][0] *= oa0; O_acc[dt][1] *= oa0; }
        }
        if (m1 > -1e20f && oa1 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < 16; dt++) { O_acc[dt][2] *= oa1; O_acc[dt][3] *= oa1; }
        }

        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            S[nt][0] = (S[nt][0] > -1e20f) ? exp2f((S[nt][0] - mn0) * LOG2E) : 0.0f;
            S[nt][1] = (S[nt][1] > -1e20f) ? exp2f((S[nt][1] - mn0) * LOG2E) : 0.0f;
            S[nt][2] = (S[nt][2] > -1e20f) ? exp2f((S[nt][2] - mn1) * LOG2E) : 0.0f;
            S[nt][3] = (S[nt][3] > -1e20f) ? exp2f((S[nt][3] - mn1) * LOG2E) : 0.0f;
            ps0 += S[nt][0] + S[nt][1];
            ps1 += S[nt][2] + S[nt][3];
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * oa0 + ps0;
        l1 = l1 * oa1 + ps1;
        m0 = mn0;
        m1 = mn1;

        // O_acc += P(16x32) @ V(32x128) directly from P in registers!
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            __nv_bfloat162 p01 = __floats2bfloat162_rn(S[ks * 2][0], S[ks * 2][1]);
            __nv_bfloat162 p23 = __floats2bfloat162_rn(S[ks * 2][2], S[ks * 2][3]);
            __nv_bfloat162 q01 = __floats2bfloat162_rn(S[ks * 2 + 1][0], S[ks * 2 + 1][1]);
            __nv_bfloat162 q23 = __floats2bfloat162_rn(S[ks * 2 + 1][2], S[ks * 2 + 1][3]);
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&p01);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&p23);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&q01);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&q23);
            int kv_r = ks * 16 + ((g & 1) ? 8 : 0) + l8;
            #pragma unroll
            for (int d16 = 0; d16 < 8; d16++) {
                int d_c = d16 * 16 + ((g & 2) ? 8 : 0);
                uint32_t b0, b1, b2, b3;
                ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swiz(kv_r, d_c)]);
                ptx_mma_m16n8k16_f32_bf16(O_acc[d16 * 2 + 0], a0, a1, a2, a3, b0, b1);
                ptx_mma_m16n8k16_f32_bf16(O_acc[d16 * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    // Write final O((B, T, Hq, 128)) and lse((B, T, Hq))
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int d_lane = (lane & 3) * 2;
    if (qr0 < T) {
        __nv_bfloat16* row_out = O_head + (int64_t)qr0 * Hq * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            __nv_bfloat162 v = __floats2bfloat162_rn(O_acc[dt][0] * inv0, O_acc[dt][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(row_out + dt * 8 + d_lane) = v;
        }
        if ((lane & 3) == 0) {
            lse_bth[((int64_t)b * T + qr0) * Hq + hq] = (l0 > 0.0f) ? (m0 + logf(l0)) : -CUDART_INF_F;
        }
    }
    if (qr1 < T) {
        __nv_bfloat16* row_out = O_head + (int64_t)qr1 * Hq * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; dt++) {
            __nv_bfloat162 v = __floats2bfloat162_rn(O_acc[dt][2] * inv1, O_acc[dt][3] * inv1);
            *reinterpret_cast<__nv_bfloat162*>(row_out + dt * 8 + d_lane) = v;
        }
        if ((lane & 3) == 0) {
            lse_bth[((int64_t)b * T + qr1) * Hq + hq] = (l1 > 0.0f) ? (m1 + logf(l1)) : -CUDART_INF_F;
        }
    }
}

// SMEM layout (dynamic, 38,400 B -> fits 2 CTAs/SM on L4 100 KB):
//   [0 .. 8KB]:     sK   (32 x 128 BF16 swizzled)
//   [8 .. 16KB]:    sV   (32 x 128 BF16 swizzled)
//   [16 .. 24KB]:   sQ   (32 x 128 BF16 swizzled)
//   [24 .. 32KB]:   sdO  (32 x 128 BF16 swizzled)
//   [32 .. 34.5KB]: sP   (32 x 40  BF16 zero bank conflicts)
//   [34.5 .. 37KB]: sdS  (32 x 40  BF16 zero bank conflicts)
//   [37 .. 37.5KB]: sLSE(32f), sDelta(32f), sDocK(32 u16), sDocQ(32 u16)
__global__ __launch_bounds__(128, 2) void k_flash_attn_bwd_fa25(
    const __nv_bfloat16* __restrict__ Q,   // (B, Hq, T, 128)
    const __nv_bfloat16* __restrict__ K,   // (B, Hkv, T, 128)
    const __nv_bfloat16* __restrict__ V,   // (B, T, Hkv, 128)
    const __nv_bfloat16* __restrict__ dO,  // (B, T, Hq, 128)
    const float* __restrict__ lse_bth,     // (B, T, Hq)
    const float* __restrict__ delta_bth,   // (B, T, Hq)
    const uint16_t* __restrict__ doc_ids,  // (B, T) or nullptr
    float* __restrict__ dQ_f32,            // (B, Hq, T, 128)
    float* __restrict__ dK_kv_f32,         // (B, Hkv, T, 128)
    float* __restrict__ dV_kv_f32,         // (B, T, Hkv, 128)
    int B, int Hq, int Hkv, int T, int window, float scale
) {
    extern __shared__ __align__(16) uint8_t fa25_bwd_smem[];
    __nv_bfloat16* sK   = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem);
    __nv_bfloat16* sV   = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem + 8192);
    __nv_bfloat16* sQ   = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem + 16384);
    __nv_bfloat16* sdO  = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem + 24576);
    __nv_bfloat16* sP   = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem + 32768); // 32*40*2 = 2560
    __nv_bfloat16* sdS  = reinterpret_cast<__nv_bfloat16*>(fa25_bwd_smem + 35328); // 32*40*2 = 2560
    float* sLSE         = reinterpret_cast<float*>(fa25_bwd_smem + 37888);         // 128 B
    float* sDelta       = reinterpret_cast<float*>(fa25_bwd_smem + 38016);         // 128 B
    uint16_t* sDocK     = reinterpret_cast<uint16_t*>(fa25_bwd_smem + 38144);      // 64 B
    uint16_t* sDocQ     = reinterpret_cast<uint16_t*>(fa25_bwd_smem + 38208);      // 64 B

    const int kv0 = blockIdx.x * 32;
    if (kv0 >= T) return;
    const int bhq = blockIdx.y;
    const int b = bhq / Hq;
    const int hq = bhq % Hq;
    const int hkv = hq / (Hq / Hkv);

    const int q_start = kv0;
    const int q_end = (window < 0) ? T : min(T, kv0 + 32 + window);
    if (q_start >= q_end) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int wm = wid >> 1; // 0..1
    const int wn = wid & 1;  // 0..1
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int l8 = lane & 7;

    const __nv_bfloat16* Q_head = Q + ((int64_t)b * Hq + hq) * T * 128;
    const __nv_bfloat16* K_head = K + ((int64_t)b * Hkv + hkv) * T * 128;
    const __nv_bfloat16* V_head = V + ((int64_t)b * T * Hkv + hkv) * 128;
    const __nv_bfloat16* dO_head = dO + ((int64_t)b * T * Hq + hq) * 128;
    float* dQ_head = dQ_f32 + ((int64_t)b * Hq + hq) * T * 128;
    float* dK_head = dK_kv_f32 + ((int64_t)b * Hkv + hkv) * T * 128;
    float* dV_head = dV_kv_f32 + ((int64_t)b * T * Hkv + hkv) * 128;
    const uint16_t* doc_b = doc_ids ? (doc_ids + (int64_t)b * T) : nullptr;

    // Load persistent K, V tile into SMEM
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        int r = i >> 4;
        int c = (i & 15) << 3;
        int kr = kv0 + r;
        bool ok = kr < T;
        ptx_cp_async_16_or_zero(&sK[fa_swiz(r, c)], K_head + (int64_t)kr * 128 + c, ok);
        ptx_cp_async_16_or_zero(&sV[fa_swiz(r, c)], V_head + (int64_t)kr * Hkv * 128 + c, ok);
    }
    if (tid < 32) {
        int kr = kv0 + tid;
        sDocK[tid] = (doc_b && kr < T) ? doc_b[kr] : 0u;
    }
    asm volatile("cp.async.commit_group;\n");

    float dK_acc[8][4];
    float dV_acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        dK_acc[i][0] = 0.0f; dK_acc[i][1] = 0.0f; dK_acc[i][2] = 0.0f; dK_acc[i][3] = 0.0f;
        dV_acc[i][0] = 0.0f; dV_acc[i][1] = 0.0f; dV_acc[i][2] = 0.0f; dV_acc[i][3] = 0.0f;
    }

    for (int r0 = q_start; r0 < q_end; r0 += 32) {
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int r = i >> 4;
            int c = (i & 15) << 3;
            int qr = r0 + r;
            bool ok = qr < T;
            ptx_cp_async_16_or_zero(&sQ[fa_swiz(r, c)], Q_head + (int64_t)qr * 128 + c, ok);
            ptx_cp_async_16_or_zero(&sdO[fa_swiz(r, c)], dO_head + (int64_t)qr * Hq * 128 + c, ok);
        }
        if (tid < 32) {
            int qr = r0 + tid;
            if (qr < T) {
                int64_t idx = ((int64_t)b * T + qr) * Hq + hq;
                sLSE[tid] = lse_bth[idx];
                sDelta[tid] = delta_bth[idx];
                sDocQ[tid] = doc_b ? doc_b[qr] : 0u;
            } else {
                sLSE[tid] = -1e30f;
                sDelta[tid] = 0.0f;
                sDocQ[tid] = 0u;
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // 1. S^T = K[wm] @ Q[wn]^T, dP^T = V[wm] @ dO[wn]^T (16 K x 16 Q per warp)
        float ST[2][4] = {};
        float dPT[2][4] = {};
        #pragma unroll
        for (int k16 = 0; k16 < 8; k16++) {
            uint32_t k0, k1, k2, k3, v0, v1, v2, v3;
            int kr_a = wm * 16 + (lane & 15);
            int kc_a = k16 * 16 + ((lane >> 4) << 3);
            ptx_ldmatrix_x4(k0, k1, k2, k3, &sK[fa_swiz(kr_a, kc_a)]);
            ptx_ldmatrix_x4(v0, v1, v2, v3, &sV[fa_swiz(kr_a, kc_a)]);

            int qr_b = wn * 16 + ((g & 2) ? 8 : 0) + l8;
            int qc_b = k16 * 16 + ((g & 1) ? 8 : 0);
            uint32_t q0, q1, q2, q3, do0, do1, do2, do3;
            ptx_ldmatrix_x4(q0, q1, q2, q3, &sQ[fa_swiz(qr_b, qc_b)]);
            ptx_ldmatrix_x4(do0, do1, do2, do3, &sdO[fa_swiz(qr_b, qc_b)]);

            ptx_mma_m16n8k16_f32_bf16(ST[0],  k0, k1, k2, k3, q0,  q1);
            ptx_mma_m16n8k16_f32_bf16(ST[1],  k0, k1, k2, k3, q2,  q3);
            ptx_mma_m16n8k16_f32_bf16(dPT[0], v0, v1, v2, v3, do0, do1);
            ptx_mma_m16n8k16_f32_bf16(dPT[1], v0, v1, v2, v3, do2, do3);
        }

        // 2. P^T and dS^T -> write sP[k_local * 40 + q_local] and sdS[k_local * 40 + q_local]
        const int kl0 = wm * 16 + (lane >> 2);
        const int kl1 = kl0 + 8;
        const int k_abs0 = kv0 + kl0;
        const int k_abs1 = kv0 + kl1;
        const uint16_t kd0 = sDocK[kl0];
        const uint16_t kd1 = sDocK[kl1];

        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            int ql = wn * 16 + nt * 8 + (lane & 3) * 2;
            int qa0 = r0 + ql, qa1 = qa0 + 1;
            float lse0 = sLSE[ql], lse1 = sLSE[ql + 1];
            float del0 = sDelta[ql], del1 = sDelta[ql + 1];
            uint16_t qd0 = sDocQ[ql], qd1 = sDocQ[ql + 1];

            bool ok00 = (qa0 < T) && (k_abs0 < T) && (k_abs0 <= qa0) && (window < 0 || (qa0 - k_abs0) <= window) && (!doc_b || qd0 == kd0) && (lse0 > -1e20f);
            bool ok01 = (qa1 < T) && (k_abs0 < T) && (k_abs0 <= qa1) && (window < 0 || (qa1 - k_abs0) <= window) && (!doc_b || qd1 == kd0) && (lse1 > -1e20f);
            bool ok10 = (qa0 < T) && (k_abs1 < T) && (k_abs1 <= qa0) && (window < 0 || (qa0 - k_abs1) <= window) && (!doc_b || qd0 == kd1) && (lse0 > -1e20f);
            bool ok11 = (qa1 < T) && (k_abs1 < T) && (k_abs1 <= qa1) && (window < 0 || (qa1 - k_abs1) <= window) && (!doc_b || qd1 == kd1) && (lse1 > -1e20f);

            float p00 = ok00 ? exp2f((ST[nt][0] * scale - lse0) * LOG2E) : 0.0f;
            float p01 = ok01 ? exp2f((ST[nt][1] * scale - lse1) * LOG2E) : 0.0f;
            float p10 = ok10 ? exp2f((ST[nt][2] * scale - lse0) * LOG2E) : 0.0f;
            float p11 = ok11 ? exp2f((ST[nt][3] * scale - lse1) * LOG2E) : 0.0f;

            float ds00 = ok00 ? (p00 * (dPT[nt][0] - del0) * scale) : 0.0f;
            float ds01 = ok01 ? (p01 * (dPT[nt][1] - del1) * scale) : 0.0f;
            float ds10 = ok10 ? (p10 * (dPT[nt][2] - del0) * scale) : 0.0f;
            float ds11 = ok11 ? (p11 * (dPT[nt][3] - del1) * scale) : 0.0f;

            *reinterpret_cast<__nv_bfloat162*>(&sP[kl0 * 40 + ql])  = __floats2bfloat162_rn(p00, p01);
            *reinterpret_cast<__nv_bfloat162*>(&sP[kl1 * 40 + ql])  = __floats2bfloat162_rn(p10, p11);
            *reinterpret_cast<__nv_bfloat162*>(&sdS[kl0 * 40 + ql]) = __floats2bfloat162_rn(ds00, ds01);
            *reinterpret_cast<__nv_bfloat162*>(&sdS[kl1 * 40 + ql]) = __floats2bfloat162_rn(ds10, ds11);
        }
        __syncthreads();

        // 3. dV += P^T @ dO, dK += dS^T @ Q, and dQ += dS @ K
        float dQ_acc[8][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            uint32_t pa0, pa1, pa2, pa3, sa0, sa1, sa2, sa3, qt0, qt1, qt2, qt3;
            int kr_p = wm * 16 + (lane & 15);
            int kc_p = ks * 16 + ((lane >> 4) << 3);
            ptx_ldmatrix_x4(pa0, pa1, pa2, pa3, &sP[kr_p * 40 + kc_p]);
            ptx_ldmatrix_x4(sa0, sa1, sa2, sa3, &sdS[kr_p * 40 + kc_p]);

            // dS(Q_wm, K_ks) via .trans.x4 on sdS[K, Q]: M=Q (g&1), K=K (g&2)
            int ds_kr = ks * 16 + ((g & 2) ? 8 : 0) + l8;
            int ds_qc = wm * 16 + ((g & 1) ? 8 : 0);
            ptx_ldmatrix_x4_trans(qt0, qt1, qt2, qt3, &sdS[ds_kr * 40 + ds_qc]);

            int br = ks * 16 + ((g & 1) ? 8 : 0) + l8;
            #pragma unroll
            for (int d16 = 0; d16 < 4; d16++) {
                int bc = wn * 64 + d16 * 16 + ((g & 2) ? 8 : 0);
                uint32_t bdo0, bdo1, bdo2, bdo3, bq0, bq1, bq2, bq3, bk0, bk1, bk2, bk3;
                ptx_ldmatrix_x4_trans(bdo0, bdo1, bdo2, bdo3, &sdO[fa_swiz(br, bc)]);
                ptx_ldmatrix_x4_trans(bq0,  bq1,  bq2,  bq3,  &sQ[fa_swiz(br, bc)]);
                ptx_ldmatrix_x4_trans(bk0,  bk1,  bk2,  bk3,  &sK[fa_swiz(br, bc)]);

                ptx_mma_m16n8k16_f32_bf16(dV_acc[d16 * 2 + 0], pa0, pa1, pa2, pa3, bdo0, bdo1);
                ptx_mma_m16n8k16_f32_bf16(dV_acc[d16 * 2 + 1], pa0, pa1, pa2, pa3, bdo2, bdo3);
                ptx_mma_m16n8k16_f32_bf16(dK_acc[d16 * 2 + 0], sa0, sa1, sa2, sa3, bq0,  bq1);
                ptx_mma_m16n8k16_f32_bf16(dK_acc[d16 * 2 + 1], sa0, sa1, sa2, sa3, bq2,  bq3);
                ptx_mma_m16n8k16_f32_bf16(dQ_acc[d16 * 2 + 0], qt0, qt1, qt2, qt3, bk0,  bk1);
                ptx_mma_m16n8k16_f32_bf16(dQ_acc[d16 * 2 + 1], qt0, qt1, qt2, qt3, bk2,  bk3);
            }
        }

        // Atomic accumulate dQ_acc -> dQ_head (B, Hq, T, 128)
        const int qa0 = r0 + wm * 16 + (lane >> 2);
        const int qa1 = qa0 + 8;
        const int dc = wn * 64 + (lane & 3) * 2;
        if (qa0 < T) {
            float* dst = dQ_head + (int64_t)qa0 * 128 + dc;
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                atomicAdd(dst + dt * 8,     dQ_acc[dt][0]);
                atomicAdd(dst + dt * 8 + 1, dQ_acc[dt][1]);
            }
        }
        if (qa1 < T) {
            float* dst = dQ_head + (int64_t)qa1 * 128 + dc;
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                atomicAdd(dst + dt * 8,     dQ_acc[dt][2]);
                atomicAdd(dst + dt * 8 + 1, dQ_acc[dt][3]);
            }
        }
        __syncthreads();
    }

    // Atomic accumulate dK_acc -> (B, Hkv, T, 128), dV_acc -> (B, T, Hkv, 128)
    const int ka0 = kv0 + wm * 16 + (lane >> 2);
    const int ka1 = ka0 + 8;
    const int dc = wn * 64 + (lane & 3) * 2;
    if (ka0 < T) {
        float* dk_dst = dK_head + (int64_t)ka0 * 128 + dc;
        float* dv_dst = dV_head + (int64_t)ka0 * Hkv * 128 + dc;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            atomicAdd(dk_dst + dt * 8,     dK_acc[dt][0]);
            atomicAdd(dk_dst + dt * 8 + 1, dK_acc[dt][1]);
            atomicAdd(dv_dst + dt * 8,     dV_acc[dt][0]);
            atomicAdd(dv_dst + dt * 8 + 1, dV_acc[dt][1]);
        }
    }
    if (ka1 < T) {
        float* dk_dst = dK_head + (int64_t)ka1 * 128 + dc;
        float* dv_dst = dV_head + (int64_t)ka1 * Hkv * 128 + dc;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            atomicAdd(dk_dst + dt * 8,     dK_acc[dt][2]);
            atomicAdd(dk_dst + dt * 8 + 1, dK_acc[dt][3]);
            atomicAdd(dv_dst + dt * 8,     dV_acc[dt][2]);
            atomicAdd(dv_dst + dt * 8 + 1, dV_acc[dt][3]);
        }
    }
}

// -----------------------------------------------------------------------------
// ReLU^2 MLP Activation
// -----------------------------------------------------------------------------

__global__ void k_relu_sq_fwd_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)x) & 15) == 0) && ((((uintptr_t)y) & 15) == 0)) {
        float2 f[4];
        bf16x8_to_f2(reinterpret_cast<const uint4*>(x)[i8], f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float vx = fmaxf(f[k].x, 0.0f);
            float vy = fmaxf(f[k].y, 0.0f);
            f[k] = make_float2(vx * vx, vy * vy);
        }
        reinterpret_cast<uint4*>(y)[i8] = f2_to_bf16x8(f);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        float v = fmaxf(__bfloat162float(x[base + k]), 0.0f);
        y[base + k] = __float2bfloat16_rn(v * v);
    }
}

__global__ void k_relu_sq_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x_pre,
    __nv_bfloat16* __restrict__ dx,
    size_t n
) {
    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)dy) & 15) == 0) && ((((uintptr_t)x_pre) & 15) == 0) && ((((uintptr_t)dx) & 15) == 0)) {
        float2 fd[4], fp[4], fx[4];
        bf16x8_to_f2(reinterpret_cast<const uint4*>(dy)[i8], fd);
        bf16x8_to_f2(reinterpret_cast<const uint4*>(x_pre)[i8], fp);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float vx = (fp[k].x > 0.0f) ? (2.0f * fp[k].x * fd[k].x) : 0.0f;
            float vy = (fp[k].y > 0.0f) ? (2.0f * fp[k].y * fd[k].y) : 0.0f;
            fx[k] = make_float2(vx, vy);
        }
        reinterpret_cast<uint4*>(dx)[i8] = f2_to_bf16x8(fx);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        float xp = __bfloat162float(x_pre[base + k]);
        dx[base + k] = __float2bfloat16_rn(xp > 0.0f ? (2.0f * xp * __bfloat162float(dy[base + k])) : 0.0f);
    }
}

// -----------------------------------------------------------------------------
// Zero-Recompute Softcapped Chunked Cross-Entropy Forward + Gradient
// -----------------------------------------------------------------------------

__device__ __forceinline__ void block_reduce_online_softmax(
    float& lmax, float& lsum, float* sm_max, float* sm_sum
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float omax = __shfl_xor_sync(0xffffffffu, lmax, offset);
        float osum = __shfl_xor_sync(0xffffffffu, lsum, offset);
        float m = fmaxf(lmax, omax);
        lsum = (lsum > 0.0f ? lsum * expf(lmax - m) : 0.0f)
             + (osum > 0.0f ? osum * expf(omax - m) : 0.0f);
        lmax = m;
    }
    if (lane == 0) {
        sm_max[wid] = lmax;
        sm_sum[wid] = lsum;
    }
    __syncthreads();
    float tmax = (tid < num_warps) ? sm_max[tid] : -CUDART_INF_F;
    float tsum = (tid < num_warps) ? sm_sum[tid] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float omax = __shfl_xor_sync(0xffffffffu, tmax, offset);
            float osum = __shfl_xor_sync(0xffffffffu, tsum, offset);
            float m = fmaxf(tmax, omax);
            tsum = (tsum > 0.0f ? tsum * expf(tmax - m) : 0.0f)
                 + (osum > 0.0f ? osum * expf(omax - m) : 0.0f);
            tmax = m;
        }
        if (tid == 0) {
            sm_max[0] = tmax;
            sm_sum[0] = tsum;
        }
    }
    __syncthreads();
    lmax = sm_max[0];
    lsum = sm_sum[0];
}

__global__ void k_softcap_ce_chunk(
    float* __restrict__ logits_f32,         // (M_c, V_pad) overwritten in-place with softcapped logits
    const int32_t* __restrict__ targets,    // (M_c,)
    __nv_bfloat16* __restrict__ dlogits_bf, // (M_c, V_pad)
    float* __restrict__ loss_sum_out,       // scalar accumulator
    int M_c, int V_real, int V_pad, float grad_scale
) {
    __shared__ float sm_max[32];
    __shared__ float sm_sum[32];
    __shared__ float sh_sc_tgt;
    int r = blockIdx.x;
    if (r >= M_c) return;
    int tgt = targets[r];
    float* z = logits_f32 + (int64_t)r * V_pad;
    __nv_bfloat16* dz = dlogits_bf + (int64_t)r * V_pad;

    bool vec_ok = ((V_pad & 3) == 0)
        && ((((uintptr_t)z) & 15) == 0)
        && ((((uintptr_t)dz) & 7) == 0);

    if (tgt < 0 || tgt >= V_real) {
        if (vec_ok) {
            uint2* dz2 = reinterpret_cast<uint2*>(dz);
            uint2 zero2;
            zero2.x = 0u;
            zero2.y = 0u;
            int vp4 = V_pad >> 2;
            for (int c4 = threadIdx.x; c4 < vp4; c4 += blockDim.x) dz2[c4] = zero2;
        } else {
            for (int c = threadIdx.x; c < V_pad; c += blockDim.x) dz[c] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    float lmax = -CUDART_INF_F;
    float lsum = 0.0f;
    const float inv_sc = 1.0f / SOFTCAP;
    int vr4 = V_real >> 2;

    if (vec_ok) {
        float4* z4 = reinterpret_cast<float4*>(z);
        for (int c4 = threadIdx.x; c4 < vr4; c4 += blockDim.x) {
            float4 v = z4[c4];
            v.x = SOFTCAP * tanhf(v.x * inv_sc);
            v.y = SOFTCAP * tanhf(v.y * inv_sc);
            v.z = SOFTCAP * tanhf(v.z * inv_sc);
            v.w = SOFTCAP * tanhf(v.w * inv_sc);
            z4[c4] = v;

            float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            float m_new = fmaxf(lmax, m4);
            float s4 = expf(v.x - m_new) + expf(v.y - m_new)
                     + expf(v.z - m_new) + expf(v.w - m_new);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + s4;
            lmax = m_new;

            int base = c4 << 2;
            if (tgt >= base && tgt < base + 4) {
                int off = tgt - base;
                sh_sc_tgt = (off == 0) ? v.x : (off == 1) ? v.y : (off == 2) ? v.z : v.w;
            }
        }
        for (int c = (vr4 << 2) + threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(z[c] * inv_sc);
            z[c] = sc;
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + expf(sc - m_new);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    } else {
        for (int c = threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(z[c] * inv_sc);
            z[c] = sc;
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + expf(sc - m_new);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    }

    block_reduce_online_softmax(lmax, lsum, sm_max, sm_sum);
    float row_max = lmax;
    float row_sum = lsum;
    float inv_sum = 1.0f / row_sum;

    if (threadIdx.x == 0) {
        float nll = -(sh_sc_tgt - row_max - logf(row_sum));
        atomicAdd(loss_sum_out, nll);
    }

    if (vec_ok) {
        const float4* z4 = reinterpret_cast<const float4*>(z);
        uint2* dz2 = reinterpret_cast<uint2*>(dz);
        for (int c4 = threadIdx.x; c4 < vr4; c4 += blockDim.x) {
            float4 sc = z4[c4];
            int base = c4 << 2;
            float p0 = expf(sc.x - row_max) * inv_sum;
            float p1 = expf(sc.y - row_max) * inv_sum;
            float p2 = expf(sc.z - row_max) * inv_sum;
            float p3 = expf(sc.w - row_max) * inv_sum;
            float u0 = sc.x * inv_sc;
            float u1 = sc.y * inv_sc;
            float u2 = sc.z * inv_sc;
            float u3 = sc.w * inv_sc;
            float g0 = (p0 - ((base + 0 == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u0 * u0);
            float g1 = (p1 - ((base + 1 == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u1 * u1);
            float g2 = (p2 - ((base + 2 == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u2 * u2);
            float g3 = (p3 - ((base + 3 == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u3 * u3);
            __nv_bfloat162 b01 = __floats2bfloat162_rn(g0, g1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(g2, g3);
            uint2 out2;
            out2.x = *reinterpret_cast<const unsigned int*>(&b01);
            out2.y = *reinterpret_cast<const unsigned int*>(&b23);
            dz2[c4] = out2;
        }
        for (int c = (vr4 << 2) + threadIdx.x; c < V_pad; c += blockDim.x) {
            if (c < V_real) {
                float sc = z[c];
                float prob = expf(sc - row_max) * inv_sum;
                float ds = (prob - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale;
                float u = sc * inv_sc;
                dz[c] = __float2bfloat16_rn(ds * (1.0f - u * u));
            } else {
                dz[c] = __float2bfloat16_rn(0.0f);
            }
        }
    } else {
        for (int c = threadIdx.x; c < V_pad; c += blockDim.x) {
            if (c < V_real) {
                float sc = z[c];
                float prob = expf(sc - row_max) * inv_sum;
                float ds = (prob - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale;
                float u = sc * inv_sc;
                dz[c] = __float2bfloat16_rn(ds * (1.0f - u * u));
            } else {
                dz[c] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

__global__ void k_softcap_ce_eval_chunk(
    const float* __restrict__ logits_f32, // (M_c, V_pad)
    const int32_t* __restrict__ targets,  // (M_c,)
    const int32_t* __restrict__ tok_bytes,// (V_real,)
    float* __restrict__ nats_sum_out,
    int64_t* __restrict__ bytes_sum_out,
    int M_c, int V_real, int V_pad
) {
    __shared__ float sm_max[32];
    __shared__ float sm_sum[32];
    __shared__ float sh_sc_tgt;
    int r = blockIdx.x;
    if (r >= M_c) return;
    int tgt = targets[r];
    if (tgt < 0 || tgt >= V_real) return;

    const float* z = logits_f32 + (int64_t)r * V_pad;
    float lmax = -CUDART_INF_F;
    float lsum = 0.0f;
    const float inv_sc = 1.0f / SOFTCAP;
    int vr4 = V_real >> 2;
    bool vec_ok = ((V_pad & 3) == 0) && ((((uintptr_t)z) & 15) == 0);

    if (vec_ok) {
        const float4* z4 = reinterpret_cast<const float4*>(z);
        for (int c4 = threadIdx.x; c4 < vr4; c4 += blockDim.x) {
            float4 v = z4[c4];
            v.x = SOFTCAP * tanhf(v.x * inv_sc);
            v.y = SOFTCAP * tanhf(v.y * inv_sc);
            v.z = SOFTCAP * tanhf(v.z * inv_sc);
            v.w = SOFTCAP * tanhf(v.w * inv_sc);

            float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            float m_new = fmaxf(lmax, m4);
            float s4 = expf(v.x - m_new) + expf(v.y - m_new)
                     + expf(v.z - m_new) + expf(v.w - m_new);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + s4;
            lmax = m_new;

            int base = c4 << 2;
            if (tgt >= base && tgt < base + 4) {
                int off = tgt - base;
                sh_sc_tgt = (off == 0) ? v.x : (off == 1) ? v.y : (off == 2) ? v.z : v.w;
            }
        }
        for (int c = (vr4 << 2) + threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(z[c] * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + expf(sc - m_new);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    } else {
        for (int c = threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(z[c] * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * expf(lmax - m_new) : 0.0f) + expf(sc - m_new);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    }

    block_reduce_online_softmax(lmax, lsum, sm_max, sm_sum);

    if (threadIdx.x == 0) {
        int32_t nb = tok_bytes[tgt];
        if (nb > 0) {
            float nll = -(sh_sc_tgt - lmax - logf(lsum));
            atomicAdd(nats_sum_out, nll);
            atomicAdd((unsigned long long*)bytes_sum_out, (unsigned long long)nb);
        }
    }
}

// -----------------------------------------------------------------------------
// v3 BF16-Logits + exp2f Online Softcap Cross-Entropy (zero Pass-1 writeback)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void block_reduce_online_softmax_exp2(
    float& lmax, float& lsum, float* sm_max, float* sm_sum
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float omax = __shfl_xor_sync(0xffffffffu, lmax, offset);
        float osum = __shfl_xor_sync(0xffffffffu, lsum, offset);
        float m = fmaxf(lmax, omax);
        lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m) * LOG2E) : 0.0f)
             + (osum > 0.0f ? osum * exp2f((omax - m) * LOG2E) : 0.0f);
        lmax = m;
    }
    if (lane == 0) {
        sm_max[wid] = lmax;
        sm_sum[wid] = lsum;
    }
    __syncthreads();
    float tmax = (tid < num_warps) ? sm_max[tid] : -CUDART_INF_F;
    float tsum = (tid < num_warps) ? sm_sum[tid] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float omax = __shfl_xor_sync(0xffffffffu, tmax, offset);
            float osum = __shfl_xor_sync(0xffffffffu, tsum, offset);
            float m = fmaxf(tmax, omax);
            tsum = (tsum > 0.0f ? tsum * exp2f((tmax - m) * LOG2E) : 0.0f)
                 + (osum > 0.0f ? osum * exp2f((omax - m) * LOG2E) : 0.0f);
            tmax = m;
        }
        if (tid == 0) {
            sm_max[0] = tmax;
            sm_sum[0] = tsum;
        }
    }
    __syncthreads();
    lmax = sm_max[0];
    lsum = sm_sum[0];
}

__device__ __forceinline__ uint2 pack_e5m2_x8(const float* g) {
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_fp8_storage_t v = __nv_cvt_float_to_fp8(g[i], __NV_SATFINITE, __NV_E5M2);
        b[i] = (uint8_t)v;
    }
    uint2 u;
    u.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    u.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    return u;
}

__device__ __forceinline__ uint2 pack_e4m3_x8(const float* g) {
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_fp8_storage_t v = __nv_cvt_float_to_fp8(g[i], __NV_SATFINITE, __NV_E4M3);
        b[i] = (uint8_t)v;
    }
    uint2 u;
    u.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    u.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    return u;
}

__global__ void k_softcap_ce_chunk_bf16(
    const __nv_bfloat16* __restrict__ logits_bf, // (M_c, V_pad) read-only!
    const int32_t* __restrict__ targets,         // (M_c,)
    __nv_bfloat16* __restrict__ dlogits_bf,      // (M_c, V_pad) nullable if dlogits_e5m2 set
    uint8_t* __restrict__ dlogits_e5m2,          // (M_c, V_pad) nullable
    float* __restrict__ dlogits_scale_out,       // nullable device scalar
    float* __restrict__ loss_sum_out,            // scalar accumulator
    int M_c, int V_real, int V_pad, float grad_scale
) {
    __shared__ float sm_max[32];
    __shared__ float sm_sum[32];
    __shared__ float sh_sc_tgt;
    int r = blockIdx.x;
    if (r >= M_c) return;
    if (r == 0 && threadIdx.x == 0 && dlogits_scale_out != nullptr) {
        float amax = fmaxf(grad_scale, 1e-12f);
        *dlogits_scale_out = amax / 32768.0f;
    }
    int tgt = targets[r];
    const __nv_bfloat16* z = logits_bf + (int64_t)r * V_pad;
    __nv_bfloat16* dz = dlogits_bf ? (dlogits_bf + (int64_t)r * V_pad) : nullptr;
    uint8_t* dz8 = dlogits_e5m2 ? (dlogits_e5m2 + (int64_t)r * V_pad) : nullptr;

    bool vec_ok = ((V_pad & 7) == 0)
        && ((((uintptr_t)z) & 15) == 0)
        && (!dz || ((((uintptr_t)dz) & 15) == 0))
        && (!dz8 || ((((uintptr_t)dz8) & 7) == 0));

    if (tgt < 0 || tgt >= V_real) {
        if (dz) {
            if (vec_ok) {
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                uint4* dz4 = reinterpret_cast<uint4*>(dz);
                int vp8 = V_pad >> 3;
                for (int c8 = threadIdx.x; c8 < vp8; c8 += blockDim.x) dz4[c8] = zero4;
            } else {
                for (int c = threadIdx.x; c < V_pad; c += blockDim.x) dz[c] = __float2bfloat16_rn(0.0f);
            }
        }
        if (dz8) {
            if (vec_ok) {
                uint2 zero2 = make_uint2(0u, 0u);
                uint2* d8_2 = reinterpret_cast<uint2*>(dz8);
                int vp8 = V_pad >> 3;
                for (int c8 = threadIdx.x; c8 < vp8; c8 += blockDim.x) d8_2[c8] = zero2;
            } else {
                for (int c = threadIdx.x; c < V_pad; c += blockDim.x) dz8[c] = 0u;
            }
        }
        return;
    }

    float lmax = -CUDART_INF_F;
    float lsum = 0.0f;
    const float inv_sc = 1.0f / SOFTCAP;
    int vr8 = V_real >> 3;

    if (vec_ok) {
        const uint4* z8 = reinterpret_cast<const uint4*>(z);
        for (int c8 = threadIdx.x; c8 < vr8; c8 += blockDim.x) {
            float2 f[4];
            bf16x8_to_f2(z8[c8], f);
            float sc[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sc[2 * k]     = SOFTCAP * tanhf(f[k].x * inv_sc);
                sc[2 * k + 1] = SOFTCAP * tanhf(f[k].y * inv_sc);
            }
            float m8 = fmaxf(
                fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3])),
                fmaxf(fmaxf(sc[4], sc[5]), fmaxf(sc[6], sc[7]))
            );
            float m_new = fmaxf(lmax, m8);
            float s8 = exp2f((sc[0] - m_new) * LOG2E) + exp2f((sc[1] - m_new) * LOG2E)
                     + exp2f((sc[2] - m_new) * LOG2E) + exp2f((sc[3] - m_new) * LOG2E)
                     + exp2f((sc[4] - m_new) * LOG2E) + exp2f((sc[5] - m_new) * LOG2E)
                     + exp2f((sc[6] - m_new) * LOG2E) + exp2f((sc[7] - m_new) * LOG2E);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + s8;
            lmax = m_new;
            int base = c8 << 3;
            if (tgt >= base && tgt < base + 8) sh_sc_tgt = sc[tgt - base];
        }
        for (int c = (vr8 << 3) + threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + exp2f((sc - m_new) * LOG2E);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    } else {
        for (int c = threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + exp2f((sc - m_new) * LOG2E);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    }

    block_reduce_online_softmax_exp2(lmax, lsum, sm_max, sm_sum);
    float row_max = lmax;
    float inv_sum = 1.0f / lsum;
    float inv_dscale = 32768.0f / fmaxf(grad_scale, 1e-12f);

    if (threadIdx.x == 0) {
        float nll = -(sh_sc_tgt - row_max - logf(lsum));
        atomicAdd(loss_sum_out, nll);
    }

    if (vec_ok) {
        const uint4* z8 = reinterpret_cast<const uint4*>(z);
        uint4* dz4 = dz ? reinterpret_cast<uint4*>(dz) : nullptr;
        uint2* d8_2 = dz8 ? reinterpret_cast<uint2*>(dz8) : nullptr;
        for (int c8 = threadIdx.x; c8 < vr8; c8 += blockDim.x) {
            float2 f[4];
            bf16x8_to_f2(z8[c8], f);
            int base = c8 << 3;
            float g[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s0 = SOFTCAP * tanhf(f[k].x * inv_sc);
                float s1 = SOFTCAP * tanhf(f[k].y * inv_sc);
                float p0 = exp2f((s0 - row_max) * LOG2E) * inv_sum;
                float p1 = exp2f((s1 - row_max) * LOG2E) * inv_sum;
                float u0 = s0 * inv_sc;
                float u1 = s1 * inv_sc;
                g[2 * k]     = (p0 - ((base + 2 * k == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u0 * u0);
                g[2 * k + 1] = (p1 - ((base + 2 * k + 1 == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u1 * u1);
            }
            if (dz4) {
                float2 gf[4] = {
                    make_float2(g[0], g[1]), make_float2(g[2], g[3]),
                    make_float2(g[4], g[5]), make_float2(g[6], g[7])
                };
                dz4[c8] = f2_to_bf16x8(gf);
            }
            if (d8_2) {
                float gs[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) gs[i] = g[i] * inv_dscale;
                d8_2[c8] = pack_e5m2_x8(gs);
            }
        }
        for (int c = (vr8 << 3) + threadIdx.x; c < V_pad; c += blockDim.x) {
            float g = 0.0f;
            if (c < V_real) {
                float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
                float p = exp2f((sc - row_max) * LOG2E) * inv_sum;
                float u = sc * inv_sc;
                g = (p - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u * u);
            }
            if (dz) dz[c] = __float2bfloat16_rn(g);
            if (dz8) dz8[c] = (uint8_t)__nv_cvt_float_to_fp8(g * inv_dscale, __NV_SATFINITE, __NV_E5M2);
        }
    } else {
        for (int c = threadIdx.x; c < V_pad; c += blockDim.x) {
            float g = 0.0f;
            if (c < V_real) {
                float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
                float p = exp2f((sc - row_max) * LOG2E) * inv_sum;
                float u = sc * inv_sc;
                g = (p - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale * (1.0f - u * u);
            }
            if (dz) dz[c] = __float2bfloat16_rn(g);
            if (dz8) dz8[c] = (uint8_t)__nv_cvt_float_to_fp8(g * inv_dscale, __NV_SATFINITE, __NV_E5M2);
        }
    }
}

__global__ void k_softcap_ce_eval_chunk_bf16(
    const __nv_bfloat16* __restrict__ logits_bf, // (M_c, V_pad)
    const int32_t* __restrict__ targets,         // (M_c,)
    const int32_t* __restrict__ tok_bytes,       // (V_real,)
    float* __restrict__ nats_sum_out,
    int64_t* __restrict__ bytes_sum_out,
    int M_c, int V_real, int V_pad
) {
    __shared__ float sm_max[32];
    __shared__ float sm_sum[32];
    __shared__ float sh_sc_tgt;
    int r = blockIdx.x;
    if (r >= M_c) return;
    int tgt = targets[r];
    if (tgt < 0 || tgt >= V_real) return;

    const __nv_bfloat16* z = logits_bf + (int64_t)r * V_pad;
    float lmax = -CUDART_INF_F;
    float lsum = 0.0f;
    const float inv_sc = 1.0f / SOFTCAP;
    int vr8 = V_real >> 3;
    bool vec_ok = ((V_pad & 7) == 0) && ((((uintptr_t)z) & 15) == 0);

    if (vec_ok) {
        const uint4* z8 = reinterpret_cast<const uint4*>(z);
        for (int c8 = threadIdx.x; c8 < vr8; c8 += blockDim.x) {
            float2 f[4];
            bf16x8_to_f2(z8[c8], f);
            float sc[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sc[2 * k]     = SOFTCAP * tanhf(f[k].x * inv_sc);
                sc[2 * k + 1] = SOFTCAP * tanhf(f[k].y * inv_sc);
            }
            float m8 = fmaxf(
                fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3])),
                fmaxf(fmaxf(sc[4], sc[5]), fmaxf(sc[6], sc[7]))
            );
            float m_new = fmaxf(lmax, m8);
            float s8 = exp2f((sc[0] - m_new) * LOG2E) + exp2f((sc[1] - m_new) * LOG2E)
                     + exp2f((sc[2] - m_new) * LOG2E) + exp2f((sc[3] - m_new) * LOG2E)
                     + exp2f((sc[4] - m_new) * LOG2E) + exp2f((sc[5] - m_new) * LOG2E)
                     + exp2f((sc[6] - m_new) * LOG2E) + exp2f((sc[7] - m_new) * LOG2E);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + s8;
            lmax = m_new;
            int base = c8 << 3;
            if (tgt >= base && tgt < base + 8) sh_sc_tgt = sc[tgt - base];
        }
        for (int c = (vr8 << 3) + threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + exp2f((sc - m_new) * LOG2E);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    } else {
        for (int c = threadIdx.x; c < V_real; c += blockDim.x) {
            float sc = SOFTCAP * tanhf(__bfloat162float(z[c]) * inv_sc);
            float m_new = fmaxf(lmax, sc);
            lsum = (lsum > 0.0f ? lsum * exp2f((lmax - m_new) * LOG2E) : 0.0f) + exp2f((sc - m_new) * LOG2E);
            lmax = m_new;
            if (c == tgt) sh_sc_tgt = sc;
        }
    }

    block_reduce_online_softmax_exp2(lmax, lsum, sm_max, sm_sum);

    if (threadIdx.x == 0) {
        int32_t nb = tok_bytes[tgt];
        if (nb > 0) {
            float nll = -(sh_sc_tgt - lmax - logf(lsum));
            atomicAdd(nats_sum_out, nll);
            atomicAdd((unsigned long long*)bytes_sum_out, (unsigned long long)nb);
        }
    }
}

// -----------------------------------------------------------------------------
// v3 Ada sm_89 FP8 Quantization & Coalesced Transpose Kernels
// -----------------------------------------------------------------------------

__global__ void k_absmax_bf16(const __nv_bfloat16* __restrict__ x, float* __restrict__ out_amax, size_t n) {
    __shared__ float sm[32];
    float mx = 0.0f;
    size_t n8 = n >> 3;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)x) & 15) == 0) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += stride) {
            float2 f[4];
            bf16x8_to_f2(x8[i], f);
            mx = fmaxf(mx, fmaxf(fabsf(f[0].x), fabsf(f[0].y)));
            mx = fmaxf(mx, fmaxf(fabsf(f[1].x), fabsf(f[1].y)));
            mx = fmaxf(mx, fmaxf(fabsf(f[2].x), fabsf(f[2].y)));
            mx = fmaxf(mx, fmaxf(fabsf(f[3].x), fabsf(f[3].y)));
        }
        size_t tail = (n8 << 3) + blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        if (tail < n) mx = fmaxf(mx, fabsf(__bfloat162float(x[tail])));
    } else {
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
            mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
        }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < nw) ? sm[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (threadIdx.x == 0) {
            atomicMax(reinterpret_cast<unsigned int*>(out_amax), __float_as_uint(v));
        }
    }
}

__global__ void k_quant_fp8_row(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ amax_ptr,
    float* __restrict__ scale_out,
    size_t n,
    int is_e5m2
) {
    float fp8_max = is_e5m2 ? 32768.0f : 448.0f;
    float amax = fmaxf(*amax_ptr, 1e-12f);
    float dscale = amax / fp8_max;
    float inv = 1.0f / dscale;
    if (blockIdx.x == 0 && threadIdx.x == 0 && scale_out != nullptr) *scale_out = dscale;

    size_t i8 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n8 = n >> 3;
    if (i8 < n8 && ((((uintptr_t)src) & 15) == 0) && ((((uintptr_t)dst) & 7) == 0)) {
        float2 f[4];
        bf16x8_to_f2(reinterpret_cast<const uint4*>(src)[i8], f);
        float s[8] = {
            f[0].x * inv, f[0].y * inv, f[1].x * inv, f[1].y * inv,
            f[2].x * inv, f[2].y * inv, f[3].x * inv, f[3].y * inv
        };
        reinterpret_cast<uint2*>(dst)[i8] = is_e5m2 ? pack_e5m2_x8(s) : pack_e4m3_x8(s);
        return;
    }
    size_t base = i8 * 8;
    for (size_t k = 0; k < 8 && (base + k) < n; ++k) {
        float v = __bfloat162float(src[base + k]) * inv;
        dst[base + k] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, is_e5m2 ? __NV_E5M2 : __NV_E4M3);
    }
}

__global__ void k_quant_fp8_2d_t(
    const __nv_bfloat16* __restrict__ src, // (R, C) row-major
    uint8_t* __restrict__ dst_row,         // (R, C) nullable
    uint8_t* __restrict__ dst_t,           // (C, R) nullable
    const float* __restrict__ amax_ptr,
    float* __restrict__ scale_out,
    int R, int C, int is_e5m2
) {
    __shared__ uint8_t tile[32][33];
    float fp8_max = is_e5m2 ? 32768.0f : 448.0f;
    float amax = fmaxf(*amax_ptr, 1e-12f);
    float dscale = amax / fp8_max;
    float inv = 1.0f / dscale;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0 && scale_out != nullptr) {
        *scale_out = dscale;
    }

    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * 32 + threadIdx.y;
    __nv_fp8_interpretation_t interp = is_e5m2 ? __NV_E5M2 : __NV_E4M3;

    #pragma unroll
    for (int off = 0; off < 32; off += 8) {
        int r = r0 + off;
        if (r < R && c < C) {
            float v = __bfloat162float(src[(int64_t)r * C + c]) * inv;
            uint8_t q = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, interp);
            if (dst_row) dst_row[(int64_t)r * C + c] = q;
            tile[threadIdx.y + off][threadIdx.x] = q;
        }
    }
    if (!dst_t) return;
    __syncthreads();

    int tc = blockIdx.y * 32 + threadIdx.x; // transposed col = original r
    int tr0 = blockIdx.x * 32 + threadIdx.y; // transposed row = original c
    #pragma unroll
    for (int off = 0; off < 32; off += 8) {
        int tr = tr0 + off;
        if (tr < C && tc < R) {
            dst_t[(int64_t)tr * R + tc] = tile[threadIdx.x][threadIdx.y + off];
        }
    }
}

__global__ void k_transpose_u8_2d(
    const uint8_t* __restrict__ src, // (R, C)
    uint8_t* __restrict__ dst_t,     // (C, R)
    int R, int C
) {
    __shared__ uint8_t tile[32][33];
    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int off = 0; off < 32; off += 8) {
        int r = r0 + off;
        if (r < R && c < C) tile[threadIdx.y + off][threadIdx.x] = src[(int64_t)r * C + c];
    }
    __syncthreads();
    int tc = blockIdx.y * 32 + threadIdx.x;
    int tr0 = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int off = 0; off < 32; off += 8) {
        int tr = tr0 + off;
        if (tr < C && tc < R) dst_t[(int64_t)tr * R + tc] = tile[threadIdx.x][threadIdx.y + off];
    }
}

// -----------------------------------------------------------------------------
// Grad Norm, Scaling, AdamW (Dense + Active-Row Sparse), & Muon Helpers
// -----------------------------------------------------------------------------

__global__ void k_sum_sq_f32(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float smem[32];
    float acc = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = x[i];
        acc += v * v;
    }
    float tot = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) atomicAdd(out, tot);
}

__global__ void k_scale_f32(float* __restrict__ x, float s, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void k_adamw_step_f32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t n,
    float lr, float beta1, float beta2, float eps, float wd, float bias1, float bias2
) {
    size_t i4 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    float decay = 1.0f - lr * wd;
    float b1c = 1.0f - beta1;
    float b2c = 1.0f - beta2;
    float lr_b1 = lr / bias1;
    float inv_b2 = 1.0f / bias2;
    if (i4 < n4
        && ((((uintptr_t)p) & 15) == 0)
        && ((((uintptr_t)g) & 15) == 0)
        && ((((uintptr_t)m) & 15) == 0)
        && ((((uintptr_t)v) & 15) == 0)) {
        float4 pv = reinterpret_cast<float4*>(p)[i4];
        float4 gv = reinterpret_cast<const float4*>(g)[i4];
        float4 mv = reinterpret_cast<float4*>(m)[i4];
        float4 vv = reinterpret_cast<float4*>(v)[i4];

        #define ADAMW_COMP(comp) \
            pv.comp *= decay; \
            mv.comp = mv.comp + b1c * (gv.comp - mv.comp); \
            vv.comp = vv.comp + b2c * (gv.comp * gv.comp - vv.comp); \
            pv.comp -= lr_b1 * (mv.comp / (sqrtf(vv.comp * inv_b2) + eps));
        ADAMW_COMP(x)
        ADAMW_COMP(y)
        ADAMW_COMP(z)
        ADAMW_COMP(w)
        #undef ADAMW_COMP

        reinterpret_cast<float4*>(m)[i4] = mv;
        reinterpret_cast<float4*>(v)[i4] = vv;
        reinterpret_cast<float4*>(p)[i4] = pv;
        return;
    }
    size_t base = i4 * 4;
    for (size_t k = 0; k < 4 && (base + k) < n; ++k) {
        size_t i = base + k;
        float pv = p[i] * decay;
        float gv = g[i];
        float mv = m[i];
        float vv = v[i];
        mv = mv + b1c * (gv - mv);
        vv = vv + b2c * (gv * gv - vv);
        m[i] = mv;
        v[i] = vv;
        p[i] = pv - lr_b1 * (mv / (sqrtf(vv * inv_b2) + eps));
    }
}

__global__ void k_sparse_emb_adamw_step_f32(
    float* __restrict__ p,
    float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const uint8_t* __restrict__ active_mask,
    int32_t* __restrict__ last_step,
    int64_t vocab,
    int64_t dim,
    int32_t cur_step,
    float lr, float beta1, float beta2, float eps, float wd
) {
    int64_t r = blockIdx.x;
    if (r >= vocab || active_mask[r] == 0) return;
    int32_t prev = last_step[r];
    int32_t dt = cur_step - prev;
    if (dt < 1) dt = 1;
    // Closed-form weight decay across (dt-1) inactive steps, then apply active step
    float decay_idle = powf(1.0f - lr * wd, (float)(dt - 1));
    float m_decay = powf(beta1, (float)(dt - 1));
    float v_decay = powf(beta2, (float)(dt - 1));
    float bias1 = 1.0f - powf(beta1, (float)cur_step);
    float bias2 = 1.0f - powf(beta2, (float)cur_step);

    int64_t off = r * dim;
    for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float pv = p[off + j] * decay_idle * (1.0f - lr * wd);
        float gv = g[off + j];
        g[off + j] = 0.0f;
        float mv = m[off + j] * m_decay;
        float vv = v[off + j] * v_decay;
        mv = mv + (1.0f - beta1) * (gv - mv);
        vv = vv + (1.0f - beta2) * (gv * gv - vv);
        m[off + j] = mv;
        v[off + j] = vv;
        float denom = sqrtf(vv / bias2) + eps;
        p[off + j] = pv - (lr / bias1) * (mv / denom);
    }
    if (threadIdx.x == 0) {
        last_step[r] = cur_step;
    }
}

// Muon Step 1: Nesterov lerp + row-per-matrix squared norm for Polar Express normalization
__global__ void k_muon_nesterov_prep(
    const float* __restrict__ grads_f32, // (K, mat_elems)
    float* __restrict__ mom_f32,         // (K, mat_elems)
    __nv_bfloat16* __restrict__ x_bf16,  // (K, mat_elems)
    float* __restrict__ mat_sq_norms,    // (K,) zeroed prior
    int mat_elems,
    float momentum
) {
    __shared__ float smem[32];
    int k_idx = blockIdx.y;
    const float* gr = grads_f32 + (int64_t)k_idx * mat_elems;
    float* mr = mom_f32 + (int64_t)k_idx * mat_elems;
    __nv_bfloat16* xr = x_bf16 + (int64_t)k_idx * mat_elems;

    float sq = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < mat_elems; idx += gridDim.x * blockDim.x) {
        float g = gr[idx];
        float m = mr[idx];
        m = m + (1.0f - momentum) * (g - m);
        mr[idx] = m;
        float nesterov = g + momentum * (m - g);
        float bx = __bfloat162float(__float2bfloat16_rn(nesterov));
        xr[idx] = __float2bfloat16_rn(bx);
        sq += bx * bx;
    }
    float tot = block_reduce_sum(sq, smem);
    if (threadIdx.x == 0) atomicAdd(&mat_sq_norms[k_idx], tot);
}

__global__ void k_muon_normalize_bf16(__nv_bfloat16* __restrict__ x_bf16, const float* __restrict__ mat_sq_norms, int mat_elems) {
    int k_idx = blockIdx.y;
    float inv = 1.0f / (sqrtf(mat_sq_norms[k_idx]) * 1.01f + 1e-6f);
    __nv_bfloat16* xr = x_bf16 + (int64_t)k_idx * mat_elems;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < mat_elems; idx += gridDim.x * blockDim.x) {
        xr[idx] = __float2bfloat16_rn(__bfloat162float(xr[idx]) * inv);
    }
}

__global__ void k_muon_polar_lincomb(
    const __nv_bfloat16* __restrict__ A,   // (K, S, S)
    const __nv_bfloat16* __restrict__ AA,  // (K, S, S)
    __nv_bfloat16* __restrict__ B,         // (K, S, S)
    size_t total, float b_coef, float c_coef
) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < total) {
        B[i] = __float2bfloat16_rn(b_coef * __bfloat162float(A[i]) + c_coef * __bfloat162float(AA[i]));
    }
}

__global__ void k_muon_polar_update_x(
    const __nv_bfloat16* __restrict__ X_prev,
    const __nv_bfloat16* __restrict__ X_prod,
    __nv_bfloat16* __restrict__ X_next,
    size_t total, float a_coef
) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < total) {
        X_next[i] = __float2bfloat16_rn(a_coef * __bfloat162float(X_prev[i]) + __bfloat162float(X_prod[i]));
    }
}

// NorMuon Step 2: factored second moment + cautious weight decay update
// If rows >= cols (red_dim = -1): second_mom len = rows (one per row per matrix)
// Else (red_dim = -2): second_mom len = cols (one per col per matrix)
__global__ void k_muon_normuon_pass1(
    const __nv_bfloat16* __restrict__ g_bf16, // (K, R, C)
    float* __restrict__ v_mean_f32,           // (K, R) if rows>=cols else (K, C)
    float* __restrict__ sec_mom_f32,          // (K, R) or (K, C)
    float* __restrict__ v_norm_sq,            // (K,) zeroed prior
    float* __restrict__ v_norm_new_sq,        // (K,) zeroed prior
    int K, int R, int C, float beta2
) {
    __shared__ float smem[32];
    int k_idx = blockIdx.y;
    bool red_cols = (R >= C); // reduce over columns -> length R
    int n_slices = red_cols ? R : C;
    int s = blockIdx.x;
    if (s >= n_slices || k_idx >= K) return;

    int slice_len = red_cols ? C : R;
    const __nv_bfloat16* mat = g_bf16 + (int64_t)k_idx * R * C;

    float sq_sum = 0.0f;
    for (int t = threadIdx.x; t < slice_len; t += blockDim.x) {
        int r = red_cols ? s : t;
        int c = red_cols ? t : s;
        float v = __bfloat162float(mat[r * C + c]);
        sq_sum += v * v;
    }
    float total_slice_sq = block_reduce_sum(sq_sum, smem);
    if (threadIdx.x == 0) {
        float vm = total_slice_sq / (float)slice_len;
        int out_idx = k_idx * n_slices + s;
        v_mean_f32[out_idx] = vm;
        float sm = sec_mom_f32[out_idx];
        sm = sm + (1.0f - beta2) * (vm - sm);
        sec_mom_f32[out_idx] = sm;
        float step_sz = rsqrtf(fmaxf(sm, 1e-10f));
        float old_sq = vm * (float)slice_len;
        float new_sq = old_sq * step_sz * step_sz;
        atomicAdd(&v_norm_sq[k_idx], old_sq);
        atomicAdd(&v_norm_new_sq[k_idx], new_sq);
    }
}

__global__ void k_muon_cautious_update(
    float* __restrict__ p_f32,                // (K, R, C)
    const __nv_bfloat16* __restrict__ g_bf16, // (K, R, C)
    const float* __restrict__ sec_mom_f32,    // (K, n_slices)
    const float* __restrict__ v_norm_sq,      // (K,)
    const float* __restrict__ v_norm_new_sq,  // (K,)
    int K, int R, int C, float lr, float wd
) {
    int k_idx = blockIdx.y;
    if (k_idx >= K) return;
    bool red_cols = (R >= C);
    int n_slices = red_cols ? R : C;
    float vn = sqrtf(v_norm_sq[k_idx]);
    float vnn = fmaxf(sqrtf(v_norm_new_sq[k_idx]), 1e-10f);
    float ratio = vn / vnn;

    int mat_elems = R * C;
    float* p = p_f32 + (int64_t)k_idx * mat_elems;
    const __nv_bfloat16* g = g_bf16 + (int64_t)k_idx * mat_elems;
    const float* sm = sec_mom_f32 + (int64_t)k_idx * n_slices;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < mat_elems; idx += gridDim.x * blockDim.x) {
        int r = idx / C;
        int c = idx % C;
        int s = red_cols ? r : c;
        float step_sz = rsqrtf(fmaxf(sm[s], 1e-10f)) * ratio;
        float g_scaled = __bfloat162float(g[idx]) * step_sz;
        float pv = p[idx];
        float mask = (g_scaled * pv >= 0.0f) ? 1.0f : 0.0f;
        p[idx] = pv - (lr * g_scaled + lr * wd * pv * mask);
    }
}

// -----------------------------------------------------------------------------
// extern "C" Launchers
// -----------------------------------------------------------------------------

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

extern "C" {

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_f32_to_bf16<<<CEIL_DIV(n8, 256), 256, 0, s>>>(src, (__nv_bfloat16*)dst, n);
}

void launch_bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_bf16_to_f32<<<CEIL_DIV(n8, 256), 256, 0, s>>>((const __nv_bfloat16*)src, dst, n);
}

void launch_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_add_bf16<<<CEIL_DIV(n8, 256), 256, 0, s>>>((const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)out, n);
}

void launch_scale_bf16(uint16_t* x, float scale, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_scale_bf16<<<CEIL_DIV(n8, 256), 256, 0, s>>>((__nv_bfloat16*)x, scale, n);
}

void launch_emb_gather_bf16(const float* w, const int32_t* idx, uint16_t* out, int64_t n_tok, int64_t dim, cudaStream_t s) {
    int th = (dim >= 256) ? 256 : 128;
    k_emb_gather_bf16<<<(unsigned int)n_tok, th, 0, s>>>(w, idx, (__nv_bfloat16*)out, n_tok, dim);
}

void launch_emb_scatter_add_f32(const uint16_t* dout, const int32_t* idx, float* dw, uint8_t* active_mask, int64_t n_tok, int64_t dim, cudaStream_t s) {
    int th = (dim >= 256) ? 256 : 128;
    k_emb_scatter_add_f32<<<(unsigned int)n_tok, th, 0, s>>>((const __nv_bfloat16*)dout, idx, dw, active_mask, n_tok, dim);
}

void launch_zero_active_rows_f32(float* dw, const uint8_t* active_mask, int64_t vocab, int64_t dim, cudaStream_t s) {
    int th = (dim >= 256) ? 256 : 128;
    k_zero_active_rows_f32<<<(unsigned int)vocab, th, 0, s>>>(dw, active_mask, vocab, dim);
}

void launch_rmsnorm_fwd_bf16(const uint16_t* x, uint16_t* y, float* inv_rms, int64_t n_rows, int64_t dim, cudaStream_t s) {
    k_rmsnorm_fwd_bf16<<<(unsigned int)n_rows, 256, 0, s>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, inv_rms, n_rows, dim);
}

void launch_rmsnorm_bwd_bf16(const uint16_t* dy, const uint16_t* y, const float* inv_rms, uint16_t* dx, int accumulate_dx, int64_t n_rows, int64_t dim, cudaStream_t s) {
    k_rmsnorm_bwd_bf16<<<(unsigned int)n_rows, 256, 0, s>>>((const __nv_bfloat16*)dy, (const __nv_bfloat16*)y, inv_rms, (__nv_bfloat16*)dx, accumulate_dx != 0, n_rows, dim);
}

void launch_smear_fwd(const uint16_t* x, uint16_t* y, const float* w_gate, float smear_lambda, float* sig_cache, const uint16_t* doc_ids, int B, int T, int C, cudaStream_t s) {
    k_smear_fwd<<<(unsigned int)(B * T), 256, 0, s>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, w_gate, smear_lambda, sig_cache, doc_ids, B, T, C);
}

void launch_smear_bwd(const uint16_t* dy, const uint16_t* x, const float* w_gate, float smear_lambda, const float* sig_cache, const uint16_t* doc_ids, uint16_t* dx, float* dw_gate, float* d_lambda, int B, int T, int C, cudaStream_t s) {
    k_smear_bwd<<<(unsigned int)(B * T), 256, 0, s>>>((const __nv_bfloat16*)dy, (const __nv_bfloat16*)x, w_gate, smear_lambda, sig_cache, doc_ids, (__nv_bfloat16*)dx, dw_gate, d_lambda, B, T, C);
}

void launch_resid_x0_blend_fwd(const uint16_t* x, const uint16_t* x0, uint16_t* out, float rl, float x0l, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_resid_x0_blend_fwd<<<CEIL_DIV(n8, 256), 256, 0, s>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)x0, (__nv_bfloat16*)out, rl, x0l, n);
}

void launch_resid_x0_blend_bwd(const uint16_t* dout, const uint16_t* x, const uint16_t* x0, uint16_t* dx, uint16_t* dx0_acc, float rl, float x0l, float* d_rl, float* d_x0l, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    unsigned int grid = (unsigned int)min((size_t)1024, CEIL_DIV(n8, 256));
    if (grid == 0) grid = 1;
    k_resid_x0_blend_bwd<<<grid, 256, 0, s>>>((const __nv_bfloat16*)dout, (const __nv_bfloat16*)x, (const __nv_bfloat16*)x0, (__nv_bfloat16*)dx, (__nv_bfloat16*)dx0_acc, rl, x0l, d_rl, d_x0l, n);
}

void launch_backout_fwd(uint16_t* x, const uint16_t* x_mid, float backout_lambda, size_t n, cudaStream_t s) {
    k_backout_fwd<<<CEIL_DIV(n, 256), 256, 0, s>>>((__nv_bfloat16*)x, (const __nv_bfloat16*)x_mid, backout_lambda, n);
}

void launch_backout_bwd(const uint16_t* dx_out, const uint16_t* x_mid, uint16_t* dx_mid_acc, float backout_lambda, float* d_backout_lambda, size_t n, cudaStream_t s) {
    unsigned int grid = (unsigned int)min((size_t)1024, CEIL_DIV(n, 256));
    k_backout_bwd<<<grid, 256, 0, s>>>((const __nv_bfloat16*)dx_out, (const __nv_bfloat16*)x_mid, (__nv_bfloat16*)dx_mid_acc, backout_lambda, d_backout_lambda, n);
}

void launch_ve_gate_add_fwd(uint16_t* v, const uint16_t* ve, const uint16_t* x_norm, const float* w_gate, float* sig_cache, int BT, int C, int Hkv, int D, cudaStream_t s) {
    dim3 grid((unsigned int)BT, (unsigned int)Hkv);
    k_ve_gate_add_fwd<<<grid, 128, 0, s>>>((__nv_bfloat16*)v, (const __nv_bfloat16*)ve, (const __nv_bfloat16*)x_norm, w_gate, sig_cache, BT, C, Hkv, D);
}

void launch_ve_gate_bwd(const uint16_t* dv, const uint16_t* ve, const uint16_t* x_norm, const float* w_gate, const float* sig_cache, uint16_t* dve, uint16_t* dx_norm, float* dw_gate, int BT, int C, int Hkv, int D, cudaStream_t s) {
    k_ve_gate_bwd_exact<<<(unsigned int)BT, 128, 0, s>>>((const __nv_bfloat16*)dv, (const __nv_bfloat16*)ve, (const __nv_bfloat16*)x_norm, w_gate, sig_cache, (__nv_bfloat16*)dve, (__nv_bfloat16*)dx_norm, dw_gate, BT, C, Hkv, D);
}

void launch_rope_qknorm_fwd(const uint16_t* inp, const uint16_t* cos_t, const uint16_t* sin_t, uint16_t* out, float* inv_rms, int B, int T, int H, int D, float qk_scale, cudaStream_t s) {
    k_rope_qknorm_fwd<<<(unsigned int)(B * H * T), 128, 0, s>>>((const __nv_bfloat16*)inp, (const __nv_bfloat16*)cos_t, (const __nv_bfloat16*)sin_t, (__nv_bfloat16*)out, inv_rms, B, T, H, D, qk_scale);
}

void launch_rope_qknorm_bwd(const uint16_t* dy, const uint16_t* y_scaled, const float* inv_rms, const uint16_t* cos_t, const uint16_t* sin_t, uint16_t* dinp, int B, int T, int H, int D, float qk_scale, cudaStream_t s) {
    k_rope_qknorm_bwd<<<(unsigned int)(B * H * T), 128, 0, s>>>((const __nv_bfloat16*)dy, (const __nv_bfloat16*)y_scaled, inv_rms, (const __nv_bfloat16*)cos_t, (const __nv_bfloat16*)sin_t, (__nv_bfloat16*)dinp, B, T, H, D, qk_scale);
}

void launch_gqa_expand_bf16(const uint16_t* src_kv, uint16_t* dst_q, int B, int Hq, int Hkv, int T, int D, cudaStream_t s) {
    dim3 grid((unsigned int)(B * Hq), (unsigned int)T);
    k_gqa_expand_bf16<<<grid, 128, 0, s>>>((const __nv_bfloat16*)src_kv, (__nv_bfloat16*)dst_q, B, Hq, Hkv, T, D);
}

void launch_gqa_reduce_f32_to_bf16(const float* src_hq_f32, uint16_t* dst_kv, int B, int Hq, int Hkv, int T, int D, cudaStream_t s) {
    dim3 grid((unsigned int)(B * Hkv), (unsigned int)T);
    k_gqa_reduce_f32_to_bf16<<<grid, 128, 0, s>>>(src_hq_f32, (__nv_bfloat16*)dst_kv, B, Hq, Hkv, T, D);
}

void launch_transpose_bhtd_bthd_bf16(const uint16_t* src, uint16_t* dst, int B, int H, int T, int D, int to_bthd, cudaStream_t s) {
    k_transpose_bhtd_bthd_bf16<<<(unsigned int)(B * H * T), 128, 0, s>>>((const __nv_bfloat16*)src, (__nv_bfloat16*)dst, B, H, T, D, to_bthd != 0);
}

void launch_attn_softmax_strip_fwd(const float* scores_f32, uint16_t* p_bf16, float* lse_f32, const uint16_t* doc_ids, int B, int Hq, int T, int r0, int q_len, int c0, int w_k, int window, float scale, cudaStream_t s) {
    dim3 grid((unsigned int)(B * Hq), (unsigned int)q_len);
    k_attn_softmax_strip_fwd<<<grid, 256, 0, s>>>(scores_f32, (__nv_bfloat16*)p_bf16, lse_f32, doc_ids, B, Hq, T, r0, q_len, c0, w_k, window, scale);
}

void launch_attn_delta_f32(const uint16_t* dO, const uint16_t* O, float* delta, int n_rows, int D, cudaStream_t s) {
    if (n_rows <= 0) return;
    unsigned int grid = CEIL_DIV((unsigned int)n_rows, 4u);
    k_attn_delta_f32<<<grid, 128, 0, s>>>((const __nv_bfloat16*)dO, (const __nv_bfloat16*)O, delta, n_rows, D);
}

void launch_flash_attn_fwd_wmma(
    const uint16_t* q_bthd, const uint16_t* k_bthd, const uint16_t* v_bthd,
    const uint16_t* doc_ids, uint16_t* o_bthd, float* lse_bth,
    int B, int Hq, int Hkv, int T, int D, int window, float scale, cudaStream_t s
) {
    if (D != 128 || B <= 0 || T <= 0) return;
    static bool smem_init = false;
    if (!smem_init) {
        cudaFuncSetAttribute(k_flash_attn_fwd_wmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_init = true;
    }
    unsigned int tr = CEIL_DIV((unsigned int)T, 64u);
    dim3 grid(tr, (unsigned int)(B * Hq));
    k_flash_attn_fwd_wmma<<<grid, 128, 80896, s>>>(
        (const __nv_bfloat16*)q_bthd, (const __nv_bfloat16*)k_bthd, (const __nv_bfloat16*)v_bthd,
        doc_ids, (__nv_bfloat16*)o_bthd, lse_bth, B, Hq, Hkv, T, window, scale
    );
}

void launch_flash_attn_bwd_wmma(
    const uint16_t* q_bthd, const uint16_t* k_bthd, const uint16_t* v_bthd,
    const uint16_t* do_bthd, const float* lse_bth, const float* delta_bth, const uint16_t* doc_ids,
    float* dq_f32, float* dk_kv_f32, float* dv_kv_f32,
    int B, int Hq, int Hkv, int T, int D, int window, float scale, cudaStream_t s
) {
    if (D != 128 || B <= 0 || T <= 0) return;
    static bool smem_init = false;
    if (!smem_init) {
        cudaFuncSetAttribute(k_flash_attn_bwd_wmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        smem_init = true;
    }
    unsigned int tc = CEIL_DIV((unsigned int)T, 64u);
    dim3 grid(tc, (unsigned int)(B * Hq));
    k_flash_attn_bwd_wmma<<<grid, 128, 97280, s>>>(
        (const __nv_bfloat16*)q_bthd, (const __nv_bfloat16*)k_bthd, (const __nv_bfloat16*)v_bthd,
        (const __nv_bfloat16*)do_bthd, lse_bth, delta_bth, doc_ids,
        dq_f32, dk_kv_f32, dv_kv_f32, B, Hq, Hkv, T, window, scale
    );
}

void launch_attn_softmax_strip_bwd(const float* scores_f32, const float* dp_f32, const float* lse_f32, const float* delta_f32, uint16_t* p_bf16, uint16_t* ds_bf16, const uint16_t* doc_ids, int B, int Hq, int T, int r0, int q_len, int c0, int w_k, int window, float scale, cudaStream_t s) {
    dim3 grid((unsigned int)(B * Hq), (unsigned int)q_len);
    k_attn_softmax_strip_bwd<<<grid, 256, 0, s>>>(scores_f32, dp_f32, lse_f32, delta_f32, (__nv_bfloat16*)p_bf16, (__nv_bfloat16*)ds_bf16, doc_ids, B, Hq, T, r0, q_len, c0, w_k, window, scale);
}

void launch_relu_sq_fwd_bf16(const uint16_t* x, uint16_t* y, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_relu_sq_fwd_bf16<<<CEIL_DIV(n8, 256), 256, 0, s>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, n);
}

void launch_relu_sq_bwd_bf16(const uint16_t* dy, const uint16_t* x_pre, uint16_t* dx, size_t n, cudaStream_t s) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_relu_sq_bwd_bf16<<<CEIL_DIV(n8, 256), 256, 0, s>>>((const __nv_bfloat16*)dy, (const __nv_bfloat16*)x_pre, (__nv_bfloat16*)dx, n);
}

void launch_softcap_ce_chunk(float* logits_f32, const int32_t* targets, uint16_t* dlogits_bf, float* loss_sum_out, int M_c, int V_real, int V_pad, float grad_scale, cudaStream_t s) {
    k_softcap_ce_chunk<<<(unsigned int)M_c, 256, 0, s>>>(logits_f32, targets, (__nv_bfloat16*)dlogits_bf, loss_sum_out, M_c, V_real, V_pad, grad_scale);
}

void launch_softcap_ce_eval_chunk(const float* logits_f32, const int32_t* targets, const int32_t* tok_bytes, float* nats_sum_out, int64_t* bytes_sum_out, int M_c, int V_real, int V_pad, cudaStream_t s) {
    k_softcap_ce_eval_chunk<<<(unsigned int)M_c, 256, 0, s>>>(logits_f32, targets, tok_bytes, nats_sum_out, bytes_sum_out, M_c, V_real, V_pad);
}

void launch_sum_sq_f32(const float* x, float* out, size_t n, cudaStream_t s) {
    unsigned int grid = (unsigned int)min((size_t)1024, CEIL_DIV(n, 256));
    if (grid == 0) grid = 1;
    k_sum_sq_f32<<<grid, 256, 0, s>>>(x, out, n);
}

void launch_scale_f32(float* x, float scale, size_t n, cudaStream_t s) {
    if (n == 0) return;
    k_scale_f32<<<CEIL_DIV(n, 256), 256, 0, s>>>(x, scale, n);
}

void launch_adamw_step_f32(float* p, const float* g, float* m, float* v, size_t n, float lr, float beta1, float beta2, float eps, float wd, float bias1, float bias2, cudaStream_t s) {
    if (n == 0) return;
    size_t n4 = CEIL_DIV(n, 4);
    k_adamw_step_f32<<<CEIL_DIV(n4, 256), 256, 0, s>>>(p, g, m, v, n, lr, beta1, beta2, eps, wd, bias1, bias2);
}

void launch_sparse_emb_adamw_step_f32(float* p, float* g, float* m, float* v, const uint8_t* active_mask, int32_t* last_step, int64_t vocab, int64_t dim, int32_t cur_step, float lr, float beta1, float beta2, float eps, float wd, cudaStream_t s) {
    int th = (dim >= 256) ? 256 : 128;
    k_sparse_emb_adamw_step_f32<<<(unsigned int)vocab, th, 0, s>>>(p, g, m, v, active_mask, last_step, vocab, dim, cur_step, lr, beta1, beta2, eps, wd);
}

void launch_muon_nesterov_prep(const float* grads_f32, float* mom_f32, uint16_t* x_bf16, float* mat_sq_norms, int K, int mat_elems, float momentum, cudaStream_t s) {
    unsigned int gx = (unsigned int)min(64, (int)CEIL_DIV(mat_elems, 256));
    if (gx == 0) gx = 1;
    dim3 grid(gx, (unsigned int)K);
    k_muon_nesterov_prep<<<grid, 256, 0, s>>>(grads_f32, mom_f32, (__nv_bfloat16*)x_bf16, mat_sq_norms, mat_elems, momentum);
}

void launch_muon_normalize_bf16(uint16_t* x_bf16, const float* mat_sq_norms, int K, int mat_elems, cudaStream_t s) {
    unsigned int gx = (unsigned int)min(64, (int)CEIL_DIV(mat_elems, 256));
    if (gx == 0) gx = 1;
    dim3 grid(gx, (unsigned int)K);
    k_muon_normalize_bf16<<<grid, 256, 0, s>>>((__nv_bfloat16*)x_bf16, mat_sq_norms, mat_elems);
}

void launch_muon_polar_lincomb(const uint16_t* A, const uint16_t* AA, uint16_t* B, size_t total, float b_coef, float c_coef, cudaStream_t s) {
    k_muon_polar_lincomb<<<CEIL_DIV(total, 256), 256, 0, s>>>((const __nv_bfloat16*)A, (const __nv_bfloat16*)AA, (__nv_bfloat16*)B, total, b_coef, c_coef);
}

void launch_muon_polar_update_x(const uint16_t* X_prev, const uint16_t* X_prod, uint16_t* X_next, size_t total, float a_coef, cudaStream_t s) {
    k_muon_polar_update_x<<<CEIL_DIV(total, 256), 256, 0, s>>>((const __nv_bfloat16*)X_prev, (const __nv_bfloat16*)X_prod, (__nv_bfloat16*)X_next, total, a_coef);
}

void launch_muon_normuon_pass1(const uint16_t* g_bf16, float* v_mean_f32, float* sec_mom_f32, float* v_norm_sq, float* v_norm_new_sq, int K, int R, int C, float beta2, cudaStream_t s) {
    int n_slices = (R >= C) ? R : C;
    dim3 grid((unsigned int)n_slices, (unsigned int)K);
    k_muon_normuon_pass1<<<grid, 256, 0, s>>>((const __nv_bfloat16*)g_bf16, v_mean_f32, sec_mom_f32, v_norm_sq, v_norm_new_sq, K, R, C, beta2);
}

void launch_muon_cautious_update(float* p_f32, const uint16_t* g_bf16, const float* sec_mom_f32, const float* v_norm_sq, const float* v_norm_new_sq, int K, int R, int C, float lr, float wd, cudaStream_t s) {
    int mat_elems = R * C;
    unsigned int gx = (unsigned int)min(64, (int)CEIL_DIV(mat_elems, 256));
    if (gx == 0) gx = 1;
    dim3 grid(gx, (unsigned int)K);
    k_muon_cautious_update<<<grid, 256, 0, s>>>(p_f32, (const __nv_bfloat16*)g_bf16, sec_mom_f32, v_norm_sq, v_norm_new_sq, K, R, C, lr, wd);
}

void launch_flash_attn_fwd_fa25(
    const uint16_t* q_bhtd, const uint16_t* k_bhtd, const uint16_t* v_bthd,
    const uint16_t* doc_ids, uint16_t* o_bthd, float* lse_bth,
    int B, int Hq, int Hkv, int T, int D, int window, float scale, cudaStream_t s
) {
    if (D != 128 || B <= 0 || T <= 0) return;
    unsigned int tr = CEIL_DIV((unsigned int)T, 64u);
    dim3 grid(tr, (unsigned int)(B * Hq));
    k_flash_attn_fwd_fa25<<<grid, 128, 33024, s>>>(
        (const __nv_bfloat16*)q_bhtd, (const __nv_bfloat16*)k_bhtd, (const __nv_bfloat16*)v_bthd,
        doc_ids, (__nv_bfloat16*)o_bthd, lse_bth, B, Hq, Hkv, T, window, scale
    );
}

void launch_flash_attn_bwd_fa25(
    const uint16_t* q_bhtd, const uint16_t* k_bhtd, const uint16_t* v_bthd,
    const uint16_t* do_bthd, const float* lse_bth, const float* delta_bth, const uint16_t* doc_ids,
    float* dq_f32, float* dk_kv_f32, float* dv_kv_f32,
    int B, int Hq, int Hkv, int T, int D, int window, float scale, cudaStream_t s
) {
    if (D != 128 || B <= 0 || T <= 0) return;
    unsigned int tc = CEIL_DIV((unsigned int)T, 32u);
    dim3 grid(tc, (unsigned int)(B * Hq));
    k_flash_attn_bwd_fa25<<<grid, 128, 38400, s>>>(
        (const __nv_bfloat16*)q_bhtd, (const __nv_bfloat16*)k_bhtd, (const __nv_bfloat16*)v_bthd,
        (const __nv_bfloat16*)do_bthd, lse_bth, delta_bth, doc_ids,
        dq_f32, dk_kv_f32, dv_kv_f32, B, Hq, Hkv, T, window, scale
    );
}

void launch_softcap_ce_chunk_bf16(
    const uint16_t* logits_bf, const int32_t* targets,
    uint16_t* dlogits_bf, uint8_t* dlogits_e5m2, float* dlogits_scale_out,
    float* loss_sum_out, int M_c, int V_real, int V_pad, float grad_scale, cudaStream_t s
) {
    k_softcap_ce_chunk_bf16<<<(unsigned int)M_c, 256, 0, s>>>(
        (const __nv_bfloat16*)logits_bf, targets,
        (__nv_bfloat16*)dlogits_bf, dlogits_e5m2, dlogits_scale_out,
        loss_sum_out, M_c, V_real, V_pad, grad_scale
    );
}

void launch_softcap_ce_eval_chunk_bf16(
    const uint16_t* logits_bf, const int32_t* targets, const int32_t* tok_bytes,
    float* nats_sum_out, int64_t* bytes_sum_out, int M_c, int V_real, int V_pad, cudaStream_t s
) {
    k_softcap_ce_eval_chunk_bf16<<<(unsigned int)M_c, 256, 0, s>>>(
        (const __nv_bfloat16*)logits_bf, targets, tok_bytes,
        nats_sum_out, bytes_sum_out, M_c, V_real, V_pad
    );
}

void launch_absmax_bf16(const uint16_t* x, float* out_amax, size_t n, cudaStream_t s) {
    cudaMemsetAsync(out_amax, 0, sizeof(float), s);
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    unsigned int grid = (unsigned int)min((size_t)1024, CEIL_DIV(n8, 256));
    if (grid == 0) grid = 1;
    k_absmax_bf16<<<grid, 256, 0, s>>>((const __nv_bfloat16*)x, out_amax, n);
}

void launch_quant_fp8_row(
    const uint16_t* src, uint8_t* dst, const float* amax_ptr, float* scale_out,
    size_t n, int is_e5m2, cudaStream_t s
) {
    if (n == 0) return;
    size_t n8 = CEIL_DIV(n, 8);
    k_quant_fp8_row<<<(unsigned int)CEIL_DIV(n8, 256), 256, 0, s>>>(
        (const __nv_bfloat16*)src, dst, amax_ptr, scale_out, n, is_e5m2
    );
}

void launch_quant_fp8_2d_t(
    const uint16_t* src, uint8_t* dst_row, uint8_t* dst_t,
    const float* amax_ptr, float* scale_out, int R, int C, int is_e5m2, cudaStream_t s
) {
    if (R <= 0 || C <= 0) return;
    dim3 block(32, 8);
    dim3 grid((unsigned int)CEIL_DIV(C, 32), (unsigned int)CEIL_DIV(R, 32));
    k_quant_fp8_2d_t<<<grid, block, 0, s>>>(
        (const __nv_bfloat16*)src, dst_row, dst_t, amax_ptr, scale_out, R, C, is_e5m2
    );
}

void launch_transpose_u8_2d(const uint8_t* src, uint8_t* dst_t, int R, int C, cudaStream_t s) {
    if (R <= 0 || C <= 0) return;
    dim3 block(32, 8);
    dim3 grid((unsigned int)CEIL_DIV(C, 32), (unsigned int)CEIL_DIV(R, 32));
    k_transpose_u8_2d<<<grid, block, 0, s>>>(src, dst_t, R, C);
}

} // extern "C"

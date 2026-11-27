#include "../include/conv2d_gemm_cuda.cuh"
#include "../include/custom_logger.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace {

constexpr unsigned int THREADS = 256;
// 1 GB im2col/col2im scratch budget (256M floats) to saturate Blackwell Tensor Cores
constexpr size_t COL_BUDGET = size_t(1) << 28;

unsigned int blocks_for(size_t n) {
    return static_cast<unsigned int>((n + THREADS - 1) / THREADS);
}

cublasHandle_t get_cublas_handle(bool use_tf32) {
    static cublasHandle_t handle = nullptr;
    static int cur_tf32 = -1;
    if (handle == nullptr) {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            LOG(LogLevel::ERROR, "conv2d GEMM: cublasCreate failed.");
        }
    }
    int want = use_tf32 ? 1 : 0;
    if (cur_tf32 != want) {
        cublasSetMathMode(handle, use_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH
                                           : CUBLAS_DEFAULT_MATH);
        cur_tf32 = want;
    }
    return handle;
}

struct Scratch {
    float* ptr = nullptr;
    size_t cap = 0;
    float* get(size_t n) {
        if (n > cap) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
            if (cudaMalloc(&ptr, n * sizeof(float)) != cudaSuccess) {
                LOG(LogLevel::ERROR, "conv2d GEMM: out of device memory.");
            }
            cap = n;
        }
        return ptr;
    }
};

Scratch ws_col0, ws_col1, ws_col2, ws_col3;
Scratch ws_out0, ws_out1, ws_out2, ws_out3;
Scratch ws_w0, ws_w1, ws_perm, ws_acc;

void sgemm(bool use_tf32, cublasOperation_t ta, cublasOperation_t tb,
           int m, int n, int k, const float* a, int lda, const float* b,
           int ldb, float beta, float* c, int ldc) {
    const float alpha = 1.0f;
    cublasStatus_t status = cublasSgemm(get_cublas_handle(use_tf32), ta, tb,
                                        m, n, k, &alpha, a, lda, b, ldb,
                                        &beta, c, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) {
        LOG(LogLevel::ERROR,
            "conv2d GEMM: cublasSgemm failed (" + std::to_string(status) + ")");
    }
}

int chunk_batches(size_t rows, int woho, int B) {
    size_t per_batch = rows * static_cast<size_t>(woho);
    size_t nb = std::max<size_t>(1, COL_BUDGET / std::max<size_t>(per_batch, 1));
    return static_cast<int>(std::min<size_t>(nb, B));
}

////////////////////////////////////////////////////////////////////////////////
// Direct-2D-arithmetic im2col / col2im & helper kernels (zero index tables)
////////////////////////////////////////////////////////////////////////////////
__global__ void im2col_direct_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const float* __restrict__ x2_sq, const float* __restrict__ x3,
    int b0, int nb, int fi, int wi, int hi, int wo, int ho, int ki,
    int stride, int pad_tl,
    float* __restrict__ out0, float* __restrict__ out1,
    float* __restrict__ out2, float* __restrict__ out3) {
    // 2D grid: blockIdx.y = kk in [0, fi*ki*ki), blockIdx.x covers nc = nb*wo*ho
    int kk = blockIdx.y;
    int nc = nb * wo * ho;
    int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= nc) return;

    int woho = wo * ho;
    int wihi = wi * hi;
    int ki2 = ki * ki;

    int ci = kk / ki2;
    int rem_k = kk - ci * ki2;
    int kh = rem_k / ki;
    int kw = rem_k - kh * ki;

    int bi = n / woho;
    int p = n - bi * woho;
    int oh = p / wo;
    int ow = p - oh * wo;

    int ih = oh * stride + kh - pad_tl;
    int iw = ow * stride + kw - pad_tl;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (static_cast<unsigned int>(ih) < static_cast<unsigned int>(hi) &&
        static_cast<unsigned int>(iw) < static_cast<unsigned int>(wi)) {
        size_t src = (static_cast<size_t>(b0 + bi) * fi + ci) * wihi +
                     static_cast<size_t>(ih) * wi + iw;
        if (out0 != nullptr) v0 = x0[src];
        if (out1 != nullptr) v1 = x1[src];
        if (out2 != nullptr) {
            float m = (x2_sq == x0 && out0 != nullptr) ? v0 : x2_sq[src];
            v2 = m * m;
        }
        if (out3 != nullptr) v3 = x3[src];
    }
    size_t dst = static_cast<size_t>(kk) * nc + n;
    if (out0 != nullptr) out0[dst] = v0;
    if (out1 != nullptr) out1[dst] = v1;
    if (out2 != nullptr) out2[dst] = v2;
    if (out3 != nullptr) out3[dst] = v3;
}

__global__ void col2im_direct_kernel(
    const float* __restrict__ g, const float* __restrict__ jcb,
    int b0, int nb, int fi, int wi, int hi, int wo, int ho, int ki,
    int stride, int pad_tl, int jcb_power, float* __restrict__ out) {
    // 2D grid: blockIdx.x = bi * fi + ci, blockIdx.y covers wihi
    int row = blockIdx.x;
    int wihi = wi * hi;
    int pos = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pos >= wihi) return;

    int bi = row / fi;
    int ci = row - bi * fi;
    int ih = pos / wi;
    int iw = pos - ih * wi;

    int h_off = ih + pad_tl;
    int w_off = iw + pad_tl;
    int oh_min = (h_off - ki + 1 > 0) ? ((h_off - ki + stride) / stride) : 0;
    int oh_max = min(ho - 1, h_off / stride);
    int ow_min = (w_off - ki + 1 > 0) ? ((w_off - ki + stride) / stride) : 0;
    int ow_max = min(wo - 1, w_off / stride);

    int woho = wo * ho;
    int nc = nb * woho;
    int ki2 = ki * ki;
    int k_base = ci * ki2;
    int col_base = bi * woho;

    float sum = 0.0f;
    for (int oh = oh_min; oh <= oh_max; oh++) {
        int kh = h_off - oh * stride;
        for (int ow = ow_min; ow <= ow_max; ow++) {
            int kw = w_off - ow * stride;
            int kk = k_base + kh * ki + kw;
            int col = col_base + oh * wo + ow;
            sum += g[static_cast<size_t>(kk) * nc + col];
        }
    }

    size_t dst = (static_cast<size_t>(b0 + bi) * fi + ci) * wihi + pos;
    float j = jcb[dst];
    out[dst] = sum * ((jcb_power == 2) ? (j * j) : j);
}

__global__ void weight_sq_and_sum_kernel(const float* __restrict__ mu_w,
                                         const float* __restrict__ var_w,
                                         size_t n,
                                         float* __restrict__ mu2_plus_var,
                                         float* __restrict__ mu2_only) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float m2 = mu_w[i] * mu_w[i];
    if (mu2_plus_var != nullptr) mu2_plus_var[i] = m2 + var_w[i];
    if (mu2_only != nullptr) mu2_only[i] = m2;
}

// Scatter [fo][nb*woho] -> [B][fo][woho], optionally adding a second [fo][nb*woho] and bias[fo]
__global__ void scatter_out_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b_opt,
                                   const float* __restrict__ bias_opt,
                                   int b0, int nb, int fo, int woho,
                                   float* __restrict__ dst) {
    int row = blockIdx.x;  // bi * fo + j
    int p = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (p >= woho) return;
    int bi = row / fo;
    int j = row - bi * fo;
    int nc = nb * woho;
    size_t src = static_cast<size_t>(j) * nc + static_cast<size_t>(bi) * woho + p;
    float v = a[src];
    if (b_opt != nullptr) v += b_opt[src];
    if (bias_opt != nullptr) v += bias_opt[j];
    size_t out_idx = (static_cast<size_t>(b0 + bi) * fo + j) * woho + p;
    dst[out_idx] = v;
}

// Permute [B][fo][woho] -> [fo][B*woho]
__global__ void permute_delta_kernel(const float* __restrict__ src,
                                     int B, int fo, int woho,
                                     float* __restrict__ dst) {
    int row = blockIdx.x;  // b * fo + j
    int p = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (p >= woho) return;
    int b = row / fo;
    int j = row - b * fo;
    size_t s = static_cast<size_t>(row) * woho + p;
    size_t d = (static_cast<size_t>(j) * B + b) * woho + p;
    dst[d] = src[s];
}

__global__ void param_scale_kernel(const float* __restrict__ acc,
                                   const float* __restrict__ var_w,
                                   size_t n, int power,
                                   float* __restrict__ out) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float vw = var_w[i];
    out[i] = acc[i] * ((power == 2) ? (vw * vw) : vw);
}

__global__ void bias_deltas_kernel(const float* __restrict__ src,
                                   const float* __restrict__ var_b,
                                   int B, int fo, int woho, int power,
                                   float* __restrict__ out) {
    __shared__ float smem[THREADS];
    int j = blockIdx.x;
    float acc = 0.0f;
    size_t total = static_cast<size_t>(B) * woho;
    for (size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        size_t b = idx / woho;
        size_t p = idx - b * woho;
        acc += src[(b * fo + j) * woho + p];
    }
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float vb = var_b[j];
        out[j] = smem[0] * ((power == 2) ? (vb * vb) : vb);
    }
}

}  // namespace

////////////////////////////////////////////////////////////////////////////////
// Forward (4K GEMM reuse: var_W * A^2 computed ONCE and shared by var_z & nu_z)
////////////////////////////////////////////////////////////////////////////////
void conv2d_fwd_mean_var_gemm(const ConvGemmDims& d, const float* mu_w,
                              const float* var_w, const float* mu_b,
                              const float* var_b, bool bias, const float* mu_a,
                              const float* var_a, float* mu_z, float* var_z,
                              const float* nu_a, float* nu_z) {
    int ki2 = d.ki * d.ki;
    int K = d.fi * ki2;
    int woho = d.wo * d.ho;
    bool with_nu = (nu_a != nullptr && nu_z != nullptr);
    size_t n_w = static_cast<size_t>(d.fo) * K;

    float* w_m2v = ws_w0.get(n_w);
    float* w_m2 = with_nu ? ws_w1.get(n_w) : nullptr;
    weight_sq_and_sum_kernel<<<blocks_for(n_w), THREADS>>>(mu_w, var_w, n_w,
                                                           w_m2v, w_m2);

    int n_cols_buf = with_nu ? 4 : 3;
    int nb_max = chunk_batches(static_cast<size_t>(n_cols_buf) * K, woho, d.B);

    for (int b0 = 0; b0 < d.B; b0 += nb_max) {
        int nb = std::min(nb_max, d.B - b0);
        int nc = nb * woho;
        size_t n_col = static_cast<size_t>(K) * nc;

        float* c_mu = ws_col0.get(n_col);
        float* c_va = ws_col1.get(n_col);
        float* c_a2 = ws_col2.get(n_col);
        float* c_nu = with_nu ? ws_col3.get(n_col) : nullptr;

        dim3 grid_im((nc + THREADS - 1) / THREADS, K);
        im2col_direct_kernel<<<grid_im, THREADS>>>(
            mu_a, var_a, mu_a, nu_a, b0, nb, d.fi, d.wi, d.hi, d.wo, d.ho,
            d.ki, d.stride, d.pad_tl, c_mu, c_va, c_a2, c_nu);

        size_t n_out = static_cast<size_t>(d.fo) * nc;
        float* y_mu = ws_out0.get(n_out);
        float* y_va = ws_out1.get(n_out);
        float* y_w2a = ws_out2.get(n_out);

        // 4K GEMMs total (instead of 5K): y_w2a = var_W * A^2 reused by both var_z and nu_z!
        sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
              c_mu, nc, mu_w, K, 0.0f, y_mu, nc);
        sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
              c_va, nc, w_m2v, K, 0.0f, y_va, nc);
        sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
              c_a2, nc, var_w, K, 0.0f, y_w2a, nc);

        dim3 grid_sc(nb * d.fo, (woho + THREADS - 1) / THREADS);
        scatter_out_kernel<<<grid_sc, THREADS>>>(
            y_mu, nullptr, bias ? mu_b : nullptr, b0, nb, d.fo, woho, mu_z);
        scatter_out_kernel<<<grid_sc, THREADS>>>(
            y_va, y_w2a, bias ? var_b : nullptr, b0, nb, d.fo, woho, var_z);

        if (with_nu) {
            float* y_nu = ws_out3.get(n_out);
            sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
                  c_nu, nc, w_m2, K, 0.0f, y_nu, nc);
            scatter_out_kernel<<<grid_sc, THREADS>>>(
                y_nu, y_w2a, bias ? var_b : nullptr, b0, nb, d.fo, woho, nu_z);
        }
    }
}

void conv2d_fwd_movable_var_gemm(const ConvGemmDims& d, const float* mu_w,
                                 const float* var_w, const float* var_b,
                                 bool bias, const float* mu_a,
                                 const float* nu_a, float* nu_z) {
    int ki2 = d.ki * d.ki;
    int K = d.fi * ki2;
    int woho = d.wo * d.ho;
    size_t n_w = static_cast<size_t>(d.fo) * K;
    float* w_m2 = ws_w1.get(n_w);
    weight_sq_and_sum_kernel<<<blocks_for(n_w), THREADS>>>(mu_w, var_w, n_w,
                                                           nullptr, w_m2);

    int nb_max = chunk_batches(2 * static_cast<size_t>(K), woho, d.B);
    for (int b0 = 0; b0 < d.B; b0 += nb_max) {
        int nb = std::min(nb_max, d.B - b0);
        int nc = nb * woho;
        size_t n_col = static_cast<size_t>(K) * nc;
        float* c_nu = ws_col0.get(n_col);
        float* c_a2 = ws_col2.get(n_col);

        dim3 grid_im((nc + THREADS - 1) / THREADS, K);
        im2col_direct_kernel<<<grid_im, THREADS>>>(
            nu_a, nullptr, mu_a, nullptr, b0, nb, d.fi, d.wi, d.hi, d.wo, d.ho,
            d.ki, d.stride, d.pad_tl, c_nu, nullptr, c_a2, nullptr);

        size_t n_out = static_cast<size_t>(d.fo) * nc;
        float* y_nu = ws_out0.get(n_out);
        float* y_w2a = ws_out2.get(n_out);
        sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
              c_nu, nc, w_m2, K, 0.0f, y_nu, nc);
        sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_N, nc, d.fo, K,
              c_a2, nc, var_w, K, 0.0f, y_w2a, nc);

        dim3 grid_sc(nb * d.fo, (woho + THREADS - 1) / THREADS);
        scatter_out_kernel<<<grid_sc, THREADS>>>(
            y_nu, y_w2a, bias ? var_b : nullptr, b0, nb, d.fo, woho, nu_z);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Backward (fused multi-channel, direct-2D im2col & col2im)
////////////////////////////////////////////////////////////////////////////////
void conv2d_bwd_gemm(const ConvGemmBackward& a) {
    const ConvGemmDims& d = a.d;
    int ki2 = d.ki * d.ki;
    int K = d.fi * ki2;
    int woho = d.wo * d.ho;
    int wihi = d.wi * d.hi;
    int N = d.B * woho;
    int n_ch = a.n_mu + a.n_var;
    if (n_ch == 0) return;

    size_t n_delta = static_cast<size_t>(d.fo) * N;
    float* perm = ws_perm.get(static_cast<size_t>(n_ch) * n_delta);
    dim3 grid_perm(d.B * d.fo, (woho + THREADS - 1) / THREADS);
    for (int c = 0; c < a.n_mu; c++) {
        permute_delta_kernel<<<grid_perm, THREADS>>>(
            a.mu_out[c], d.B, d.fo, woho, perm + static_cast<size_t>(c) * n_delta);
    }
    for (int c = 0; c < a.n_var; c++) {
        permute_delta_kernel<<<grid_perm, THREADS>>>(
            a.var_out[c], d.B, d.fo, woho,
            perm + static_cast<size_t>(a.n_mu + c) * n_delta);
    }

    size_t n_w = static_cast<size_t>(d.fo) * K;
    bool do_mu_w = (a.mu_w_out != nullptr && a.n_mu > 0);
    bool do_var_w = (a.var_w_out != nullptr && a.n_var > 0);
    if (do_mu_w || do_var_w) {
        float* acc = ws_acc.get(static_cast<size_t>(n_ch) * n_w);
        float* perm_var = perm + static_cast<size_t>(a.n_mu) * n_delta;
        int nb_max = chunk_batches(2 * static_cast<size_t>(K), woho, d.B);
        for (int b0 = 0; b0 < d.B; b0 += nb_max) {
            int nb = std::min(nb_max, d.B - b0);
            int nc = nb * woho;
            size_t n_col = static_cast<size_t>(K) * nc;
            float* c_mu = do_mu_w ? ws_col0.get(n_col) : nullptr;
            float* c_a2 = do_var_w ? ws_col2.get(n_col) : nullptr;

            dim3 grid_im((nc + THREADS - 1) / THREADS, K);
            im2col_direct_kernel<<<grid_im, THREADS>>>(
                a.mu_a, nullptr, a.mu_a, nullptr, b0, nb, d.fi, d.wi, d.hi,
                d.wo, d.ho, d.ki, d.stride, d.pad_tl, c_mu, nullptr, c_a2,
                nullptr);

            float beta = (b0 == 0) ? 0.0f : 1.0f;
            size_t off = static_cast<size_t>(b0) * woho;
            if (do_mu_w) {
                sgemm(d.use_tf32, CUBLAS_OP_T, CUBLAS_OP_N, K, d.fo * a.n_mu,
                      nc, c_mu, nc, perm + off, N, beta, acc, K);
            }
            if (do_var_w) {
                sgemm(d.use_tf32, CUBLAS_OP_T, CUBLAS_OP_N, K, d.fo * a.n_var,
                      nc, c_a2, nc, perm_var + off, N, beta,
                      acc + static_cast<size_t>(a.n_mu) * n_w, K);
            }
        }
        for (int c = 0; c < a.n_mu; c++) {
            if (a.mu_w_out[c] != nullptr) {
                param_scale_kernel<<<blocks_for(n_w), THREADS>>>(
                    acc + static_cast<size_t>(c) * n_w, a.var_w, n_w, 1,
                    a.mu_w_out[c]);
            }
        }
        for (int c = 0; c < a.n_var; c++) {
            if (a.var_w_out[c] != nullptr) {
                param_scale_kernel<<<blocks_for(n_w), THREADS>>>(
                    acc + static_cast<size_t>(a.n_mu + c) * n_w, a.var_w, n_w,
                    2, a.var_w_out[c]);
            }
        }
    }

    bool do_mu_in = (a.mu_in != nullptr && a.n_mu > 0);
    bool do_var_in = (a.var_in != nullptr && a.n_var > 0);
    if (!do_mu_in && !do_var_in) return;

    float* w_m2 = nullptr;
    if (do_var_in) {
        w_m2 = ws_w1.get(n_w);
        weight_sq_and_sum_kernel<<<blocks_for(n_w), THREADS>>>(a.mu_w, a.var_w,
                                                               n_w, nullptr,
                                                               w_m2);
    }

    int nb_max = chunk_batches(static_cast<size_t>(K), woho, d.B);
    for (int c = 0; c < n_ch; c++) {
        bool is_mu = (c < a.n_mu);
        float* out = is_mu ? (do_mu_in ? a.mu_in[c] : nullptr)
                           : (do_var_in ? a.var_in[c - a.n_mu] : nullptr);
        if (out == nullptr) continue;
        const float* w = is_mu ? a.mu_w : w_m2;
        for (int b0 = 0; b0 < d.B; b0 += nb_max) {
            int nb = std::min(nb_max, d.B - b0);
            int nc = nb * woho;
            float* g = ws_col0.get(static_cast<size_t>(K) * nc);
            size_t off = static_cast<size_t>(b0) * woho;
            sgemm(d.use_tf32, CUBLAS_OP_N, CUBLAS_OP_T, nc, K, d.fo,
                  perm + static_cast<size_t>(c) * n_delta + off, N, w, K, 0.0f,
                  g, nc);
            dim3 grid_c2i(nb * d.fi, (wihi + THREADS - 1) / THREADS);
            col2im_direct_kernel<<<grid_c2i, THREADS>>>(
                g, a.jcb, b0, nb, d.fi, d.wi, d.hi, d.wo, d.ho, d.ki,
                d.stride, d.pad_tl, is_mu ? 1 : 2, out);
        }
    }
}

void conv2d_bias_deltas_gemm(const float* const* mu_out,
                             const float* const* var_out, int n_mu, int n_var,
                             const float* var_b, int B, int fo, int woho,
                             float* const* mu_b_out, float* const* var_b_out) {
    for (int c = 0; c < n_mu; c++) {
        if (mu_b_out[c] != nullptr) {
            bias_deltas_kernel<<<fo, THREADS>>>(mu_out[c], var_b, B, fo, woho,
                                                1, mu_b_out[c]);
        }
    }
    for (int c = 0; c < n_var; c++) {
        if (var_b_out[c] != nullptr) {
            bias_deltas_kernel<<<fo, THREADS>>>(var_out[c], var_b, B, fo, woho,
                                                2, var_b_out[c]);
        }
    }
}

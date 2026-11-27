#include "../include/capfree_cat_cuda.cuh"
#include "../include/cuda_error_checking.cuh"

#include <cmath>
#include <vector>

namespace {
constexpr int BLOCK_THREADS = 256;

__device__ __forceinline__ double warp_sum_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

template <typename T>
void ensure_buf(T*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        cudaFree(ptr);
        CHECK_CUDA_ERROR(cudaMalloc((void**)&ptr, need * sizeof(T)));
        cap = need;
    }
}

int* d_labels_buf = nullptr;
size_t d_labels_cap = 0;

float* d_y_buf = nullptr;
size_t d_y_cap = 0;

float* d_vv_buf = nullptr;
size_t d_vv_cap = 0;

double* d_stats_buf = nullptr;
double* d_met_buf = nullptr;

__global__ void cat_ep_labels_kernel(
    const float* __restrict__ d_p, const float* __restrict__ d_vz,
    const float* __restrict__ d_nuz, const int* __restrict__ d_labels,
    double tau, int batch_tokens, int num_classes,
    float* __restrict__ d_delta_mu, float* __restrict__ d_delta_var,
    float* __restrict__ d_delta_var_floor, double* __restrict__ d_stats) {
    __shared__ double smem[5][BLOCK_THREADS / 32];
    double l_u2 = 0.0, l_hu2 = 0.0, l_num = 0.0, l_npsi = 0.0, l_nuh = 0.0;

    size_t total = static_cast<size_t>(batch_tokens) * num_classes;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        int row = static_cast<int>(idx / num_classes);
        int col = static_cast<int>(idx % num_classes);
        int lbl = d_labels[row];
        double y = (lbl >= 0 && lbl < num_classes && col == lbl) ? 1.0 : 0.0;
        double p = fmin(fmax(static_cast<double>(d_p[idx]), 0.0), 1.0);
        double vz = fmax(static_cast<double>(d_vz[idx]), 0.0);
        double nuz = fmin(fmax(static_cast<double>(d_nuz[idx]), 0.0), vz);
        double psiz = fmax(vz - nuz, 0.0);
        double h = p * (1.0 - p) / tau;
        double denom_i = 1.0 + vz * h;
        double denom_f = 1.0 + psiz * h;
        double u = (y - p) / (tau * denom_i);
        d_delta_mu[idx] = static_cast<float>(u);
        d_delta_var[idx] = static_cast<float>(-h / denom_i);
        if (d_delta_var_floor != nullptr) {
            d_delta_var_floor[idx] = static_cast<float>(-h / denom_f);
        }
        double u2 = u * u;
        l_u2 += u2;
        l_hu2 += h * u2;
        l_num += denom_i * u2;
        l_npsi += denom_f * u2;
        l_nuh += nuz * h * u2;
    }

    l_u2 = warp_sum_d(l_u2);
    l_hu2 = warp_sum_d(l_hu2);
    l_num = warp_sum_d(l_num);
    l_npsi = warp_sum_d(l_npsi);
    l_nuh = warp_sum_d(l_nuh);

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) {
        smem[0][warp] = l_u2;
        smem[1][warp] = l_hu2;
        smem[2][warp] = l_num;
        smem[3][warp] = l_npsi;
        smem[4][warp] = l_nuh;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = BLOCK_THREADS / 32;
        double v0 = lane < NW ? smem[0][lane] : 0.0;
        double v1 = lane < NW ? smem[1][lane] : 0.0;
        double v2 = lane < NW ? smem[2][lane] : 0.0;
        double v3 = lane < NW ? smem[3][lane] : 0.0;
        double v4 = lane < NW ? smem[4][lane] : 0.0;
        v0 = warp_sum_d(v0);
        v1 = warp_sum_d(v1);
        v2 = warp_sum_d(v2);
        v3 = warp_sum_d(v3);
        v4 = warp_sum_d(v4);
        if (lane == 0) {
            atomicAdd(&d_stats[0], v0);
            atomicAdd(&d_stats[1], v1);
            atomicAdd(&d_stats[2], v2);
            atomicAdd(&d_stats[3], v3);
            atomicAdd(&d_stats[4], v4);
        }
    }
}

__global__ void cat_ep_dense_kernel(
    const float* __restrict__ d_p, const float* __restrict__ d_vz,
    const float* __restrict__ d_nuz, const float* __restrict__ d_y,
    const float* __restrict__ d_vv, size_t n,
    float* __restrict__ d_delta_mu, float* __restrict__ d_delta_var,
    float* __restrict__ d_delta_var_floor, double* __restrict__ d_stats) {
    __shared__ double smem[5][BLOCK_THREADS / 32];
    double l_u2 = 0.0, l_hu2 = 0.0, l_num = 0.0, l_npsi = 0.0, l_nuh = 0.0;

    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n; idx += stride) {
        float y_f = d_y[idx];
        float vv_f = d_vv[idx];
        float p_f = d_p[idx];
        float vz_f = d_vz[idx];
        float nuz_f = d_nuz[idx];
        if (!isfinite(y_f) || !isfinite(vv_f) || !isfinite(p_f) ||
            !isfinite(vz_f) || !isfinite(nuz_f) || vv_f < 0.0f) {
            d_delta_mu[idx] = 0.0f;
            d_delta_var[idx] = 0.0f;
            if (d_delta_var_floor != nullptr) d_delta_var_floor[idx] = 0.0f;
            continue;
        }
        double p = fmin(fmax(static_cast<double>(p_f), 0.0), 1.0);
        double y = static_cast<double>(y_f);
        double tau = fmax(static_cast<double>(vv_f), 1e-12);
        double vz = fmax(static_cast<double>(vz_f), 0.0);
        double nuz = fmin(fmax(static_cast<double>(nuz_f), 0.0), vz);
        double psiz = fmax(vz - nuz, 0.0);
        double h = p * (1.0 - p) / tau;
        double denom_i = 1.0 + vz * h;
        double denom_f = 1.0 + psiz * h;
        double u = (y - p) / (tau * denom_i);
        d_delta_mu[idx] = static_cast<float>(u);
        d_delta_var[idx] = static_cast<float>(-h / denom_i);
        if (d_delta_var_floor != nullptr) {
            d_delta_var_floor[idx] = static_cast<float>(-h / denom_f);
        }
        double u2 = u * u;
        l_u2 += u2;
        l_hu2 += h * u2;
        l_num += denom_i * u2;
        l_npsi += denom_f * u2;
        l_nuh += nuz * h * u2;
    }

    l_u2 = warp_sum_d(l_u2);
    l_hu2 = warp_sum_d(l_hu2);
    l_num = warp_sum_d(l_num);
    l_npsi = warp_sum_d(l_npsi);
    l_nuh = warp_sum_d(l_nuh);

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) {
        smem[0][warp] = l_u2;
        smem[1][warp] = l_hu2;
        smem[2][warp] = l_num;
        smem[3][warp] = l_npsi;
        smem[4][warp] = l_nuh;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = BLOCK_THREADS / 32;
        double v0 = lane < NW ? smem[0][lane] : 0.0;
        double v1 = lane < NW ? smem[1][lane] : 0.0;
        double v2 = lane < NW ? smem[2][lane] : 0.0;
        double v3 = lane < NW ? smem[3][lane] : 0.0;
        double v4 = lane < NW ? smem[4][lane] : 0.0;
        v0 = warp_sum_d(v0);
        v1 = warp_sum_d(v1);
        v2 = warp_sum_d(v2);
        v3 = warp_sum_d(v3);
        v4 = warp_sum_d(v4);
        if (lane == 0) {
            atomicAdd(&d_stats[0], v0);
            atomicAdd(&d_stats[1], v1);
            atomicAdd(&d_stats[2], v2);
            atomicAdd(&d_stats[3], v3);
            atomicAdd(&d_stats[4], v4);
        }
    }
}

__global__ void cat_ep_floor_kernel(
    const float* __restrict__ d_p, const float* __restrict__ d_vz,
    const float* __restrict__ d_nuz, double scalar_tau,
    const float* __restrict__ d_vv_opt, size_t n,
    float* __restrict__ d_delta_mu, float* __restrict__ d_delta_var) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n; idx += stride) {
        d_delta_mu[idx] = 0.0f;
        float p_f = d_p[idx];
        float vz_f = d_vz[idx];
        float nuz_f = d_nuz[idx];
        double tau = (d_vv_opt != nullptr)
                         ? fmax(static_cast<double>(d_vv_opt[idx]), 1e-12)
                         : scalar_tau;
        if (!isfinite(p_f) || !isfinite(vz_f) || !isfinite(nuz_f) ||
            (d_vv_opt != nullptr && (!isfinite(d_vv_opt[idx]) || d_vv_opt[idx] < 0.0f))) {
            d_delta_var[idx] = 0.0f;
            continue;
        }
        double p = fmin(fmax(static_cast<double>(p_f), 0.0), 1.0);
        double vz = fmax(static_cast<double>(vz_f), 0.0);
        double nuz = fmin(fmax(static_cast<double>(nuz_f), 0.0), vz);
        double psiz = fmax(vz - nuz, 0.0);
        double h = p * (1.0 - p) / tau;
        double denom_f = 1.0 + psiz * h;
        d_delta_var[idx] = static_cast<float>(-h / denom_f);
    }
}

__global__ void cat_metrics_kernel(const float* __restrict__ d_p,
                                   const int* __restrict__ d_labels,
                                   int num_classes,
                                   double* __restrict__ d_out) {
    __shared__ double warp_sum[BLOCK_THREADS / 32];
    __shared__ float warp_max[BLOCK_THREADS / 32];
    __shared__ int warp_idx[BLOCK_THREADS / 32];

    int row = blockIdx.x;
    size_t base = static_cast<size_t>(row) * num_classes;
    double l_sum = 0.0;
    float l_max = -1.0f;
    int l_arg = 0;

    for (int c = threadIdx.x; c < num_classes; c += BLOCK_THREADS) {
        float pv = fmaxf(d_p[base + c], 0.0f);
        l_sum += static_cast<double>(pv);
        if (pv > l_max) {
            l_max = pv;
            l_arg = c;
        }
    }

    l_sum = warp_sum_d(l_sum);
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o_val = __shfl_down_sync(0xffffffff, l_max, offset);
        int o_idx = __shfl_down_sync(0xffffffff, l_arg, offset);
        if (o_val > l_max || (o_val == l_max && o_idx < l_arg)) {
            l_max = o_val;
            l_arg = o_idx;
        }
    }

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) {
        warp_sum[warp] = l_sum;
        warp_max[warp] = l_max;
        warp_idx[warp] = l_arg;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = BLOCK_THREADS / 32;
        double s = lane < NW ? warp_sum[lane] : 0.0;
        float mv = lane < NW ? warp_max[lane] : -1.0f;
        int mi = lane < NW ? warp_idx[lane] : 0;
        s = warp_sum_d(s);
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o_val = __shfl_down_sync(0xffffffff, mv, offset);
            int o_idx = __shfl_down_sync(0xffffffff, mi, offset);
            if (o_val > mv || (o_val == mv && o_idx < mi)) {
                mv = o_val;
                mi = o_idx;
            }
        }
        if (lane == 0) {
            int lbl = d_labels[row];
            if (lbl >= 0 && lbl < num_classes) {
                double pt = fmax(static_cast<double>(d_p[base + lbl]), 0.0);
                double norm_s = fmax(s, 1e-12);
                double ce = -log(fmax(pt / norm_s, 1e-12));
                double err = (mi != lbl) ? 1.0 : 0.0;
                atomicAdd(&d_out[0], ce);
                atomicAdd(&d_out[1], err);
                atomicAdd(&d_out[2], s);
            }
        }
    }
}
}  // namespace

CatEpStats capfree_cat_ep_labels_cuda(const float* d_p, const float* d_vz,
                                      const float* d_nuz, const int* h_labels,
                                      float tau, int batch_tokens,
                                      int num_classes, float* d_delta_mu,
                                      float* d_delta_var,
                                      float* d_delta_var_floor) {
    ensure_buf(d_labels_buf, d_labels_cap, batch_tokens);
    if (d_stats_buf == nullptr) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&d_stats_buf, 5 * sizeof(double)));
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_labels_buf, h_labels,
                                batch_tokens * sizeof(int),
                                cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_stats_buf, 0, 5 * sizeof(double)));

    size_t total = static_cast<size_t>(batch_tokens) * num_classes;
    int blocks = static_cast<int>(
        std::min<size_t>(2048, (total + BLOCK_THREADS - 1) / BLOCK_THREADS));
    double tau_d = std::fmax(static_cast<double>(tau), 1e-12);
    cat_ep_labels_kernel<<<blocks, BLOCK_THREADS>>>(
        d_p, d_vz, d_nuz, d_labels_buf, tau_d, batch_tokens, num_classes,
        d_delta_mu, d_delta_var, d_delta_var_floor, d_stats_buf);

    double h_stats[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK_CUDA_ERROR(cudaMemcpy(h_stats, d_stats_buf, 5 * sizeof(double),
                                cudaMemcpyDeviceToHost));
    return {h_stats[0], h_stats[1], h_stats[2], h_stats[3], h_stats[4]};
}

CatEpStats capfree_cat_ep_dense_cuda(const float* d_p, const float* d_vz,
                                     const float* d_nuz, const float* h_y,
                                     const float* h_var_v, int n,
                                     float* d_delta_mu, float* d_delta_var,
                                     float* d_delta_var_floor) {
    ensure_buf(d_y_buf, d_y_cap, n);
    ensure_buf(d_vv_buf, d_vv_cap, n);
    if (d_stats_buf == nullptr) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&d_stats_buf, 5 * sizeof(double)));
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_y_buf, h_y, n * sizeof(float),
                                cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_vv_buf, h_var_v, n * sizeof(float),
                                cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_stats_buf, 0, 5 * sizeof(double)));

    int blocks = static_cast<int>(
        std::min<size_t>(2048, (static_cast<size_t>(n) + BLOCK_THREADS - 1) /
                                   BLOCK_THREADS));
    cat_ep_dense_kernel<<<blocks, BLOCK_THREADS>>>(
        d_p, d_vz, d_nuz, d_y_buf, d_vv_buf, static_cast<size_t>(n),
        d_delta_mu, d_delta_var, d_delta_var_floor, d_stats_buf);

    double h_stats[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK_CUDA_ERROR(cudaMemcpy(h_stats, d_stats_buf, 5 * sizeof(double),
                                cudaMemcpyDeviceToHost));
    return {h_stats[0], h_stats[1], h_stats[2], h_stats[3], h_stats[4]};
}

void capfree_cat_ep_floor_cuda(const float* d_p, const float* d_vz,
                               const float* d_nuz, float tau,
                               const float* h_var_v_opt, int n,
                               float* d_delta_mu, float* d_delta_var) {
    const float* d_vv_ptr = nullptr;
    if (h_var_v_opt != nullptr) {
        ensure_buf(d_vv_buf, d_vv_cap, n);
        CHECK_CUDA_ERROR(cudaMemcpy(d_vv_buf, h_var_v_opt, n * sizeof(float),
                                    cudaMemcpyHostToDevice));
        d_vv_ptr = d_vv_buf;
    }
    int blocks = static_cast<int>(
        std::min<size_t>(2048, (static_cast<size_t>(n) + BLOCK_THREADS - 1) /
                                   BLOCK_THREADS));
    double tau_d = std::fmax(static_cast<double>(tau), 1e-12);
    cat_ep_floor_kernel<<<blocks, BLOCK_THREADS>>>(
        d_p, d_vz, d_nuz, tau_d, d_vv_ptr, static_cast<size_t>(n),
        d_delta_mu, d_delta_var);
}

CatMetrics capfree_cat_metrics_cuda(const float* d_p, const int* h_labels,
                                    int batch_tokens, int num_classes) {
    ensure_buf(d_labels_buf, d_labels_cap, batch_tokens);
    if (d_met_buf == nullptr) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&d_met_buf, 3 * sizeof(double)));
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_labels_buf, h_labels,
                                batch_tokens * sizeof(int),
                                cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemsetAsync(d_met_buf, 0, 3 * sizeof(double)));
    cat_metrics_kernel<<<batch_tokens, BLOCK_THREADS>>>(
        d_p, d_labels_buf, num_classes, d_met_buf);

    double h_met[3] = {0.0, 0.0, 0.0};
    CHECK_CUDA_ERROR(cudaMemcpy(h_met, d_met_buf, 3 * sizeof(double),
                                cudaMemcpyDeviceToHost));
    double inv_b = 1.0 / std::fmax(static_cast<double>(batch_tokens), 1.0);
    return {static_cast<float>(h_met[0] * inv_b),
            static_cast<float>(h_met[1] * inv_b),
            static_cast<float>(h_met[2] * inv_b)};
}

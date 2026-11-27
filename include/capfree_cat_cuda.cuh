#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

struct CatEpStats {
    double sum_u2;
    double sum_hu2;
    double sum_num;
    double sum_npsi;
    double sum_nuh;
};

struct CatMetrics {
    float ce_loss;
    float err_rate;
    float prob_sum;
};

// GPU-native Exact Categorical Laplace-EP (labels mode): writes u, -h/(1+vz*h),
// and (optionally) floor -h/(1+psiz*h) directly into device delta buffers.
CatEpStats capfree_cat_ep_labels_cuda(const float* d_p, const float* d_vz,
                                      const float* d_nuz, const int* h_labels,
                                      float tau, int batch_tokens,
                                      int num_classes, float* d_delta_mu,
                                      float* d_delta_var,
                                      float* d_delta_var_floor = nullptr);

// GPU-native Exact Categorical Laplace-EP (dense y, var_v mode).
CatEpStats capfree_cat_ep_dense_cuda(const float* d_p, const float* d_vz,
                                     const float* d_nuz, const float* h_y,
                                     const float* h_var_v, int n,
                                     float* d_delta_mu, float* d_delta_var,
                                     float* d_delta_var_floor = nullptr);

// GPU-native Categorical Laplace-EP floor pass (for unfused fallback).
void capfree_cat_ep_floor_cuda(const float* d_p, const float* d_vz,
                               const float* d_nuz, float tau,
                               const float* h_var_v_opt, int n,
                               float* d_delta_mu, float* d_delta_var);

// Exact full-batch CE loss, top-1 error rate, and probability sum on GPU.
CatMetrics capfree_cat_metrics_cuda(const float* d_p, const int* h_labels,
                                    int batch_tokens, int num_classes);

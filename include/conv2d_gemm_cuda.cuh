#pragma once
#include <cuda_runtime.h>

struct ConvGemmDims {
    int B;          // effective batch (batch_size * seq_len)
    int fi, fo;     // input and output channels
    int wi, hi;     // input width and height
    int wo, ho;     // output width and height
    int ki;         // square kernel size
    int stride;     // stride
    int pad_tl;     // top/left padding offset (padding for type 1/3, 0 for type 2)
    bool use_tf32;  // TF32 Tensor Cores for cuBLAS SGEMM
};

void conv2d_fwd_mean_var_gemm(const ConvGemmDims& d, const float* mu_w,
                              const float* var_w, const float* mu_b,
                              const float* var_b, bool bias, const float* mu_a,
                              const float* var_a, float* mu_z, float* var_z);

void conv2d_bwd_gemm(const ConvGemmDims& d, const float* mu_w,
                     const float* var_w, const float* mu_a, const float* jcb,
                     const float* delta_mu_out, const float* delta_var_out,
                     float* delta_mu_in, float* delta_var_in,
                     float* delta_mu_w, float* delta_var_w);

void conv2d_bias_deltas_gemm(const float* delta_mu_out,
                             const float* delta_var_out, const float* var_b,
                             int B, int fo, int woho, float* delta_mu_b,
                             float* delta_var_b);

#pragma once
#include <cuda_runtime.h>

struct ConvGemmDims {
    int B;             // effective batch (batch_size * seq_len)
    int fi, fo;        // input and output channels
    int wi, hi;        // input width and height
    int wo, ho;        // output width and height
    int ki;            // square kernel size
    int stride;        // stride
    int pad_tl;        // top/left padding offset (padding for type 1/3, 0 for type 2)
    bool use_tf32;     // TF32 Tensor Cores for cuBLAS SGEMM
};

struct ConvGemmBackward {
    ConvGemmDims d;
    const float* mu_w = nullptr;
    const float* var_w = nullptr;
    const float* mu_a = nullptr;
    const float* jcb = nullptr;

    int n_mu = 1;
    int n_var = 1;
    const float* const* mu_out = nullptr;   // [n_mu], each [B][fo][woho]
    const float* const* var_out = nullptr;  // [n_var]
    float* const* mu_in = nullptr;          // [n_mu], each [B][fi][wihi] (or null)
    float* const* var_in = nullptr;         // [n_var]
    float* const* mu_w_out = nullptr;       // [n_mu], each [fo][fi*ki*ki] (or null)
    float* const* var_w_out = nullptr;      // [n_var]
};

void conv2d_fwd_mean_var_gemm(const ConvGemmDims& d, const float* mu_w,
                              const float* var_w, const float* mu_b,
                              const float* var_b, bool bias, const float* mu_a,
                              const float* var_a, float* mu_z, float* var_z,
                              const float* nu_a = nullptr,
                              float* nu_z = nullptr);

void conv2d_fwd_movable_var_gemm(const ConvGemmDims& d, const float* mu_w,
                                 const float* var_w, const float* var_b,
                                 bool bias, const float* mu_a,
                                 const float* nu_a, float* nu_z);

void conv2d_bwd_gemm(const ConvGemmBackward& a);

void conv2d_bias_deltas_gemm(const float* const* mu_out,
                             const float* const* var_out, int n_mu, int n_var,
                             const float* var_b, int B, int fo, int woho,
                             float* const* mu_b_out, float* const* var_b_out);

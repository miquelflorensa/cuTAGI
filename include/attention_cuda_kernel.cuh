#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include "attention.h"

// Mirrors the CPU stage functions in src/attention.cpp. One thread per output
// element except the two tiled score kernels. Q, K, V are
// [batch_size, num_heads, timestep, head_dim] and scores are
// [batch_size, num_heads, timestep, timestep].

// Side of the square score tile and of the head-dimension chunk that
// query_key_kernel and mha_delta_score_kernel stage in shared memory.
constexpr int SCORE_TILE = 32;
constexpr int SCORE_THREADS = SCORE_TILE * SCORE_TILE;

// ---------------------------------------------------------------------------
// Forward Pass
// ---------------------------------------------------------------------------

// in_proj [batch_size*timestep, 3*num_heads*head_dim]  ->
// q,k,v each [batch_size, num_heads, timestep, head_dim]
__global__ void separate_in_proj_components_kernel(
    const float *mu_embs, const float *var_embs, int batch_size, int num_heads,
    int timestep, int head_dim, float *mu_q, float *var_q, float *mu_k,
    float *var_k, float *mu_v, float *var_v) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    int emb_size = num_heads * head_dim;
    int row_size = 3 * emb_size;
    int token_idx = batch_idx * timestep + timestep_idx;
    int head_off = head_idx * head_dim + dim_idx;
    int q_emb_idx = token_idx * row_size + head_off;
    int k_emb_idx = q_emb_idx + emb_size;
    int v_emb_idx = q_emb_idx + 2 * emb_size;

    mu_q[idx] = mu_embs[q_emb_idx];
    var_q[idx] = var_embs[q_emb_idx];
    mu_k[idx] = mu_embs[k_emb_idx];
    var_k[idx] = var_embs[k_emb_idx];
    mu_v[idx] = mu_embs[v_emb_idx];
    var_v[idx] = var_embs[v_emb_idx];
}

// Inverse: q,k,v -> in_proj.
__global__ void cat_in_proj_components_kernel(
    const float *mu_q, const float *var_q, const float *mu_k,
    const float *var_k, const float *mu_v, const float *var_v, int batch_size,
    int num_heads, int timestep, int head_dim, float *mu_embs,
    float *var_embs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    int emb_size = num_heads * head_dim;
    int row_size = 3 * emb_size;
    int token_idx = batch_idx * timestep + timestep_idx;
    int head_off = head_idx * head_dim + dim_idx;
    int q_emb_idx = token_idx * row_size + head_off;
    int k_emb_idx = q_emb_idx + emb_size;
    int v_emb_idx = q_emb_idx + 2 * emb_size;

    mu_embs[q_emb_idx] = mu_q[idx];
    var_embs[q_emb_idx] = var_q[idx];
    mu_embs[k_emb_idx] = mu_k[idx];
    var_embs[k_emb_idx] = var_k[idx];
    mu_embs[v_emb_idx] = mu_v[idx];
    var_embs[v_emb_idx] = var_v[idx];
}

// QK^T with TAGI variance, scaled by 1/sqrt(head_dim).
// qk shape [batch_size, num_heads, timestep, timestep].
// Block (SCORE_TILE, SCORE_TILE) computes one SCORE_TILE x SCORE_TILE score
// tile of one (batch, head) = blockIdx.z; the head dimension streams through
// shared memory SCORE_TILE columns at a time with coalesced loads. Each thread
// sums its score over the head dimension in order, as the CPU query_key does.
// batch_size and num_heads are not read: the grid's z extent is their product.
__global__ void __launch_bounds__(SCORE_THREADS)
    query_key_kernel(const float *mu_q, const float *var_q, const float *mu_k,
                     const float *var_k, int batch_size, int num_heads,
                     int timestep, int head_dim, float *mu_qk, float *var_qk) {
    __shared__ float mu_q_tile[SCORE_TILE][SCORE_TILE + 1];
    __shared__ float var_q_tile[SCORE_TILE][SCORE_TILE + 1];
    __shared__ float mu_k_tile[SCORE_TILE][SCORE_TILE + 1];
    __shared__ float var_k_tile[SCORE_TILE][SCORE_TILE + 1];

    int tile_col = threadIdx.x, tile_row = threadIdx.y;
    int query_timestep_idx = blockIdx.y * SCORE_TILE + tile_row;
    int key_timestep_idx = blockIdx.x * SCORE_TILE + tile_col;
    int load_key_timestep_idx = blockIdx.x * SCORE_TILE + tile_row;
    int base = blockIdx.z * timestep * head_dim;
    int q_off = base + query_timestep_idx * head_dim;
    int k_off = base + load_key_timestep_idx * head_dim;

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    for (int dim_start = 0; dim_start < head_dim; dim_start += SCORE_TILE) {
        int dim_idx = dim_start + tile_col;
        bool q_in = dim_idx < head_dim && query_timestep_idx < timestep;
        bool k_in = dim_idx < head_dim && load_key_timestep_idx < timestep;
        mu_q_tile[tile_row][tile_col] = q_in ? mu_q[q_off + dim_idx] : 0.0f;
        var_q_tile[tile_row][tile_col] = q_in ? var_q[q_off + dim_idx] : 0.0f;
        mu_k_tile[tile_row][tile_col] = k_in ? mu_k[k_off + dim_idx] : 0.0f;
        var_k_tile[tile_row][tile_col] = k_in ? var_k[k_off + dim_idx] : 0.0f;
        __syncthreads();
        int tile_dims = min(SCORE_TILE, head_dim - dim_start);
        for (int tile_dim = 0; tile_dim < tile_dims; tile_dim++) {
            float mq = mu_q_tile[tile_row][tile_dim];
            float vq = var_q_tile[tile_row][tile_dim];
            float mk = mu_k_tile[tile_col][tile_dim];
            float vk = var_k_tile[tile_col][tile_dim];
            sum_mu += mq * mk;
            sum_var += vq * vk + vq * mk * mk + vk * mq * mq;
        }
        __syncthreads();
    }
    if (query_timestep_idx >= timestep || key_timestep_idx >= timestep) return;
    float scale = rsqrtf((float)head_dim);
    int idx = blockIdx.z * timestep * timestep + query_timestep_idx * timestep +
              key_timestep_idx;
    mu_qk[idx] = sum_mu * scale;
    var_qk[idx] = sum_var * scale * scale;
}

// In-place causal mask before remax: positions with key > query get sentinels.
__global__ void apply_causal_mask_pre_remax_kernel(float *mu, float *var,
                                                   int batch_size,
                                                   int num_heads,
                                                   int timestep) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * timestep;
    if (idx >= total) return;
    int key_timestep_idx = idx % timestep;
    int query_timestep_idx = (idx / timestep) % timestep;
    if (key_timestep_idx > query_timestep_idx) {
        mu[idx] = ATTENTION_MASK_MU;
        var[idx] = ATTENTION_MASK_VAR;
    }
}

// In-place causal mask after remax: zero future positions in att/var/jcb.
__global__ void apply_causal_mask_post_remax_kernel(float *mu_att,
                                                    float *var_att, float *jcb,
                                                    int batch_size,
                                                    int num_heads,
                                                    int timestep) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * timestep;
    if (idx >= total) return;
    int key_timestep_idx = idx % timestep;
    int query_timestep_idx = (idx / timestep) % timestep;
    if (key_timestep_idx > query_timestep_idx) {
        mu_att[idx] = 0.0f;
        var_att[idx] = 0.0f;
        jcb[idx] = 0.0f;
    }
}

// SV[b,h,q,d] = sum_k att[b,h,q,k] * V[b,h,k,d]  (TAGI variance).
// att in [batch_size,num_heads,timestep,timestep],
// v   in [batch_size,num_heads,timestep,head_dim],
// out in [batch_size,num_heads,timestep,head_dim].
__global__ void att_score_value_kernel(const float *mu_att,
                                       const float *var_att, const float *mu_v,
                                       const float *var_v, int batch_size,
                                       int num_heads, int timestep,
                                       int head_dim, float *mu_sv,
                                       float *var_sv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int query_timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    int a_base = batch_idx * num_heads * timestep * timestep +
                 head_idx * timestep * timestep + query_timestep_idx * timestep;
    int v_base = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim;
    for (int key_timestep_idx = 0; key_timestep_idx < timestep;
         key_timestep_idx++) {
        float ma = mu_att[a_base + key_timestep_idx];
        float va = var_att[a_base + key_timestep_idx];
        float mb = mu_v[v_base + key_timestep_idx * head_dim + dim_idx];
        float vb = var_v[v_base + key_timestep_idx * head_dim + dim_idx];
        sum_mu += ma * mb;
        sum_var += va * vb + va * mb * mb + vb * ma * ma;
    }
    mu_sv[idx] = sum_mu;
    var_sv[idx] = sum_var;
}

// [batch_size, num_heads, timestep, head_dim] ->
// [batch_size, timestep, num_heads, head_dim] (forward output projection).
__global__ void project_output_forward_kernel(const float *mu_in,
                                              const float *var_in,
                                              int batch_size, int num_heads,
                                              int timestep, int head_dim,
                                              float *mu_out, float *var_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * timestep * num_heads * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int head_idx = (idx / head_dim) % num_heads;
    int timestep_idx = (idx / (num_heads * head_dim)) % timestep;
    int batch_idx = idx / (timestep * num_heads * head_dim);

    int in_idx = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim + timestep_idx * head_dim +
                 dim_idx;
    mu_out[idx] = mu_in[in_idx];
    var_out[idx] = var_in[in_idx];
}

// Inverse: [batch_size, timestep, num_heads, head_dim] ->
// [batch_size, num_heads, timestep, head_dim] (used at start of backward).
__global__ void project_output_backward_kernel(const float *mu_in,
                                               const float *var_in,
                                               int batch_size, int num_heads,
                                               int timestep, int head_dim,
                                               float *mu_out, float *var_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    int in_idx = batch_idx * timestep * num_heads * head_dim +
                 timestep_idx * num_heads * head_dim + head_idx * head_dim +
                 dim_idx;
    mu_out[idx] = mu_in[in_idx];
    var_out[idx] = var_in[in_idx];
}

// ---------------------------------------------------------------------------
// Backward pass
// ---------------------------------------------------------------------------
// delta_s[b,h,q,k] = sum_d V[b,h,k,d] * delta[b,h,q,d]. Same tiling as
// query_key_kernel.
__global__ void __launch_bounds__(SCORE_THREADS)
    mha_delta_score_kernel(const float *mu_v, const float *delta_mu,
                           const float *delta_var, int batch_size,
                           int num_heads, int timestep, int head_dim,
                           float *delta_mu_s, float *delta_var_s) {
    __shared__ float mu_v_tile[SCORE_TILE][SCORE_TILE + 1];
    __shared__ float delta_mu_tile[SCORE_TILE][SCORE_TILE + 1];
    __shared__ float delta_var_tile[SCORE_TILE][SCORE_TILE + 1];

    int tile_col = threadIdx.x, tile_row = threadIdx.y;
    int query_timestep_idx = blockIdx.y * SCORE_TILE + tile_row;
    int key_timestep_idx = blockIdx.x * SCORE_TILE + tile_col;
    int load_key_timestep_idx = blockIdx.x * SCORE_TILE + tile_row;
    int base = blockIdx.z * timestep * head_dim;
    int d_off = base + query_timestep_idx * head_dim;
    int v_off = base + load_key_timestep_idx * head_dim;

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    for (int dim_start = 0; dim_start < head_dim; dim_start += SCORE_TILE) {
        int dim_idx = dim_start + tile_col;
        bool d_in = dim_idx < head_dim && query_timestep_idx < timestep;
        bool v_in = dim_idx < head_dim && load_key_timestep_idx < timestep;
        delta_mu_tile[tile_row][tile_col] =
            d_in ? delta_mu[d_off + dim_idx] : 0.0f;
        delta_var_tile[tile_row][tile_col] =
            d_in ? delta_var[d_off + dim_idx] : 0.0f;
        mu_v_tile[tile_row][tile_col] = v_in ? mu_v[v_off + dim_idx] : 0.0f;
        __syncthreads();
        int tile_dims = min(SCORE_TILE, head_dim - dim_start);
        for (int tile_dim = 0; tile_dim < tile_dims; tile_dim++) {
            float mv = mu_v_tile[tile_col][tile_dim];
            sum_mu += mv * delta_mu_tile[tile_row][tile_dim];
            sum_var += mv * delta_var_tile[tile_row][tile_dim] * mv;
        }
        __syncthreads();
    }
    if (query_timestep_idx >= timestep || key_timestep_idx >= timestep) return;
    int idx = blockIdx.z * timestep * timestep + query_timestep_idx * timestep +
              key_timestep_idx;
    delta_mu_s[idx] = sum_mu;
    delta_var_s[idx] = sum_var;
}

// Device version of center_delta_score, one thread per score row.
__global__ void center_delta_score_kernel(const float *mu_att, int num_rows,
                                          int timestep, float *delta_mu_score) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    int base = row * timestep;
    float weighted_mean = 0.0f;
    for (int j = 0; j < timestep; j++) {
        weighted_mean += mu_att[base + j] * delta_mu_score[base + j];
    }
    for (int j = 0; j < timestep; j++) {
        delta_mu_score[base + j] -= weighted_mean;
    }
}

__global__ void mha_delta_value_kernel(const float *mu_s, const float *delta_mu,
                                       const float *delta_var, int batch_size,
                                       int num_heads, int timestep,
                                       int head_dim, float *delta_mu_v,
                                       float *delta_var_v) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int value_timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    int s_base = batch_idx * num_heads * timestep * timestep +
                 head_idx * timestep * timestep;
    int v_base = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim;
    for (int query_timestep_idx = 0; query_timestep_idx < timestep;
         query_timestep_idx++) {
        float ms =
            mu_s[s_base + query_timestep_idx * timestep + value_timestep_idx];
        sum_mu +=
            ms * delta_mu[v_base + query_timestep_idx * head_dim + dim_idx];
        sum_var += ms *
                   delta_var[v_base + query_timestep_idx * head_dim + dim_idx] *
                   ms;
    }
    delta_mu_v[idx] = sum_mu;
    delta_var_v[idx] = sum_var;
}

__global__ void mha_delta_query_kernel(
    const float *mu_k, const float *delta_mu_s, const float *delta_var_s,
    const float *jcb_mqk, int batch_size, int num_heads, int timestep,
    int head_dim, float *delta_mu_q, float *delta_var_q) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int query_timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    int k_base = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim;
    int s_base = batch_idx * num_heads * timestep * timestep +
                 head_idx * timestep * timestep + query_timestep_idx * timestep;
    for (int key_timestep_idx = 0; key_timestep_idx < timestep;
         key_timestep_idx++) {
        float mk = mu_k[k_base + key_timestep_idx * head_dim + dim_idx];
        float jc = (jcb_mqk != nullptr) ? jcb_mqk[s_base + key_timestep_idx] : 1.0f;
        sum_mu += mk * delta_mu_s[s_base + key_timestep_idx] * jc;
        sum_var += mk * mk * delta_var_s[s_base + key_timestep_idx] * jc * jc;
    }
    float scale = rsqrtf((float)head_dim);
    delta_mu_q[idx] = sum_mu * scale;
    delta_var_q[idx] = sum_var * scale * scale;
}

__global__ void mha_delta_key_kernel(const float *mu_q, const float *delta_mu_s,
                                     const float *delta_var_s,
                                     const float *jcb_mqk, int batch_size,
                                     int num_heads, int timestep, int head_dim,
                                     float *delta_mu_k, float *delta_var_k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int key_timestep_idx = (idx / head_dim) % timestep;
    int head_idx = (idx / (timestep * head_dim)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * head_dim);

    float sum_mu = 0.0f;
    float sum_var = 0.0f;
    int q_base = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim;
    int s_base = batch_idx * num_heads * timestep * timestep +
                 head_idx * timestep * timestep;
    for (int query_timestep_idx = 0; query_timestep_idx < timestep;
         query_timestep_idx++) {
        float mq = mu_q[q_base + query_timestep_idx * head_dim + dim_idx];
        int s_idx = s_base + query_timestep_idx * timestep + key_timestep_idx;
        float jc = (jcb_mqk != nullptr) ? jcb_mqk[s_idx] : 1.0f;
        sum_mu += mq * delta_mu_s[s_idx] * jc;
        sum_var += mq * mq * delta_var_s[s_idx] * jc * jc;
    }
    float scale = rsqrtf((float)head_dim);
    delta_mu_k[idx] = sum_mu * scale;
    delta_var_k[idx] = sum_var * scale * scale;
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

__global__ void apply_rope_kernel(const float *mu_in, const float *var_in,
                                  const float *cos_cache,
                                  const float *sin_cache, int batch_size,
                                  int num_heads, int timestep, int head_dim,
                                  float *mu_out, float *var_out) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * half;
    if (idx >= total) return;
    int dim_pair_idx = idx % half;
    int timestep_idx = (idx / half) % timestep;
    int head_idx = (idx / (timestep * half)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * half);

    int in_idx = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim + timestep_idx * head_dim +
                 2 * dim_pair_idx;
    int cache_idx = timestep_idx * half + dim_pair_idx;

    float mu_x1 = mu_in[in_idx];
    float mu_x2 = mu_in[in_idx + 1];
    float var_x1 = var_in[in_idx];
    float var_x2 = var_in[in_idx + 1];
    float cos_val = cos_cache[cache_idx];
    float sin_val = sin_cache[cache_idx];

    mu_out[in_idx] = mu_x1 * cos_val - mu_x2 * sin_val;
    mu_out[in_idx + 1] = mu_x1 * sin_val + mu_x2 * cos_val;
    var_out[in_idx] = var_x1 * cos_val * cos_val + var_x2 * sin_val * sin_val;
    var_out[in_idx + 1] =
        var_x1 * sin_val * sin_val + var_x2 * cos_val * cos_val;
}

__global__ void rope_backward_kernel(
    const float *delta_mu_in, const float *delta_var_in, const float *cos_cache,
    const float *sin_cache, int batch_size, int num_heads, int timestep,
    int head_dim, float *delta_mu_out, float *delta_var_out) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * half;
    if (idx >= total) return;
    int dim_pair_idx = idx % half;
    int timestep_idx = (idx / half) % timestep;
    int head_idx = (idx / (timestep * half)) % num_heads;
    int batch_idx = idx / (num_heads * timestep * half);

    int in_idx = batch_idx * num_heads * timestep * head_dim +
                 head_idx * timestep * head_dim + timestep_idx * head_dim +
                 2 * dim_pair_idx;
    int cache_idx = timestep_idx * half + dim_pair_idx;

    float dmu_y1 = delta_mu_in[in_idx];
    float dmu_y2 = delta_mu_in[in_idx + 1];
    float dvar_y1 = delta_var_in[in_idx];
    float dvar_y2 = delta_var_in[in_idx + 1];
    float cos_val = cos_cache[cache_idx];
    float sin_val = sin_cache[cache_idx];

    delta_mu_out[in_idx] = dmu_y1 * cos_val + dmu_y2 * sin_val;
    delta_mu_out[in_idx + 1] = -dmu_y1 * sin_val + dmu_y2 * cos_val;
    delta_var_out[in_idx] =
        dvar_y1 * cos_val * cos_val + dvar_y2 * sin_val * sin_val;
    delta_var_out[in_idx + 1] =
        dvar_y1 * sin_val * sin_val + dvar_y2 * cos_val * cos_val;
}

constexpr int ATTN_SOFTMAX_THREADS = 128;

__device__ __forceinline__ double attn_warp_sum_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ double attn_warp_max_d(double v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffff, v, offset));
    return v;
}

__global__ void attn_cfsoftmax_fwd_cuda(const float *mu_qk, const float *var_qk,
                                        int timestep, bool use_causal_mask,
                                        float *mu_att, float *var_att,
                                        float *j_mqk) {
    __shared__ double warp_buf[ATTN_SOFTMAX_THREADS / 32];
    __shared__ double warp_buf2[ATTN_SOFTMAX_THREADS / 32];
    __shared__ double s_cmax, s_sum_mu, s_mu_ls, s_var_ls, s_norm;

    int row = blockIdx.x;
    int query_t = row % timestep;
    int k_end = use_causal_mask ? (query_t + 1) : timestep;
    size_t base = static_cast<size_t>(row) * timestep;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    constexpr int NUM_WARPS = ATTN_SOFTMAX_THREADS / 32;

    double local_max = -1e300;
    for (int k = threadIdx.x; k < k_end; k += ATTN_SOFTMAX_THREADS) {
        double vz = fmin(fmax(static_cast<double>(var_qk[base + k]), 0.0), 80.0);
        double v = static_cast<double>(mu_qk[base + k]) + 0.5 * vz;
        if (v > local_max) local_max = v;
    }
    local_max = attn_warp_max_d(local_max);
    if (lane == 0) warp_buf[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        double m = lane < NUM_WARPS ? warp_buf[lane] : -1e300;
        m = attn_warp_max_d(m);
        if (lane == 0) s_cmax = m;
    }
    __syncthreads();
    double c_max = s_cmax;

    double sum_mu = 0.0, sum_var = 0.0;
    for (int k = threadIdx.x; k < k_end; k += ATTN_SOFTMAX_THREADS) {
        double vz = fmin(fmax(static_cast<double>(var_qk[base + k]), 0.0), 80.0);
        double me = exp(static_cast<double>(mu_qk[base + k]) + 0.5 * vz - c_max);
        sum_mu += me;
        sum_var += me * me * expm1(vz);
    }
    sum_mu = attn_warp_sum_d(sum_mu);
    sum_var = attn_warp_sum_d(sum_var);
    if (lane == 0) {
        warp_buf[warp] = sum_mu;
        warp_buf2[warp] = sum_var;
    }
    __syncthreads();
    if (warp == 0) {
        double sm = lane < NUM_WARPS ? warp_buf[lane] : 0.0;
        double sv = lane < NUM_WARPS ? warp_buf2[lane] : 0.0;
        sm = attn_warp_sum_d(sm);
        sv = attn_warp_sum_d(sv);
        if (lane == 0) {
            s_sum_mu = sm;
            double vls = log1p(sv / (sm * sm));
            s_var_ls = vls;
            s_mu_ls = log(sm) - 0.5 * vls;
        }
    }
    __syncthreads();

    double sm_tot = s_sum_mu;
    double var_ls = s_var_ls;
    double mu_ls = s_mu_ls;
    double norm_mu = 0.0;
    for (int k = threadIdx.x; k < k_end; k += ATTN_SOFTMAX_THREADS) {
        double vz = fmin(fmax(static_cast<double>(var_qk[base + k]), 0.0), 80.0);
        double mu_k = static_cast<double>(mu_qk[base + k]);
        double me = exp(mu_k + 0.5 * vz - c_max);
        double cov_z_ls = log1p((me / sm_tot) * expm1(vz));
        double mu_la = (mu_k - c_max) - mu_ls;
        double var_la = fmax(vz + var_ls - 2.0 * cov_z_ls, 0.0);
        double ma = exp(mu_la + 0.5 * var_la);
        mu_att[base + k] = static_cast<float>(ma);
        var_att[base + k] = static_cast<float>(expm1(var_la));
        norm_mu += ma;
    }
    norm_mu = attn_warp_sum_d(norm_mu);
    if (lane == 0) warp_buf[warp] = norm_mu;
    __syncthreads();
    if (warp == 0) {
        double nm = lane < NUM_WARPS ? warp_buf[lane] : 0.0;
        nm = attn_warp_sum_d(nm);
        if (lane == 0) s_norm = nm;
    }
    __syncthreads();

    double inv_norm = 1.0 / s_norm;
    for (int k = threadIdx.x; k < timestep; k += ATTN_SOFTMAX_THREADS) {
        if (k < k_end) {
            double p = static_cast<double>(mu_att[base + k]) * inv_norm;
            double va = static_cast<double>(var_att[base + k]) * p * p;
            mu_att[base + k] = static_cast<float>(p);
            var_att[base + k] = static_cast<float>(fmin(va, p * (1.0 - p)));
            j_mqk[base + k] = static_cast<float>(p * (1.0 - p));
        } else {
            mu_att[base + k] = 0.0f;
            var_att[base + k] = 0.0f;
            j_mqk[base + k] = 0.0f;
        }
    }
}

__global__ void attn_softmax_rank1_bwd_cuda(
    const float *mu_att, const float *remax_jcb_m, const float *remax_mu_mt,
    int timestep, bool use_causal_mask, bool use_cfsoftmax,
    float *delta_mu_att, float *delta_var_att) {
    __shared__ double warp_u[ATTN_SOFTMAX_THREADS / 32];
    __shared__ double warp_s[ATTN_SOFTMAX_THREADS / 32];
    __shared__ double s_ubar, s_sbar;

    int row = blockIdx.x;
    int query_t = row % timestep;
    int k_end = use_causal_mask ? (query_t + 1) : timestep;
    size_t base = static_cast<size_t>(row) * timestep;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    constexpr int NUM_WARPS = ATTN_SOFTMAX_THREADS / 32;

    double u_sum = 0.0, s_sum = 0.0;
    for (int k = threadIdx.x; k < k_end; k += ATTN_SOFTMAX_THREADS) {
        double p = static_cast<double>(mu_att[base + k]);
        u_sum += p * static_cast<double>(delta_mu_att[base + k]);
        s_sum += p * p * static_cast<double>(delta_var_att[base + k]);
    }
    u_sum = attn_warp_sum_d(u_sum);
    s_sum = attn_warp_sum_d(s_sum);
    if (lane == 0) {
        warp_u[warp] = u_sum;
        warp_s[warp] = s_sum;
    }
    __syncthreads();
    if (warp == 0) {
        double us = lane < NUM_WARPS ? warp_u[lane] : 0.0;
        double ss = lane < NUM_WARPS ? warp_s[lane] : 0.0;
        us = attn_warp_sum_d(us);
        ss = attn_warp_sum_d(ss);
        if (lane == 0) {
            s_ubar = us;
            s_sbar = ss;
        }
    }
    __syncthreads();

    double u_bar = s_ubar;
    double s_bar = s_sbar;
    double mt = (!use_cfsoftmax && remax_mu_mt != nullptr)
                    ? fmax(static_cast<double>(remax_mu_mt[row]), 1e-12)
                    : 1.0;
    for (int k = threadIdx.x; k < timestep; k += ATTN_SOFTMAX_THREADS) {
        if (k < k_end) {
            double p = static_cast<double>(mu_att[base + k]);
            double rho = use_cfsoftmax
                             ? p
                             : (static_cast<double>(remax_jcb_m[base + k]) / mt);
            double j_kk = rho * (1.0 - p);
            double dmu_o = static_cast<double>(delta_mu_att[base + k]);
            double dvar_o = static_cast<double>(delta_var_att[base + k]);
            delta_mu_att[base + k] = static_cast<float>(rho * (dmu_o - u_bar));
            delta_var_att[base + k] = static_cast<float>(
                j_kk * j_kk * dvar_o +
                rho * rho * (s_bar - p * p * dvar_o));
        } else {
            delta_mu_att[base + k] = 0.0f;
            delta_var_att[base + k] = 0.0f;
        }
    }
}

__global__ void capfree_score_movable_var_kernel(
    const float *mu_q, const float *nu_q, const float *mu_k, const float *nu_k,
    const float *j_mqk, int batch_size, int num_heads, int timestep,
    int head_dim, float *nu_att) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * timestep;
    if (idx >= total) return;
    int key_timestep_idx = idx % timestep;
    int query_timestep_idx = (idx / timestep) % timestep;
    int bh = idx / (timestep * timestep);
    float j = j_mqk[idx];
    if (j == 0.0f) {
        nu_att[idx] = 0.0f;
        return;
    }
    int q_off = (bh * timestep + query_timestep_idx) * head_dim;
    int k_off = (bh * timestep + key_timestep_idx) * head_dim;
    float sum = 0.0f;
    for (int d = 0; d < head_dim; d++) {
        float mq = mu_q[q_off + d], mk = mu_k[k_off + d];
        sum += nu_q[q_off + d] * mk * mk + nu_k[k_off + d] * mq * mq;
    }
    nu_att[idx] = j * j * sum / head_dim;
}

__global__ void capfree_score_value_movable_var_kernel(
    const float *mu_att, const float *nu_att, const float *mu_v,
    const float *nu_v, int batch_size, int num_heads, int timestep,
    int head_dim, float *nu_sv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * timestep * head_dim;
    if (idx >= total) return;
    int dim_idx = idx % head_dim;
    int query_timestep_idx = (idx / head_dim) % timestep;
    int bh = idx / (timestep * head_dim);
    int a_base = (bh * timestep + query_timestep_idx) * timestep;
    int v_base = bh * timestep * head_dim;
    float sum = 0.0f;
    for (int k = 0; k < timestep; k++) {
        float ma = mu_att[a_base + k];
        float mv = mu_v[v_base + k * head_dim + dim_idx];
        sum += nu_att[a_base + k] * mv * mv +
               nu_v[v_base + k * head_dim + dim_idx] * ma * ma;
    }
    nu_sv[idx] = sum;
}

#include "../include/batchnorm_layer_cuda.cuh"
#include "../include/capfree.h"
#include "../include/param_init.h"

// Sum reduction kernels
__device__ void warp_smem_reduction(volatile float *smem_mu, int tx, int ty,
                                    int BLOCK_DIM)
/*
 */
{
    float mu_x = smem_mu[ty * BLOCK_DIM + tx];

    if (blockDim.x >= WARP_SIZE * 2) {
        mu_x += smem_mu[ty * BLOCK_DIM + tx + 32];
        __syncwarp();
        smem_mu[ty * BLOCK_DIM + tx] = mu_x;
        __syncwarp();
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        mu_x += smem_mu[ty * BLOCK_DIM + tx + offset];
        __syncwarp();
        smem_mu[ty * BLOCK_DIM + tx] = mu_x;
        __syncwarp();
    }
}

__device__ void dual_warp_smem_reduction(volatile float *smem_mu,
                                         volatile float *smem_var, int tx,
                                         int ty, int BLOCK_DIM)
/*
 */
{
    float mu_x = smem_mu[ty * BLOCK_DIM + tx];
    float var_x = smem_var[ty * BLOCK_DIM + tx];

    if (blockDim.x >= WARP_SIZE * 2) {
        mu_x += smem_mu[ty * BLOCK_DIM + tx + 32];
        var_x += smem_var[ty * BLOCK_DIM + tx + 32];
        __syncwarp();
        smem_mu[ty * BLOCK_DIM + tx] = mu_x;
        smem_var[ty * BLOCK_DIM + tx] = var_x;
        __syncwarp();
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        mu_x += smem_mu[ty * BLOCK_DIM + tx + offset];
        var_x += smem_var[ty * BLOCK_DIM + tx + offset];
        __syncwarp();
        smem_mu[ty * BLOCK_DIM + tx] = mu_x;
        smem_var[ty * BLOCK_DIM + tx] = var_x;
        __syncwarp();
    }
}

template <int BLOCK_TILE_X, int BLOCK_TILE_Y>
__global__ void dual_sum_reduction(float const *delta_mu_in,
                                   float const *delta_var_in, size_t len_x,
                                   size_t len_y, float *delta_mu_out,
                                   float *delta_var_out)
/*
 */
{
    __shared__ float smem_mu[BLOCK_TILE_Y * BLOCK_TILE_X];
    __shared__ float smem_var[BLOCK_TILE_Y * BLOCK_TILE_X];

    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t col = blockIdx.x * BLOCK_TILE_X + threadIdx.x;
    const size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < len_x && row < len_y) {
        smem_mu[ty * BLOCK_TILE_X + tx] = delta_mu_in[row * len_x + col];
        smem_var[ty * BLOCK_TILE_X + tx] = delta_var_in[row * len_x + col];
    } else {
        smem_mu[ty * BLOCK_TILE_X + tx] = 0.0f;
        smem_var[ty * BLOCK_TILE_X + tx] = 0.0f;
    }

    __syncthreads();

    for (size_t i = BLOCK_TILE_X / 2; i > WARP_SIZE; i >>= 1) {
        if (tx < i) {
            smem_mu[ty * BLOCK_TILE_X + tx] +=
                smem_mu[ty * BLOCK_TILE_X + tx + i];
            smem_var[ty * BLOCK_TILE_X + tx] +=
                smem_var[ty * BLOCK_TILE_X + tx + i];
        }
        __syncthreads();
    }

    if (tx < WARP_SIZE) {
        dual_warp_smem_reduction(smem_mu, smem_var, tx, ty, BLOCK_TILE_X);
    }

    if (tx == 0 && row < len_y) {
        delta_mu_out[row * gridDim.x + blockIdx.x] =
            smem_mu[ty * BLOCK_TILE_X + tx];
        delta_var_out[row * gridDim.x + blockIdx.x] =
            smem_var[ty * BLOCK_TILE_X + tx];
    }
}

template <int BLOCK_TILE_X, int BLOCK_TILE_Y>
__global__ void sum_reduction(float const *mu_in, size_t len_x, size_t len_y,
                              float *mu_out)
/*
 */
{
    __shared__ float smem_mu[BLOCK_TILE_Y * BLOCK_TILE_X];

    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;
    const size_t col = blockIdx.x * BLOCK_TILE_X + threadIdx.x;
    const size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < len_x && row < len_y) {
        smem_mu[ty * BLOCK_TILE_X + tx] = mu_in[row * len_x + col];
    } else {
        smem_mu[ty * BLOCK_TILE_X + tx] = 0.0f;
    }

    __syncthreads();

    for (size_t i = BLOCK_TILE_X / 2; i > WARP_SIZE; i >>= 1) {
        if (tx < i) {
            smem_mu[ty * BLOCK_TILE_X + tx] +=
                smem_mu[ty * BLOCK_TILE_X + tx + i];
        }
        __syncthreads();
    }

    if (tx < WARP_SIZE) {
        warp_smem_reduction(smem_mu, tx, ty, BLOCK_TILE_X);
    }

    if (tx == 0 && row < len_y) {
        mu_out[row * gridDim.x + blockIdx.x] = smem_mu[ty * BLOCK_TILE_X + tx];
    }
}

__global__ void running_mean_var_cuda(float const *mu_s, float const *var_s,
                                      float momentum, int num_states,
                                      float *mu_ra, float *var_ra)
/*Copute the running average for the normalization layers.
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < num_states) {
        mu_ra[col] = mu_ra[col] * momentum + mu_s[col] * (1.0f - momentum);
        var_ra[col] = var_ra[col] * momentum + var_s[col] * (1.0f - momentum);
    }
}

__global__ void batchnorm_stat_mean_var_cuda(float const *mu_a,
                                             float const *var_a, int ni,
                                             int batch_size, float *mu_s,
                                             float *var_s)
/*Compute sample mean and variance of activation units of full-connected layer
for each batch.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum_mu = 0;
    float sum_var = 0;
    if (col < ni) {
        for (int i = 0; i < batch_size; i++)  // n = wihi*B
        {
            sum_mu += mu_a[col + i * ni];
            sum_var += var_a[col + i * ni];
        }
        mu_s[col] = sum_mu / batch_size;
        var_s[col] = sum_var;
    }
}

__global__ void batchnorm_sample_var_cuda(float const *mu_a, float const *mu_s,
                                          float const *var_s, int ni,
                                          int batch_size, float *var)
/*Compute statistical mean and variance of activation units for full-connected
layer for each batch.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    if (col < ni) {
        for (int i = 0; i < batch_size; i++) {
            sum += (mu_a[col + i * ni] - mu_s[col]) *
                   (mu_a[col + i * ni] - mu_s[col]);
        }
        var[col] = (sum + var_s[col]) / (batch_size - 1);
    }
}

__global__ void batchnorm_fwd_mean_var_cuda(
    float const *mu_w, float const *var_w, float const *mu_b,
    float const *var_b, float const *mu_a, float const *var_a,
    float const *mu_ra, float const *var_ra, bool bias, float epsilon, int ni,
    int batch_size, float *mu_z, float *var_z)
/*Compute pmean of product WA of batch-normalization layer.
 */
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < ni && row < batch_size) {
        float inv_sqrt_var_ra = 1.0f / sqrtf(var_ra[col] + epsilon);
        int idx = col + row * ni;
        float mu_a_tilde = mu_a[idx] - mu_ra[col];

        float tmp_mu_z = inv_sqrt_var_ra * mu_a_tilde * mu_w[col];
        float tmp_var_z = inv_sqrt_var_ra * inv_sqrt_var_ra *
                          (var_a[idx] * (mu_w[col] * mu_w[col] + var_w[col]) +
                           var_w[col] * mu_a_tilde * mu_a_tilde);

        mu_z[idx] = bias ? tmp_mu_z + mu_b[col] : tmp_mu_z;
        var_z[idx] = bias ? tmp_var_z + var_b[col] : tmp_var_z;
    }
}

template <int BLOCK_TILE_X, int BLOCK_TILE_Y>
__global__ void batchnorm2d_dual_sum_reduction(float const *delta_mu_e,
                                               float const *delta_var_e,
                                               int wihi, int fi, int batch_size,
                                               float *delta_mu,
                                               float *delta_var) {
    __shared__ float smem_mu[BLOCK_TILE_Y * BLOCK_TILE_X];
    __shared__ float smem_var[BLOCK_TILE_Y * BLOCK_TILE_X];

    const size_t col = blockIdx.x * BLOCK_TILE_X + threadIdx.x;
    const size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;

    const size_t idx = row * wihi + (col / wihi) * wihi * fi + col % wihi;

    if (col < wihi * batch_size && row < fi) {
        smem_mu[ty * BLOCK_TILE_X + tx] = delta_mu_e[idx];
        smem_var[ty * BLOCK_TILE_X + tx] = delta_var_e[idx];
    } else {
        smem_mu[ty * BLOCK_TILE_X + tx] = 0.0f;
        smem_var[ty * BLOCK_TILE_X + tx] = 0.0f;
    }

    __syncthreads();
    for (size_t i = BLOCK_TILE_X / 2; i > WARP_SIZE; i >>= 1) {
        if (tx < i) {
            smem_mu[ty * BLOCK_TILE_X + tx] +=
                smem_mu[ty * BLOCK_TILE_X + tx + i];
            smem_var[ty * BLOCK_TILE_X + tx] +=
                smem_var[ty * BLOCK_TILE_X + tx + i];
        }
        __syncthreads();
    }

    if (tx < WARP_SIZE) {
        dual_warp_smem_reduction(smem_mu, smem_var, tx, ty, BLOCK_TILE_X);
    }
    if (tx == 0 && row < fi) {
        delta_mu[row * gridDim.x + blockIdx.x] =
            smem_mu[ty * BLOCK_TILE_X + tx];
        delta_var[row * gridDim.x + blockIdx.x] =
            smem_var[ty * BLOCK_TILE_X + tx];
    }
}

template <int BLOCK_TILE_X, int BLOCK_TILE_Y>
__global__ void batchnorm2d_sample_sum_reduction(float const *sample,
                                                 float const *mu_s, int wihi,
                                                 int fi, int batch_size,
                                                 float *var) {
    __shared__ float smem_mu[BLOCK_TILE_Y * BLOCK_TILE_X];

    const size_t col = blockIdx.x * BLOCK_TILE_X + threadIdx.x;
    const size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t tx = threadIdx.x;
    const size_t ty = threadIdx.y;

    const size_t idx = row * wihi + (col / wihi) * wihi * fi + col % wihi;

    if (col < wihi * batch_size && row < fi) {
        float diff = sample[idx] - mu_s[row];
        smem_mu[ty * BLOCK_TILE_X + tx] = __fmul_rn(diff, diff);

    } else {
        smem_mu[ty * BLOCK_TILE_X + tx] = 0.0f;
    }

    __syncthreads();

    for (size_t i = BLOCK_TILE_X / 2; i > WARP_SIZE; i >>= 1) {
        if (tx < i) {
            smem_mu[ty * BLOCK_TILE_X + tx] +=
                smem_mu[ty * BLOCK_TILE_X + tx + i];
        }
        __syncthreads();
    }

    if (tx < WARP_SIZE) {
        warp_smem_reduction(smem_mu, tx, ty, BLOCK_TILE_X);
    }
    if (tx == 0 && row < fi) {
        var[row * gridDim.x + blockIdx.x] = smem_mu[ty * BLOCK_TILE_X + tx];
    }
}

void batchnorm2d_fwd_sum_reduction(float *&sample, float *&mu_s, int batch_size,
                                   int wihi, int fi, float *&buf_mu_in,
                                   float *&buf_mu_out, float *&mu_out)
/*
 */
{
    // TODO: remove this hard code
    constexpr unsigned int BLOCK_SIZE_X = 64;
    constexpr unsigned int BLOCK_SIZE_Y = 16;
    const dim3 block_dim_rd(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1U);
    unsigned int grid_size_y = (fi + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;
    unsigned int grid_size_x =
        (batch_size * wihi + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
    dim3 grid_dim_rd(grid_size_x, grid_size_y, 1U);
    size_t reduced_size = grid_size_x;

    // Stage 1: Perform custom sum reduction
    batchnorm2d_sample_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_rd, block_dim_rd>>>(sample, mu_s, wihi, fi, batch_size,
                                        buf_mu_out);

    // Stage 2: Perform recursive reduction sum
    while (grid_size_x > BLOCK_SIZE_X) {
        grid_size_x = (grid_size_x + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
        grid_dim_rd.x = grid_size_x;
        sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
            <<<grid_dim_rd, block_dim_rd>>>(buf_mu_out, reduced_size, fi,
                                            buf_mu_in);

        // Swap the buffers
        std::swap(buf_mu_out, buf_mu_in);

        reduced_size = grid_size_x;
    }

    // Stage 3: Perform the final reduction
    dim3 grid_dim_1b(1, grid_size_y);
    sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_1b, block_dim_rd>>>(buf_mu_out, reduced_size, fi, mu_out);
}

void batchnorm2d_fwd_dual_sum_reduction(float *&mu_in, float *&var_in,
                                        int batch_size, int wihi, int fi,
                                        float *&buf_mu_in, float *&buf_var_in,
                                        float *&buf_mu_out, float *&buf_var_out,
                                        float *&mu_out, float *&var_out)
/*
 */
{
    // TODO: remove this hard code
    constexpr unsigned int BLOCK_SIZE_X = 64U;
    constexpr unsigned int BLOCK_SIZE_Y = 16U;
    const dim3 block_dim_rd(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1U);
    unsigned int grid_size_y = (fi + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;
    unsigned int grid_size_x =
        (batch_size * wihi + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
    dim3 grid_dim_rd(grid_size_x, grid_size_y, 1U);
    size_t reduced_size = grid_size_x;

    // Stage 1: Perform custom sum reduction
    batchnorm2d_dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_rd, block_dim_rd>>>(mu_in, var_in, wihi, fi, batch_size,
                                        buf_mu_out, buf_var_out);

    // Stage 2: Perform recursive reduction sum
    while (grid_size_x > BLOCK_SIZE_X) {
        grid_size_x = (grid_size_x + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
        grid_dim_rd.x = grid_size_x;
        dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
            <<<grid_dim_rd, block_dim_rd>>>(buf_mu_out, buf_var_out,
                                            reduced_size, fi, buf_mu_in,
                                            buf_var_in);

        // Swap the buffers
        std::swap(buf_mu_out, buf_mu_in);
        std::swap(buf_var_out, buf_var_in);

        reduced_size = grid_size_x;
    }

    // Stage 3: Perform the final reduction
    dim3 grid_dim_1b(1, grid_size_y);
    dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_1b, block_dim_rd>>>(buf_mu_out, buf_var_out, reduced_size,
                                        fi, mu_out, var_out);
}

void batchnorm2d_bwd_dual_sum_reduction(int batch_size, int wihi, int fi,
                                        float *&buf_mu_in, float *&buf_var_in,
                                        float *&buf_mu_out, float *&buf_var_out,
                                        float *&delta_mu, float *&delta_var)
/*
 */
{
    // TODO: remove this hard code
    constexpr unsigned BLOCK_SIZE_X = 64;
    constexpr unsigned BLOCK_SIZE_Y = 16;
    const dim3 block_dim_rd(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1U);
    unsigned int grid_size_y =
        (static_cast<unsigned int>(fi) + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y;
    unsigned int grid_size_x =
        (static_cast<unsigned int>(batch_size * wihi) + BLOCK_SIZE_X - 1) /
        BLOCK_SIZE_X;
    dim3 grid_dim_rd(grid_size_x, grid_size_y, 1U);
    size_t reduced_size = grid_size_x;

    // Stage 1: Perform custom sum reduction
    batchnorm2d_dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_rd, block_dim_rd>>>(buf_mu_in, buf_var_in, wihi, fi,
                                        batch_size, buf_mu_out, buf_var_out);

    // Stage 2: Perform recursive reduction sum
    while (grid_size_x > BLOCK_SIZE_X) {
        grid_size_x = (grid_size_x + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;
        grid_dim_rd.x = grid_size_x;
        dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
            <<<grid_dim_rd, block_dim_rd>>>(buf_mu_out, buf_var_out,
                                            reduced_size, fi, buf_mu_in,
                                            buf_var_in);

        // Swap the buffers
        std::swap(buf_mu_out, buf_mu_in);
        std::swap(buf_var_out, buf_var_in);

        reduced_size = grid_size_x;
    }

    // Stage 3: Perform the final reduction
    dim3 grid_dim_1b(1, grid_size_y);
    dual_sum_reduction<BLOCK_SIZE_X, BLOCK_SIZE_Y>
        <<<grid_dim_1b, block_dim_rd>>>(buf_mu_out, buf_var_out, reduced_size,
                                        fi, delta_mu, delta_var);
}

__global__ void batchnorm2d_stat_mean_var_cuda(float const *mu_a,
                                               float const *var_a, int wihi,
                                               int fi, int batch_size,
                                               float *mu_s, float *var_s)
/*Compute sample mean and variance of activation units for batch-normalization
layer.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum_mu = 0;
    float sum_var = 0;
    if (col < fi) {
        for (int i = 0; i < wihi * batch_size; i++)  // n = wihi*B
        {
            sum_mu += mu_a[(i / wihi) * wihi * fi + i % wihi + col * wihi];
            sum_var += var_a[(i / wihi) * wihi * fi + i % wihi + col * wihi];
        }
        mu_s[col] = sum_mu / (wihi * batch_size);
        var_s[col] = sum_var;
    }
}

__global__ void batchnorm2d_sample_var_cuda(float const *mu_a,
                                            float const *mu_s,
                                            float const *var_s, int wihi,
                                            int fi, int batch_size, float *var)
/*Compute statistical mean and variance of activation units for
batch-normalization layer.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    if (col < fi) {
        for (int i = 0; i < wihi * batch_size; i++) {
            sum += (mu_a[(i / wihi) * wihi * fi + i % wihi + col * wihi] -
                    mu_s[col]) *
                   (mu_a[(i / wihi) * wihi * fi + i % wihi + col * wihi] -
                    mu_s[col]);
        }
        var[col] = (sum + var_s[col]) / (wihi * batch_size - 1);
    }
}

__global__ void batchnorm2d_sample_mu_post_processing(float const *data_in,
                                                      int fi, float scale,
                                                      float *data_out)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < fi) {
        data_out[col] = data_in[col] / scale;
    }
}

__global__ void batchnorm2d_sample_var_post_processing(float const *data_in,
                                                       float const *bias,
                                                       int fi, float scale,
                                                       float *data_out)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < fi) {
        data_out[col] = (data_in[col] + bias[col]) / scale;
    }
}

__global__ void batchnorm2d_fwd_mean_var_cuda(
    float const *mu_w, float const *var_w, float const *mu_b,
    float const *var_b, float const *mu_a, float const *var_a,
    float const *mu_ra, float const *var_ra, bool bias, float epsilon, int wihi,
    int fi, int m, float *mu_z, float *var_z)
/*Compute mean of product WA of batch-normalization. Note that the previous
layer is a convolutional layer.
*/
{
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    int k = wihi;
    if (col < k && row < m)  // k = wihi, m = fi*B
    {
        int div_idx = row % fi;
        float inv_var_ra = 1.0f / (var_ra[div_idx] + epsilon);
        float inv_var_ra_sqrt = sqrtf(inv_var_ra);

        int idx = col + row * k;

        float tmp_mu_a = mu_a[idx];
        float tmp_var_a = var_a[idx];
        float tmp_mu_w = mu_w[div_idx];
        float tmp_mu_w_2 = tmp_mu_w * tmp_mu_w;
        float tmp_mu_ra = mu_ra[div_idx];
        float tmp_mu_a_tilde = tmp_mu_a - tmp_mu_ra;

        float tmp_mu_z = inv_var_ra_sqrt * tmp_mu_a_tilde * tmp_mu_w;

        float tmp_var_z =
            inv_var_ra * (tmp_var_a * (tmp_mu_w_2 + var_w[div_idx]) +
                          var_w[div_idx] * tmp_mu_a_tilde * tmp_mu_a_tilde);

        mu_z[idx] = bias ? tmp_mu_z + mu_b[div_idx] : tmp_mu_z;
        var_z[idx] = bias ? tmp_var_z + var_b[div_idx] : tmp_var_z;
    }
}

__global__ void batchnorm_bwd_delta_z_cuda(
    float const *mu_w, float const *jcb, float const *var_hat,
    float const *delta_mu_out, float const *delta_var_out, float epsilon,
    int ni, int batch_size, float *delta_mu, float *delta_var)
/* Compute updated quantities for the mean and variance of hidden states for
BATCH-NORMALIZATION layer whose the previous layer is full-connected layer.
*/
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < ni && row < batch_size) {
        float inv_var_hat = 1.0f / (var_hat[col] + epsilon);
        float inv_var_hat_sqrt = sqrtf(inv_var_hat);
        float tmp = mu_w[col] * jcb[col + row * ni];

        delta_mu[col + row * ni] =
            tmp * delta_mu_out[col + row * ni] * inv_var_hat_sqrt;
        delta_var[col + row * ni] =
            tmp * delta_var_out[col + row * ni] * tmp * inv_var_hat;
    }
}

__global__ void batchnorm2d_bwd_delta_z_cuda(
    float const *mu_w, float const *jcb, float const *var_hat,
    float const *delta_mu_out, float const *delta_var_out, float epsilon,
    int wihi, int fi, int m, float *delta_mu, float *delta_var)
/* Compute updated quantities for the mean and variance of hidden states for
BATCH-NORMALIZATION layer whose the previous layer is convolutional layer.
 */
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < wihi && row < m)  // k = wihi * fi, m = B
    {
        float inv_var_hat = 1.0f / (var_hat[row % fi] + epsilon);
        float inv_var_hat_sqrt = sqrtf(inv_var_hat);
        float tmp = mu_w[row % fi] * jcb[col + row * wihi];

        delta_mu[col + row * wihi] =
            tmp * delta_mu_out[col + row * wihi] * inv_var_hat_sqrt;

        delta_var[col + row * wihi] =
            tmp * delta_var_out[col + row * wihi] * tmp * inv_var_hat;
    }
}

__global__ void batchnorm_bwd_delta_w_cuda(
    float const *var_w, float const *mu_a, float const *mu_ra,
    float const *var_ra, float const *delta_mu_out, float const *delta_var_out,
    float epsilon, int ni, int batch_size, float *delta_mu_w,
    float *delta_var_w)
/* Compute update quantities for the mean & variance of weights for
batch-normalization layer applied to full-connected layer.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < ni) {
        float sum_mu = 0;
        float sum_var = 0;
        for (int i = 0; i < batch_size; i++) {
            float inv_var_ra = 1.0f / (var_ra[col] + epsilon);
            float inv_var_ra_sqrt = sqrtf(inv_var_ra);

            float tmp = (mu_a[col + i * ni] - mu_ra[col]) * var_w[col];
            sum_mu += tmp * delta_mu_out[col + i * ni] * inv_var_ra_sqrt;
            sum_var += tmp * delta_var_out[col + i * ni] * tmp * inv_var_ra;
        }
        delta_mu_w[col] = sum_mu;
        delta_var_w[col] = sum_var;
    }
}

__global__ void batchnorm_bwd_delta_b_cuda(float const *var_b,
                                           float const *delta_mu_out,
                                           float const *delta_var_out,
                                           float epsilon, int ni,
                                           int batch_size, float *delta_mu_b,
                                           float *delta_var_b)
/* Compute update quantities for the mean & variance of biases for
batch-normalization layer applied to full-connected layer.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < ni) {
        float sum_mu = 0.0f;
        float sum_var = 0.0f;
        for (int i = 0; i < batch_size; i++) {
            float tmp = var_b[col];
            sum_mu += tmp * delta_mu_out[col + i * ni];
            sum_var += tmp * delta_var_out[col + i * ni] * tmp;
        }
        delta_mu_b[col] = sum_mu;
        delta_var_b[col] = sum_var;
    }
}

__global__ void batchnorm2d_bwd_delta_w_cuda(
    float const *var_w, float const *mu_a, float const *mu_ra,
    float const *var_ra, float const *delta_mu_out, float const *delta_var_out,
    float epsilon, int wihi, int fi, int m, float *delta_mu_w,
    float *delta_var_w)
/* Compute update quantities for the mean & variance of weights for
batch-normalization layer applied to convolutional layer.
*/
// TODO: remove the duplicates
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < wihi && row < m)  // k = wihi, m = fi*B
    {
        float inv_var_ra = 1.0f / (var_ra[row % fi] + epsilon);
        float inv_var_ra_sqrt = sqrtf(inv_var_ra);
        float tmp =
            (mu_a[col + row * wihi] - mu_ra[row % fi]) * var_w[row % fi];

        delta_mu_w[col + row * wihi] =
            tmp * delta_mu_out[col + row * wihi] * inv_var_ra_sqrt;
        delta_var_w[col + row * wihi] =
            tmp * delta_var_out[col + row * wihi] * tmp * inv_var_ra;
    }
}

__global__ void batchnorm2d_bwd_delta_b_cuda(float const *var_b,
                                             float const *delta_mu_out,
                                             float const *delta_var_out,
                                             float epsilon, int wihi, int fi,
                                             int m, float *delta_mu_b,
                                             float *delta_var_b)
/* Compute update quantities for the mean & variance of biases for
batch-normalization layer applied to convolutional layer.
*/
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < wihi && row < m)  // k = wihi, m = fi*B
    {
        float tmp = var_b[row % fi];

        delta_mu_b[col + row * wihi] = tmp * delta_mu_out[col + row * wihi];
        delta_var_b[col + row * wihi] =
            tmp * delta_var_out[col + row * wihi] * tmp;
    }
}

////////////////////////////////////////////////////////////////////////////////
//// Batch Norm
////////////////////////////////////////////////////////////////////////////////
BatchNorm2dCuda::BatchNorm2dCuda(int num_features, float eps, float momentum,
                                 bool bias, float gain_weight, float gain_bias,
                                 int device_idx)
    : num_features(num_features),
      epsilon(eps),
      momentum(momentum),
      gain_w(gain_weight),
      gain_b(gain_bias)
/*
 */
{
    this->bias = bias;
    this->device_idx = device_idx;
    this->lowrank_norm = cutagi_lowrank_norm_enabled();
    this->init_weight_bias();
    this->allocate_running_mean_var();
    if (this->training) {
        this->allocate_param_delta();
    }
}

BatchNorm2dCuda::~BatchNorm2dCuda()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaFree(d_mu_ra);
    cudaFree(d_var_ra);
}

std::string BatchNorm2dCuda::get_layer_info() const
/*
 */
{
    return "BatchNorm2d()";
}

std::string BatchNorm2dCuda::get_layer_name() const
/*
 */
{
    return "BatchNorm2dCuda";
}

LayerType BatchNorm2dCuda::get_layer_type() const
/*
 */
{
    return LayerType::Norm;
}

void BatchNorm2dCuda::init_weight_bias()
/*
 */
{
    this->num_weights = this->num_features;
    this->num_biases = this->bias ? this->num_features : 0;
    std::tie(this->mu_w, this->var_w, this->mu_b, this->var_b) =
        init_weight_bias_norm("", this->gain_w, this->gain_b,
                              this->num_features, this->num_features,
                              this->num_weights, this->num_biases);

    this->allocate_param_memory();
    this->params_to_device();
}

void BatchNorm2dCuda::deallocate_running_mean_var() {
    cudaSetDevice(this->device_idx);
    cudaFree(this->d_mu_ra);
    cudaFree(this->d_var_ra);
    cudaFree(this->d_mu_norm_batch);
    cudaFree(this->d_var_norm_batch);
    this->d_mu_ra = nullptr;
    this->d_var_ra = nullptr;
    this->d_mu_norm_batch = nullptr;
    this->d_var_norm_batch = nullptr;
}

void BatchNorm2dCuda::allocate_running_mean_var()
/*
 */
{
    cudaSetDevice(this->device_idx);
    this->mu_ra.resize(this->num_features, 0.0f);
    this->var_ra.resize(this->num_features, 1.0f);
    this->mu_norm_batch.resize(this->num_features, 0.0f);
    this->var_norm_batch.resize(this->num_features, 0.0f);

    // Memory aligment
    unsigned int size_num_features =
        ((this->num_features + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;

    cudaMalloc(&this->d_mu_ra, size_num_features * sizeof(float));
    cudaMalloc(&this->d_var_ra, size_num_features * sizeof(float));
    cudaMalloc(&this->d_mu_norm_batch, size_num_features * sizeof(float));
    cudaMalloc(&this->d_var_norm_batch, size_num_features * sizeof(float));

    CHECK_LAST_CUDA_ERROR();
    this->running_mean_var_to_device();
}

void BatchNorm2dCuda::running_mean_var_to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_mu_ra, this->mu_ra.data(),
               this->mu_ra.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_ra, this->var_ra.data(),
               this->var_ra.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_mu_norm_batch, this->mu_norm_batch.data(),
               this->mu_norm_batch.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_norm_batch, this->var_norm_batch.data(),
               this->var_norm_batch.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    CHECK_LAST_CUDA_ERROR();
}

void BatchNorm2dCuda::running_mean_var_to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->mu_ra.data(), this->d_mu_ra,
               this->mu_ra.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_ra.data(), this->d_var_ra,
               this->var_ra.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(this->mu_norm_batch.data(), this->d_mu_norm_batch,
               this->mu_norm_batch.size() * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_norm_batch.data(), this->d_var_norm_batch,
               this->var_norm_batch.size() * sizeof(float),
               cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

void BatchNorm2dCuda::forward(BaseHiddenStates &input_states,
                              BaseHiddenStates &output_states,
                              BaseTempStates &temp_states)
/*
 */
{
    // New poitner will point to the same memory location when casting
    HiddenStateCuda *cu_input_states =
        dynamic_cast<HiddenStateCuda *>(&input_states);
    HiddenStateCuda *cu_output_states =
        dynamic_cast<HiddenStateCuda *>(&output_states);
    TempStateCuda *cu_temp_states = dynamic_cast<TempStateCuda *>(&temp_states);

    int batch_size = input_states.block_size;
    int seq_len = input_states.seq_len;
    int effective_batch = batch_size * seq_len;
    this->set_cap_factor_udapte(effective_batch);
    int num_threads = this->num_cuda_threads;
    dim3 block_dim(num_threads, num_threads);

    if (this->input_size == 0 || this->output_size == 0) {
        this->input_size = input_states.actual_size;
        this->output_size = input_states.actual_size;
    }
    float _momentum = this->momentum;

    // if (this->first_batch) {
    //     if (this->training) {
    //         _momentum = 0.0f;
    //     }
    //     this->first_batch = false;
    // }

    // Assign output dimensions
    output_states.width = this->out_width;
    output_states.height = this->out_height;
    output_states.depth = this->out_channels;
    output_states.block_size = batch_size;
    output_states.actual_size = this->output_size;
    output_states.seq_len = seq_len;

    auto d_mu_target = this->training ? this->d_mu_norm_batch : this->d_mu_ra;
    auto d_var_target =
        this->training ? this->d_var_norm_batch : this->d_var_ra;

    if (this->num_features != this->in_channels) {
        unsigned int grid_size_ra =
            (this->input_size + num_threads - 1) / num_threads;

        if (this->training) {
            batchnorm_stat_mean_var_cuda<<<grid_size_ra, num_threads>>>(
                cu_input_states->d_mu_a, cu_input_states->d_var_a,
                this->input_size, effective_batch, this->d_mu_norm_batch,
                cu_temp_states->d_tmp_2);

            batchnorm_sample_var_cuda<<<grid_size_ra, num_threads>>>(
                cu_input_states->d_mu_a, this->d_mu_norm_batch,
                cu_temp_states->d_tmp_2, this->input_size, effective_batch,
                this->d_var_norm_batch);

            if (this->training) {
                running_mean_var_cuda<<<grid_size_ra, num_threads>>>(
                    this->d_mu_norm_batch, this->d_var_norm_batch, _momentum,
                    this->input_size, this->d_mu_ra, this->d_var_ra);
            }
        }
        unsigned int grid_col =
            (this->input_size + num_threads - 1) / num_threads;
        unsigned int grid_row =
            (effective_batch + num_threads - 1) / num_threads;
        dim3 grid_size(grid_col, grid_row);

        batchnorm_fwd_mean_var_cuda<<<grid_size, block_dim>>>(
            this->d_mu_w, this->d_var_w, this->d_mu_b, this->d_var_b,
            cu_input_states->d_mu_a, cu_input_states->d_var_a, d_mu_target,
            d_var_target, this->bias, this->epsilon, this->input_size,
            effective_batch, cu_output_states->d_mu_a,
            cu_output_states->d_var_a);
    } else {
        int wihi = this->in_height * this->in_width;
        unsigned int grid_size_ra =
            (this->in_channels + num_threads - 1) / num_threads;

        // Local pointer for swapping. Leverage the existing and
        // not-yet-used memory block defined in GPU device to reduce the
        // memory allocation
        float *buf_mu_out = cu_output_states->d_mu_a;
        float *buf_var_out = cu_output_states->d_var_a;
        float *buf_mu_in = cu_temp_states->d_tmp_1;
        float *buf_var_in = cu_temp_states->d_tmp_2;
        if (this->training) {
            // Calculate  sum_val = \sum (samples)
            batchnorm2d_fwd_dual_sum_reduction(
                cu_input_states->d_mu_a, cu_input_states->d_var_a,
                effective_batch, wihi, this->in_channels, buf_mu_in, buf_var_in,
                buf_mu_out, buf_var_out, this->d_mu_norm_batch,
                this->d_var_norm_batch);

            // Calculate mean, mu_val = sum_val / (wihi * batch_size)
            float scale = wihi * effective_batch;
            batchnorm2d_sample_mu_post_processing<<<grid_size_ra,
                                                    num_threads>>>(
                this->d_mu_norm_batch, this->in_channels, scale,
                this->d_mu_norm_batch);

            // Calculate variance, stat_var = (sample - mu)^2
            batchnorm2d_fwd_sum_reduction(
                cu_input_states->d_mu_a, this->d_mu_norm_batch, effective_batch,
                wihi, this->in_channels, buf_mu_in, buf_mu_out,
                cu_temp_states->d_tmp_2);

            // Statistical sample variance, var = (sum_val + stat var) / (wihi *
            // batch_size)
            // scale = scale - 1.0f;
            batchnorm2d_sample_var_post_processing<<<grid_size_ra,
                                                     num_threads>>>(
                this->d_var_norm_batch, cu_temp_states->d_tmp_2,
                this->in_channels, scale, this->d_var_norm_batch);

            running_mean_var_cuda<<<grid_size_ra, num_threads>>>(
                this->d_mu_norm_batch, this->d_var_norm_batch, _momentum,
                this->in_channels, this->d_mu_ra, this->d_var_ra);
        }

        int fi_batch = this->in_channels * effective_batch;
        constexpr unsigned int BN_T = 256;
        dim3 grid_size(fi_batch, (wihi + BN_T - 1) / BN_T);
        dim3 block_1d(BN_T, 1);

        batchnorm2d_fwd_mean_var_cuda<<<grid_size, block_1d>>>(
            this->d_mu_w, this->d_var_w, this->d_mu_b, this->d_var_b,
            cu_input_states->d_mu_a, cu_input_states->d_var_a, d_mu_target,
            d_var_target, this->bias, this->epsilon, wihi, this->in_channels,
            fi_batch, cu_output_states->d_mu_a, cu_output_states->d_var_a);
    }

    // Update backward state for inferring parameters
    if (this->training) {
        this->store_states_for_training_cuda(*cu_input_states,
                                             *cu_output_states);
    }
}

namespace {
constexpr int CF_BN_MAX_CH = 2;
constexpr int CF_BN_PARTS = 32;

struct CfBnChannels {
    const float *mu_out[CF_BN_MAX_CH];
    const float *var_out[CF_BN_MAX_CH];
    float *mu_in[CF_BN_MAX_CH];
    float *var_in[CF_BN_MAX_CH];
    int n_mu, n_var;
};

struct CfBnParamOut {
    float *mu_w[CF_BN_MAX_CH];
    float *var_w[CF_BN_MAX_CH];
    float *mu_b[CF_BN_MAX_CH];
    float *var_b[CF_BN_MAX_CH];
};

// Fast 2D-grid BN2d state backward: grid.y = b * fi + f, grid.x covers wihi (ZERO 64-bit div!)
__global__ void cf_bn2d_state_cuda(CfBnChannels ch, const float *__restrict__ mu_w,
                                   const float *__restrict__ jcb,
                                   const float *__restrict__ var_hat,
                                   const float *__restrict__ mu_a,
                                   const float *__restrict__ mu_hat,
                                   const float *__restrict__ rank2_stats,
                                   float epsilon, int wihi, int fi) {
    int row = blockIdx.x;  // b * fi + f
    int pos = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pos >= wihi) return;
    int f = row % fi;
    size_t idx = static_cast<size_t>(row) * wihi + pos;

    float inv = 1.0f / (var_hat[f] + epsilon);
    float t = mu_w[f] * jcb[idx];
    float a = t * sqrtf(inv);
    float a2 = t * t * inv;

    if (rank2_stats != nullptr) {
        float x = mu_a[idx] - mu_hat[f];
        for (int c = 0; c < ch.n_mu; c++) {
            float md = rank2_stats[c * fi + f];
            float mxd = rank2_stats[(CF_BN_MAX_CH + c) * fi + f];
            ch.mu_in[c][idx] = a * (ch.mu_out[c][idx] - md - x * mxd);
        }
    } else {
        for (int c = 0; c < ch.n_mu; c++) {
            ch.mu_in[c][idx] = a * ch.mu_out[c][idx];
        }
    }
    for (int c = 0; c < ch.n_var; c++) {
        ch.var_in[c][idx] = a2 * ch.var_out[c][idx];
    }
}

__global__ void cf_bn2d_param_partial_cuda(CfBnChannels ch,
                                           const float *__restrict__ mu_a,
                                           const float *__restrict__ mu_hat,
                                           int wihi, int fi, int batch,
                                           float *__restrict__ partial) {
    __shared__ float smem[4 * CF_BN_MAX_CH][32];
    int f = blockIdx.y;
    int p = blockIdx.x;
    size_t n_f = static_cast<size_t>(batch) * wihi;
    size_t per_part = (n_f + gridDim.x - 1) / gridDim.x;
    size_t start = p * per_part;
    size_t end = min(start + per_part, n_f);

    float acc[4 * CF_BN_MAX_CH];
#pragma unroll
    for (int i = 0; i < 4 * CF_BN_MAX_CH; i++) acc[i] = 0.0f;

    float m_hat = mu_hat[f];
    for (size_t e = start + threadIdx.x; e < end; e += blockDim.x) {
        size_t b = e / wihi;
        size_t pos = e - b * wihi;
        size_t idx = (b * fi + f) * wihi + pos;
        float x = mu_a[idx] - m_hat;
#pragma unroll
        for (int c = 0; c < CF_BN_MAX_CH; c++) {
            if (c < ch.n_mu) {
                float d = ch.mu_out[c][idx];
                acc[c] += x * d;
                acc[CF_BN_MAX_CH + c] += d;
            }
            if (c < ch.n_var) {
                float d = ch.var_out[c][idx];
                acc[2 * CF_BN_MAX_CH + c] += x * x * d;
                acc[3 * CF_BN_MAX_CH + c] += d;
            }
        }
    }

    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int n_warps = blockDim.x / 32;
#pragma unroll
    for (int i = 0; i < 4 * CF_BN_MAX_CH; i++) {
        float v = acc[i];
        for (int o = 16; o > 0; o >>= 1)
            v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) smem[i][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < 4 * CF_BN_MAX_CH) {
        float v = 0.0f;
        for (int w = 0; w < n_warps; w++) v += smem[threadIdx.x][w];
        partial[(static_cast<size_t>(f) * gridDim.x + p) * 4 * CF_BN_MAX_CH +
                threadIdx.x] = v;
    }
}

__global__ void cf_bn2d_param_final_cuda(
    CfBnChannels ch, CfBnParamOut out, const float *__restrict__ var_w,
    const float *__restrict__ var_b, const float *__restrict__ var_hat,
    float epsilon, int fi, int parts, bool bias, bool do_param_update,
    size_t m_count, const float *__restrict__ partial,
    float *__restrict__ rank2_stats) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= fi) return;
    float inv = 1.0f / (var_hat[f] + epsilon);
    float inv_sqrt = sqrtf(inv);
    float s[4 * CF_BN_MAX_CH];
    for (int i = 0; i < 4 * CF_BN_MAX_CH; i++) s[i] = 0.0f;
    for (int p = 0; p < parts; p++) {
        const float *row =
            partial + (static_cast<size_t>(f) * parts + p) * 4 * CF_BN_MAX_CH;
        for (int i = 0; i < 4 * CF_BN_MAX_CH; i++) s[i] += row[i];
    }
    if (rank2_stats != nullptr && m_count > 0) {
        float inv_m = 1.0f / static_cast<float>(m_count);
        for (int c = 0; c < ch.n_mu; c++) {
            rank2_stats[c * fi + f] = s[CF_BN_MAX_CH + c] * inv_m;
            rank2_stats[(CF_BN_MAX_CH + c) * fi + f] = s[c] * inv * inv_m;
        }
    }
    if (!do_param_update) return;
    float vw = var_w[f];
    if (ch.n_mu > 0 && out.mu_w[0] != nullptr) {
        out.mu_w[0][f] = vw * s[0] * inv_sqrt;
        if (bias && out.mu_b[0] != nullptr) out.mu_b[0][f] = var_b[f] * s[CF_BN_MAX_CH];
    }
    for (int c = 0; c < ch.n_var; c++) {
        if (out.var_w[c] != nullptr) {
            out.var_w[c][f] = vw * vw * s[2 * CF_BN_MAX_CH + c] * inv;
        }
        if (bias && out.var_b[c] != nullptr) {
            float vb = var_b[f];
            out.var_b[c][f] = vb * vb * s[3 * CF_BN_MAX_CH + c];
        }
    }
}

__global__ void cf_bn2d_movable_var_cuda(
    const float *__restrict__ mu_w, const float *__restrict__ var_w,
    const float *__restrict__ var_b, const float *__restrict__ mu_a,
    const float *__restrict__ nu_a, const float *__restrict__ mu_hat,
    const float *__restrict__ var_hat, float epsilon, bool bias, int wihi,
    int fi, float *__restrict__ nu_z) {
    int row = blockIdx.x;  // b * fi + f
    int pos = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pos >= wihi) return;
    int f = row % fi;
    size_t idx = static_cast<size_t>(row) * wihi + pos;
    float inv = 1.0f / (var_hat[f] + epsilon);
    float x = mu_a[idx] - mu_hat[f];
    float m = mu_w[f];
    float v = (m * m * nu_a[idx] + var_w[f] * x * x) * inv;
    nu_z[idx] = bias ? v + var_b[f] : v;
}

// Exact Rank-2 BatchNorm1d backward (matches forward 1/(B-1) variance denominator)
__global__ void batchnorm1d_bwd_delta_z_rank2_cuda(
    const float *__restrict__ mu_w, const float *__restrict__ jcb,
    const float *__restrict__ mu_a, const float *__restrict__ mu_hat,
    const float *__restrict__ var_hat, const float *__restrict__ delta_mu_out,
    const float *__restrict__ delta_var_out, float epsilon, int ni,
    int batch_size, float *__restrict__ delta_mu,
    float *__restrict__ delta_var) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ni) return;
    double v = static_cast<double>(var_hat[col]) + static_cast<double>(epsilon);
    double inv_v = 1.0 / v;
    double inv_sqrt_v = sqrt(inv_v);
    double mh = static_cast<double>(mu_hat[col]);
    double mw = static_cast<double>(mu_w[col]);

    double sum_d = 0.0, sum_xd = 0.0;
    for (int b = 0; b < batch_size; b++) {
        size_t idx = static_cast<size_t>(b) * ni + col;
        double d = static_cast<double>(delta_mu_out[idx]);
        double x = static_cast<double>(mu_a[idx]) - mh;
        sum_d += d;
        sum_xd += x * d;
    }
    double d_bar = sum_d / static_cast<double>(batch_size);
    double denom_var = (batch_size > 1) ? static_cast<double>(batch_size - 1) : 1.0;
    double g_bar = sum_xd / (denom_var * v);

    for (int b = 0; b < batch_size; b++) {
        size_t idx = static_cast<size_t>(b) * ni + col;
        double x = static_cast<double>(mu_a[idx]) - mh;
        double a = mw * static_cast<double>(jcb[idx]) * inv_sqrt_v;
        delta_mu[idx] = static_cast<float>(
            a * (static_cast<double>(delta_mu_out[idx]) - d_bar - x * g_bar));
        delta_var[idx] = static_cast<float>(a * a * delta_var_out[idx]);
    }
}

float *cf_bn_partial = nullptr;
size_t cf_bn_partial_cap = 0;
float *cf_bn_rank2 = nullptr;
size_t cf_bn_rank2_cap = 0;
}  // namespace

void BatchNorm2dCuda::capfree_backward_2d(DeltaStateCuda &input_delta_states,
                                          DeltaStateCuda &output_delta_states,
                                          bool state_update) {
    auto &in = input_delta_states;
    auto &out = output_delta_states;
    int n_mu = in.cf_n_mu, n_var = in.cf_n_var;
    if (n_mu > 2 || n_var > 2) {
        LOG(LogLevel::ERROR, "BatchNorm2dCuda: too many delta channels.");
    }
    if (state_update) out.cf_set_channels(n_mu, n_var);

    auto *bwd = dynamic_cast<BackwardStateCuda *>(this->bwd_states.get());
    int batch = in.block_size * in.seq_len;
    int wihi = static_cast<int>(this->in_width * this->in_height);
    int fi = static_cast<int>(this->in_channels);

    CfBnChannels ch{};
    ch.n_mu = n_mu;
    ch.n_var = n_var;
    for (int c = 0; c < n_mu; c++) {
        ch.mu_out[c] = in.cf_mu(c);
        if (state_update) ch.mu_in[c] = out.cf_mu(c);
    }
    for (int c = 0; c < n_var; c++) {
        ch.var_out[c] = in.cf_var(c);
        if (state_update) ch.var_in[c] = out.cf_var(c);
    }

    constexpr unsigned int THREADS = 256;
    bool rank2_on = this->lowrank_norm && state_update && (n_mu > 0);
    float *rank2_ptr = nullptr;
    if (rank2_on) {
        size_t n_r2 = static_cast<size_t>(fi) * 2 * CF_BN_MAX_CH;
        if (n_r2 > cf_bn_rank2_cap) {
            cudaFree(cf_bn_rank2);
            cudaMalloc(&cf_bn_rank2, n_r2 * sizeof(float));
            cf_bn_rank2_cap = n_r2;
        }
        rank2_ptr = cf_bn_rank2;
    }

    if (this->param_update || rank2_on) {
        size_t n_partial =
            static_cast<size_t>(fi) * CF_BN_PARTS * 4 * CF_BN_MAX_CH;
        if (n_partial > cf_bn_partial_cap) {
            cudaFree(cf_bn_partial);
            cudaMalloc(&cf_bn_partial, n_partial * sizeof(float));
            cf_bn_partial_cap = n_partial;
        }
        dim3 grid(CF_BN_PARTS, fi);
        cf_bn2d_param_partial_cuda<<<grid, THREADS>>>(
            ch, bwd->d_mu_a, this->d_mu_norm_batch, wihi, fi, batch,
            cf_bn_partial);

        CfBnParamOut po{};
        if (this->param_update) {
            po.mu_w[0] = this->d_delta_mu_w;
            po.mu_b[0] = this->d_delta_mu_b;
            for (int c = 0; c < n_var; c++) {
                po.var_w[c] = (c == 0) ? this->d_delta_var_w : this->d_cf_floor_w;
                po.var_b[c] = (c == 0) ? this->d_delta_var_b : this->d_cf_floor_b;
            }
        }
        bool has_bias = this->bias && this->num_biases > 0;
        size_t m_count = static_cast<size_t>(batch) * static_cast<size_t>(wihi);
        cf_bn2d_param_final_cuda<<<(fi + 63) / 64, 64>>>(
            ch, po, this->d_var_w, this->d_var_b, this->d_var_norm_batch,
            this->epsilon, fi, CF_BN_PARTS, has_bias, this->param_update,
            m_count, cf_bn_partial, rank2_ptr);
    }

    if (state_update) {
        dim3 grid_st(batch * fi, (wihi + THREADS - 1) / THREADS);
        cf_bn2d_state_cuda<<<grid_st, THREADS>>>(
            ch, this->d_mu_w, bwd->d_jcb, this->d_var_norm_batch,
            bwd->d_mu_a, this->d_mu_norm_batch, rank2_ptr, this->epsilon,
            wihi, fi);
    }
}

void BatchNorm2dCuda::backward(BaseDeltaStates &input_delta_states,
                               BaseDeltaStates &output_delta_states,
                               BaseTempStates & /*temp_states*/,
                               bool state_udapte) {
    auto *cu_in = dynamic_cast<DeltaStateCuda *>(&input_delta_states);
    auto *cu_out = dynamic_cast<DeltaStateCuda *>(&output_delta_states);
    auto *cu_bwd = dynamic_cast<BackwardStateCuda *>(this->bwd_states.get());

    int batch_size = cu_in->block_size;
    int seq_len = cu_in->seq_len;
    int effective_batch = batch_size * seq_len;

    if (this->num_features == this->in_channels) {
        this->capfree_backward_2d(*cu_in, *cu_out, state_udapte);
        cu_out->seq_len = seq_len;
        return;
    }

    // 1D BatchNorm path (num_features != in_channels)
    int n_mu = cu_in->cf_n_mu, n_var = cu_in->cf_n_var;
    if (state_udapte) cu_out->cf_set_channels(n_mu, n_var);
    int n_passes = std::max(n_mu, n_var);
    int num_threads = this->num_cuda_threads;
    dim3 block_dim(num_threads, num_threads);

    for (int c = n_passes - 1; c >= 0; c--) {
        const float *in_mu = (c < n_mu) ? cu_in->cf_mu(c) : cu_in->d_delta_mu;
        const float *in_var = (c < n_var) ? cu_in->cf_var(c) : cu_in->d_delta_var;
        if (state_udapte) {
            float *out_mu = (c < n_mu) ? cu_out->cf_mu(c) : cu_out->d_delta_mu;
            float *out_var = (c < n_var) ? cu_out->cf_var(c) : cu_out->d_delta_var;
            if (this->lowrank_norm) {
                constexpr unsigned int T = 256;
                batchnorm1d_bwd_delta_z_rank2_cuda<<<(this->input_size + T - 1) / T, T>>>(
                    this->d_mu_w, cu_bwd->d_jcb, cu_bwd->d_mu_a,
                    this->d_mu_norm_batch, this->d_var_norm_batch, in_mu, in_var,
                    this->epsilon, static_cast<int>(this->input_size),
                    effective_batch, out_mu, out_var);
            } else {
                unsigned int grid_col = (this->input_size + num_threads - 1) / num_threads;
                unsigned int grid_row = (effective_batch + num_threads - 1) / num_threads;
                dim3 grid_size(grid_col, grid_row);
                batchnorm_bwd_delta_z_cuda<<<grid_size, block_dim>>>(
                    this->d_mu_w, cu_bwd->d_jcb, this->d_var_norm_batch, in_mu,
                    in_var, this->epsilon, static_cast<int>(this->input_size),
                    effective_batch, out_mu, out_var);
            }
            cu_out->seq_len = seq_len;
        }
        if (this->param_update) {
            unsigned int grid_size_w =
                (this->input_size + num_threads - 1) / num_threads;
            float *dw_mu = (c == 0) ? this->d_delta_mu_w : this->d_cf_mu_w;
            float *dw_var = (c == 0) ? this->d_delta_var_w : this->d_cf_floor_w;
            batchnorm_bwd_delta_w_cuda<<<grid_size_w, num_threads>>>(
                this->d_var_w, cu_bwd->d_mu_a, this->d_mu_norm_batch,
                this->d_var_norm_batch, in_mu, in_var, this->epsilon,
                static_cast<int>(this->input_size), effective_batch, dw_mu,
                dw_var);
            if (this->bias) {
                float *db_mu = (c == 0) ? this->d_delta_mu_b : this->d_cf_mu_b;
                float *db_var = (c == 0) ? this->d_delta_var_b : this->d_cf_floor_b;
                batchnorm_bwd_delta_b_cuda<<<grid_size_w, num_threads>>>(
                    this->d_var_b, in_mu, in_var, this->epsilon,
                    static_cast<int>(this->input_size), effective_batch, db_mu,
                    db_var);
            }
        }
    }
}

void BatchNorm2dCuda::forward_movable_var(BaseHiddenStates &input_states,
                                          BaseHiddenStates & /*output_states*/,
                                          BaseTempStates &temp_states,
                                          BaseHiddenStates &nu_in,
                                          BaseHiddenStates &nu_out) {
    if (this->num_features == this->in_channels && this->in_channels > 0) {
        auto *cu_in = dynamic_cast<HiddenStateCuda *>(&input_states);
        auto *cu_nu_in = dynamic_cast<HiddenStateCuda *>(&nu_in);
        auto *cu_nu_out = dynamic_cast<HiddenStateCuda *>(&nu_out);
        int batch = input_states.block_size * input_states.seq_len;
        int wihi = static_cast<int>(this->in_width * this->in_height);
        int fi = static_cast<int>(this->in_channels);
        constexpr unsigned int THREADS = 256;
        dim3 grid(batch * fi, (wihi + THREADS - 1) / THREADS);
        cf_bn2d_movable_var_cuda<<<grid, THREADS>>>(
            this->d_mu_w, this->d_var_w, this->d_var_b, cu_in->d_mu_a,
            cu_nu_in->d_var_a, this->d_mu_norm_batch, this->d_var_norm_batch,
            this->epsilon, this->bias && this->num_biases > 0, wihi, fi,
            cu_nu_out->d_var_a);
        return;
    }
    std::swap(this->d_mu_ra, this->d_mu_norm_batch);
    std::swap(this->d_var_ra, this->d_var_norm_batch);
    this->capfree_movable_var_by_forward(input_states, temp_states, nu_in,
                                         nu_out, false);
    std::swap(this->d_mu_ra, this->d_mu_norm_batch);
    std::swap(this->d_var_ra, this->d_var_norm_batch);
}

std::unique_ptr<BaseLayer> BatchNorm2dCuda::to_host()
/* Transfer to cpu version
 */
{
    std::unique_ptr<BaseLayer> host_layer = std::make_unique<BatchNorm2d>(
        this->num_features, this->epsilon, this->momentum, this->bias,
        this->gain_w, this->gain_b);

    host_layer->mu_w = this->mu_w;
    host_layer->var_w = this->var_w;
    host_layer->mu_b = this->mu_b;
    host_layer->var_b = this->var_b;

    return host_layer;
}

void BatchNorm2dCuda::save(std::ofstream &file)
/*
 */
{
    if (!file.is_open()) {
        LOG(LogLevel::ERROR, "Failed to open file for saving");
    }
    // Transfer data to host
    this->params_to_host();
    this->running_mean_var_to_host();

    // Save the name length and name
    auto layer_name = this->get_layer_info();
    size_t name_length = layer_name.length();
    file.write(reinterpret_cast<char *>(&name_length), sizeof(name_length));
    file.write(layer_name.c_str(), name_length);

    for (const auto &m_w : this->mu_w) {
        file.write(reinterpret_cast<const char *>(&m_w), sizeof(m_w));
    }
    for (const auto &v_w : this->var_w) {
        file.write(reinterpret_cast<const char *>(&v_w), sizeof(v_w));
    }
    for (const auto &m_b : this->mu_b) {
        file.write(reinterpret_cast<const char *>(&m_b), sizeof(m_b));
    }
    for (const auto &v_b : this->var_b) {
        file.write(reinterpret_cast<const char *>(&v_b), sizeof(v_b));
    }

    // Running average for nomalization
    for (const auto &m_ra : this->mu_ra) {
        file.write(reinterpret_cast<const char *>(&m_ra), sizeof(m_ra));
    }
    for (const auto &v_ra : this->var_ra) {
        file.write(reinterpret_cast<const char *>(&v_ra), sizeof(v_ra));
    }
}

void BatchNorm2dCuda::load(std::ifstream &file)
/*
 */
{
    if (!file.is_open()) {
        LOG(LogLevel::ERROR, "Failed to open file for loading");
    }
    // Load the name length and name
    auto layer_name = this->get_layer_info();
    std::string loaded_name;
    size_t name_length;
    file.read(reinterpret_cast<char *>(&name_length), sizeof(name_length));
    loaded_name.resize(name_length);
    file.read(&loaded_name[0], name_length);

    // Check layer name
    if (layer_name != loaded_name) {
        std::string message =
            ". Layer name are not match. Expected: " + layer_name +
            ", Found: " + loaded_name;
        LOG(LogLevel::ERROR, message);
    }

    for (auto &m_w : this->mu_w) {
        file.read(reinterpret_cast<char *>(&m_w), sizeof(m_w));
    }
    for (auto &v_w : this->var_w) {
        file.read(reinterpret_cast<char *>(&v_w), sizeof(v_w));
    }
    for (auto &m_b : this->mu_b) {
        file.read(reinterpret_cast<char *>(&m_b), sizeof(m_b));
    }
    for (auto &v_b : this->var_b) {
        file.read(reinterpret_cast<char *>(&v_b), sizeof(v_b));
    }

    // Running average for nomalization
    for (auto &m_ra : this->mu_ra) {
        file.read(reinterpret_cast<char *>(&m_ra), sizeof(m_ra));
    }
    for (auto &v_ra : this->var_ra) {
        file.read(reinterpret_cast<char *>(&v_ra), sizeof(v_ra));
    }

    this->num_weights = this->mu_w.size();
    this->num_biases = this->mu_b.size();
    if (this->training) {
        this->allocate_param_delta();
    }

    // It wont set momentum to zero for running average of norm's mean & var
    this->first_batch = false;

    // Transfer data to device
    this->params_to_device();
    this->running_mean_var_to_device();
}

std::tuple<std::vector<std::vector<float>>, std::vector<std::vector<float>>,
           std::vector<std::vector<float>>, std::vector<std::vector<float>>>
BatchNorm2dCuda::get_norm_mean_var() {
    this->running_mean_var_to_host();
    std::vector<std::vector<float>> mu_ras = {this->mu_ra};
    std::vector<std::vector<float>> var_ras = {this->var_ra};
    std::vector<std::vector<float>> mu_norms = {this->mu_norm_batch};
    std::vector<std::vector<float>> var_norms = {this->var_norm_batch};

    return std::make_tuple(mu_ras, var_ras, mu_norms, var_norms);
}

void BatchNorm2dCuda::to(int device_idx) { this->device_idx = device_idx; }

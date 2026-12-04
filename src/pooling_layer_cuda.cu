#include <cuda.h>
#include <cuda_runtime.h>

#include "../include/config.h"
#include "../include/conv2d_layer.h"
#include "../include/cuda_error_checking.cuh"
#include "../include/pooling_layer.h"
#include "../include/pooling_layer_cuda.cuh"

////////////////////////////////////////////////////////////////////////////////
// CUDA Kernels
////////////////////////////////////////////////////////////////////////////////
__global__ void avgpool2d_fwd_overlapped_mean_var_cuda(
    float const *mu_a, float const *var_a, int const *a_idx, int woho, int wihi,
    int ki, int k, int pad_idx, float *mu_z, float *var_z)
/*Compute product mean & variance WA for average pooling for the case where
there is the overlap when sliding kernel size.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum_mu_z = 0;
    float sum_var_z = 0;
    int a_idx_tmp = 0;
    int ki2 = ki * ki;
    if (col < k) {
        for (int i = 0; i < ki2; i++) {
            a_idx_tmp = a_idx[col % woho + woho * i];
            if (a_idx_tmp > -1) {
                a_idx_tmp += (col / woho) * wihi;
                // index in a_idx starts at 1
                sum_mu_z += mu_a[a_idx_tmp - 1];
                sum_var_z += var_a[a_idx_tmp - 1];
            }
        }
        mu_z[col] = sum_mu_z / ki2;
        var_z[col] = sum_var_z / (ki2 * ki2);
    }
}

__global__ void avgpool2d_fwd_mean_var_cuda(float const *mu_a,
                                            float const *var_a,
                                            int const *a_idx, int woho,
                                            int wihi, int ki, int k,
                                            float *mu_z, float *var_z)
/* Compute product mean & variance WA for average pooling for the case there
is no overlap when sliding kernel size.
*/
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum_mu_z = 0;
    float sum_var_z = 0;
    int a_idx_tmp = 0;
    int ki2 = ki * ki;
    if (col < k) {
        for (int i = 0; i < ki2; i++) {
            // index in a_idx starts at 1
            a_idx_tmp = a_idx[col % woho + woho * i] + (col / woho) * wihi - 1;
            sum_mu_z += mu_a[a_idx_tmp];
            sum_var_z += var_a[a_idx_tmp];
        }
        mu_z[col] = sum_mu_z / ki2;
        var_z[col] = sum_var_z / (ki2 * ki2);
    }
}

__global__ void avgpool2d_bwd_overlapped_delta_z_cuda(
    float const *jcb, float const *delta_mu_out, float const *delta_var_out,
    int const *z_ud_idx, int woho, int wihi, int ki, int n, int k, int pad_idx,
    float *delta_mu, float *delta_var)
/* Compute updated quantities for the mean and variance of hidden states for
 average pooling layer. Note that this case the kernel size overlap each other
 when scaning images.
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum_delta_mu = 0;
    float sum_delta_var = 0;
    int z_idx_tmp = 0;
    int ki2 = ki * ki;
    if (col < k) {
        for (int i = 0; i < n; i++) {
            z_idx_tmp = z_ud_idx[col % wihi + wihi * i];
            if (z_idx_tmp > -1) {
                z_idx_tmp += (col / wihi) * woho;
                sum_delta_mu += delta_mu_out[z_idx_tmp - 1];
                sum_delta_var += delta_var_out[z_idx_tmp - 1];
            }
        }
        delta_mu[col] = sum_delta_mu * jcb[col] / ki2;
        delta_var[col] = sum_delta_var * jcb[col] * jcb[col] / (ki2 * ki2);
    }
}

__global__ void avgpool2d_bwd_delta_z_cuda(float const *jcb,
                                           float const *delta_mu_out,
                                           float const *delta_var_out, int wo,
                                           int ki, int k, float *delta_mu,
                                           float *delta_var)
/* Compute updated quantities for the mean and variance of hidden states for
 average pooling layer.

 */
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int ki2 = ki * ki;
    int m = ki * wo;
    if (col < k && row < m)  // k = wihi * fi * B / (k*wo); m = k*wo
    {
        delta_mu[row + col * m] =
            delta_mu_out[row / ki + (col / ki) * wo] * jcb[row + col * m] / ki2;

        delta_var[row + col * m] = delta_var_out[row / ki + (col / ki) * wo] *
                                   jcb[row + col * m] * jcb[row + col * m] /
                                   (ki2 * ki2);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Avg. Pooling 2D
////////////////////////////////////////////////////////////////////////////////

AvgPool2dCuda::AvgPool2dCuda(size_t kernel_size, int stride, int padding,
                             int padding_type, int device_idx)
    : kernel_size(kernel_size),
      stride(stride),
      padding(padding),
      padding_type(padding_type) {
    this->device_idx = device_idx;
}

AvgPool2dCuda::~AvgPool2dCuda() {
    cudaFree(d_pool_idx);
    cudaFree(d_z_ud_idx);
}

std::string AvgPool2dCuda::get_layer_info() const {
    return "AvgPool2d(" + std::to_string(this->in_channels) + "," +
           std::to_string(this->out_channels) + "," +
           std::to_string(this->out_width) + "," +
           std::to_string(this->out_height) + "," +
           std::to_string(this->kernel_size) + ")";
}

std::string AvgPool2dCuda::get_layer_name() const { return "AvgPool2dCuda"; }

LayerType AvgPool2dCuda::get_layer_type() const { return LayerType::Pool2d; }

void AvgPool2dCuda::compute_input_output_size(const InitArgs &args)
/*
 */
{
    this->in_width = args.width;
    this->in_height = args.height;
    this->in_channels = args.depth;
    this->out_channels = args.depth;

    std::tie(this->out_width, this->out_height) =
        compute_downsample_img_size_v2(this->kernel_size, this->stride,
                                       this->in_width, this->in_height,
                                       this->padding, this->padding_type);

    this->input_size = this->in_width * this->in_width * this->in_channels;
    this->output_size = this->out_width * this->out_height * this->out_channels;
}

namespace {
constexpr unsigned int POOL_THREADS = 256;

__global__ void avgpool2d_fwd_direct_cuda(
    const float *__restrict__ mu_a, const float *__restrict__ var_a, int wi,
    int hi, int wo, int ho, int ki, int stride, int pad_tl,
    float *__restrict__ mu_z, float *__restrict__ var_z) {
    int row = blockIdx.x;
    int woho = wo * ho;
    int pos = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pos >= woho) return;

    int oh = pos / wo;
    int ow = pos - oh * wo;
    int h0 = oh * stride - pad_tl;
    int w0 = ow * stride - pad_tl;
    int h_start = max(h0, 0);
    int h_end = min(h0 + ki, hi);
    int w_start = max(w0, 0);
    int w_end = min(w0 + ki, wi);

    size_t in_base = static_cast<size_t>(row) * wi * hi;
    float s_mu = 0.0f, s_var = 0.0f;
    for (int ih = h_start; ih < h_end; ih++) {
        size_t r_off = in_base + static_cast<size_t>(ih) * wi;
        for (int iw = w_start; iw < w_end; iw++) {
            s_mu += mu_a[r_off + iw];
            s_var += var_a[r_off + iw];
        }
    }
    float inv_k2 = 1.0f / static_cast<float>(ki * ki);
    float inv_k4 = inv_k2 * inv_k2;
    size_t out_idx = static_cast<size_t>(row) * woho + pos;
    mu_z[out_idx] = s_mu * inv_k2;
    var_z[out_idx] = s_var * inv_k4;
}

__global__ void avgpool2d_bwd_direct_cuda(
    const float *__restrict__ jcb, const float *__restrict__ delta_mu_out,
    const float *__restrict__ delta_var_out, int wi, int hi, int wo, int ho,
    int ki, int stride, int pad_tl, float *__restrict__ delta_mu_in,
    float *__restrict__ delta_var_in) {
    int row = blockIdx.x;
    int wihi = wi * hi;
    int pos = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pos >= wihi) return;

    int ih = pos / wi;
    int iw = pos - ih * wi;
    int h_off = ih + pad_tl;
    int w_off = iw + pad_tl;
    int oh_min = (h_off - ki + 1 > 0) ? ((h_off - ki + stride) / stride) : 0;
    int oh_max = min(ho - 1, h_off / stride);
    int ow_min = (w_off - ki + 1 > 0) ? ((w_off - ki + stride) / stride) : 0;
    int ow_max = min(wo - 1, w_off / stride);

    size_t out_base = static_cast<size_t>(row) * wo * ho;
    size_t in_idx = static_cast<size_t>(row) * wihi + pos;
    float j = jcb[in_idx];
    float inv_k2 = 1.0f / static_cast<float>(ki * ki);
    float sc_mu = j * inv_k2;
    float sc_var = sc_mu * sc_mu;

    float smu = 0.0f, svar = 0.0f;
    for (int oh = oh_min; oh <= oh_max; oh++) {
        size_t o_row = out_base + static_cast<size_t>(oh) * wo;
        for (int ow = ow_min; ow <= ow_max; ow++) {
            size_t oidx = o_row + ow;
            smu += delta_mu_out[oidx];
            svar += delta_var_out[oidx];
        }
    }
    delta_mu_in[in_idx] = smu * sc_mu;
    delta_var_in[in_idx] = svar * sc_var;
}
}  // namespace

void AvgPool2dCuda::forward(BaseHiddenStates &input_states,
                            BaseHiddenStates &output_states,
                            BaseTempStates & /*temp_states*/) {
    HiddenStateCuda *cu_input_states =
        dynamic_cast<HiddenStateCuda *>(&input_states);
    HiddenStateCuda *cu_output_states =
        dynamic_cast<HiddenStateCuda *>(&output_states);

    int batch_size = input_states.block_size;
    int seq_len = input_states.seq_len;
    int effective_batch = batch_size * seq_len;

    cu_output_states->width = this->out_width;
    cu_output_states->height = this->out_height;
    cu_output_states->depth = this->out_channels;
    cu_output_states->block_size = batch_size;
    cu_output_states->seq_len = seq_len;
    cu_output_states->actual_size = this->output_size;

    int woho = static_cast<int>(this->out_width * this->out_height);
    int pad_tl =
        (this->padding > 0 && this->padding_type != 2) ? this->padding : 0;
    dim3 grid(effective_batch * static_cast<int>(this->in_channels),
              (woho + POOL_THREADS - 1) / POOL_THREADS);
    int eff_stride =
        (this->stride > 0) ? this->stride : static_cast<int>(this->kernel_size);
    avgpool2d_fwd_direct_cuda<<<grid, POOL_THREADS>>>(
        cu_input_states->d_mu_a, cu_input_states->d_var_a,
        static_cast<int>(this->in_width), static_cast<int>(this->in_height),
        static_cast<int>(this->out_width), static_cast<int>(this->out_height),
        static_cast<int>(this->kernel_size), eff_stride, pad_tl,
        cu_output_states->d_mu_a, cu_output_states->d_var_a);

    if (this->training) {
        this->store_states_for_training_cuda(*cu_input_states,
                                             *cu_output_states);
    }
}

void AvgPool2dCuda::backward(BaseDeltaStates &input_delta_states,
                             BaseDeltaStates &output_delta_states,
                             BaseTempStates & /*temp_states*/,
                             bool state_udapte) {
    if (!state_udapte) return;
    BackwardStateCuda *cu_next_bwd_states =
        dynamic_cast<BackwardStateCuda *>(this->bwd_states.get());
    DeltaStateCuda *cu_input_delta_states =
        dynamic_cast<DeltaStateCuda *>(&input_delta_states);
    DeltaStateCuda *cu_output_delta_states =
        dynamic_cast<DeltaStateCuda *>(&output_delta_states);

    int batch_size = input_delta_states.block_size;
    int seq_len = input_delta_states.seq_len;
    int effective_batch = batch_size * seq_len;
    int wihi = static_cast<int>(this->in_width * this->in_height);
    int pad_tl =
        (this->padding > 0 && this->padding_type != 2) ? this->padding : 0;

    dim3 grid(effective_batch * static_cast<int>(this->in_channels),
              (wihi + POOL_THREADS - 1) / POOL_THREADS);
    int eff_stride =
        (this->stride > 0) ? this->stride : static_cast<int>(this->kernel_size);
    avgpool2d_bwd_direct_cuda<<<grid, POOL_THREADS>>>(
        cu_next_bwd_states->d_jcb, cu_input_delta_states->d_delta_mu,
        cu_input_delta_states->d_delta_var, static_cast<int>(this->in_width),
        static_cast<int>(this->in_height), static_cast<int>(this->out_width),
        static_cast<int>(this->out_height), static_cast<int>(this->kernel_size),
        eff_stride, pad_tl, cu_output_delta_states->d_delta_mu,
        cu_output_delta_states->d_delta_var);
}

void AvgPool2dCuda::lazy_index_init()
/*
 */
{
    if (this->kernel_size == this->stride ||
        this->kernel_size == this->in_width) {
        this->overlap = false;
    }

    int pad_idx_in = -1;
    int pad_idx_out = -1;

    auto idx = get_pool_index(this->kernel_size, this->stride, this->in_width,
                              this->in_height, this->out_width,
                              this->out_height, this->padding,
                              this->padding_type, pad_idx_in, pad_idx_out);

    this->pool_idx = idx.pool_idx;
    this->z_ud_idx = idx.z_ud_idx;
    this->row_zw = idx.w;
    this->col_z_ud = idx.h;

    // Allocate memory for indices and send them to cuda device
    this->allocate_avgpool2d_index();
    this->avgpool2d_index_to_device();
}

void AvgPool2dCuda::allocate_avgpool2d_index()
/*
 */
{
    cudaSetDevice(this->device_idx);
    // Memory aligment
    unsigned int size_pool_idx =
        ((this->pool_idx.size() + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;
    unsigned int size_z_ud_idx =
        ((this->z_ud_idx.size() + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;

    cudaMalloc(&this->d_pool_idx, size_pool_idx * sizeof(int));
    cudaMalloc(&this->d_z_ud_idx, size_z_ud_idx * sizeof(int));
    CHECK_LAST_CUDA_ERROR();
}

void AvgPool2dCuda::avgpool2d_index_to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_pool_idx, this->pool_idx.data(),
               this->pool_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_z_ud_idx, this->z_ud_idx.data(),
               this->z_ud_idx.size() * sizeof(int), cudaMemcpyHostToDevice);

    cudaError_t error = cudaGetLastError();
    CHECK_LAST_CUDA_ERROR();
}

void AvgPool2dCuda::preinit_layer() {
    if (this->pool_idx.size() == 0) {
        this->lazy_index_init();
    }
}

void AvgPool2dCuda::to(int device_idx_) { this->device_idx = device_idx_; }

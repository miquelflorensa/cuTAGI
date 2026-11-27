#include <cstring>
#include <map>
#include "../include/config.h"
#include "../include/cuda_error_checking.cuh"
#include "../include/custom_logger.h"
#include "../include/data_struct_cuda.cuh"

////////////////////////////////////////////////////////////////////////////////
// Hidden States
////////////////////////////////////////////////////////////////////////////////
HiddenStateCuda::HiddenStateCuda(size_t size, size_t block_size, int device_idx)
    : BaseHiddenStates(size, block_size, device_idx)
/*
 */
{
    cudaSetDevice(this->device_idx);
    this->allocate_memory();
}

HiddenStateCuda::HiddenStateCuda() : BaseHiddenStates() {}

HiddenStateCuda::~HiddenStateCuda()
/*
Free GPU memory using cudaFree
*/
{
    this->deallocate_memory();
}
void HiddenStateCuda::deallocate_memory() {
    cudaSetDevice(this->device_idx);
    cudaFree(this->d_mu_a);
    cudaFree(this->d_var_a);
    cudaFree(this->d_jcb);

    // Reset pointers to nullptr to avoid dangling pointers
    this->d_mu_a = nullptr;
    this->d_var_a = nullptr;
    this->d_jcb = nullptr;
}

namespace {
__global__ void fill_ones_cuda(float *dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 1.0f;
}

float *g_pinned_in = nullptr;
size_t g_pinned_in_cap = 0;
float *get_pinned_in(size_t n) {
    if (n > g_pinned_in_cap) {
        if (g_pinned_in != nullptr) cudaFreeHost(g_pinned_in);
        g_pinned_in = nullptr;
        if (cudaHostAlloc((void **)&g_pinned_in, n * sizeof(float),
                          cudaHostAllocDefault) == cudaSuccess) {
            g_pinned_in_cap = n;
        } else {
            g_pinned_in_cap = 0;
        }
    }
    return g_pinned_in;
}
}  // namespace

void HiddenStateCuda::set_input_x_ptr(const float *mu_x, const float *var_x,
                                      size_t data_size, size_t block_size,
                                      size_t seq_len) {
    cudaSetDevice(this->device_idx);
    assert(data_size <= this->size);
    this->actual_size = data_size / (block_size * seq_len);
    this->block_size = block_size;
    this->seq_len = seq_len;

    size_t bytes = data_size * sizeof(float);
    float *pin = get_pinned_in(data_size);
    if (pin != nullptr) {
        std::memcpy(pin, mu_x, bytes);
        cudaMemcpyAsync(this->d_mu_a, pin, bytes, cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(this->d_mu_a, mu_x, bytes, cudaMemcpyHostToDevice);
    }

    if (var_x != nullptr) {
        if (pin != nullptr) {
            cudaStreamSynchronize(0);
            std::memcpy(pin, var_x, bytes);
            cudaMemcpyAsync(this->d_var_a, pin, bytes, cudaMemcpyHostToDevice);
        } else {
            cudaMemcpy(this->d_var_a, var_x, bytes, cudaMemcpyHostToDevice);
        }
    } else {
        cudaMemsetAsync(this->d_var_a, 0, bytes);
    }

    constexpr unsigned int T = 256;
    unsigned int blocks = static_cast<unsigned int>((data_size + T - 1) / T);
    if (blocks > 0) fill_ones_cuda<<<blocks, T>>>(this->d_jcb, data_size);
    if (pin != nullptr) cudaStreamSynchronize(0);
    CHECK_LAST_CUDA_ERROR();
}

void HiddenStateCuda::set_input_x(const std::vector<float> &mu_x,
                                  const std::vector<float> &var_x,
                                  const size_t block_size, const size_t seq_len) {
    size_t data_size = mu_x.size();
    const float *var_ptr = (var_x.size() == data_size) ? var_x.data() : nullptr;
    this->set_input_x_ptr(mu_x.data(), var_ptr, data_size, block_size, seq_len);
}

void HiddenStateCuda::allocate_memory() {
    cudaSetDevice(this->device_idx);
    // Check if already allocated, and deallocate if necessary
    if (this->d_mu_a != nullptr || this->d_var_a != nullptr ||
        this->d_jcb != nullptr) {
        this->deallocate_memory();
    }
    // Allocate memory on the GPU using cudaMalloc
    CHECK_CUDA_ERROR(cudaMalloc((void **)&this->d_mu_a, size * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc((void **)&this->d_var_a, size * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc((void **)&this->d_jcb, size * sizeof(float)));

    // TODO: Jacobian needs to be intialized at 1.0. Zeros to mu_a and var_a?
    cudaMemcpy(this->d_jcb, this->jcb.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
};

void HiddenStateCuda::to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_mu_a, this->mu_a.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_a, this->var_a.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_jcb, this->jcb.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);

    CHECK_LAST_CUDA_ERROR();
}

void HiddenStateCuda::chunks_to_device(const size_t chunk_size)
/*
 */
{
    cudaSetDevice(this->device_idx);
    assert(chunk_size <= this->size);

    cudaMemcpy(this->d_mu_a, this->mu_a.data(), chunk_size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_a, this->var_a.data(), chunk_size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_jcb, this->jcb.data(), chunk_size * sizeof(float),
               cudaMemcpyHostToDevice);
}

void HiddenStateCuda::to_host() { this->to_host(this->mu_a.size()); }

void HiddenStateCuda::to_host(size_t num_data)
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->mu_a.data(), this->d_mu_a, num_data * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_a.data(), this->d_var_a, num_data * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb.data(), this->d_jcb, num_data * sizeof(float),
               cudaMemcpyDeviceToHost);
    this->host_stale = false;
}

void HiddenStateCuda::sync_to_host() {
    if (this->host_stale) {
        this->to_host(this->block_size * this->seq_len * this->actual_size);
    }
}

void HiddenStateCuda::to_host(float *mu_a_dst, float *var_a_dst,
                              size_t num_data) const
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(mu_a_dst, this->d_mu_a, num_data * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(var_a_dst, this->d_var_a, num_data * sizeof(float),
               cudaMemcpyDeviceToHost);
}

void HiddenStateCuda::set_size(size_t new_size, size_t new_block_size)
/*
 */
{
    // NOTE: hidden state is used as buffer, so we only care the max size of
    // hidden states in the total network in order to store the data. We only
    // reallocate the pointer if the new size is greater than the current size.
    if (new_size > this->size) {
        cudaDeviceSynchronize();

        this->size = new_size;
        this->mu_a.resize(this->size, 0.0f);
        this->var_a.resize(this->size, 0.0f);
        this->jcb.resize(this->size, 1.0f);

        this->deallocate_memory();
        this->allocate_memory();
    }
    // The actual size and block size need to be updated because these sizes
    // will be required between layers during forward pass
    this->block_size = new_block_size;
    this->actual_size = new_size / new_block_size;
}

void HiddenStateCuda::swap(BaseHiddenStates &other) {
    HiddenStateCuda *cu_other = dynamic_cast<HiddenStateCuda *>(&other);
    if (this->device_idx != cu_other->device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch.");
    }
    if (cu_other) {
        BaseHiddenStates::swap(other);
        std::swap(this->d_mu_a, cu_other->d_mu_a);
        std::swap(this->d_var_a, cu_other->d_var_a);
        std::swap(this->d_jcb, cu_other->d_jcb);
    } else {
        LOG(LogLevel::ERROR, "Swap input invalid.");
    }
}

void HiddenStateCuda::copy_from(const BaseHiddenStates &source, int num_data)
/*
 */
{
    cudaSetDevice(this->device_idx);
    if (num_data == -1) {
        num_data = std::min(this->size, source.size);
    }

    const HiddenStateCuda *cu_source =
        dynamic_cast<const HiddenStateCuda *>(&source);

    if (!cu_source) {
        LOG(LogLevel::ERROR, "Invalid source.");
    }

    if (this->device_idx != cu_source->device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch.");
    }

    cudaMemcpy(this->d_mu_a, cu_source->d_mu_a, num_data * sizeof(float),
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(this->d_var_a, cu_source->d_var_a, num_data * sizeof(float),
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(this->d_jcb, cu_source->d_jcb, num_data * sizeof(float),
               cudaMemcpyDeviceToDevice);

    CHECK_LAST_CUDA_ERROR();

    this->block_size = source.block_size;
    this->actual_size = source.actual_size;
    this->width = source.width;
    this->height = source.height;
    this->depth = source.depth;
    this->device_idx = source.device_idx;
}

////////////////////////////////////////////////////////////////////////////////
// Delta Hidden States
////////////////////////////////////////////////////////////////////////////////
DeltaStateCuda::DeltaStateCuda(size_t size, size_t block_size, int device_idx)
    : BaseDeltaStates(size, block_size, device_idx)
/*
 */
{
    // Allocate data on gpu device
    cudaSetDevice(this->device_idx);
    this->allocate_memory();
}

DeltaStateCuda::DeltaStateCuda() : BaseDeltaStates() {}

DeltaStateCuda::~DeltaStateCuda()
/*
 */
{
    this->deallocate_memory();
}

void DeltaStateCuda::deallocate_memory() {
    cudaSetDevice(this->device_idx);
    this->cf_release();
    cudaFree(this->d_delta_mu);
    cudaFree(this->d_delta_var);

    CHECK_LAST_CUDA_ERROR();

    // Reset pointers to nullptr to avoid dangling pointers
    this->d_delta_mu = nullptr;
    this->d_delta_var = nullptr;
}

void DeltaStateCuda::allocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    // Allocate memory on the GPU using cudaMalloc
    cudaMalloc(&this->d_delta_mu, size * sizeof(float));
    cudaMalloc(&this->d_delta_var, size * sizeof(float));

    CHECK_LAST_CUDA_ERROR();
}

void DeltaStateCuda::to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_delta_mu, this->delta_mu.data(),
               this->size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_delta_var, this->delta_var.data(),
               this->size * sizeof(float), cudaMemcpyHostToDevice);

    CHECK_LAST_CUDA_ERROR();
}

void DeltaStateCuda::to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->delta_mu.data(), this->d_delta_mu,
               this->size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->delta_var.data(), this->d_delta_var,
               this->size * sizeof(float), cudaMemcpyDeviceToHost);
}

void DeltaStateCuda::reset_zeros() {
    cudaSetDevice(this->device_idx);
    cudaMemset(d_delta_mu, 0, sizeof(float) * size);
    cudaMemset(d_delta_var, 0, sizeof(float) * size);
}

void DeltaStateCuda::copy_from(const BaseDeltaStates &source, int num_data)
/*
 */
{
    cudaSetDevice(this->device_idx);
    if (this->device_idx != source.device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch.");
    }
    if (num_data == -1) {
        num_data = this->size;
    }

    const DeltaStateCuda *cu_source =
        dynamic_cast<const DeltaStateCuda *>(&source);

    if (!cu_source) {
        LOG(LogLevel::ERROR, "Invalid source.");
    }
    if (this->device_idx != cu_source->device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch.");
    }

    cudaMemcpy(this->d_delta_mu, cu_source->d_delta_mu,
               num_data * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(this->d_delta_var, cu_source->d_delta_var,
               num_data * sizeof(float), cudaMemcpyDeviceToDevice);
    this->cf_set_channels(cu_source->cf_n_mu, cu_source->cf_n_var);
    for (int c = 1; c < cu_source->cf_n_mu; c++) {
        cudaMemcpy(this->cf_mu_x[c - 1], cu_source->cf_mu_x[c - 1],
                   num_data * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    for (int c = 1; c < cu_source->cf_n_var; c++) {
        cudaMemcpy(this->cf_var_x[c - 1], cu_source->cf_var_x[c - 1],
                   num_data * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    CHECK_LAST_CUDA_ERROR();

    this->block_size = source.block_size;
    this->device_idx = source.device_idx;
}

void DeltaStateCuda::set_size(size_t new_size, size_t new_block_size)
/*
 */
{
    // Same as HiddenStateCuda
    if (new_size > this->size) {
        cudaDeviceSynchronize();
        int n_mu = this->cf_n_mu, n_var = this->cf_n_var;
        this->deallocate_memory();
        this->size = new_size;
        this->allocate_memory();
        this->reset_zeros();
        this->cf_set_channels(n_mu, n_var);
    }
    this->block_size = new_block_size;
    this->actual_size = new_size / new_block_size;
}

namespace {
std::multimap<size_t, float *> cf_pool;

float *cf_pool_get(size_t n) {
    auto it = cf_pool.find(n);
    if (it != cf_pool.end()) {
        float *p = it->second;
        cf_pool.erase(it);
        return p;
    }
    float *p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
        for (auto &kv : cf_pool) cudaFree(kv.second);
        cf_pool.clear();
        cudaGetLastError();
        if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
            LOG(LogLevel::ERROR,
                "Cap-free fused backward: out of device memory.");
        }
    }
    return p;
}
}  // namespace

void DeltaStateCuda::cf_set_channels(int n_mu, int n_var) {
    cudaSetDevice(this->device_idx);
    while (static_cast<int>(this->cf_mu_x.size()) < n_mu - 1) {
        this->cf_mu_x.push_back(cf_pool_get(this->size));
    }
    while (static_cast<int>(this->cf_var_x.size()) < n_var - 1) {
        this->cf_var_x.push_back(cf_pool_get(this->size));
    }
    this->cf_n_mu = n_mu;
    this->cf_n_var = n_var;
}

void DeltaStateCuda::cf_release() {
    for (float *p : this->cf_mu_x) cf_pool.emplace(this->size, p);
    for (float *p : this->cf_var_x) cf_pool.emplace(this->size, p);
    this->cf_mu_x.clear();
    this->cf_var_x.clear();
    this->cf_n_mu = this->cf_n_var = 1;
}

void DeltaStateCuda::swap(BaseDeltaStates &other) {
    DeltaStateCuda *cu_other = dynamic_cast<DeltaStateCuda *>(&other);
    if (this->device_idx != cu_other->device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch.");
    }

    if (cu_other) {
        BaseDeltaStates::swap(other);
        std::swap(this->d_delta_mu, cu_other->d_delta_mu);
        std::swap(this->d_delta_var, cu_other->d_delta_var);
        std::swap(this->cf_n_mu, cu_other->cf_n_mu);
        std::swap(this->cf_n_var, cu_other->cf_n_var);
        std::swap(this->cf_mu_x, cu_other->cf_mu_x);
        std::swap(this->cf_var_x, cu_other->cf_var_x);
    } else {
        LOG(LogLevel::ERROR, "Swap input invalid.");
    }
}

////////////////////////////////////////////////////////////////////////////////
// Temporary Hidden States
////////////////////////////////////////////////////////////////////////////////
TempStateCuda::TempStateCuda(size_t size, size_t block_size, int device_idx)
    : BaseTempStates(size, block_size, device_idx)
/*
 */
{
    // Allocate memory on the GPU using cudaMalloc
    cudaSetDevice(this->device_idx);
    this->allocate_memory();
}

TempStateCuda::TempStateCuda() : BaseTempStates() {}

TempStateCuda::~TempStateCuda()
/*
 */
{
    this->deallocate_memory();
}

void TempStateCuda::deallocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaFree(this->d_tmp_1);
    cudaFree(this->d_tmp_2);

    CHECK_LAST_CUDA_ERROR();

    this->d_tmp_1 = nullptr;
    this->d_tmp_2 = nullptr;
}

void TempStateCuda::to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_tmp_1, this->tmp_1.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_tmp_2, this->tmp_2.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
}

void TempStateCuda::allocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMalloc(&this->d_tmp_1, size * sizeof(float));
    cudaMalloc(&this->d_tmp_2, size * sizeof(float));
}

void TempStateCuda::to_host() {
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->tmp_1.data(), this->d_tmp_1, this->size * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->tmp_2.data(), this->d_tmp_2, this->size * sizeof(float),
               cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

void TempStateCuda::set_size(size_t new_size, size_t new_block_size)
/*
 */
{
    if (new_size > this->size) {
        cudaDeviceSynchronize();
        this->size = new_size;
        this->tmp_1.resize(this->size, 0.0f);
        this->tmp_2.resize(this->size, 0.0f);

        this->deallocate_memory();
        this->allocate_memory();
    }
    this->size = new_size;
    this->block_size = new_block_size;
}

////////////////////////////////////////////////////////////////////////////////
// Backward States
////////////////////////////////////////////////////////////////////////////////

BackwardStateCuda::BackwardStateCuda() { cudaSetDevice(this->device_idx); }
BackwardStateCuda::~BackwardStateCuda()
/*
 */
{
    this->deallocate_memory();
}

void BackwardStateCuda::deallocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaFree(this->d_mu_a);
    cudaFree(this->d_jcb);
    this->d_mu_a = nullptr;
    this->d_jcb = nullptr;
}

void BackwardStateCuda::allocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);

    if (this->d_mu_a != nullptr || this->d_jcb != nullptr) {
        this->deallocate_memory();
    }
    this->mu_a.resize(this->size, 0.0f);
    this->jcb.resize(this->size, 1.0f);
    cudaMalloc(&this->d_mu_a, this->size * sizeof(float));
    cudaMalloc(&this->d_jcb, this->size * sizeof(float));
    this->to_device();
    CHECK_LAST_CUDA_ERROR();
}

void BackwardStateCuda::to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_mu_a, this->mu_a.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_jcb, this->jcb.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
}

void BackwardStateCuda::to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->mu_a.data(), this->d_mu_a, this->size * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb.data(), this->d_jcb, this->size * sizeof(float),
               cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

void BackwardStateCuda::copy_from(const HiddenStateCuda &source, int num_data)
/*
 */
{
    cudaSetDevice(this->device_idx);
    if (this->device_idx != source.device_idx) {
        LOG(LogLevel::ERROR, "Device index mismatch. " +
                                 std::to_string(this->device_idx) +
                                 " != " + std::to_string(source.device_idx));
    }
    cudaMemcpy(this->d_mu_a, source.d_mu_a, num_data * sizeof(float),
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(this->d_jcb, source.d_jcb, num_data * sizeof(float),
               cudaMemcpyDeviceToDevice);
}

void BackwardStateCuda::set_size(size_t new_size)
/*
//  */
{
    cudaSetDevice(this->device_idx);
    if (new_size > this->size) {
        cudaDeviceSynchronize();
        this->size = new_size;
        this->mu_a.resize(new_size, 0.0);
        this->jcb.resize(new_size, 1.0f);

        this->deallocate_memory();
        this->allocate_memory();
    }
}

void BackwardStateCuda::set_device_idx(int device_idx) {
    this->device_idx = device_idx;
}

////////////////////////////////////////////////////////////////////////////////
// Observation
////////////////////////////////////////////////////////////////////////////////
ObservationCuda::ObservationCuda(int device_idx) {
    cudaSetDevice(device_idx);
    this->device_idx = device_idx;
}
ObservationCuda::~ObservationCuda()
/*
 */
{
    this->deallocate_memory();
}

void ObservationCuda::deallocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaFree(d_mu_obs);
    cudaFree(d_var_obs);
    cudaFree(d_selected_idx);

    CHECK_LAST_CUDA_ERROR();

    this->d_mu_obs = nullptr;
    this->d_var_obs = nullptr;
    this->d_selected_idx = nullptr;
}

void ObservationCuda::allocate_memory() {
    cudaSetDevice(this->device_idx);
    cudaMalloc(&this->d_mu_obs, this->size * sizeof(float));
    cudaMalloc(&this->d_var_obs, this->size * sizeof(float));

    if (this->idx_size != 0) {
        cudaMalloc(&this->d_selected_idx, this->idx_size * sizeof(int));
    }

    CHECK_LAST_CUDA_ERROR();
}

void ObservationCuda::to_device() {
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->d_mu_obs, this->mu_obs.data(), this->size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_obs, this->var_obs.data(),
               this->size * sizeof(float), cudaMemcpyHostToDevice);
    if (this->idx_size != 0) {
        cudaMemcpy(this->d_selected_idx, this->selected_idx.data(),
                   this->size * sizeof(int), cudaMemcpyHostToDevice);
    }

    CHECK_LAST_CUDA_ERROR();
}

void ObservationCuda::to_host() {
    cudaSetDevice(this->device_idx);
    cudaMemcpy(this->mu_obs.data(), this->d_mu_obs, this->size * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_obs.data(), this->d_var_obs,
               this->size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->selected_idx.data(), this->d_selected_idx,
               this->size * sizeof(int), cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}
void ObservationCuda::set_size(size_t new_size, size_t new_block_size)
/*
 */
{
    if (new_size > this->size) {
        cudaDeviceSynchronize();
        this->size = size;

        this->deallocate_memory();
        this->allocate_memory();
    }
    this->block_size = new_block_size;
    this->actual_size = new_size / new_block_size;
}

////////////////////////////////////////////////////////////////////////////////
// LSTM states
////////////////////////////////////////////////////////////////////////////////
LSTMStateCuda::LSTMStateCuda() {}
LSTMStateCuda::LSTMStateCuda(size_t num_states, size_t num_inputs,
                             int device_idx)
    : BaseLSTMStates(num_states, num_inputs, device_idx)
/*
 */
{
    cudaSetDevice(this->device_idx);
    this->allocate_memory();
}

LSTMStateCuda::~LSTMStateCuda()
/*
 */
{
    this->deallocate_memory();
}

void LSTMStateCuda::deallocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaFree(d_mu_ha);
    d_mu_ha = nullptr;
    cudaFree(d_var_ha);
    d_var_ha = nullptr;
    cudaFree(d_mu_f_ga);
    d_mu_f_ga = nullptr;
    cudaFree(d_var_f_ga);
    d_var_f_ga = nullptr;
    cudaFree(d_jcb_f_ga);
    d_jcb_f_ga = nullptr;
    cudaFree(d_mu_i_ga);
    d_mu_i_ga = nullptr;
    cudaFree(d_var_i_ga);
    d_var_i_ga = nullptr;
    cudaFree(d_jcb_i_ga);
    d_jcb_i_ga = nullptr;
    cudaFree(d_mu_c_ga);
    d_mu_c_ga = nullptr;
    cudaFree(d_var_c_ga);
    d_var_c_ga = nullptr;
    cudaFree(d_jcb_c_ga);
    d_jcb_c_ga = nullptr;
    cudaFree(d_mu_o_ga);
    d_mu_o_ga = nullptr;
    cudaFree(d_var_o_ga);
    d_var_o_ga = nullptr;
    cudaFree(d_jcb_o_ga);
    d_jcb_o_ga = nullptr;
    cudaFree(d_mu_ca);
    d_mu_ca = nullptr;
    cudaFree(d_var_ca);
    d_var_ca = nullptr;
    cudaFree(d_jcb_ca);
    d_jcb_ca = nullptr;
    cudaFree(d_mu_c);
    d_mu_c = nullptr;
    cudaFree(d_var_c);
    d_var_c = nullptr;
    cudaFree(d_mu_c_prev);
    d_mu_c_prev = nullptr;
    cudaFree(d_var_c_prev);
    d_var_c_prev = nullptr;
    cudaFree(d_mu_h_prev);
    d_mu_h_prev = nullptr;
    cudaFree(d_var_h_prev);
    d_var_h_prev = nullptr;
    cudaFree(d_cov_i_c);
    d_cov_i_c = nullptr;
    cudaFree(d_cov_o_tanh_c);
    d_cov_o_tanh_c = nullptr;

    // Prior for hidden and cell states
    cudaFree(d_mu_c_prior);
    d_mu_c_prior = nullptr;
    cudaFree(d_var_c_prior);
    d_var_c_prior = nullptr;
    cudaFree(d_mu_h_prior);
    d_mu_h_prior = nullptr;
    cudaFree(d_var_h_prior);
    d_var_h_prior = nullptr;

    CHECK_LAST_CUDA_ERROR();
}

void LSTMStateCuda::set_num_states(size_t num_states, size_t num_inputs,
                                   int device_idx_)
/*
 */
{
    this->device_idx = device_idx_;
    cudaSetDevice(this->device_idx);
    this->num_states = num_states;
    this->num_inputs = num_inputs;
    this->reset_zeros();

    this->deallocate_memory();
    this->allocate_memory();
}

void LSTMStateCuda::reset_prev_states()
/*
 */
{
    cudaSetDevice(this->device_idx);
    cudaMemset(d_mu_h_prev, 0, this->num_states * sizeof(float));
    cudaMemset(d_var_h_prev, 0, this->num_states * sizeof(float));
    cudaMemset(d_mu_c_prev, 0, this->num_states * sizeof(float));
    cudaMemset(d_var_c_prev, 0, this->num_states * sizeof(float));
}
void LSTMStateCuda::allocate_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    size_t size =
        ((num_states + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE * sizeof(float);
    size_t size_ha = ((num_states + num_inputs + PACK_SIZE - 1) / PACK_SIZE) *
                     PACK_SIZE * sizeof(float);

    cudaMalloc((void **)&d_mu_ha, size_ha);
    cudaMalloc((void **)&d_var_ha, size_ha);

    cudaMalloc((void **)&d_mu_f_ga, size);
    cudaMalloc((void **)&d_var_f_ga, size);
    cudaMalloc((void **)&d_jcb_f_ga, size);

    cudaMalloc((void **)&d_mu_i_ga, size);
    cudaMalloc((void **)&d_var_i_ga, size);
    cudaMalloc((void **)&d_jcb_i_ga, size);

    cudaMalloc((void **)&d_mu_c_ga, size);
    cudaMalloc((void **)&d_var_c_ga, size);
    cudaMalloc((void **)&d_jcb_c_ga, size);

    cudaMalloc((void **)&d_mu_o_ga, size);
    cudaMalloc((void **)&d_var_o_ga, size);
    cudaMalloc((void **)&d_jcb_o_ga, size);

    cudaMalloc((void **)&d_mu_ca, size);
    cudaMalloc((void **)&d_var_ca, size);
    cudaMalloc((void **)&d_jcb_ca, size);

    cudaMalloc((void **)&d_mu_c, size);
    cudaMalloc((void **)&d_var_c, size);

    cudaMalloc((void **)&d_mu_c_prev, size);
    cudaMalloc((void **)&d_var_c_prev, size);

    cudaMalloc((void **)&d_mu_h_prev, size);
    cudaMalloc((void **)&d_var_h_prev, size);

    cudaMalloc((void **)&d_cov_i_c, size);
    cudaMalloc((void **)&d_cov_o_tanh_c, size);

    cudaMalloc((void **)&d_mu_c_prior, size);
    cudaMalloc((void **)&d_var_c_prior, size);

    cudaMalloc((void **)&d_mu_h_prior, size);
    cudaMalloc((void **)&d_var_h_prior, size);

    // TODO: do we need to clear out all data
    this->to_device();
}

void LSTMStateCuda::to_device() {
    cudaSetDevice(this->device_idx);
    // Copy mu_ha and var_ha
    cudaMemcpy(d_mu_ha, this->mu_ha.data(),
               (this->num_states + this->num_inputs) * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_ha, this->var_ha.data(),
               (this->num_states + this->num_inputs) * sizeof(float),
               cudaMemcpyHostToDevice);

    // Copy mu_f_ga and var_f_ga
    cudaMemcpy(d_mu_f_ga, this->mu_f_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_f_ga, this->var_f_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_jcb_f_ga, this->jcb_f_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy mu_i_ga, var_i_ga, and jcb_i_ga
    cudaMemcpy(d_mu_i_ga, this->mu_i_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_i_ga, this->var_i_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_jcb_i_ga, this->jcb_i_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy mu_c_ga, var_c_ga, and jcb_c_ga
    cudaMemcpy(d_mu_c_ga, this->mu_c_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_c_ga, this->var_c_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_jcb_c_ga, this->jcb_c_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy mu_o_ga, var_o_ga, and jcb_o_ga
    cudaMemcpy(d_mu_o_ga, this->mu_o_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_o_ga, this->var_o_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_jcb_o_ga, this->jcb_o_ga.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy mu_ca, var_ca, and jcb_ca
    cudaMemcpy(d_mu_ca, this->mu_ca.data(), this->num_states * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_ca, this->var_ca.data(), this->num_states * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_jcb_ca, this->jcb_ca.data(), this->num_states * sizeof(float),
               cudaMemcpyHostToDevice);

    // Copy mu_c, var_c, mu_c_prev, and var_c_prev
    cudaMemcpy(d_mu_c, this->mu_c.data(), this->num_states * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_c, this->var_c.data(), this->num_states * sizeof(float),
               cudaMemcpyHostToDevice);

    cudaMemcpy(d_mu_c_prev, this->mu_c_prev.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_c_prev, this->var_c_prev.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy mu_h_prev and var_h_prev
    cudaMemcpy(d_mu_h_prev, this->mu_h_prev.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_h_prev, this->var_h_prev.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Copy cov_i_c and cov_o_tanh_c
    cudaMemcpy(d_cov_i_c, this->cov_i_c.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cov_o_tanh_c, this->cov_o_tanh_c.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    // Prior for cell and hidden states
    cudaMemcpy(d_mu_c_prior, this->mu_c_prior.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_c_prior, this->var_c_prior.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_mu_h_prior, this->mu_h_prior.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_var_h_prior, this->var_h_prior.data(),
               this->num_states * sizeof(float), cudaMemcpyHostToDevice);

    CHECK_LAST_CUDA_ERROR();
}

void LSTMStateCuda::to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);
    // Copy back mu_ha and var_ha
    cudaMemcpy(this->mu_ha.data(), d_mu_ha,
               (this->num_states + this->num_inputs) * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_ha.data(), d_var_ha,
               (this->num_states + this->num_inputs) * sizeof(float),
               cudaMemcpyDeviceToHost);

    // Copy back mu_f_ga and var_f_ga
    cudaMemcpy(this->mu_f_ga.data(), d_mu_f_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_f_ga.data(), d_var_f_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back jcb_f_ga
    cudaMemcpy(this->jcb_f_ga.data(), d_jcb_f_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back mu_i_ga, var_i_ga, and jcb_i_ga
    cudaMemcpy(this->mu_i_ga.data(), d_mu_i_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_i_ga.data(), d_var_i_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb_i_ga.data(), d_jcb_i_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back mu_c_ga, var_c_ga, and jcb_c_ga
    cudaMemcpy(this->mu_c_ga.data(), d_mu_c_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_c_ga.data(), d_var_c_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb_c_ga.data(), d_jcb_c_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back mu_o_ga, var_o_ga, and jcb_o_ga
    cudaMemcpy(this->mu_o_ga.data(), d_mu_o_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_o_ga.data(), d_var_o_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb_o_ga.data(), d_jcb_o_ga,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back mu_ca, var_ca, and jcb_ca
    cudaMemcpy(this->mu_ca.data(), d_mu_ca, this->num_states * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_ca.data(), d_var_ca, this->num_states * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->jcb_ca.data(), d_jcb_ca, this->num_states * sizeof(float),
               cudaMemcpyDeviceToHost);

    // Copy back mu_c, var_c, mu_c_prev, and var_c_prev
    cudaMemcpy(this->mu_c.data(), d_mu_c, this->num_states * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_c.data(), d_var_c, this->num_states * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(this->mu_c_prev.data(), d_mu_c_prev,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_c_prev.data(), d_var_c_prev,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back mu_h_prev and var_h_prev
    cudaMemcpy(this->mu_h_prev.data(), d_mu_h_prev,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_h_prev.data(), d_var_h_prev,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Copy back cov_i_c and cov_o_tanh_c
    cudaMemcpy(this->cov_i_c.data(), d_cov_i_c,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->cov_o_tanh_c.data(), d_cov_o_tanh_c,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    // Prior for cell and hidden states
    cudaMemcpy(this->mu_c_prior.data(), d_mu_c_prior,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_c_prior.data(), d_var_c_prior,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->mu_h_prior.data(), d_mu_h_prior,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_h_prior.data(), d_var_h_prior,
               this->num_states * sizeof(float), cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

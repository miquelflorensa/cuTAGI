#include "../include/base_layer_cuda.cuh"
#include "../include/config.h"
#include "../include/cuda_error_checking.cuh"

__global__ void fill_bwd_states_on_device(float const *mu_a_in,
                                          float const *jcb_in, int size,
                                          float *mu_a, float *jcb)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        mu_a[col] = mu_a_in[col];
        jcb[col] = jcb_in[col];
    }
}

__global__ void fill_output_states_on_device(int size, float *jcb)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        jcb[col] = 1.0f;
    }
}

__global__ void device_raw_weight_update(float const *delta_mu_w,
                                         float const *delta_var_w, size_t size,
                                         float *mu_w, float *var_w)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < size) {
        mu_w[col] += delta_mu_w[col];
        var_w[col] += delta_var_w[col];
    }
}

__global__ void device_raw_bias_update(float const *delta_mu_b,
                                       float const *delta_var_b, size_t size,
                                       float *mu_b, float *var_b)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < size) {
        mu_b[col] += delta_mu_b[col];
        var_b[col] += delta_var_b[col];
    }
}

__global__ void device_var_decay(float factor, size_t size, float *var_w)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        var_w[col] *= factor;
    }
}

__device__ __forceinline__ void weight_update_at(
    float const *delta_mu_w, float const *delta_var_w, float cap_factor_udapte,
    size_t col, float *mu_w, float *var_w, int *negative_var_count)
/*
 */
{
    float delta_mu_sign, delta_var_sign, delta_bar;
    float tmp_mu = delta_mu_w[col];
    float tmp_var = delta_var_w[col];
    delta_mu_sign = (tmp_mu > 0) - (tmp_mu < 0);
    delta_var_sign = (tmp_var > 0) - (tmp_var < 0);
    delta_bar = powf(var_w[col], 0.5) / cap_factor_udapte;

    mu_w[col] += delta_mu_sign * min(sqrt(tmp_mu * tmp_mu), delta_bar);
    var_w[col] += delta_var_sign * min(sqrt(tmp_var * tmp_var), delta_bar);
    if (var_w[col] <= 0.0f) {
        var_w[col] = 1E-5f;
        atomicAdd(negative_var_count, 1);
    }
}

__device__ __forceinline__ void bias_update_at(float const *delta_mu_b,
                                               float const *delta_var_b,
                                               float cap_factor_udapte,
                                               size_t col, float *mu_b,
                                               float *var_b)
/*
 */
{
    float delta_mu_sign, delta_var_sign, delta_bar;
    delta_mu_sign = (delta_mu_b[col] > 0) - (delta_mu_b[col] < 0);
    delta_var_sign = (delta_var_b[col] > 0) - (delta_var_b[col] < 0);
    delta_bar = powf(var_b[col], 0.5) / cap_factor_udapte;

    mu_b[col] += delta_mu_sign * min(fabsf(delta_mu_b[col]), delta_bar);
    var_b[col] += delta_var_sign * min(fabsf(delta_var_b[col]), delta_bar);
    if (var_b[col] <= 0.0f) {
        var_b[col] = 1E-5f;
        // printf("b"); //Constrain printout for debugging
    }
}

__global__ void device_weight_update(float const *delta_mu_w,
                                     float const *delta_var_w,
                                     float cap_factor_udapte, size_t size,
                                     float *mu_w, float *var_w,
                                     int *negative_var_count)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        weight_update_at(delta_mu_w, delta_var_w, cap_factor_udapte, col, mu_w,
                         var_w, negative_var_count);
    }
}

__global__ void device_weight_row_update(float const *delta_mu_w,
                                         float const *delta_var_w,
                                         float cap_factor_udapte,
                                         const int *rows, size_t row_size,
                                         float *mu_w, float *var_w,
                                         int *negative_var_count)
/*
 */
{
    size_t row = rows[blockIdx.x];
    for (size_t j = threadIdx.x; j < row_size; j += blockDim.x) {
        weight_update_at(delta_mu_w, delta_var_w, cap_factor_udapte,
                         row * row_size + j, mu_w, var_w, negative_var_count);
    }
}

__global__ void device_bias_update(float const *delta_mu_b,
                                   float const *delta_var_b,
                                   float cap_factor_udapte, size_t size,
                                   float *mu_b, float *var_b)
/*
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        bias_update_at(delta_mu_b, delta_var_b, cap_factor_udapte, col, mu_b,
                       var_b);
    }
}

__global__ void device_bias_row_update(float const *delta_mu_b,
                                       float const *delta_var_b,
                                       float cap_factor_udapte, const int *rows,
                                       int num_rows, float *mu_b, float *var_b)
/*
 */
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows) {
        bias_update_at(delta_mu_b, delta_var_b, cap_factor_udapte, rows[i],
                       mu_b, var_b);
    }
}

BaseLayerCuda::BaseLayerCuda() {
    this->device = "cuda";
    if (this->training) {
        this->bwd_states = std::make_unique<BackwardStateCuda>();
    }
}

BaseLayerCuda::~BaseLayerCuda()
/*
 */
{
    cudaFree(d_mu_w);
    cudaFree(d_var_w);
    cudaFree(d_mu_b);
    cudaFree(d_var_b);
    cudaFree(d_delta_mu_w);
    cudaFree(d_delta_var_w);
    cudaFree(d_delta_mu_b);
    cudaFree(d_delta_var_b);
    cudaFree(d_neg_var_count);
}

void BaseLayerCuda::raw_update_weights()
/*
 */
{
    // TODO: replace with capped update version
    unsigned int blocks = (this->num_weights + this->num_cuda_threads - 1) /
                          this->num_cuda_threads;

    device_raw_weight_update<<<blocks, this->num_cuda_threads>>>(
        this->d_delta_mu_w, this->d_delta_var_w, this->num_weights,
        this->d_mu_w, this->d_var_w);

    // this->params_to_host();
    // this->delta_params_to_host();
}

void BaseLayerCuda::raw_update_biases()
/*
 */
{
    if (this->bias) {
        // TODO: replace with capped update version
        unsigned int blocks = (this->num_biases + this->num_cuda_threads - 1) /
                              this->num_cuda_threads;

        device_raw_bias_update<<<blocks, this->num_cuda_threads>>>(
            this->d_delta_mu_b, this->d_delta_var_b, this->num_biases,
            this->d_mu_b, this->d_var_b);
    }

    // this->params_to_host();
    // this->delta_params_to_host();
}

void BaseLayerCuda::update_weights()
/*
 */
{
    unsigned int num_add_threads = 256;
    unsigned int blocks =
        (this->num_weights + num_add_threads - 1) / num_add_threads;

    this->neg_var_w_counter = 0;
    cudaError_t err =
        cudaMemcpy(this->d_neg_var_count, &this->neg_var_w_counter, sizeof(int),
                   cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        LOG(LogLevel::ERROR, "Failed to copy negative var count to device");
    }

    device_weight_update<<<blocks, num_add_threads>>>(
        this->d_delta_mu_w, this->d_delta_var_w, this->cap_factor_update,
        this->num_weights, this->d_mu_w, this->d_var_w, this->d_neg_var_count);

    err = cudaMemcpy(&this->neg_var_w_counter, this->d_neg_var_count,
                     sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        LOG(LogLevel::ERROR, "Failed to copy negative var count from device");
    }
}

void BaseLayerCuda::update_weight_rows(const int *d_rows, int num_rows,
                                       size_t row_size)
/*
 */
{
    this->neg_var_w_counter = 0;
    cudaError_t err =
        cudaMemcpy(this->d_neg_var_count, &this->neg_var_w_counter, sizeof(int),
                   cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        LOG(LogLevel::ERROR, "Failed to copy negative var count to device");
    }

    if (num_rows > 0) {
        device_weight_row_update<<<num_rows, 256>>>(
            this->d_delta_mu_w, this->d_delta_var_w, this->cap_factor_update,
            d_rows, row_size, this->d_mu_w, this->d_var_w,
            this->d_neg_var_count);
    }

    err = cudaMemcpy(&this->neg_var_w_counter, this->d_neg_var_count,
                     sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        LOG(LogLevel::ERROR, "Failed to copy negative var count from device");
    }
}

void BaseLayerCuda::update_bias_rows(const int *d_rows, int num_rows)
/*
 */
{
    if (this->bias && num_rows > 0) {
        unsigned int num_add_threads = 256;
        unsigned int blocks =
            (num_rows + num_add_threads - 1) / num_add_threads;
        device_bias_row_update<<<blocks, num_add_threads>>>(
            this->d_delta_mu_b, this->d_delta_var_b, this->cap_factor_update,
            d_rows, num_rows, this->d_mu_b, this->d_var_b);
    }
}

void BaseLayerCuda::apply_var_decay()
/*
 */
{
    float factor = this->next_var_decay_factor();
    if (factor == 1.0f || this->num_weights == 0) {
        return;
    }
    unsigned int num_threads = 256;
    unsigned int blocks = (this->num_weights + num_threads - 1) / num_threads;
    device_var_decay<<<blocks, num_threads>>>(factor, this->num_weights,
                                              this->d_var_w);
}

void BaseLayerCuda::update_biases()
/*
 */
{
    if (this->bias) {
        // TODO: replace with capped update version
        unsigned int num_add_threads = 256;
        unsigned int blocks =
            (this->num_biases + num_add_threads - 1) / num_add_threads;

        device_bias_update<<<blocks, num_add_threads>>>(
            this->d_delta_mu_b, this->d_delta_var_b, this->cap_factor_update,
            this->num_biases, this->d_mu_b, this->d_var_b);
    }
}

void BaseLayerCuda::set_cuda_threads(int num)
/**/
{
    this->num_cuda_threads = num;
}

void BaseLayerCuda::allocate_param_memory()
/*
 */
{
    cudaSetDevice(this->device_idx);
    unsigned int num_w =
        ((this->num_weights + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;

    cudaMalloc((void **)&this->d_mu_w, num_w * sizeof(float));
    cudaMalloc((void **)&this->d_var_w, num_w * sizeof(float));

    if (this->bias) {
        unsigned int num_b =
            ((this->num_biases + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;
        cudaMalloc((void **)&this->d_mu_b, num_b * sizeof(float));
        cudaMalloc((void **)&this->d_var_b, num_b * sizeof(float));
    }

    cudaMalloc((void **)&this->d_neg_var_count, sizeof(int));

    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::params_to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);

    cudaMemcpy(this->d_mu_w, this->mu_w.data(),
               this->num_weights * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_w, this->var_w.data(),
               this->num_weights * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_mu_b, this->mu_b.data(),
               this->num_biases * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_var_b, this->var_b.data(),
               this->num_biases * sizeof(float), cudaMemcpyHostToDevice);

    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::allocate_param_delta()
/*
 */
{
    cudaSetDevice(this->device_idx);

    // Recalculate size for the memory alignment
    unsigned int num_w =
        ((this->num_weights + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;

    this->delta_mu_w.resize(this->num_weights, 0.0f);
    this->delta_var_w.resize(this->num_weights, 0.0f);

    cudaMalloc((void **)&this->d_delta_mu_w, num_w * sizeof(float));
    cudaMalloc((void **)&this->d_delta_var_w, num_w * sizeof(float));
    if (this->bias) {
        unsigned int num_b =
            ((this->num_biases + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;
        this->delta_mu_b.resize(this->num_biases, 0.0f);
        this->delta_var_b.resize(this->num_biases, 0.0f);
        cudaMalloc((void **)&this->d_delta_mu_b, num_b * sizeof(float));
        cudaMalloc((void **)&this->d_delta_var_b, num_b * sizeof(float));
    }
    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::params_to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);

    cudaMemcpy(this->mu_w.data(), this->d_mu_w,
               this->num_weights * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_w.data(), this->d_var_w,
               this->num_weights * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->mu_b.data(), this->d_mu_b,
               this->num_biases * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->var_b.data(), this->d_var_b,
               this->num_biases * sizeof(float), cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::delta_params_to_host()
/*
 */
{
    cudaSetDevice(this->device_idx);

    cudaMemcpy(this->delta_mu_w.data(), this->d_delta_mu_w,
               this->num_weights * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->delta_var_w.data(), this->d_delta_var_w,
               this->num_weights * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->delta_mu_b.data(), this->d_delta_mu_b,
               this->num_biases * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(this->delta_var_b.data(), this->d_delta_var_b,
               this->num_biases * sizeof(float), cudaMemcpyDeviceToHost);

    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::delta_params_to_device()
/*
 */
{
    cudaSetDevice(this->device_idx);

    cudaMemcpy(this->d_delta_mu_w, this->delta_mu_w.data(),
               this->num_weights * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(this->d_delta_var_w, this->delta_var_w.data(),
               this->num_weights * sizeof(float), cudaMemcpyHostToDevice);

    if (this->bias) {
        cudaMemcpy(this->d_delta_mu_b, this->delta_mu_b.data(),
                   this->num_biases * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(this->d_delta_var_b, this->delta_var_b.data(),
                   this->num_biases * sizeof(float), cudaMemcpyHostToDevice);
    }

    CHECK_LAST_CUDA_ERROR();
}

void BaseLayerCuda::to(int device_idx) { this->device_idx = device_idx; }

void BaseLayerCuda::save(std::ofstream &file)
/*
 */
{
    if (!file.is_open()) {
        LOG(LogLevel::ERROR, "Failed to open file for saving");
    }
    // Transfer data to host
    this->params_to_host();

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
}

void BaseLayerCuda::load(std::ifstream &file)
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
        LOG(LogLevel::ERROR, "Layer name are not match. Expected: " +
                                 layer_name + ", Found: " + loaded_name);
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

    this->num_weights = this->mu_w.size();
    this->num_biases = this->mu_b.size();
    if (this->training) {
        this->allocate_param_delta();
    }

    // Transfer data to device
    this->params_to_device();
}

ParameterMap BaseLayerCuda::get_parameters_as_map(std::string suffix) {
    // Send data to host
    this->params_to_host();

    std::string key = this->get_layer_name();
    if (!suffix.empty()) {
        key += "." + suffix;
    }

    ParameterTuple parameters =
        std::make_tuple(this->mu_w, this->var_w, this->mu_b, this->var_b);

    return {{key, parameters}};
}

void BaseLayerCuda::load_parameters_from_map(const ParameterMap &param_map,
                                             const std::string &suffix) {
    // Generate the key for this layer
    std::string key = this->get_layer_name();
    if (!suffix.empty()) {
        key += "." + suffix;
    }

    // Find the key in the provided map
    auto it = param_map.find(key);
    if (it == param_map.end()) {
        LOG(LogLevel::ERROR, "Key " + key + " not found in parameter map.");
    }

    // Extract the parameters from the map
    const auto &params = it->second;
    if (!std::is_same<std::decay_t<decltype(params)>, ParameterTuple>::value) {
        LOG(LogLevel::ERROR, "Parameter tuple for key " + key +
                                 " must contain exactly 4 vectors.");
    }

    this->mu_w = std::get<0>(params);
    this->var_w = std::get<1>(params);
    this->mu_b = std::get<2>(params);
    this->var_b = std::get<3>(params);

    this->params_to_device();
}

std::vector<ParameterTuple> BaseLayerCuda::parameters() {
    this->params_to_host();
    return {{this->mu_w, this->var_w, this->mu_b, this->var_b}};
}

std::unique_ptr<BaseLayer> BaseLayerCuda::to_host() {
    LOG(LogLevel::ERROR, "ErrorNotImplemented");
    return nullptr;
}

void BaseLayerCuda::store_states_for_training_cuda(
    HiddenStateCuda &input_states, HiddenStateCuda &output_states)
/*
 */
{
    BackwardStateCuda *cu_bwd_states =
        dynamic_cast<BackwardStateCuda *>(this->bwd_states.get());
    int batch_size = input_states.block_size;
    int seq_len = input_states.seq_len;
    int act_size = input_states.actual_size * batch_size * seq_len;
    if (cu_bwd_states->size != act_size) {
        cu_bwd_states->size = act_size;
        cu_bwd_states->set_device_idx(input_states.device_idx);
        cu_bwd_states->allocate_memory();
    }
    cu_bwd_states->copy_from(input_states, act_size);

    constexpr unsigned int THREADS = 256;
    int out_size = output_states.actual_size * batch_size * seq_len;
    unsigned int out_blocks = (out_size + THREADS - 1) / THREADS;

    fill_output_states_on_device<<<out_blocks, THREADS>>>(out_size,
                                                          output_states.d_jcb);
}

void BaseLayerCuda::copy_params_from(const BaseLayer &source) {
    this->allocate_param_memory();

    this->mu_w = source.mu_w;
    this->var_w = source.var_w;
    this->mu_b = source.mu_b;
    this->var_b = source.var_b;

    this->params_to_device();
}

// ============================================================================
// Scalable TAGI layer-local constrained RTS kernels (Eqs. 24, 25, 30, 31)
// ============================================================================

__global__ void scalable_reduce_q_kernel(const float *delta_mu,
                                         const float *var, size_t size,
                                         double *d_q_slot) {
    __shared__ double s_q[256];
    double lq = 0.0;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < size; i += stride) {
        double v = static_cast<double>(var[i]);
        if (v > 1e-18) {
            double dm = static_cast<double>(delta_mu[i]);
            lq += (dm * dm) / v;
        }
    }
    s_q[threadIdx.x] = lq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_q[threadIdx.x] += s_q[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(d_q_slot, s_q[0]);
    }
}

__global__ void scalable_reduce_var_kernel(const float *var, size_t size,
                                           double *d_sum_v) {
    __shared__ double s_v[256];
    double lv = 0.0;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < size; i += stride) {
        lv += static_cast<double>(var[i]);
    }
    s_v[threadIdx.x] = lv;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_v[threadIdx.x] += s_v[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(d_sum_v, s_v[0]);
    }
}

__global__ void scalable_row_norms_kernel(const float *mu_w, int num_rows,
                                          int row_len, float *d_r0) {
    int row = blockIdx.x;
    if (row >= num_rows) return;
    __shared__ double s_sum[256];
    double lsum = 0.0;
    const float *rptr = mu_w + static_cast<size_t>(row) * static_cast<size_t>(row_len);
    for (int k = threadIdx.x; k < row_len; k += blockDim.x) {
        double v = static_cast<double>(rptr[k]);
        lsum += v * v;
    }
    s_sum[threadIdx.x] = lsum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_r0[row] = static_cast<float>(sqrt(s_sum[0]));
    }
}

__global__ void scalable_retract_rows_kernel(float *mu_w, const float *d_r0,
                                             int num_rows, int row_len) {
    int row = blockIdx.x;
    if (row >= num_rows) return;
    __shared__ double s_sum[256];
    double lsum = 0.0;
    float *rptr = mu_w + static_cast<size_t>(row) * static_cast<size_t>(row_len);
    for (int k = threadIdx.x; k < row_len; k += blockDim.x) {
        double v = static_cast<double>(rptr[k]);
        lsum += v * v;
    }
    s_sum[threadIdx.x] = lsum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    __shared__ float scale;
    if (threadIdx.x == 0) {
        double rad = sqrt(s_sum[0]);
        float r0 = d_r0[row];
        scale = (rad > 1e-12 && r0 > 0.0f)
                    ? static_cast<float>(static_cast<double>(r0) / rad)
                    : 1.0f;
    }
    __syncthreads();
    float sc = scale;
    if (sc != 1.0f) {
        for (int k = threadIdx.x; k < row_len; k += blockDim.x) {
            rptr[k] *= sc;
        }
    }
}

__global__ void scalable_update_dense_kernel(const float *delta_mu,
                                             const float *delta_var, float beta,
                                             float prior_pull, float var_w0,
                                             size_t size, float *mu,
                                             float *var) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) {
        float v = var[i];
        float m = mu[i];
        float dm = delta_mu[i];
        float dv = fminf(delta_var[i], 0.0f);
        float pull = (prior_pull > 0.0f && var_w0 > 0.0f)
                         ? (prior_pull * (v / var_w0) * m)
                         : 0.0f;
        mu[i] = m + beta * dm - pull;
        float denom = v - dv;
        var[i] = (denom > 0.0f) ? ((v * v) / denom) : v;
    }
}

void BaseLayerCuda::scalable_init_state(float &var_w0,
                                        std::vector<float> &h_r0_rows,
                                        float *&d_r0_rows, int num_rows,
                                        int row_len, bool want_rows) const {
    cudaSetDevice(this->device_idx);
    var_w0 = 0.0f;
    h_r0_rows.clear();
    d_r0_rows = nullptr;
    if (this->num_weights == 0 || this->d_mu_w == nullptr ||
        this->d_var_w == nullptr) {
        return;
    }
    double *d_sum = nullptr;
    cudaMalloc(&d_sum, sizeof(double));
    cudaMemset(d_sum, 0, sizeof(double));
    int blocks = static_cast<int>((this->num_weights + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    scalable_reduce_var_kernel<<<blocks, 256>>>(this->d_var_w,
                                                this->num_weights, d_sum);
    double h_sum = 0.0;
    cudaMemcpy(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_sum);
    var_w0 = static_cast<float>(h_sum / static_cast<double>(this->num_weights));
    if (want_rows && num_rows > 0 && row_len > 0 &&
        static_cast<size_t>(num_rows) * static_cast<size_t>(row_len) ==
            this->num_weights) {
        cudaMalloc(&d_r0_rows, static_cast<size_t>(num_rows) * sizeof(float));
        scalable_row_norms_kernel<<<num_rows, 256>>>(this->d_mu_w, num_rows,
                                                     row_len, d_r0_rows);
    }
}

void BaseLayerCuda::scalable_reduce_q_cuda(double *d_q_slot) const {
    cudaSetDevice(this->device_idx);
    if (this->num_weights > 0 && this->d_delta_mu_w != nullptr &&
        this->d_var_w != nullptr) {
        int blocks = static_cast<int>((this->num_weights + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        scalable_reduce_q_kernel<<<blocks, 256>>>(
            this->d_delta_mu_w, this->d_var_w, this->num_weights, d_q_slot);
    }
    if (this->bias && this->num_biases > 0 && this->d_delta_mu_b != nullptr &&
        this->d_var_b != nullptr) {
        int blocks = static_cast<int>((this->num_biases + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        scalable_reduce_q_kernel<<<blocks, 256>>>(
            this->d_delta_mu_b, this->d_var_b, this->num_biases, d_q_slot);
    }
}

void BaseLayerCuda::scalable_apply_update(float beta, float prior_pull,
                                          float var_w0, const float *r0_rows,
                                          int num_rows, int row_len) {
    cudaSetDevice(this->device_idx);
    if (this->num_weights > 0 && this->d_mu_w != nullptr) {
        unsigned int threads = 256;
        unsigned int blocks =
            static_cast<unsigned int>((this->num_weights + threads - 1) / threads);
        scalable_update_dense_kernel<<<blocks, threads>>>(
            this->d_delta_mu_w, this->d_delta_var_w, beta, prior_pull, var_w0,
            this->num_weights, this->d_mu_w, this->d_var_w);
        if (r0_rows != nullptr && num_rows > 0 && row_len > 0 &&
            static_cast<size_t>(num_rows) * static_cast<size_t>(row_len) ==
                this->num_weights) {
            scalable_retract_rows_kernel<<<num_rows, 256>>>(
                this->d_mu_w, r0_rows, num_rows, row_len);
        }
    }
    if (this->bias && this->num_biases > 0 && this->d_mu_b != nullptr) {
        unsigned int threads = 256;
        unsigned int blocks =
            static_cast<unsigned int>((this->num_biases + threads - 1) / threads);
        scalable_update_dense_kernel<<<blocks, threads>>>(
            this->d_delta_mu_b, this->d_delta_var_b, beta, 0.0f, 0.0f,
            this->num_biases, this->d_mu_b, this->d_var_b);
    }
}

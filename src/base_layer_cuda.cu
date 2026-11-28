#include "../include/base_layer_cuda.cuh"
#include "../include/capfree.h"
#include <cmath>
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
    cudaFree(d_cf_ch_norm0);
    cudaFree(d_cf_mu_w);
    cudaFree(d_cf_var_w);
    cudaFree(d_cf_floor_w);
    cudaFree(d_cf_mu_b);
    cudaFree(d_cf_var_b);
    cudaFree(d_cf_floor_b);
    cudaFree(d_cf_v0_w);
    cudaFree(d_cf_v0_b);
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

    for (const auto *v : {&this->mu_w, &this->var_w, &this->mu_b, &this->var_b}) {
        if (!v->empty()) {
            file.write(reinterpret_cast<const char *>(v->data()),
                       v->size() * sizeof(float));
        }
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
    int batch_size = input_states.block_size;
    int seq_len = input_states.seq_len;
    if (!conv_recalibration_forward) {
        BackwardStateCuda *cu_bwd_states =
            dynamic_cast<BackwardStateCuda *>(this->bwd_states.get());
        int act_size = input_states.actual_size * batch_size * seq_len;
        if (cu_bwd_states->size != act_size) {
            cu_bwd_states->size = act_size;
            cu_bwd_states->set_device_idx(input_states.device_idx);
            cu_bwd_states->allocate_memory();
        }
        cu_bwd_states->copy_from(input_states, act_size);
    }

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

////////////////////////////////////////////////////////////////////////////////
// Cap-free CUDA kernels & BaseLayerCuda methods
////////////////////////////////////////////////////////////////////////////////
thread_local bool conv_recalibration_forward = false;

__global__ void capfree_add_cuda(float const *x, int size, float *y) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) y[col] += x[col];
}

__global__ void capfree_add_jcb_cuda(float const *x, float const *jcb,
                                     int power, int size, float *y) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        float j = jcb[col];
        float scale = (power == 2) ? (j * j) : j;
        y[col] += scale * x[col];
    }
}

__global__ void capfree_pointwise_movable_var_cuda(float const *jcb,
                                                   float const *nu_in,
                                                   int size, float *nu_out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < size) {
        float j = jcb[col];
        nu_out[col] = j * j * nu_in[col];
    }
}

__global__ void capfree_energy_cuda(float const *delta_mu, float const *var,
                                    size_t size, double *energy) {
    __shared__ double smem[256];
    int tid = threadIdx.x;
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    double v = 0.0;
    if (col < size) {
        double d = delta_mu[col];
        v = d * d / var[col];
    }
    smem[tid] = v;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(energy, smem[0]);
}

__global__ void cfx_sumsq_cuda(float const *x, size_t n, double *out) {
    __shared__ double smem[256];
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double v = (i < n) ? static_cast<double>(x[i]) * x[i] : 0.0;
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, smem[0]);
}

__global__ void cfx_scale_cuda(float *mu, float *var, size_t n, float c,
                               int scale_var) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        mu[i] *= c;
        if (scale_var) var[i] *= c * c;
    }
}

__global__ void cfx_ch_retract_cuda(float *mu, float *ch_norm0, size_t fan_in,
                                    int init_only) {
    __shared__ double smem[256];
    size_t c = static_cast<size_t>(blockIdx.x);
    float *w = mu + c * fan_in;
    double sum = 0.0;
    for (size_t j = threadIdx.x; j < fan_in; j += blockDim.x) {
        double v = static_cast<double>(w[j]);
        sum += v * v;
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    __shared__ float scale_sh;
    if (threadIdx.x == 0) {
        float nrm = static_cast<float>(sqrt(smem[0]));
        if (init_only) {
            ch_norm0[c] = nrm;
            scale_sh = 1.0f;
        } else {
            float n0 = ch_norm0[c];
            scale_sh = (nrm > 1e-12f && n0 > 0.0f) ? (n0 / nrm) : 1.0f;
        }
    }
    __syncthreads();
    if (!init_only) {
        float sc = scale_sh;
        for (size_t j = threadIdx.x; j < fan_in; j += blockDim.x) {
            w[j] *= sc;
        }
    }
}

__global__ void capfree_apply_cuda(
    float alpha, float var_scale, float const *delta_mu, float const *delta_var,
    float const *delta_floor, size_t size, float *mu, float *var,
    int *negative_var_count, float decay, float *v0,
    float prec_forget, float prec_temp, float head_prior_frac) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= size) return;
    float var_prior = var[col];
    if (v0 != nullptr && v0[col] <= 0.0f) v0[col] = var_prior;
    float fl = var_prior * var_prior / (var_prior - delta_floor[col]);
    if (!isfinite(fl)) fl = 0.0f;
    float var_post = fmaxf(var_prior + var_scale * delta_var[col], fl);
    float step = alpha * delta_mu[col];
    if (!isfinite(step)) step = 0.0f;
    float prior_pull =
        (head_prior_frac > 0.0f && v0 != nullptr && v0[col] > 0.0f)
            ? fminf(head_prior_frac * (var_prior / v0[col]), 0.5f) * mu[col]
            : 0.0f;
    mu[col] = (mu[col] + step - prior_pull) * (1.0f - decay);
    if (var_post > 0.0f && isfinite(var_post)) {
        if (v0 != nullptr && (prec_forget > 0.0f || prec_temp != 1.0f)) {
            float lam_prior = 1.0f / var_prior;
            float lam_0 = 1.0f / v0[col];
            float dlam = fmaxf(1.0f / var_post - lam_prior, 0.0f);
            float lam_new = (1.0f - prec_forget) * lam_prior +
                            prec_forget * lam_0 + prec_temp * dlam;
            if (lam_new > 0.0f && isfinite(lam_new)) var_post = 1.0f / lam_new;
        }
        var[col] = var_post;
    } else if (negative_var_count != nullptr) {
        atomicAdd(negative_var_count, 1);
    }
}

namespace {
double *cf_energy_dev = nullptr;
double *cf_energy_vec_dev = nullptr;
size_t cf_energy_vec_cap = 0;

struct CfExtras {
    float wd = 0.0f;
    float wd_bn = 0.0f;
    float bn_mult = 1.0f;
    float prec_forget = 0.0f;
    float prec_temp = 1.0f;
    float prec_forget_head = -1.0f;
    float prec_temp_head = -1.0f;
    float head_alpha_cap = -1.0f;
    float head_prior_frac = 0.0f;
} g_cfx;
}  // namespace

void capfree_cuda_set_extras(float wd, float wd_bn, float bn_mult,
                             float prec_forget, float prec_temp,
                             float prec_forget_head, float prec_temp_head,
                             float head_alpha_cap, float head_prior_frac) {
    g_cfx = {wd, wd_bn, bn_mult, prec_forget, prec_temp, prec_forget_head,
             prec_temp_head, head_alpha_cap, head_prior_frac};
}

void capfree_cuda_energy_reset() {
    if (cf_energy_dev == nullptr) cudaMalloc(&cf_energy_dev, sizeof(double));
    cudaMemsetAsync(cf_energy_dev, 0, sizeof(double));
}

double capfree_cuda_energy_total() {
    if (cf_energy_dev == nullptr) return 0.0;
    double q = 0.0;
    cudaMemcpy(&q, cf_energy_dev, sizeof(double), cudaMemcpyDeviceToHost);
    return q;
}

double *capfree_cuda_energy_vec_reset(size_t n) {
    if (n > cf_energy_vec_cap) {
        cudaFree(cf_energy_vec_dev);
        cudaMalloc(&cf_energy_vec_dev, n * sizeof(double));
        cf_energy_vec_cap = n;
    }
    cudaMemsetAsync(cf_energy_vec_dev, 0, n * sizeof(double));
    return cf_energy_vec_dev;
}

void capfree_cuda_energy_vec_read(double *d_vec, std::vector<double> &out) {
    if (out.empty()) return;
    cudaMemcpy(out.data(), d_vec, out.size() * sizeof(double),
               cudaMemcpyDeviceToHost);
}

void BaseLayerCuda::capfree_allocate_buffers() {
    cudaSetDevice(this->device_idx);
    if (this->num_weights > 0 && this->d_cf_mu_w == nullptr) {
        size_t bytes = this->num_weights * sizeof(float);
        cudaMalloc(&this->d_cf_mu_w, bytes);
        cudaMalloc(&this->d_cf_var_w, bytes);
        cudaMalloc(&this->d_cf_floor_w, bytes);
    }
    if (this->bias && this->num_biases > 0 && this->d_cf_mu_b == nullptr) {
        size_t bytes = this->num_biases * sizeof(float);
        cudaMalloc(&this->d_cf_mu_b, bytes);
        cudaMalloc(&this->d_cf_var_b, bytes);
        cudaMalloc(&this->d_cf_floor_b, bytes);
    }
}

void BaseLayerCuda::capfree_begin_fused() { this->capfree_allocate_buffers(); }

void BaseLayerCuda::capfree_hold_fused() {
    this->capfree_allocate_buffers();
    if (this->num_weights > 0) {
        size_t bytes = this->num_weights * sizeof(float);
        cudaMemcpyAsync(this->d_cf_mu_w, this->d_delta_mu_w, bytes,
                        cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(this->d_cf_var_w, this->d_delta_var_w, bytes,
                        cudaMemcpyDeviceToDevice);
    }
    if (this->bias && this->num_biases > 0) {
        size_t bytes = this->num_biases * sizeof(float);
        cudaMemcpyAsync(this->d_cf_mu_b, this->d_delta_mu_b, bytes,
                        cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(this->d_cf_var_b, this->d_delta_var_b, bytes,
                        cudaMemcpyDeviceToDevice);
    }
}

void BaseLayerCuda::capfree_hold_deltas() { this->capfree_hold_fused(); }

void BaseLayerCuda::capfree_store_floor() {
    this->capfree_allocate_buffers();
    if (this->num_weights > 0) {
        cudaMemcpyAsync(this->d_cf_floor_w, this->d_delta_var_w,
                        this->num_weights * sizeof(float),
                        cudaMemcpyDeviceToDevice);
    }
    if (this->bias && this->num_biases > 0) {
        cudaMemcpyAsync(this->d_cf_floor_b, this->d_delta_var_b,
                        this->num_biases * sizeof(float),
                        cudaMemcpyDeviceToDevice);
    }
}

float BaseLayerCuda::capfree_energy() {
    this->capfree_energy_into(cf_energy_dev);
    return 0.0f;
}

void BaseLayerCuda::capfree_energy_into(double *d_slot) {
    if (d_slot == nullptr) return;
    constexpr unsigned int T = 256;
    if (this->num_weights > 0) {
        unsigned int b = static_cast<unsigned int>((this->num_weights + T - 1) / T);
        capfree_energy_cuda<<<b, T>>>(this->d_cf_mu_w, this->d_var_w,
                                      this->num_weights, d_slot);
    }
    if (this->bias && this->num_biases > 0) {
        unsigned int b = static_cast<unsigned int>((this->num_biases + T - 1) / T);
        capfree_energy_cuda<<<b, T>>>(this->d_cf_mu_b, this->d_var_b,
                                      this->num_biases, d_slot);
    }
}

void BaseLayerCuda::capfree_apply(float alpha, float var_scale) {
    constexpr unsigned int T = 256;
    LayerType lt = this->get_layer_type();
    bool is_norm = (lt == LayerType::Norm);
    bool is_head = (lt == LayerType::Linear);

    float a_eff = is_norm ? (alpha * g_cfx.bn_mult) : alpha;
    if (is_head && g_cfx.head_alpha_cap > 0.0f && a_eff > g_cfx.head_alpha_cap) {
        a_eff = g_cfx.head_alpha_cap;
    }
    float decay_w = is_norm ? g_cfx.wd_bn : g_cfx.wd;
    float pf = (is_head && g_cfx.prec_forget_head >= 0.0f)
                   ? g_cfx.prec_forget_head
                   : g_cfx.prec_forget;
    float pt = (is_head && g_cfx.prec_temp_head >= 0.0f)
                   ? g_cfx.prec_temp_head
                   : g_cfx.prec_temp;
    float hp = is_head ? g_cfx.head_prior_frac : 0.0f;

    bool need_v0 = (pf > 0.0f || pt != 1.0f || hp > 0.0f);
    if (need_v0) {
        if (this->num_weights > 0 && this->d_cf_v0_w == nullptr) {
            cudaMalloc(&this->d_cf_v0_w, this->num_weights * sizeof(float));
            cudaMemsetAsync(this->d_cf_v0_w, 0, this->num_weights * sizeof(float));
        }
        if (this->bias && this->num_biases > 0 && this->d_cf_v0_b == nullptr) {
            cudaMalloc(&this->d_cf_v0_b, this->num_biases * sizeof(float));
            cudaMemsetAsync(this->d_cf_v0_b, 0, this->num_biases * sizeof(float));
        }
    }

    if (this->num_weights > 0) {
        unsigned int b = static_cast<unsigned int>((this->num_weights + T - 1) / T);
        capfree_apply_cuda<<<b, T>>>(
            a_eff, var_scale, this->d_cf_mu_w, this->d_cf_var_w,
            this->d_cf_floor_w, this->num_weights, this->d_mu_w, this->d_var_w,
            this->d_neg_var_count, decay_w, this->d_cf_v0_w, pf, pt, hp);
    }
    if (this->bias && this->num_biases > 0) {
        unsigned int b = static_cast<unsigned int>((this->num_biases + T - 1) / T);
        capfree_apply_cuda<<<b, T>>>(
            a_eff, var_scale, this->d_cf_mu_b, this->d_cf_var_b,
            this->d_cf_floor_b, this->num_biases, this->d_mu_b, this->d_var_b,
            this->d_neg_var_count, 0.0f, this->d_cf_v0_b, pf, pt, 0.0f);
    }
}

void BaseLayerCuda::capfree_norm_project(int mode, std::vector<float> &norms) {
    if (this->get_layer_type() != LayerType::Conv2d || this->num_weights == 0) {
        return;
    }
    if (mode == 3 && this->out_channels > 0 &&
        this->num_weights % this->out_channels == 0) {
        constexpr unsigned int T = 256;
        size_t fan_in = this->num_weights / this->out_channels;
        unsigned int C = static_cast<unsigned int>(this->out_channels);
        if (this->d_cf_ch_norm0 == nullptr) {
            cudaMalloc(&this->d_cf_ch_norm0, this->out_channels * sizeof(float));
            cfx_ch_retract_cuda<<<C, T>>>(this->d_mu_w, this->d_cf_ch_norm0,
                                          fan_in, 1);
            return;
        }
        cfx_ch_retract_cuda<<<C, T>>>(this->d_mu_w, this->d_cf_ch_norm0,
                                      fan_in, 0);
        return;
    }
    constexpr unsigned int T = 256;
    if (cf_energy_dev == nullptr) cudaMalloc(&cf_energy_dev, sizeof(double));
    cudaMemsetAsync(cf_energy_dev, 0, sizeof(double));
    unsigned int b = static_cast<unsigned int>((this->num_weights + T - 1) / T);
    cfx_sumsq_cuda<<<b, T>>>(this->d_mu_w, this->num_weights, cf_energy_dev);
    double s2 = 0.0;
    cudaMemcpy(&s2, cf_energy_dev, sizeof(double), cudaMemcpyDeviceToHost);
    float nrm = static_cast<float>(std::sqrt(s2));
    norms.push_back(nrm);
    if (mode == 0 || this->cf_norm0 <= 0.0f) {
        this->cf_norm0 = nrm;
        return;
    }
    if (nrm > 0.0f && (mode == 1 || mode == 2)) {
        float c = this->cf_norm0 / nrm;
        cfx_scale_cuda<<<b, T>>>(this->d_mu_w, this->d_var_w,
                                 this->num_weights, c, mode == 2 ? 1 : 0);
    }
}

void BaseLayerCuda::forward_movable_var(BaseHiddenStates &input_states,
                                        BaseHiddenStates &output_states,
                                        BaseTempStates &temp_states,
                                        BaseHiddenStates &nu_in,
                                        BaseHiddenStates &nu_out) {
    if (capfree_is_pointwise_activation(*this)) {
        auto *cu_out = dynamic_cast<HiddenStateCuda *>(&output_states);
        auto *cu_nu_in = dynamic_cast<HiddenStateCuda *>(&nu_in);
        auto *cu_nu_out = dynamic_cast<HiddenStateCuda *>(&nu_out);
        int n = static_cast<int>(output_states.actual_size *
                                 output_states.block_size *
                                 output_states.seq_len);
        constexpr unsigned int T = 256;
        unsigned int blocks = static_cast<unsigned int>((n + T - 1) / T);
        capfree_pointwise_movable_var_cuda<<<blocks, T>>>(
            cu_out->d_jcb, cu_nu_in->d_var_a, n, cu_nu_out->d_var_a);
        return;
    }
    BaseLayer::forward_movable_var(input_states, output_states, temp_states,
                                   nu_in, nu_out);
}

void BaseLayerCuda::capfree_movable_var_by_forward(
    BaseHiddenStates &input_states, BaseTempStates &temp_states,
    BaseHiddenStates &nu_in, BaseHiddenStates &nu_out, bool /*linear_in_input*/) {
    auto *cu_in = dynamic_cast<HiddenStateCuda *>(&input_states);
    auto *cu_nu_in = dynamic_cast<HiddenStateCuda *>(&nu_in);
    bool was_training = this->training;
    this->training = false;
    std::swap(cu_in->d_var_a, cu_nu_in->d_var_a);
    this->forward(input_states, nu_out, temp_states);
    std::swap(cu_in->d_var_a, cu_nu_in->d_var_a);
    this->training = was_training;
}

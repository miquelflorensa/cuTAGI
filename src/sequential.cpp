#include "../include/sequential.h"

#include "../include/activation.h"
#include "../include/attention.h"
#include "../include/batchnorm_layer.h"
#include "../include/capfree.h"
#include "../include/common.h"
#include "../include/config.h"
#include "../include/conv2d_layer.h"
#include "../include/custom_logger.h"
#include "../include/layer_block.h"
#include "../include/pooling_layer.h"
#include "../include/resnet_block.h"
#include "../include/slstm_layer.h"
#ifdef USE_CUDA
#include <cuda_runtime.h>

#include "../include/activation_cuda.cuh"
#include "../include/attention_cuda.cuh"
#include "../include/base_layer_cuda.cuh"
#include "../include/batchnorm_layer_cuda.cuh"
#include "../include/capfree_cat_cuda.cuh"
#include "../include/resnet_block_cuda.cuh"
#endif
#include <cmath>
#include <cstdlib>
#include <limits>
#include <functional>
#include <memory>

#include "../include/cuda_utils.h"

namespace {
void for_each_leaf_layer(BaseLayer *layer,
                         const std::function<void(BaseLayer &)> &fn)
/*Depth-first walk through container layers in forward order, calling fn on
every layer that is not a container.
 */
{
    if (layer == nullptr) return;
    if (auto *block = dynamic_cast<LayerBlock *>(layer)) {
        for (auto &child : block->layers) {
            for_each_leaf_layer(child.get(), fn);
        }
    } else if (auto *resnet = dynamic_cast<ResNetBlock *>(layer)) {
        for_each_leaf_layer(resnet->main_block.get(), fn);
        for_each_leaf_layer(resnet->shortcut.get(), fn);
    }
#ifdef USE_CUDA
    else if (auto *resnet = dynamic_cast<ResNetBlockCuda *>(layer)) {
        for_each_leaf_layer(resnet->main_block.get(), fn);
        for_each_leaf_layer(resnet->shortcut.get(), fn);
    }
#endif
    else {
        fn(*layer);
    }
}
}  // namespace

// Sequential::Sequential() {}
Sequential::~Sequential() { this->valid_ = false; }

void Sequential::switch_to_cuda() {
    for (size_t i = 0; i < this->layers.size(); ++i) {
        auto cuda_layer = layers[i]->to_cuda(this->device_idx);
        layers[i] = std::move(cuda_layer);
    }
}

void Sequential::to_device(const std::string &new_device) {
    if (new_device == "cpu") {
        this->device = "cpu";
        return;
    }
    // Check if device string contains index (e.g. "cuda:0")
    size_t colon_pos = new_device.find(':');

    if (colon_pos != std::string::npos) {
        this->device = new_device.substr(0, colon_pos);
        try {
            this->device_idx = std::stoi(new_device.substr(colon_pos + 1));

            int device_count = 0;
#ifdef USE_CUDA
            cudaGetDeviceCount(&device_count);
            if (this->device_idx < 0 || this->device_idx >= device_count) {
                LOG(LogLevel::ERROR,
                    "Invalid CUDA device index: " +
                        std::to_string(this->device_idx) +
                        ". Available devices: " + std::to_string(device_count));
                return;
            }
#endif

        } catch (const std::exception &e) {
            LOG(LogLevel::ERROR,
                "Invalid device index format in: [" + new_device + "]");
            return;
        }
    } else {
        this->device = new_device;
    }
    if (this->device == "cuda" && !is_cuda_available()) {
        LOG(LogLevel::ERROR, "CUDA is not available");
    }
    this->switch_to_cuda();

    // TODO: We should not run this again when switching device
    this->compute_input_output_size();
    this->set_buffer_size();
}
#ifdef USE_CUDA
void Sequential::params_to_host() {
    for (auto &layer : this->layers) {
        auto cuda_layer = dynamic_cast<BaseLayerCuda *>(layer.get());
        if (cuda_layer) {
            cuda_layer->params_to_host();
        }
    }
}

void Sequential::params_to_device() {
    for (auto &layer : this->layers) {
        auto cuda_layer = dynamic_cast<BaseLayerCuda *>(layer.get());
        if (cuda_layer) {
            cuda_layer->params_to_device();
        }
    }
}
#else
void Sequential::params_to_host() {
    // No CUDA support, do nothing
}

void Sequential::params_to_device() {
    // No CUDA support, do nothing
}
#endif

void Sequential::add_layers()
/*
 */
{
    if (this->device == "cpu") {
        this->compute_input_output_size();
        this->set_buffer_size();
    }
}

void Sequential::add_layer(std::shared_ptr<BaseLayer> layer)
/*
NOTE: The output buffer size is determinated based on the output size for each
layer assuming that batch size = 1. If the batch size in the forward pass > 1,
it will be corrected at the first run in the forward pass.
 */
{
    // Stack layer
    if (this->device.compare("cpu") == 0) {
        this->layers.push_back(layer);
    } else if (this->device.compare("cuda") == 0) {
        this->layers.push_back(layer->to_cuda());
    } else {
        LOG(LogLevel::ERROR, "Invalid device: [" + this->device + "]");
    }
}

void Sequential::set_buffer_size()
/*
 */
{
    for (auto &layer : this->layers) {
        int max_size = layer->get_max_num_states();
        this->z_buffer_size = std::max(max_size, this->z_buffer_size);
    }

    // Convert to the size that is multiple of PACK_SIZE
    if (this->z_buffer_size % PACK_SIZE != 0) {
        this->z_buffer_size =
            ((this->z_buffer_size + PACK_SIZE - 1) / PACK_SIZE) * PACK_SIZE;
    }
}

void Sequential::compute_input_output_size()
/* TODO: this function is prone to error. Needs to come up with something more
 * robust.
 */
{
    int in_width = this->layers.front()->in_width;
    int in_height = this->layers.front()->in_height;
    int in_depth = this->layers.front()->in_channels;

    for (size_t i = 0; i < this->layers.size(); i++) {
        InitArgs args = InitArgs(in_width, in_height, in_depth);
        this->layers[i]->compute_input_output_size(args);

        // For next iteration
        in_width = this->layers[i]->out_width;
        in_height = this->layers[i]->out_height;
        in_depth = this->layers[i]->out_channels;
    }
}

void Sequential::init_output_state_buffer()
/*
 */
{
    if (this->device.compare("cpu") == 0) {
        if (this->layers[0]->get_layer_type() == LayerType::SLSTM) {
            if (this->num_samples == 0 && this->training) {
                LOG(LogLevel::ERROR,
                    "num_samples was not initialized for smoothing.");
            }
            this->output_z_buffer = std::make_shared<SmoothingHiddenStates>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->num_samples);
            this->input_z_buffer = std::make_shared<SmoothingHiddenStates>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->num_samples);
        } else {
            this->output_z_buffer = std::make_shared<BaseHiddenStates>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->device_idx);
            this->input_z_buffer = std::make_shared<BaseHiddenStates>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->device_idx);
        }
        this->temp_states = std::make_shared<BaseTempStates>(
            this->z_buffer_size, this->z_buffer_block_size, this->device_idx);
    }
#ifdef USE_CUDA
    else if (this->device.compare("cuda") == 0) {
        if (this->layers[0]->get_layer_type() != LayerType::SLSTM) {
            this->output_z_buffer = std::make_shared<HiddenStateCuda>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->device_idx);
            this->input_z_buffer = std::make_shared<HiddenStateCuda>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->device_idx);
            this->temp_states = std::make_shared<TempStateCuda>(
                this->z_buffer_size, this->z_buffer_block_size,
                this->device_idx);
        } else {
            LOG(LogLevel::ERROR, "Smoothing feature does not support CUDA");
        }
    }
#endif
    else {
        LOG(LogLevel::ERROR, "Invalid device: [" + this->device + "]");
    }
}

void Sequential::init_delta_state_buffer()
/*
 */
{
    if (this->device.compare("cpu") == 0) {
        this->output_delta_z_buffer = std::make_shared<BaseDeltaStates>(
            this->z_buffer_size, this->z_buffer_block_size, this->device_idx);
        this->input_delta_z_buffer = std::make_shared<BaseDeltaStates>(
            this->z_buffer_size, this->z_buffer_block_size, this->device_idx);
    }
#ifdef USE_CUDA
    else if (this->device.compare("cuda") == 0) {
        this->output_delta_z_buffer = std::make_shared<DeltaStateCuda>(
            this->z_buffer_size, this->z_buffer_block_size, this->device_idx);
        this->input_delta_z_buffer = std::make_shared<DeltaStateCuda>(
            this->z_buffer_size, this->z_buffer_block_size, this->device_idx);
    }
#endif
    else {
        LOG(LogLevel::ERROR, "Invalid device: [" + this->device + "]");
    }
}

void Sequential::set_threads(unsigned int num_threads)
/*
 */
{
    this->num_threads = num_threads;
    for (auto &layer : this->layers) {
        layer->set_threads(num_threads);
    }
}

void Sequential::train() {
    this->training = true;
    for (auto &layer : this->layers) {
        layer->train();
    }
}

void Sequential::eval() {
    this->training = false;
    for (auto &layer : this->layers) {
        layer->eval();
    }
}

std::string Sequential::get_device()
/*
 */
{
    for (auto &layer : this->layers) {
        auto layer_device = layer->get_device();
        if (layer_device != this->device) {
            return layer_device;
        }
    }
    return this->device;
}

void Sequential::forward(const std::vector<float> &mu_x,
                         const std::vector<float> &var_x,
                         bool propagate_movable_variance) {
    int input_size = this->layers.front()->get_input_size();

    if (mu_x.size() % input_size != 0) {
        LOG(LogLevel::ERROR, "Input size mismatch: expected multiple of " +
                                 std::to_string(input_size) + ", got " +
                                 std::to_string(mu_x.size()));
    }

    int batch_size = mu_x.size() / input_size;
    std::vector<int> shapes = {batch_size, input_size};

    this->forward_ptr(mu_x.data(), var_x.empty() ? nullptr : var_x.data(),
                      mu_x.size(), var_x.size(), shapes,
                      propagate_movable_variance);
}

void Sequential::forward(const std::vector<float> &mu_x,
                         const std::vector<float> &var_x,
                         const std::vector<int> &shapes,
                         bool propagate_movable_variance) {
    this->forward_ptr(mu_x.data(), var_x.empty() ? nullptr : var_x.data(),
                      mu_x.size(), var_x.size(), shapes,
                      propagate_movable_variance);
}

void Sequential::forward_ptr(const float *mu_x, const float *var_x,
                             size_t n_mu, size_t n_var,
                             const std::vector<int> &shapes,
                             bool propagate_movable_variance) {
    if (shapes.size() < 2 || shapes.size() > 5) {
        LOG(LogLevel::ERROR,
            "Invalid shapes size: expected 2-5 dimensions, got " +
                std::to_string(shapes.size()));
    }

    int batch_size = shapes[0];
    int seq_len = 1;
    int channels = 1;
    int height = 1;
    int width = 1;

    switch (shapes.size()) {
        case 2:
            break;
        case 3:
            seq_len = shapes[1];
            break;
        case 4:
            channels = shapes[1];
            height = shapes[2];
            width = shapes[3];
            break;
        case 5:
            seq_len = shapes[1];
            channels = shapes[2];
            height = shapes[3];
            width = shapes[4];
            break;
    }

    size_t expected_size = 1;
    for (int dim : shapes) {
        expected_size *= static_cast<size_t>(dim);
    }
    if (n_mu != expected_size) {
        std::string msg = "Input size mismatch: expected " +
                          std::to_string(expected_size) + " from shapes [";
        for (size_t i = 0; i < shapes.size(); i++) {
            msg += std::to_string(shapes[i]);
            if (i + 1 < shapes.size()) msg += ", ";
        }
        msg += "], got " + std::to_string(n_mu);
        LOG(LogLevel::ERROR, msg);
    }

    if (this->z_buffer_block_size == 0) {
        this->z_buffer_block_size = batch_size;
        this->z_buffer_seq_len = seq_len;
        this->z_buffer_size = batch_size * seq_len * this->z_buffer_size;

        this->init_output_state_buffer();
        if (this->training) {
            this->init_delta_state_buffer();
        }
    }

    if (this->training && this->input_delta_z_buffer == nullptr) {
        this->init_delta_state_buffer();
    }

    if (batch_size != this->z_buffer_block_size ||
        seq_len != this->z_buffer_seq_len) {
        int old_per_sample_size =
            this->z_buffer_size /
            (this->z_buffer_block_size * this->z_buffer_seq_len);
        this->z_buffer_size = batch_size * seq_len * old_per_sample_size;
        this->z_buffer_block_size = batch_size;
        this->z_buffer_seq_len = seq_len;

        this->input_z_buffer->set_size(this->z_buffer_size, batch_size);
        this->output_z_buffer->set_size(this->z_buffer_size, batch_size);
        if (this->input_delta_z_buffer != nullptr) {
            this->input_delta_z_buffer->set_size(this->z_buffer_size,
                                                 batch_size);
            this->output_delta_z_buffer->set_size(this->z_buffer_size,
                                                  batch_size);
        }
    }

#ifdef USE_CUDA
    if (this->device == "cuda") {
        auto *cu_in =
            dynamic_cast<HiddenStateCuda *>(this->input_z_buffer.get());
        cu_in->set_input_x_ptr(mu_x, (n_var > 0) ? var_x : nullptr, n_mu,
                               batch_size, seq_len);
    } else
#endif
    {
        std::vector<float> mu_vec(mu_x, mu_x + n_mu);
        std::vector<float> var_vec;
        if (var_x != nullptr && n_var > 0) {
            var_vec.assign(var_x, var_x + n_var);
        }
        this->input_z_buffer->set_input_x(mu_vec, var_vec, batch_size, seq_len);
    }

    this->input_z_buffer->width = width;
    this->input_z_buffer->height = height;
    this->input_z_buffer->depth = channels;

    bool use_nu =
        this->capfree_enabled() && this->training && propagate_movable_variance;
    if (use_nu) {
        this->capfree_prepare_nu(n_mu, batch_size, seq_len);
    }

    for (auto &layer : this->layers) {
        auto *current_layer = layer.get();
        if (use_nu) {
            capfree_forward_layer(*current_layer, *this->input_z_buffer,
                                  *this->output_z_buffer, *this->temp_states,
                                  this->nu_in_buffer.get(),
                                  this->nu_out_buffer.get());
            std::swap(this->nu_in_buffer, this->nu_out_buffer);
        } else {
            current_layer->forward(*this->input_z_buffer,
                                   *this->output_z_buffer, *this->temp_states);
        }
        std::swap(this->input_z_buffer, this->output_z_buffer);
    }

    std::swap(this->output_z_buffer, this->input_z_buffer);
    if (use_nu) {
        std::swap(this->nu_out_buffer, this->nu_in_buffer);
    }
    this->output_z_buffer->host_stale = this->device.compare("cuda") == 0;
}

void Sequential::forward(BaseHiddenStates &input_states)
/*This function is used for forward pass with hidden states as input applied for
 * connection for two sequential models
 */
{
    int batch_size = input_states.block_size;
    int seq_len = input_states.seq_len;

    if (this->z_buffer_block_size == 0) {
        this->z_buffer_block_size = batch_size;
        this->z_buffer_seq_len = seq_len;
        this->z_buffer_size = batch_size * seq_len * this->z_buffer_size;

        this->init_output_state_buffer();
        if (this->training) {
            this->init_delta_state_buffer();
        }
    }

    // Reallocate if batch size or seq_len changes
    if (batch_size != this->z_buffer_block_size ||
        seq_len != this->z_buffer_seq_len) {
        int old_per_sample_size =
            this->z_buffer_size /
            (this->z_buffer_block_size * this->z_buffer_seq_len);
        this->z_buffer_size = batch_size * seq_len * old_per_sample_size;
        this->z_buffer_block_size = batch_size;
        this->z_buffer_seq_len = seq_len;

        this->input_z_buffer->set_size(this->z_buffer_size, batch_size);
        if (this->training) {
            this->input_delta_z_buffer->set_size(this->z_buffer_size,
                                                 batch_size);
            this->output_delta_z_buffer->set_size(this->z_buffer_size,
                                                  batch_size);
        }
    }

    auto *first_layer = this->layers[0].get();
    first_layer->forward(input_states, *this->input_z_buffer,
                         *this->temp_states);

    for (int i = 1; i < this->layers.size(); i++) {
        auto *current_layer = this->layers[i].get();

        current_layer->forward(*this->input_z_buffer, *this->output_z_buffer,
                               *this->temp_states);

        std::swap(this->input_z_buffer, this->output_z_buffer);
    }
    // Output buffer is considered as the final output of network
    std::swap(this->output_z_buffer, this->input_z_buffer);
    this->output_z_buffer->host_stale = this->device.compare("cuda") == 0;
}

void Sequential::backward()
/*
 */
{
    // Hidden layers
    for (auto layer = this->layers.rbegin(); layer != this->layers.rend() - 1;
         ++layer) {
        auto *current_layer = layer->get();

        // Backward pass for hidden states
        current_layer->backward(*this->input_delta_z_buffer,
                                *this->output_delta_z_buffer,
                                *this->temp_states);

        // Pass new input data for next iteration
        if (current_layer->get_layer_type() != LayerType::Activation) {
            std::swap(this->input_delta_z_buffer, this->output_delta_z_buffer);
        }
    }

    // State update for input layer
    this->layers[0]->backward(*this->input_delta_z_buffer,
                              *this->output_delta_z_buffer, *this->temp_states,
                              this->input_state_update);
}

std::tuple<std::vector<float>, std::vector<float>> Sequential::smoother()
/*
 */
{
    std::vector<float> mu_zo_smooths, var_zo_smooths;
    std::vector<float> mu_h_smooths_last_slstm, var_h_smooths_lastm_slstm;
    // Hidden layers
    for (auto layer = this->layers.begin(); layer != this->layers.end();
         layer++) {
        auto *current_layer = layer->get();
        if (current_layer->get_layer_type() == LayerType::SLSTM) {
            auto *slstm_layer = dynamic_cast<SLSTM *>(current_layer);
            slstm_layer->smoother();
            mu_h_smooths_last_slstm = slstm_layer->smooth_states.mu_h_smooths;
            var_h_smooths_lastm_slstm =
                slstm_layer->smooth_states.var_h_smooths;
        } else if (current_layer->get_layer_type() == LayerType::SLinear) {
            auto *slinear_layer = dynamic_cast<SLinear *>(current_layer);
            slinear_layer->smoother(mu_h_smooths_last_slstm,
                                    var_h_smooths_lastm_slstm);
            mu_zo_smooths = slinear_layer->smooth_states.mu_zo_smooths;
            var_zo_smooths = slinear_layer->smooth_states.var_zo_smooths;
        }
    }
    return std::make_tuple(mu_zo_smooths, var_zo_smooths);
}

void Sequential::step()
/*
 */
{
    for (const auto &layer : this->layers) {
        layer->update_weights();
        layer->update_biases();
        for_each_leaf_layer(layer.get(),
                            [](BaseLayer &leaf) { leaf.apply_var_decay(); });
    }
}

void Sequential::set_output_indices(const std::vector<int> &unit_idx, int n_obs)
/*
 */
{
    this->layers.back()->set_output_indices(unit_idx, n_obs);
}

void Sequential::set_tf32(bool on)
/*TF32 tensor cores for the cuBLAS GEMMs of every CUDA Conv2d and Linear layer.
Applies to the current layers, so call it after to_device.
 */
{
    for (auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(),
                            [on](BaseLayer &leaf) { leaf.set_tf32(on); });
    }
}

void Sequential::set_lowrank_norm(bool on)
/*Enable or disable exact low-rank normalization Jacobians (Rank-2 BN/LN,
Rank-1 RMSNorm/Attention Softmax) on all leaf layers.
 */
{
    for (auto &layer : this->layers) {
        for_each_leaf_layer(
            layer.get(), [on](BaseLayer &leaf) { leaf.set_lowrank_norm(on); });
    }
}

void Sequential::set_batch_update(const std::string &rule) {
    if (rule != "capped" && rule != "capfree" && rule != "capfree_var") {
        LOG(LogLevel::ERROR,
            "Invalid batch_update: [" + rule +
                "]. Options: capped, capfree, capfree_var.");
    }
    this->batch_update = rule;
    this->capfree_stats.clear();
}

void Sequential::set_capfree_obs_mode(const std::string &mode) {
    if (mode != "gaussian" && mode != "rank1" && mode != "categorical") {
        LOG(LogLevel::ERROR,
            "Invalid capfree_obs_mode: [" + mode +
                "]. Options: gaussian, rank1, categorical.");
    }
    this->capfree_obs_mode = mode;
}

bool Sequential::capfree_enabled() const {
    return this->batch_update != "capped";
}

bool Sequential::capfree_use_fused() const {
    if (this->device != "cuda") return false;
    const char *env = std::getenv("CUTAGI_CAPFREE_FUSED");
    if (env != nullptr && env[0] == '0') return false;
    for (const auto &layer : this->layers) {
        if (!layer->capfree_fused_supported()) return false;
    }
    return true;
}

void Sequential::capfree_prepare_nu(size_t n_in, int batch_size, int seq_len) {
    if (this->nu_in_buffer == nullptr) {
        if (this->device == "cpu") {
            this->nu_in_buffer = std::make_shared<BaseHiddenStates>(
                this->z_buffer_size, batch_size, this->device_idx);
            this->nu_out_buffer = std::make_shared<BaseHiddenStates>(
                this->z_buffer_size, batch_size, this->device_idx);
        }
#ifdef USE_CUDA
        else {
            this->nu_in_buffer = std::make_shared<HiddenStateCuda>(
                this->z_buffer_size, batch_size, this->device_idx);
            this->nu_out_buffer = std::make_shared<HiddenStateCuda>(
                this->z_buffer_size, batch_size, this->device_idx);
        }
#endif
    } else {
        this->nu_in_buffer->set_size(this->z_buffer_size, batch_size);
        this->nu_out_buffer->set_size(this->z_buffer_size, batch_size);
    }
    this->nu_in_buffer->seq_len = seq_len;
    this->nu_out_buffer->seq_len = seq_len;

    if (this->device == "cpu") {
        std::fill(this->nu_in_buffer->var_a.begin(),
                  this->nu_in_buffer->var_a.begin() + n_in, 0.0f);
    }
#ifdef USE_CUDA
    else {
        auto *cu_nu =
            dynamic_cast<HiddenStateCuda *>(this->nu_in_buffer.get());
        cudaMemsetAsync(cu_nu->d_var_a, 0, n_in * sizeof(float));
    }
#endif
}

void Sequential::capfree_set_output_delta(const std::vector<float> &delta_mu,
                                          const std::vector<float> &delta_var) {
    size_t n = delta_mu.size();
    auto &buffer = *this->input_delta_z_buffer;
#ifdef USE_CUDA
    if (this->device == "cuda") {
        auto *cu_delta = dynamic_cast<DeltaStateCuda *>(&buffer);
        cudaMemcpy(cu_delta->d_delta_mu, delta_mu.data(), n * sizeof(float),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(cu_delta->d_delta_var, delta_var.data(), n * sizeof(float),
                   cudaMemcpyHostToDevice);
        return;
    }
#endif
    std::copy(delta_mu.begin(), delta_mu.end(), buffer.delta_mu.begin());
    std::copy(delta_var.begin(), delta_var.end(), buffer.delta_var.begin());
}

void Sequential::capfree_set_output_channels(
    const std::vector<float> &delta_mu, const std::vector<float> &delta_var,
    int n_mu, int n_var) {
#ifdef USE_CUDA
    auto *cu_in =
        dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get());
    auto *cu_out =
        dynamic_cast<DeltaStateCuda *>(this->output_delta_z_buffer.get());
    size_t n = delta_mu.size() / static_cast<size_t>(n_mu);
    cu_in->cf_set_channels(n_mu, n_var);
    cu_out->cf_set_channels(n_mu, n_var);
    for (int c = 0; c < n_mu; c++) {
        cudaMemcpy(cu_in->cf_mu(c), delta_mu.data() + c * n, n * sizeof(float),
                   cudaMemcpyHostToDevice);
    }
    for (int c = 0; c < n_var; c++) {
        cudaMemcpy(cu_in->cf_var(c), delta_var.data() + c * n,
                   n * sizeof(float), cudaMemcpyHostToDevice);
    }
#endif
}

void Sequential::capfree_finish_step(double numer, double denom_noise,
                                     double r_dot_u_val, double noise_val,
                                     double cat_h_eff, double cat_nuh_min,
                                     bool is_cat_ep) {
    double q = 0.0;
    bool layer_alpha_on = (this->device == "cuda" &&
                           this->capfree_layer_alpha_mode > 0 &&
                           this->capfree_layer_alpha_p != 0.0f);
    std::vector<BaseLayer *> la_leaves;
    std::vector<float> la_w;
    float la_wmin = 1.0f, la_wmax = 1.0f;

#ifdef USE_CUDA
    if (layer_alpha_on) {
        for (auto &layer : this->layers) {
            if (layer->param_update) layer->capfree_collect_leaves(la_leaves);
        }
        size_t L = la_leaves.size();
        std::vector<double> q_leaves(L, 0.0);
        if (L > 0) {
            double *d_q = capfree_cuda_energy_vec_reset(L);
            for (size_t i = 0; i < L; i++) {
                la_leaves[i]->capfree_energy_into(d_q + i);
            }
            capfree_cuda_energy_vec_read(d_q, q_leaves);
        }
        for (size_t i = 0; i < L; i++) q += q_leaves[i];

        la_w.assign(L, 1.0f);
        int mode = this->capfree_layer_alpha_mode;
        double p = static_cast<double>(this->capfree_layer_alpha_p);
        double clip =
            std::max(1.0, static_cast<double>(this->capfree_layer_alpha_clip));
        std::vector<bool> active(L, false);
        std::vector<double> dens(L, 0.0);
        double log_sum = 0.0;
        int n_act = 0;
        double q_act = 0.0;
        for (size_t i = 0; i < L; i++) {
            size_t ni = la_leaves[i]->num_weights +
                        (la_leaves[i]->bias ? la_leaves[i]->num_biases : 0);
            bool is_act = (mode == 2)
                              ? (ni > 0)
                              : (la_leaves[i]->get_layer_type() ==
                                 LayerType::Conv2d);
            active[i] = is_act;
            if (!is_act) continue;
            q_act += q_leaves[i];
            if (q_leaves[i] > 0.0 && std::isfinite(q_leaves[i])) {
                double d = q_leaves[i] /
                           static_cast<double>(std::max<size_t>(ni, 1));
                if (d > 0.0 && std::isfinite(d)) {
                    dens[i] = d;
                    log_sum += std::log(d);
                    n_act++;
                }
            }
        }
        if (n_act > 0 && q_act > 0.0) {
            double gmean = std::exp(log_sum / n_act);
            double denom_w = 0.0;
            for (size_t i = 0; i < L; i++) {
                if (!active[i]) continue;
                double wi = 1.0;
                if (dens[i] > 0.0) {
                    wi = std::pow(gmean / dens[i], p);
                    wi = std::min(std::max(wi, 1.0 / clip), clip);
                }
                la_w[i] = static_cast<float>(wi);
                denom_w += wi * wi * q_leaves[i];
            }
            if (denom_w > 0.0 && std::isfinite(denom_w)) {
                double sc = std::sqrt(q_act / denom_w);
                la_wmin = 1e30f;
                la_wmax = 0.0f;
                for (size_t i = 0; i < L; i++) {
                    if (!active[i]) continue;
                    la_w[i] = static_cast<float>(la_w[i] * sc);
                    if (la_w[i] < la_wmin) la_wmin = la_w[i];
                    if (la_w[i] > la_wmax) la_wmax = la_w[i];
                }
            }
        }
    } else
#endif
    {
#ifdef USE_CUDA
        if (this->device == "cuda") capfree_cuda_energy_reset();
#endif
        for (auto &layer : this->layers) {
            if (layer->param_update) q += layer->capfree_energy();
        }
#ifdef USE_CUDA
        if (this->device == "cuda") q += capfree_cuda_energy_total();
#endif
    }

    double denom =
        is_cat_ep ? (std::max(cat_h_eff * q, cat_nuh_min) + denom_noise)
                  : (q + denom_noise);
    float alpha = 0.0f;
    if (denom > 0.0 && std::isfinite(denom)) {
        alpha = static_cast<float>(numer / denom);
    }
    if (!std::isfinite(alpha)) alpha = 0.0f;

    float var_scale =
        (this->batch_update == "capfree_var") ? std::min(alpha, 1.0f) : 1.0f;
    float alpha_mean = alpha * this->capfree_step_scale;

#ifdef USE_CUDA
    if (this->device == "cuda") {
        capfree_cuda_set_extras(this->capfree_wd, this->capfree_wd_bn,
                                this->capfree_bn_mult,
                                this->capfree_prec_forget,
                                this->capfree_prec_temp,
                                this->capfree_prec_forget_head,
                                this->capfree_prec_temp_head,
                                this->capfree_head_alpha_cap,
                                this->capfree_head_prior_frac);
    }
#endif
    if (layer_alpha_on) {
        for (size_t i = 0; i < la_leaves.size(); i++) {
            la_leaves[i]->capfree_apply(alpha_mean * la_w[i], var_scale);
        }
    } else {
        for (auto &layer : this->layers) {
            if (layer->param_update) {
                layer->capfree_apply(alpha_mean, var_scale);
            }
        }
    }
#ifdef USE_CUDA
    if (this->device == "cuda") {
        capfree_cuda_set_extras(0.0f, 0.0f, 1.0f, 0.0f, 1.0f, -1.0f, -1.0f);
    }
#endif

    this->capfree_stats.clear();
    this->capfree_stats["alpha"] = alpha;
    this->capfree_stats["Q"] = static_cast<float>(q);
    this->capfree_stats["r_dot_u"] = static_cast<float>(r_dot_u_val);
    this->capfree_stats["noise"] = static_cast<float>(noise_val);
    if (layer_alpha_on) {
        this->capfree_stats["la_wmin"] = la_wmin;
        this->capfree_stats["la_wmax"] = la_wmax;
    }
}

void Sequential::capfree_update(const std::vector<float> &mu_obs,
                                const std::vector<float> &var_obs,
                                const std::vector<int> &selected_idx) {
    if (!this->capfree_enabled()) {
        LOG(LogLevel::ERROR,
            "capfree_update requires batch_update = 'capfree'.");
    }
    if (this->nu_out_buffer == nullptr) {
        LOG(LogLevel::ERROR,
            "capfree_update requires a forward pass in training mode first.");
    }
    auto &out = *this->output_z_buffer;
    int B = out.block_size * out.seq_len;
    int C = out.actual_size;
    int n = B * C;

    this->input_delta_z_buffer->block_size = out.block_size;
    this->input_delta_z_buffer->seq_len = out.seq_len;
    this->input_delta_z_buffer->actual_size = out.actual_size;
    this->output_delta_z_buffer->block_size = out.block_size;
    this->output_delta_z_buffer->seq_len = out.seq_len;

    bool use_cat_ep =
        (this->capfree_obs_mode == "categorical" && selected_idx.empty());

#ifdef USE_CUDA
    // Fast GPU-native Exact Categorical Laplace-EP (zero D2H of logits/probs)
    if (use_cat_ep && this->device == "cuda") {
        if (static_cast<int>(mu_obs.size()) != n ||
            static_cast<int>(var_obs.size()) != n) {
            LOG(LogLevel::ERROR, "capfree_update: expected " +
                                     std::to_string(n) + " observations, got " +
                                     std::to_string(mu_obs.size()));
        }
        auto *cu_out = dynamic_cast<HiddenStateCuda *>(&out);
        auto *cu_pre =
            dynamic_cast<HiddenStateCuda *>(this->input_z_buffer.get());
        auto *cu_pnu =
            dynamic_cast<HiddenStateCuda *>(this->nu_in_buffer.get());
        auto *cu_din =
            dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get());
        auto *cu_dout =
            dynamic_cast<DeltaStateCuda *>(this->output_delta_z_buffer.get());

        CatEpStats st;
        if (this->capfree_use_fused()) {
            cu_din->cf_set_channels(1, 2);
            cu_dout->cf_set_channels(1, 2);
            st = capfree_cat_ep_dense_cuda(cu_out->d_mu_a, cu_pre->d_var_a,
                                           cu_pnu->d_var_a, mu_obs.data(),
                                           var_obs.data(), n, cu_din->cf_mu(0),
                                           cu_din->cf_var(0),
                                           cu_din->cf_var(1));
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_begin_fused();
            }
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_hold_fused();
            }
            cu_din->cf_release();
            cu_dout->cf_release();
        } else {
            st = capfree_cat_ep_dense_cuda(cu_out->d_mu_a, cu_pre->d_var_a,
                                           cu_pnu->d_var_a, mu_obs.data(),
                                           var_obs.data(), n,
                                           cu_din->d_delta_mu,
                                           cu_din->d_delta_var, nullptr);
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_hold_deltas();
            }
            capfree_cat_ep_floor_cuda(cu_out->d_mu_a, cu_pre->d_var_a,
                                      cu_pnu->d_var_a, 1.0f, var_obs.data(), n,
                                      cu_din->d_delta_mu, cu_din->d_delta_var);
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_store_floor();
            }
        }
        double h_eff = (st.sum_u2 > 0.0) ? (st.sum_hu2 / st.sum_u2) : 0.0;
        this->capfree_finish_step(st.sum_num, st.sum_npsi, st.sum_num,
                                  st.sum_npsi, h_eff, st.sum_nuh, true);
        return;
    }
#endif

    CapFreeMessage msg;
    msg.batch_size = B;
    msg.num_outputs = C;

    float nan = std::numeric_limits<float>::quiet_NaN();
    msg.y.assign(n, nan);
    msg.var_v.assign(n, nan);
    if (selected_idx.empty()) {
        if (static_cast<int>(mu_obs.size()) != n ||
            static_cast<int>(var_obs.size()) != n) {
            LOG(LogLevel::ERROR, "capfree_update: expected " +
                                     std::to_string(n) + " observations, got " +
                                     std::to_string(mu_obs.size()));
        }
        msg.y = mu_obs;
        msg.var_v = var_obs;
    } else {
        if (var_obs.size() != mu_obs.size()) {
            LOG(LogLevel::ERROR,
                "capfree_update: mu_obs and var_obs sizes differ.");
        }
        int n_enc = static_cast<int>(selected_idx.size()) / B;
        for (int b = 0; b < B; b++) {
            for (int k = 0; k < n_enc; k++) {
                int col = b * n_enc + k;
                int i = b * C + selected_idx[col] - 1;
                msg.y[i] = mu_obs[col];
                msg.var_v[i] = var_obs[col];
            }
        }
    }

    msg.mu_z.resize(n);
    msg.var_z.resize(n);
    msg.jcb.resize(n);
    msg.nu.resize(n);
#ifdef USE_CUDA
    if (this->device == "cuda") {
        auto *cu_out = dynamic_cast<HiddenStateCuda *>(&out);
        auto *cu_nu =
            dynamic_cast<HiddenStateCuda *>(this->nu_out_buffer.get());
        cudaMemcpy(msg.mu_z.data(), cu_out->d_mu_a, n * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(msg.var_z.data(), cu_out->d_var_a, n * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(msg.jcb.data(), cu_out->d_jcb, n * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(msg.nu.data(), cu_nu->d_var_a, n * sizeof(float),
                   cudaMemcpyDeviceToHost);
    } else
#endif
    {
        std::copy(out.mu_a.begin(), out.mu_a.begin() + n, msg.mu_z.begin());
        std::copy(out.var_a.begin(), out.var_a.begin() + n, msg.var_z.begin());
        std::copy(out.jcb.begin(), out.jcb.begin() + n, msg.jcb.begin());
        std::copy(this->nu_out_buffer->var_a.begin(),
                  this->nu_out_buffer->var_a.begin() + n, msg.nu.begin());
    }

    msg.compute();

    std::vector<float> ch_mu(static_cast<size_t>(n), 0.0f);
    std::vector<float> ch_var(2 * static_cast<size_t>(n), 0.0f);
    double cat_r_u = 0.0, cat_noise_e = 0.0, cat_h_eff = 1.0,
           cat_nuh_min = 0.0;

    if (use_cat_ep) {
        auto &pre_buf = *this->input_z_buffer;
        auto &pre_nu = *this->nu_in_buffer;
        double sum_u2 = 0.0, sum_hu2 = 0.0, sum_num = 0.0, sum_npsi = 0.0,
               sum_nuh = 0.0;
        for (int i = 0; i < n; i++) {
            if (!msg.valid[i]) continue;
            double p =
                std::min(std::max(static_cast<double>(msg.mu_z[i]), 0.0), 1.0);
            double y = static_cast<double>(msg.y[i]);
            double tau = std::max(static_cast<double>(msg.var_v[i]), 1e-12);
            double vz = std::max(static_cast<double>(pre_buf.var_a[i]), 0.0);
            double nuz = std::min(
                std::max(static_cast<double>(pre_nu.var_a[i]), 0.0), vz);
            double psiz = std::max(vz - nuz, 0.0);
            double h = p * (1.0 - p) / tau;
            double denom_i = 1.0 + vz * h;
            double denom_f = 1.0 + psiz * h;
            double u = (y - p) / (tau * denom_i);
            ch_mu[i] = static_cast<float>(u);
            ch_var[i] = -static_cast<float>(h / denom_i);
            ch_var[n + i] = -static_cast<float>(h / denom_f);
            double u2 = u * u;
            sum_u2 += u2;
            sum_hu2 += h * u2;
            sum_num += denom_i * u2;
            sum_npsi += denom_f * u2;
            sum_nuh += nuz * h * u2;
        }
        cat_r_u = sum_num;
        cat_noise_e = sum_npsi;
        cat_nuh_min = sum_nuh;
        cat_h_eff = (sum_u2 > 0.0) ? (sum_hu2 / sum_u2) : 0.0;
    } else if (this->capfree_obs_mode == "rank1" && selected_idx.empty()) {
        std::vector<float> remax_cdfn, remax_mu_mt;
        bool is_remax = false;
        if (!this->layers.empty()) {
#ifdef USE_CUDA
            if (auto *rc = dynamic_cast<RemaxCuda *>(
                    this->layers.back().get())) {
                remax_cdfn.resize(n);
                remax_mu_mt.resize(B);
                cudaMemcpy(remax_cdfn.data(), rc->d_jcb_m, n * sizeof(float),
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(remax_mu_mt.data(), rc->d_mu_mt, B * sizeof(float),
                           cudaMemcpyDeviceToHost);
                is_remax = true;
            }
#endif
            if (!is_remax) {
                if (auto *rh =
                        dynamic_cast<Remax *>(this->layers.back().get())) {
                    remax_cdfn.assign(rh->jcb_m.begin(),
                                      rh->jcb_m.begin() + n);
                    remax_mu_mt.assign(rh->mu_mt.begin(),
                                       rh->mu_mt.begin() + B);
                    is_remax = true;
                }
            }
        }
        for (int b = 0; b < B; b++) {
            double u_bar = 0.0, s_bar = 0.0, sf_bar = 0.0;
            for (int c = 0; c < C; c++) {
                int i = b * C + c;
                if (!msg.valid[i]) continue;
                double p = std::min(
                    std::max(static_cast<double>(msg.mu_z[i]), 0.0), 1.0);
                u_bar += p * msg.u[i];
                s_bar += p * p * msg.s[i];
                sf_bar += p * p * msg.s_floor[i];
            }
            double mt = is_remax ? std::max(static_cast<double>(remax_mu_mt[b]),
                                            1e-6)
                                 : 1.0;
            for (int c = 0; c < C; c++) {
                int i = b * C + c;
                if (!msg.valid[i]) continue;
                double p = std::min(
                    std::max(static_cast<double>(msg.mu_z[i]), 0.0), 1.0);
                double jr = is_remax ? (static_cast<double>(remax_cdfn[i]) / mt)
                                     : p;
                double j = jr * (1.0 - p);
                ch_mu[i] = static_cast<float>(jr * (msg.u[i] - u_bar));
                double off_s = std::max(s_bar - p * p * msg.s[i], 0.0);
                double off_sf = std::max(sf_bar - p * p * msg.s_floor[i], 0.0);
                ch_var[i] =
                    -static_cast<float>(j * j * msg.s[i] + jr * jr * off_s);
                ch_var[n + i] = -static_cast<float>(j * j * msg.s_floor[i] +
                                                    jr * jr * off_sf);
            }
        }
    } else {
        for (int i = 0; i < n; i++) {
            if (!msg.valid[i]) continue;
            float j = msg.jcb[i];
            ch_mu[i] = j * msg.u[i];
            ch_var[i] = -j * j * msg.s[i];
            ch_var[n + i] = -j * j * msg.s_floor[i];
        }
    }

    if (this->capfree_use_fused()) {
        this->capfree_set_output_channels(ch_mu, ch_var, 1, 2);
        for (auto &layer : this->layers) {
            if (layer->param_update) layer->capfree_begin_fused();
        }
        this->backward();
        for (auto &layer : this->layers) {
            if (layer->param_update) layer->capfree_hold_fused();
        }
#ifdef USE_CUDA
        dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get())
            ->cf_release();
        dynamic_cast<DeltaStateCuda *>(this->output_delta_z_buffer.get())
            ->cf_release();
#endif
    } else {
        std::vector<float> var_main(ch_var.begin(), ch_var.begin() + n);
        this->capfree_set_output_delta(ch_mu, var_main);
        this->backward();
        for (auto &layer : this->layers) {
            if (layer->param_update) layer->capfree_hold_deltas();
        }
        std::vector<float> zeros(n, 0.0f);
        std::vector<float> var_floor(ch_var.begin() + n, ch_var.end());
        this->capfree_set_output_delta(zeros, var_floor);
        this->backward();
        for (auto &layer : this->layers) {
            if (layer->param_update) layer->capfree_store_floor();
        }
    }

    if (use_cat_ep) {
        this->capfree_finish_step(cat_r_u, cat_noise_e, cat_r_u, cat_noise_e,
                                  cat_h_eff, cat_nuh_min, true);
    } else {
        this->capfree_finish_step(msg.r_dot_u, msg.noise_energy, msg.r_dot_u,
                                  msg.noise_energy, 1.0, 0.0, false);
    }
}

void Sequential::capfree_update_categorical(const std::vector<int> &labels,
                                            float tau) {
    if (!this->capfree_enabled()) {
        LOG(LogLevel::ERROR,
            "capfree_update_categorical requires batch_update = 'capfree'.");
    }
    if (this->nu_out_buffer == nullptr) {
        LOG(LogLevel::ERROR,
            "capfree_update_categorical requires a training forward pass.");
    }
    auto &out = *this->output_z_buffer;
    int B = out.block_size * out.seq_len;
    int C = out.actual_size;
    int n = B * C;
    if (static_cast<int>(labels.size()) != B) {
        LOG(LogLevel::ERROR, "capfree_update_categorical: expected " +
                                 std::to_string(B) + " labels, got " +
                                 std::to_string(labels.size()));
    }

    this->input_delta_z_buffer->block_size = out.block_size;
    this->input_delta_z_buffer->seq_len = out.seq_len;
    this->input_delta_z_buffer->actual_size = out.actual_size;
    this->output_delta_z_buffer->block_size = out.block_size;
    this->output_delta_z_buffer->seq_len = out.seq_len;

#ifdef USE_CUDA
    if (this->device == "cuda") {
        auto *cu_out = dynamic_cast<HiddenStateCuda *>(&out);
        auto *cu_pre =
            dynamic_cast<HiddenStateCuda *>(this->input_z_buffer.get());
        auto *cu_pnu =
            dynamic_cast<HiddenStateCuda *>(this->nu_in_buffer.get());
        auto *cu_din =
            dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get());
        auto *cu_dout =
            dynamic_cast<DeltaStateCuda *>(this->output_delta_z_buffer.get());

        CatEpStats st;
        if (this->capfree_use_fused()) {
            cu_din->cf_set_channels(1, 2);
            cu_dout->cf_set_channels(1, 2);
            st = capfree_cat_ep_labels_cuda(
                cu_out->d_mu_a, cu_pre->d_var_a, cu_pnu->d_var_a, labels.data(),
                tau, B, C, cu_din->cf_mu(0), cu_din->cf_var(0),
                cu_din->cf_var(1));
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_begin_fused();
            }
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_hold_fused();
            }
            cu_din->cf_release();
            cu_dout->cf_release();
        } else {
            st = capfree_cat_ep_labels_cuda(cu_out->d_mu_a, cu_pre->d_var_a,
                                            cu_pnu->d_var_a, labels.data(), tau,
                                            B, C, cu_din->d_delta_mu,
                                            cu_din->d_delta_var, nullptr);
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_hold_deltas();
            }
            capfree_cat_ep_floor_cuda(cu_out->d_mu_a, cu_pre->d_var_a,
                                      cu_pnu->d_var_a, tau, nullptr, n,
                                      cu_din->d_delta_mu, cu_din->d_delta_var);
            this->backward();
            for (auto &layer : this->layers) {
                if (layer->param_update) layer->capfree_store_floor();
            }
        }
        double h_eff = (st.sum_u2 > 0.0) ? (st.sum_hu2 / st.sum_u2) : 0.0;
        this->capfree_finish_step(st.sum_num, st.sum_npsi, st.sum_num,
                                  st.sum_npsi, h_eff, st.sum_nuh, true);
        return;
    }
#endif
    std::vector<float> y(n, 0.0f), var_v(n, tau);
    for (int b = 0; b < B; b++) {
        int c = labels[b];
        if (c >= 0 && c < C) y[b * C + c] = 1.0f;
    }
    std::string prev = this->capfree_obs_mode;
    this->capfree_obs_mode = "categorical";
    this->capfree_update(y, var_v);
    this->capfree_obs_mode = prev;
}

std::tuple<float, float, float> Sequential::categorical_metrics(
    const std::vector<int> &labels) {
    auto &out = *this->output_z_buffer;
    int B = out.block_size * out.seq_len;
    int C = out.actual_size;
#ifdef USE_CUDA
    if (this->device == "cuda") {
        auto *cu_out = dynamic_cast<HiddenStateCuda *>(&out);
        CatMetrics m =
            capfree_cat_metrics_cuda(cu_out->d_mu_a, labels.data(), B, C);
        return {m.ce_loss, m.err_rate, m.prob_sum};
    }
#endif
    double ce = 0.0, errs = 0.0, psum = 0.0;
    int valid = 0;
    for (int b = 0; b < B; b++) {
        int y = labels[b];
        if (y < 0 || y >= C) continue;
        const float *row = out.mu_a.data() + static_cast<size_t>(b) * C;
        int best = 0;
        float best_p = row[0];
        double rsum = 0.0;
        for (int c = 0; c < C; c++) {
            rsum += row[c];
            if (row[c] > best_p) {
                best_p = row[c];
                best = c;
            }
        }
        ce += -std::log(std::max(static_cast<double>(row[y]), 1e-12));
        if (best != y) errs += 1.0;
        psum += rsum;
        valid++;
    }
    float inv = valid > 0 ? (1.0f / valid) : 0.0f;
    return {static_cast<float>(ce * inv), static_cast<float>(errs * inv),
            static_cast<float>(psum * inv)};
}

std::vector<float> Sequential::capfree_norm_project(int mode) {
    std::vector<float> norms;
    for (auto &layer : this->layers) {
        if (layer->param_update) layer->capfree_norm_project(mode, norms);
    }
    return norms;
}

void Sequential::set_var_decay(float tau, float min_gain)
/*Decay var_w(n) = var_w(0) / (1 + n / tau), floored at min_gain * var_w(0), on
every weighted layer except the last one (the output layer, already contracted
by the backward pass). Call after to_device.
*/
{
    std::vector<BaseLayer *> leaves;
    for (const auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(), [&leaves](BaseLayer &leaf) {
            leaves.push_back(&leaf);
        });
    }
    while (!leaves.empty() && leaves.back()->num_weights == 0) {
        leaves.pop_back();
    }
    if (!leaves.empty()) leaves.pop_back();
    for (auto *leaf : leaves) leaf->set_var_decay(tau, min_gain);
}

void Sequential::set_cap_factor(float cap_factor)
/*Trust-region clip |delta_mu| <= sqrt(var) / cap_factor on every parameter,
replacing the batch-size heuristic. Applies to the current layers, so call it
after to_device.
*/
{
    for (const auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(), [cap_factor](BaseLayer &leaf) {
            leaf.fixed_cap_factor = cap_factor;
        });
    }
}

void Sequential::reset_lstm_states() {
    /*
     */
    for (auto &layer : this->layers) {
        if (layer->get_layer_type() != LayerType::LSTM) {
            continue;
        }

        if (this->device == "cpu") {
            if (auto *lstm = dynamic_cast<LSTM *>(layer.get())) {
                lstm->lstm_states.reset_zeros();
            }
        }
#ifdef USE_CUDA
        else if (this->device == "cuda") {
            if (auto *lstm = dynamic_cast<LSTMCuda *>(layer.get())) {
                lstm->lstm_state.to_host();
                lstm->lstm_state.reset_zeros();
                lstm->lstm_state.to_device();
            }
        }
#endif
    }
}

void Sequential::output_to_host() {
#ifdef USE_CUDA
    if (this->device.compare("cuda") == 0) {
        HiddenStateCuda *cu_output_states =
            dynamic_cast<HiddenStateCuda *>(this->output_z_buffer.get());
        cu_output_states->to_host(cu_output_states->block_size *
                                  cu_output_states->seq_len *
                                  cu_output_states->actual_size);
    }
#endif
}

void Sequential::delta_z_to_host() {
#ifdef USE_CUDA
    if (this->device.compare("cuda") == 0) {
        DeltaStateCuda *cu_input_delta_z =
            dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get());
        DeltaStateCuda *cu_output_delta_z =
            dynamic_cast<DeltaStateCuda *>(this->output_delta_z_buffer.get());

        cu_input_delta_z->to_host();
        cu_output_delta_z->to_host();
    }
#endif
}

void Sequential::set_delta_z(std::vector<float> &delta_mu,
                             std::vector<float> &delta_var)
/*
 */
{
    this->input_delta_z_buffer->delta_mu = delta_mu;
    this->input_delta_z_buffer->delta_var = delta_var;
    if (this->output_z_buffer != nullptr) {
        this->input_delta_z_buffer->block_size = this->output_z_buffer->block_size;
        this->input_delta_z_buffer->seq_len = this->output_z_buffer->seq_len;
        this->input_delta_z_buffer->actual_size = this->output_z_buffer->actual_size;
        this->output_delta_z_buffer->block_size = this->output_z_buffer->block_size;
        this->output_delta_z_buffer->seq_len = this->output_z_buffer->seq_len;
    }

#ifdef USE_CUDA
    if (this->device.compare("cuda") == 0) {
        DeltaStateCuda *cu_input_delta_z =
            dynamic_cast<DeltaStateCuda *>(this->input_delta_z_buffer.get());

        cu_input_delta_z->to_device();
    }
#endif
}

std::unordered_map<std::string, int> Sequential::get_neg_var_w_counter() {
    std::unordered_map<std::string, int> counter;
    for (const auto &layer : this->layers) {
        counter[layer->get_layer_info()] = layer->get_neg_var_w_counter();
    }
    return counter;
}
std::unordered_map<std::string, std::tuple<std::vector<std::vector<float>>,
                                           std::vector<std::vector<float>>,
                                           std::vector<std::vector<float>>,
                                           std::vector<std::vector<float>>>>
Sequential::get_norm_mean_var()
/*
 */
{
    // Define dictionary to store the mean and variance of each layer
    std::unordered_map<std::string, std::tuple<std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>>>
        norm_mean_var;
    for (int i = 0; i < this->layers.size(); i++) {
        auto layer = this->layers[i];
        std::string layer_name =
            layer->get_layer_info() + "_" + std::to_string(i);

        std::vector<std::vector<float>> mu_ra, var_ra, mu_norm, var_norm;
        std::tie(mu_ra, var_ra, mu_norm, var_norm) = layer->get_norm_mean_var();
        // check if the mu_ra is empty
        if (mu_ra.empty()) {
            continue;
        }
        norm_mean_var[layer_name] =
            std::make_tuple(mu_ra, var_ra, mu_norm, var_norm);
    }
    return norm_mean_var;
}

// Utility function to get layer stack info
std::string Sequential::get_layer_stack_info() const {
    std::stringstream ss;
    for (const auto &layer : this->layers) {
        if (layer) {
            ss << layer->get_layer_info() << "\n";
        }
    }
    return ss.str();
}

void Sequential::preinit_layer() {
    for (const auto &layer : this->layers) {
        if (layer) {
            layer->preinit_layer();
        }
    }
}

void Sequential::save(const std::string &filename)
/**/
{
    // Extract the directory path from the filename
    std::string directory = filename.substr(0, filename.find_last_of("\\/"));
    create_directory(directory);

    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG(LogLevel::ERROR, "Failed to open file for saving");
        return;
    }

    for (const auto &layer : layers) {
        layer->save(file);
    }
    // Trailer after the parameters, so files without it still load.
    for (const auto &layer : layers) {
        for_each_leaf_layer(layer.get(), [&file](BaseLayer &leaf) {
            file.write(reinterpret_cast<const char *>(&leaf.n_var_decay),
                       sizeof(leaf.n_var_decay));
        });
    }
    file.close();
}

void Sequential::load(const std::string &filename)
/**/
{
    // Precalculate layer's properties e.g., number of parameres to load the
    // saved model
    this->preinit_layer();

    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG(LogLevel::ERROR, "Failed to open file for loading");
        return;
    }

    for (auto &layer : layers) {
        layer->load(file);
    }
    if (file.peek() != std::ifstream::traits_type::eof()) {
        for (auto &layer : layers) {
            for_each_leaf_layer(layer.get(), [&file](BaseLayer &leaf) {
                file.read(reinterpret_cast<char *>(&leaf.n_var_decay),
                          sizeof(leaf.n_var_decay));
            });
        }
    }
    file.close();
}

void Sequential::save_csv(const std::string &filename)
/*
This allows saving network's parameters in csv so that
    (1) we can test on the previous version
    (2) we have a human-readable of weights and biases
*/
{
    // Extract the directory path from the filename
    std::string directory = filename.substr(0, filename.find_last_of("\\/"));
    create_directory(directory);

    // Initialize the size counters
    size_t total_mu_w_size = 0, total_var_w_size = 0, total_mu_b_size = 0,
           total_var_b_size = 0;

    // Calculate the total size needed for each vector
    for (const auto &layer : this->layers) {
        total_mu_w_size += layer->mu_w.size();
        total_var_w_size += layer->var_w.size();
        total_mu_b_size += layer->mu_b.size();
        total_var_b_size += layer->var_b.size();
    }

    // Allocate data vectors
    std::vector<float> mu_w, var_w, mu_b, var_b;
    mu_w.reserve(total_mu_w_size);
    var_w.reserve(total_var_w_size);
    mu_b.reserve(total_mu_b_size);
    var_b.reserve(total_var_b_size);

    // Concatenate layer parameters
    for (const auto &layer : this->layers) {
        mu_w.insert(mu_w.end(), layer->mu_w.begin(), layer->mu_w.end());
        var_w.insert(var_w.end(), layer->var_w.begin(), layer->var_w.end());
        mu_b.insert(mu_b.end(), layer->mu_b.begin(), layer->mu_b.end());
        var_b.insert(var_b.end(), layer->var_b.begin(), layer->var_b.end());
    }

    // Save parameters to csv
    std::string mu_w_path = filename + "_1_mw.csv";
    std::string var_w_path = filename + "_2_Sw.csv";
    std::string mu_b_path = filename + "_3_mb.csv";
    std::string var_b_path = filename + "_4_Sb.csv";

    write_csv(mu_w_path, mu_w);
    write_csv(var_w_path, var_w);
    write_csv(mu_b_path, mu_b);
    write_csv(var_b_path, var_b);
}

void Sequential::load_csv(const std::string &filename)
/*
 */
{
    // Count number of weights & biases for the entire network
    int num_weights = 0, num_biases = 0;
    for (auto &layer : this->layers) {
        num_weights += layer->mu_w.size();
        num_biases += layer->mu_b.size();
    }

    // Define the global weight & bias vectors
    std::vector<float> mu_w(num_weights);
    std::vector<float> var_w(num_weights);
    std::vector<float> mu_b(num_biases);
    std::vector<float> var_b(num_biases);

    // Read data from csv
    std::string mu_w_path = filename + "_1_mw.csv";
    std::string var_w_path = filename + "_2_Sw.csv";
    std::string mu_b_path = filename + "_3_mb.csv";
    std::string var_b_path = filename + "_4_Sb.csv";

    read_csv(mu_w_path, mu_w, 1, false);
    read_csv(var_w_path, var_w, 1, false);
    read_csv(mu_b_path, mu_b, 1, false);
    read_csv(var_b_path, var_b, 1, false);

    // Distribute parameter for each layer
    int weight_start_idx = 0, bias_start_idx = 0;
    for (auto &layer : this->layers) {
        std::copy(mu_w.begin() + weight_start_idx,
                  mu_w.begin() + weight_start_idx + layer->mu_w.size(),
                  layer->mu_w.begin());
        std::copy(var_w.begin() + weight_start_idx,
                  var_w.begin() + weight_start_idx + layer->var_w.size(),
                  layer->var_w.begin());
        std::copy(mu_b.begin() + bias_start_idx,
                  mu_b.begin() + bias_start_idx + layer->mu_b.size(),
                  layer->mu_b.begin());
        std::copy(var_b.begin() + bias_start_idx,
                  var_b.begin() + bias_start_idx + layer->var_b.size(),
                  layer->var_b.begin());

        weight_start_idx += layer->mu_w.size();
        bias_start_idx += layer->mu_b.size();
    }
}

std::vector<ParameterTuple> Sequential::parameters() {
    std::vector<ParameterTuple> params;
    for (auto &layer : layers) {
        if (layer->get_layer_type() != LayerType::Activation &&
            layer->get_layer_type() != LayerType::Pool2d) {
            auto layer_params = layer->parameters();
            params.insert(params.end(), layer_params.begin(),
                          layer_params.end());
        }
    }
    return params;
}

ParameterMap Sequential::state_dict() {
    ParameterMap state_dict;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &layer = this->layers[i];
        if (layer->get_layer_type() != LayerType::Activation &&
            layer->get_layer_type() != LayerType::Pool2d) {
            auto params = layer->get_parameters_as_map(std::to_string(i));
            state_dict.insert(params.begin(), params.end());
        }
    }
    return state_dict;
}

void Sequential::load_state_dict(const ParameterMap &state_dict) {
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &layer = this->layers[i];
        if (layer->get_layer_type() != LayerType::Activation &&
            layer->get_layer_type() != LayerType::Pool2d) {
            layer->load_parameters_from_map(state_dict, std::to_string(i));
        }
    }
}

void Sequential::params_from(const Sequential &model_ref) {
    if (this->layers.size() != model_ref.layers.size()) {
        LOG(LogLevel::ERROR, "Model architecture is different.");
    }

    // TODO: need to add more checks before copying
    for (int i = 0; i < this->layers.size(); i++) {
        if (this->layers[i]->mu_w.size() == 0) {
            this->layers[i]->mu_w.resize(model_ref.layers[i]->mu_w.size());
            this->layers[i]->var_w.resize(model_ref.layers[i]->var_w.size());
            this->layers[i]->mu_b.resize(model_ref.layers[i]->mu_b.size());
            this->layers[i]->var_b.resize(model_ref.layers[i]->var_b.size());
        }
        this->layers[i]->num_weights = model_ref.layers[i]->num_weights;
        this->layers[i]->num_biases = model_ref.layers[i]->num_biases;

        this->layers[i]->mu_w = model_ref.layers[i]->mu_w;
        this->layers[i]->var_w = model_ref.layers[i]->var_w;
        this->layers[i]->mu_b = model_ref.layers[i]->mu_b;
        this->layers[i]->var_b = model_ref.layers[i]->var_b;
    }
}

// Python Wrapper (zero-copy into CUDA pinned staging buffer)
void Sequential::forward_py(pybind11::array_t<float> mu_a_np,
                            pybind11::array_t<float> var_a_np,
                            bool propagate_movable_variance) {
    auto mu_c = pybind11::array_t<float, pybind11::array::c_style |
                                             pybind11::array::forcecast>::
        ensure(mu_a_np);
    auto mu_a_buf = mu_c.request();
    const float *mu_a_ptr = static_cast<const float *>(mu_a_buf.ptr);
    size_t n_mu = static_cast<size_t>(mu_a_buf.size);

    pybind11::array_t<float,
                      pybind11::array::c_style | pybind11::array::forcecast>
        var_c;
    const float *var_a_ptr = nullptr;
    size_t n_var = 0;
    if (var_a_np.size() > 0) {
        var_c = pybind11::array_t<float, pybind11::array::c_style |
                                             pybind11::array::forcecast>::
            ensure(var_a_np);
        auto var_a_buf = var_c.request();
        var_a_ptr = static_cast<const float *>(var_a_buf.ptr);
        n_var = static_cast<size_t>(var_a_buf.size);
    }

    std::vector<int> shapes;
    if (mu_a_buf.ndim > 1) {
        shapes.resize(mu_a_buf.ndim);
        for (int i = 0; i < mu_a_buf.ndim; i++) {
            shapes[i] = static_cast<int>(mu_a_buf.shape[i]);
        }
    } else {
        int in_sz = this->layers.front()->get_input_size();
        if (n_mu % static_cast<size_t>(in_sz) != 0) {
            LOG(LogLevel::ERROR, "Input size mismatch: expected multiple of " +
                                     std::to_string(in_sz) + ", got " +
                                     std::to_string(n_mu));
        }
        shapes = {static_cast<int>(n_mu / static_cast<size_t>(in_sz)), in_sz};
    }
    this->forward_ptr(mu_a_ptr, var_a_ptr, n_mu, n_var, shapes,
                      propagate_movable_variance);
}

void Sequential::forward_recalibrate_bn(pybind11::array_t<float> mu_a_np,
                                        pybind11::array_t<float> var_a_np) {
#ifdef USE_CUDA
    struct Guard {
        bool prev;
        Guard() : prev(conv_recalibration_forward) {
            conv_recalibration_forward = true;
        }
        ~Guard() { conv_recalibration_forward = prev; }
    } guard;
#endif
    this->forward_py(mu_a_np, var_a_np, false);
}

std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
Sequential::get_outputs()
/*
 */
{
    size_t num_data = this->output_z_buffer->block_size *
                      this->output_z_buffer->seq_len *
                      this->output_z_buffer->actual_size;
    pybind11::array_t<float> py_m_pred(num_data);
    pybind11::array_t<float> py_v_pred(num_data);
    float *mu_a_dst = py_m_pred.mutable_data();
    float *var_a_dst = py_v_pred.mutable_data();

#ifdef USE_CUDA
    if (this->device.compare("cuda") == 0) {
        dynamic_cast<HiddenStateCuda *>(this->output_z_buffer.get())
            ->to_host(mu_a_dst, var_a_dst, num_data);
        return {py_m_pred, py_v_pred};
    }
#endif
    const auto &mu_a = this->output_z_buffer->mu_a;
    const auto &var_a = this->output_z_buffer->var_a;
    std::copy(mu_a.begin(), mu_a.begin() + num_data, mu_a_dst);
    std::copy(var_a.begin(), var_a.begin() + num_data, var_a_dst);

    return {py_m_pred, py_v_pred};
}

std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
Sequential::get_outputs_smoother()
/*
 */
{
    auto last_layer = dynamic_cast<SLinear *>(this->layers.back().get());

    int total_size = last_layer->smooth_states.mu_zo_smooths.size();
    int num_output = last_layer->output_size;
    int num_timestep = total_size / num_output;

    pybind11::array_t<float> py_mu_zo_smooths({num_output, num_timestep});
    pybind11::array_t<float> py_var_zo_smooths({num_output, num_timestep});
    auto mu_buf = py_mu_zo_smooths.mutable_unchecked<2>();
    auto var_buf = py_var_zo_smooths.mutable_unchecked<2>();
    const float *mu_zo = last_layer->smooth_states.mu_zo_smooths.data();
    const float *var_zo = last_layer->smooth_states.var_zo_smooths.data();

    for (int i = 0; i < num_timestep; i++) {
        for (int j = 0; j < num_output; j++) {
            mu_buf(j, i) = mu_zo[i * num_output + j];
            var_buf(j, i) = var_zo[i * num_output + j];
        }
    }

    return {py_mu_zo_smooths, py_var_zo_smooths};
}

std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
Sequential::get_input_states()
/*
 */
{
    // Check if input_state_update is enabled
    if (!this->input_state_update) {
        LOG(LogLevel::ERROR, "input_state_update is set to False.");
    }

#ifdef USE_CUDA
    // Output delta_states to host
    if (this->device.compare("cuda") == 0) {
        this->delta_z_to_host();
    }
#endif

    // Define the slice input states size
    const size_t end_index = this->layers.front()->get_input_size() *
                             this->input_z_buffer->block_size *
                             this->input_z_buffer->seq_len;

    // Slice delta_mu and delta_var
    std::vector<float> delta_mu_slice(
        this->output_delta_z_buffer->delta_mu.begin(),
        this->output_delta_z_buffer->delta_mu.begin() + end_index);

    std::vector<float> delta_var_slice(
        this->output_delta_z_buffer->delta_var.begin(),
        this->output_delta_z_buffer->delta_var.begin() + end_index);

    // Return the slices as pybind11::array_t
    auto py_delta_mu =
        pybind11::array_t<float>(delta_mu_slice.size(), delta_mu_slice.data());
    auto py_delta_var = pybind11::array_t<float>(delta_var_slice.size(),
                                                 delta_var_slice.data());

    return {py_delta_mu, py_delta_var};
}

std::unordered_map<int, std::tuple<std::vector<float>, std::vector<float>,
                                   std::vector<float>, std::vector<float>>>
Sequential::get_lstm_states(int time_step)
    /*
     */
    const {
    std::unordered_map<int, std::tuple<std::vector<float>, std::vector<float>,
                                       std::vector<float>, std::vector<float>>>
        lstm_states;

    // throw value error if time_step is not -1 or >=0
    if (time_step < -1) {
        LOG(LogLevel::ERROR, "Invalid time_step: " + std::to_string(time_step));
    }

    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i]->get_layer_type() == LayerType::LSTM ||
            layers[i]->get_layer_type() == LayerType::SLSTM) {
            if (this->device == "cpu") {
                if (auto slstm_layer = dynamic_cast<SLSTM *>(layers[i].get())) {
                    if (time_step == -1) {
                        lstm_states[static_cast<int>(i)] =
                            slstm_layer->get_LSTM_states();
                    } else {
                        lstm_states[static_cast<int>(i)] =
                            slstm_layer->get_smoothed_lstm_state(time_step);
                    }
                } else if (auto lstm_layer =
                               dynamic_cast<LSTM *>(layers[i].get())) {
                    lstm_states[static_cast<int>(i)] =
                        lstm_layer->get_LSTM_states();
                }
#ifdef USE_CUDA
            } else if (this->device == "cuda") {
                if (auto lstm_cuda =
                        dynamic_cast<LSTMCuda *>(layers[i].get())) {
                    std::vector<float> mu_h, var_h, mu_c, var_c;
                    lstm_cuda->d_get_LSTM_states(mu_h, var_h, mu_c, var_c);
                    lstm_states[static_cast<int>(i)] =
                        std::make_tuple(mu_h, var_h, mu_c, var_c);
                }
#endif
            }
        }
    }

    return lstm_states;
}

std::vector<AttentionScores> Sequential::get_attention_scores() const {
    std::vector<AttentionScores> scores;
    for (const auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(), [&scores](BaseLayer &leaf) {
            if (auto *attn = dynamic_cast<MultiheadAttention *>(&leaf)) {
                scores.push_back(attn->get_attention_scores());
            }
#ifdef USE_CUDA
            else if (auto *attn =
                         dynamic_cast<MultiheadAttentionCuda *>(&leaf)) {
                scores.push_back(attn->get_attention_scores());
            }
#endif
        });
    }
    return scores;
}

void Sequential::set_lstm_states(
    const std::unordered_map<
        int, std::tuple<std::vector<float>, std::vector<float>,
                        std::vector<float>, std::vector<float>>> &lstm_states)
/*
 */
{
    for (const auto &pair : lstm_states) {
        int layer_idx = pair.first;
        if (layer_idx >= 0 && layer_idx < static_cast<int>(layers.size()) &&
            (layers[layer_idx]->get_layer_type() == LayerType::LSTM ||
             layers[layer_idx]->get_layer_type() == LayerType::SLSTM)) {
            // Unpack the tuple
            const auto &state_tuple = pair.second;
            const auto &mu_h = std::get<0>(state_tuple);
            const auto &var_h = std::get<1>(state_tuple);
            const auto &mu_c = std::get<2>(state_tuple);
            const auto &var_c = std::get<3>(state_tuple);

            // CPU
            if (this->device == "cpu") {
                if (auto lstm_layer =
                        dynamic_cast<LSTM *>(layers[layer_idx].get())) {
                    lstm_layer->set_LSTM_states(mu_h, var_h, mu_c, var_c);
                } else if (auto slstm_layer =
                               dynamic_cast<SLSTM *>(layers[layer_idx].get())) {
                    slstm_layer->set_LSTM_states(mu_h, var_h, mu_c, var_c);
                }
            }
#ifdef USE_CUDA
            // CUDA
            else if (this->device == "cuda") {
                LSTMCuda *lstm_cuda =
                    dynamic_cast<LSTMCuda *>(layers[layer_idx].get());
                if (lstm_cuda) {
                    lstm_cuda->d_set_LSTM_states(mu_h, var_h, mu_c, var_c);
                }
            }
#endif
        }
    }
}

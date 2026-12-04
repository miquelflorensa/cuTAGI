#include "../include/sequential.h"

#include "../include/attention.h"
#include "../include/batchnorm_layer.h"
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

#include "../include/attention_cuda.cuh"
#include "../include/base_layer_cuda.cuh"
#include "../include/batchnorm_layer_cuda.cuh"
#include "../include/resnet_block_cuda.cuh"
#endif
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
Sequential::~Sequential() {
    this->scalable_free_state();
    this->valid_ = false;
}

void Sequential::switch_to_cuda() {
    this->scalable_free_state();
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

void Sequential::train()
/*
 */
{
    for (auto &layer : this->layers) {
        layer->train();
    }
}

void Sequential::eval()
/*
 */
{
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
                         const std::vector<float> &var_x) {
    int input_size = this->layers.front()->get_input_size();

    if (mu_x.size() % input_size != 0) {
        LOG(LogLevel::ERROR, "Input size mismatch: expected multiple of " +
                                 std::to_string(input_size) + ", got " +
                                 std::to_string(mu_x.size()));
    }

    int batch_size = mu_x.size() / input_size;
    std::vector<int> shapes = {batch_size, input_size};

    this->forward(mu_x, var_x, shapes);
}

void Sequential::forward(const std::vector<float> &mu_x,
                         const std::vector<float> &var_x,
                         const std::vector<int> &shapes)
/*
 */
{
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

    // 2D:[batch_size, input_size]
    // 3D:[batch_size, seq_len, input_size]
    // 4D:[batch_size, channels, height, width]
    // 5D:[batch_size, seq_len, channels, height, width]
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
        expected_size *= dim;
    }
    if (mu_x.size() != expected_size) {
        std::string msg = "Input size mismatch: expected " +
                          std::to_string(expected_size) + " from shapes [";
        for (size_t i = 0; i < shapes.size(); i++) {
            msg += std::to_string(shapes[i]);
            if (i + 1 < shapes.size()) msg += ", ";
        }
        msg += "], got " + std::to_string(mu_x.size());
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
        if (this->training) {
            this->input_delta_z_buffer->set_size(this->z_buffer_size,
                                                 batch_size);
            this->output_delta_z_buffer->set_size(this->z_buffer_size,
                                                  batch_size);
        }
    }

    this->input_z_buffer->set_input_x(mu_x, var_x, batch_size, seq_len);

    this->input_z_buffer->width = width;
    this->input_z_buffer->height = height;
    this->input_z_buffer->depth = channels;

    for (auto &layer : this->layers) {
        auto *current_layer = layer.get();

        current_layer->forward(*this->input_z_buffer, *this->output_z_buffer,
                               *this->temp_states);

        std::swap(this->input_z_buffer, this->output_z_buffer);
    }

    std::swap(this->output_z_buffer, this->input_z_buffer);
    bool is_cuda = this->device.compare("cuda") == 0;
    this->output_z_buffer->host_stale = is_cuda;
    this->input_z_buffer->host_stale = is_cuda;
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
    bool is_cuda = this->device.compare("cuda") == 0;
    this->output_z_buffer->host_stale = is_cuda;
    this->input_z_buffer->host_stale = is_cuda;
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
/*TF32 tensor cores for the cuBLAS GEMMs of every CUDA linear projection.
Applies to the current layers, so call it after to_device.
 */
{
    for (auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(),
                            [on](BaseLayer &leaf) { leaf.set_tf32(on); });
    }
}

void Sequential::set_lowrank_cov(bool on)
/*Enable exact diagonal-plus-low-rank cross-covariance backward updates on
normalization layers (BatchNorm, LayerNorm, RMSNorm) and attention softmax.
Applies to the current layers, so call after to_device.
 */
{
    for (auto &layer : this->layers) {
        for_each_leaf_layer(
            layer.get(), [on](BaseLayer &leaf) { leaf.set_lowrank_cov(on); });
    }
}

void Sequential::set_attn_cfsoftmax(bool on)
/*Use overflow-free shifted ClosedFormSoftmax inside MultiheadAttention layers.
Applies to the current layers, so call after to_device.
 */
{
    for (auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(), [on](BaseLayer &leaf) {
            leaf.set_attn_cfsoftmax(on);
        });
    }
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

// Python Wrapper
void Sequential::forward_py(pybind11::array_t<float> mu_a_np,
                            pybind11::array_t<float> var_a_np) {
    auto mu_a_buf = mu_a_np.request();
    float *mu_a_ptr = static_cast<float *>(mu_a_buf.ptr);
    std::vector<float> mu_a(mu_a_ptr, mu_a_ptr + mu_a_buf.size);

    std::vector<float> var_a;
    if (var_a_np.size() > 0) {
        auto var_a_buf = var_a_np.request();
        float *var_a_ptr = static_cast<float *>(var_a_buf.ptr);
        var_a.assign(var_a_ptr, var_a_ptr + var_a_buf.size);
    }

    if (mu_a_buf.ndim > 1) {
        std::vector<int> shapes(mu_a_buf.ndim);
        for (int i = 0; i < mu_a_buf.ndim; i++) {
            shapes[i] = mu_a_buf.shape[i];
        }
        this->forward(mu_a, var_a, shapes);
    } else {
        this->forward(mu_a, var_a);
    }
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
Sequential::get_pre_outputs() {
    size_t num_data = this->input_z_buffer->block_size *
                      this->input_z_buffer->seq_len *
                      this->input_z_buffer->actual_size;
    pybind11::array_t<float> py_m_pred(num_data);
    pybind11::array_t<float> py_v_pred(num_data);
    float *mu_a_dst = py_m_pred.mutable_data();
    float *var_a_dst = py_v_pred.mutable_data();

#ifdef USE_CUDA
    if (this->device.compare("cuda") == 0) {
        dynamic_cast<HiddenStateCuda *>(this->input_z_buffer.get())
            ->to_host(mu_a_dst, var_a_dst, num_data);
        return {py_m_pred, py_v_pred};
    }
#endif
    const auto &mu_a = this->input_z_buffer->mu_a;
    const auto &var_a = this->input_z_buffer->var_a;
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
                             this->input_z_buffer->block_size;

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

void Sequential::scalable_free_state() {
#ifdef USE_CUDA
    if (this->device == "cuda") {
        cudaSetDevice(this->device_idx);
    }
    for (auto &info : this->scalable_layers) {
        if (info.d_r0_rows != nullptr) {
            cudaFree(info.d_r0_rows);
            info.d_r0_rows = nullptr;
        }
    }
    if (this->d_scalable_q != nullptr) {
        cudaFree(this->d_scalable_q);
        this->d_scalable_q = nullptr;
    }
#endif
    this->scalable_layers.clear();
    this->scalable_inited = false;
    this->scalable_q0_cnt = 0;
}

void Sequential::reset_scalable_state() { this->scalable_free_state(); }

void Sequential::scalable_init_layers(bool retract) {
    this->scalable_free_state();
    this->scalable_retract_cached = retract;

    std::vector<BaseLayer *> leaves;
    for (auto &layer : this->layers) {
        for_each_leaf_layer(layer.get(),
                            [&](BaseLayer &leaf) { leaves.push_back(&leaf); });
    }

    int last_linear_idx = -1;
    for (int i = 0; i < static_cast<int>(leaves.size()); ++i) {
        if (leaves[i]->num_weights > 0 &&
            leaves[i]->get_layer_type() == LayerType::Linear) {
            last_linear_idx = i;
        }
    }

    for (int i = 0; i < static_cast<int>(leaves.size()); ++i) {
        BaseLayer *leaf = leaves[i];
        if (leaf->num_weights == 0) continue;

        ScalableLayerState info;
        info.layer = leaf;
        LayerType lt = leaf->get_layer_type();
        bool want_rows = false;
        if (i == last_linear_idx) {
            info.group = 2;  // OUTPUT (endpoint, Euclidean + exact prior pull)
        } else if (lt == LayerType::Embedding) {
            info.group = 3;  // EMBED (endpoint, sparse Euclidean)
        } else if (lt == LayerType::Norm) {
            info.group = 1;  // NORM (internal, Euclidean)
        } else {
            info.group = 0;  // BACKBONE (internal, scale-invariant rows)
            if (lt == LayerType::Conv2d && leaf->out_channels > 0 &&
                leaf->num_weights % leaf->out_channels == 0) {
                info.num_rows = static_cast<int>(leaf->out_channels);
                info.row_len =
                    static_cast<int>(leaf->num_weights / leaf->out_channels);
                want_rows = retract;
            } else if (lt == LayerType::MultiheadAttention &&
                       leaf->input_size > 0 &&
                       leaf->num_weights % leaf->input_size == 0) {
                info.row_len = static_cast<int>(leaf->input_size);
                info.num_rows =
                    static_cast<int>(leaf->num_weights / leaf->input_size);
                want_rows = retract;
            } else if (lt == LayerType::Linear && leaf->output_size > 0 &&
                       leaf->input_size > 0 &&
                       leaf->output_size * leaf->input_size ==
                           leaf->num_weights) {
                info.num_rows = static_cast<int>(leaf->output_size);
                info.row_len = static_cast<int>(leaf->input_size);
                want_rows = retract;
            }
        }
        leaf->scalable_init_state(info.var_w0, info.h_r0_rows, info.d_r0_rows,
                                  info.num_rows, info.row_len, want_rows);
        this->scalable_layers.push_back(std::move(info));
    }

#ifdef USE_CUDA
    if (this->device == "cuda" && !this->scalable_layers.empty()) {
        cudaSetDevice(this->device_idx);
        cudaMalloc(&this->d_scalable_q,
                   this->scalable_layers.size() * sizeof(double));
    }
#endif
    this->scalable_inited = true;
}

std::tuple<float, float, float, float, float, float> Sequential::step_scalable(
    float kappa, float head_prior_pull, int calib_steps, bool retract) {
    if (!this->scalable_inited || this->scalable_retract_cached != retract) {
        this->scalable_init_layers(retract);
    }

    const size_t L = this->scalable_layers.size();
    if (L == 0) return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    std::vector<double> h_q(L, 0.0);
    bool is_cuda = (this->device == "cuda");
#ifdef USE_CUDA
    if (is_cuda) {
        cudaSetDevice(this->device_idx);
        cudaMemset(this->d_scalable_q, 0, L * sizeof(double));
        for (size_t i = 0; i < L; ++i) {
            this->scalable_layers[i].layer->scalable_reduce_q_cuda(
                this->d_scalable_q + i);
        }
        cudaMemcpy(h_q.data(), this->d_scalable_q, L * sizeof(double),
                   cudaMemcpyDeviceToHost);
    } else
#endif
    {
        for (size_t i = 0; i < L; ++i) {
            h_q[i] = this->scalable_layers[i].layer->scalable_reduce_q_cpu();
        }
    }

    bool use_q0 = (calib_steps > 0);
    bool in_calib = use_q0 && (this->scalable_q0_cnt < calib_steps);
    double kappa_d = static_cast<double>(kappa);

    double max_q_bb = 0.0, max_beta_bb = 0.0, min_beta_bb = 1e9;
    double beta_head = 0.0, beta_emb = 0.0, max_beta_norm = 0.0;

    for (size_t i = 0; i < L; ++i) {
        auto &info = this->scalable_layers[i];
        BaseLayer *leaf = info.layer;
        size_t ni =
            leaf->num_weights + (leaf->bias ? leaf->num_biases : static_cast<size_t>(0));
        double qi = (ni > 0)
                        ? std::sqrt(std::max(h_q[i], 0.0) /
                                    static_cast<double>(ni))
                        : 0.0;

        double beta_d = 0.0;
        float pull_i = 0.0f;
        if (kappa_d > 0.0 && qi > 1e-12 && std::isfinite(qi)) {
            if (info.group == 2 || info.group == 3) {
                // Endpoint layers (OUTPUT, EMBED): beta = min(1, kappa / q)
                beta_d = std::min(1.0, kappa_d / qi);
            } else if (use_q0) {
                // Internal layers (BACKBONE, NORM): anchor q0 at t=0
                if (in_calib) {
                    info.q0_sum += qi;
                    beta_d = kappa_d / qi;
                } else {
                    double q0 =
                        info.q0_sum / static_cast<double>(this->scalable_q0_cnt);
                    double denom = std::max(q0, qi);
                    beta_d = (denom > 1e-12) ? (kappa_d / denom) : 0.0;
                }
            } else {
                beta_d = kappa_d / qi;
            }
        }

        if (info.group == 0) {
            if (qi > max_q_bb) max_q_bb = qi;
            if (beta_d > max_beta_bb) max_beta_bb = beta_d;
            if (beta_d < min_beta_bb) min_beta_bb = beta_d;
        } else if (info.group == 1) {
            if (beta_d > max_beta_norm) max_beta_norm = beta_d;
        } else if (info.group == 2) {
            beta_head = beta_d;
            pull_i = head_prior_pull;
        } else if (info.group == 3) {
            beta_emb = beta_d;
        }

        const float *r0_ptr = nullptr;
        if (is_cuda) {
            r0_ptr = info.d_r0_rows;
        } else if (!info.h_r0_rows.empty()) {
            r0_ptr = info.h_r0_rows.data();
        }
        leaf->scalable_apply_update(static_cast<float>(beta_d), pull_i,
                                    info.var_w0, r0_ptr, info.num_rows,
                                    info.row_len);
    }

    if (in_calib) {
        this->scalable_q0_cnt++;
    }
    if (min_beta_bb > 1e8) min_beta_bb = 0.0;

    return {static_cast<float>(max_q_bb),  static_cast<float>(max_beta_bb),
            static_cast<float>(min_beta_bb), static_cast<float>(beta_head),
            static_cast<float>(beta_emb),  static_cast<float>(max_beta_norm)};
}

std::tuple<std::vector<double>, int, float> Sequential::get_scalable_state()
    const {
    std::vector<double> q0_sums;
    q0_sums.reserve(this->scalable_layers.size());
    float head_var_w0 = 0.0f;
    for (const auto &info : this->scalable_layers) {
        q0_sums.push_back(info.q0_sum);
        if (info.group == 2) head_var_w0 = info.var_w0;
    }
    return {q0_sums, this->scalable_q0_cnt, head_var_w0};
}

void Sequential::set_scalable_state(const std::vector<double> &q0_sums,
                                    int q0_count, float head_var_w0) {
    if (!this->scalable_inited) {
        this->scalable_init_layers(true);
    }
    if (q0_sums.size() != this->scalable_layers.size()) {
        throw std::invalid_argument(
            "set_scalable_state: q0_sums length does not match layer count.");
    }
    for (size_t i = 0; i < this->scalable_layers.size(); ++i) {
        this->scalable_layers[i].q0_sum = q0_sums[i];
        if (this->scalable_layers[i].group == 2 && head_var_w0 > 0.0f) {
            this->scalable_layers[i].var_w0 = head_var_w0;
        }
    }
    this->scalable_q0_cnt = q0_count;
}

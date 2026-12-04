#pragma once

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

#include "base_layer.h"
#include "common.h"
#include "data_struct.h"
#include "linear_layer.h"
#include "lstm_layer.h"
#include "output_layer_update_cpu.h"
#include "slinear_layer.h"
#include "slstm_layer.h"
#ifdef USE_CUDA
#include "data_struct_cuda.cuh"
#include "lstm_layer_cuda.cuh"
#endif

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <unordered_map>

struct AttentionScores;

class Sequential {
   public:
    bool valid_ = true;
    std::shared_ptr<BaseHiddenStates> output_z_buffer;
    std::shared_ptr<BaseHiddenStates> input_z_buffer;
    std::shared_ptr<BaseDeltaStates> output_delta_z_buffer;
    std::shared_ptr<BaseDeltaStates> input_delta_z_buffer;
    std::shared_ptr<BaseTempStates> temp_states;

    int z_buffer_size = 0;        // e.g., batch size x seq_len x input size
    int z_buffer_block_size = 0;  // e.g., batch size
    int z_buffer_seq_len = 1;     // current buffer sequence length
    int num_samples = 0;          // number of training samples

    int input_size = 0;
    bool training = true;
    bool param_update = true;
    bool input_state_update = false;
    unsigned num_threads = 1;
    std::string device = "cpu";
    int device_idx = 0;
    std::vector<std::shared_ptr<BaseLayer>> layers;

    // Variadic template allows for arbitrary number of layers
    template <typename... Layers>
    Sequential(Layers&&... layers) {
        add_layers(std::forward<Layers>(layers)...);
    }
    // Recursive variadic template
    template <typename T, typename... Rest>
    void add_layers(T&& first, Rest&&... rest) {
        static_assert(
            std::is_base_of<BaseLayer, typename std::decay<T>::type>::value,
            "Type T must be derived from BaseLayer");

        add_layer(std::make_shared<typename std::remove_reference<T>::type>(
            std::move(first)));
        add_layers(std::forward<Rest>(rest)...);
    }

    // Base case for recursive variadic template. This function is called after
    // the last argument
    void add_layers();

    void add_layer(std::shared_ptr<BaseLayer> layer);

    Sequential() = default;

    ~Sequential();

    void switch_to_cuda();

    void to_device(const std::string& new_device);

    void params_to_host();

    void params_to_device();

    void set_buffer_size();

    void init_output_state_buffer();

    void init_delta_state_buffer();

    void set_threads(unsigned num_threads);

    void train();
    void eval();

    std::string get_device();

    void forward(const std::vector<float>& mu_a,
                 const std::vector<float>& var_a = std::vector<float>());

    void forward(const std::vector<float>& mu_a,
                 const std::vector<float>& var_a,
                 const std::vector<int>& shapes);

    void forward(BaseHiddenStates& input_states);

    void backward();

    std::tuple<std::vector<float>, std::vector<float>> smoother();

    void step();

    // Scalable TAGI layer-local KL-constrained RTS step (Eqs. 24-31).
    // Returns (max_q_bb, max_beta_bb, min_beta_bb, beta_head, beta_emb, max_beta_norm).
    std::tuple<float, float, float, float, float, float> step_scalable(
        float kappa, float head_prior_pull = 0.0f, int calib_steps = 10,
        bool retract = true);

    void reset_scalable_state();

    // Serialize/restore anchored q0^(j) calibration and output head var_w0 for exact resume.
    std::tuple<std::vector<double>, int, float> get_scalable_state() const;
    void set_scalable_state(const std::vector<double>& q0_sums, int q0_count,
                            float head_var_w0);

    void set_output_indices(const std::vector<int>& unit_idx, int n_obs);

    void set_cap_factor(float cap_factor);

    void set_var_decay(float tau, float min_gain = 0.0f);

    void set_tf32(bool on);

    void set_lowrank_cov(bool on);

    void set_attn_cfsoftmax(bool on);

    void reset_lstm_states();

    // Utility function to get layer stack info
    std::string get_layer_stack_info() const;

    std::string get_device_with_index() const {
        return this->device + ":" + std::to_string(this->device_idx);
    }

    // Saving and loading
    void save(const std::string& filename);

    void load(const std::string& filename);

    void save_csv(const std::string& filename);

    void load_csv(const std::string& filename);

    std::vector<ParameterTuple> parameters();

    ParameterMap state_dict();
    void load_state_dict(const ParameterMap& state_dict);

    // Copy model params
    void params_from(const Sequential& ref_model);

    // Python Wrapper
    void forward_py(
        pybind11::array_t<float> mu_a_np,
        pybind11::array_t<float> var_a_np = pybind11::array_t<float>());

    std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
    get_outputs();

    std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
    get_pre_outputs();

    std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
    get_outputs_smoother();

    std::tuple<pybind11::array_t<float>, pybind11::array_t<float>>
    get_input_states();

    // DEBUG
    void output_to_host();
    void delta_z_to_host();
    void set_delta_z(std::vector<float>& delta_mu,
                     std::vector<float>& delta_var);
    void preinit_layer();
    std::unordered_map<std::string, std::tuple<std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>,
                                               std::vector<std::vector<float>>>>
    get_norm_mean_var();
    std::unordered_map<std::string, int> get_neg_var_w_counter();

    std::unordered_map<int, std::tuple<std::vector<float>, std::vector<float>,
                                       std::vector<float>, std::vector<float>>>
    get_lstm_states(int time_step) const;

    // Scores of every attention layer, depth-first in forward order.
    std::vector<AttentionScores> get_attention_scores() const;

    void set_lstm_states(
        const std::unordered_map<
            int, std::tuple<std::vector<float>, std::vector<float>,
                            std::vector<float>, std::vector<float>>>&
            lstm_states);

   private:
    struct ScalableLayerState {
        BaseLayer *layer = nullptr;
        int group = 0;  // 0=BACKBONE, 1=NORM, 2=OUTPUT, 3=EMBED
        float var_w0 = 0.0f;
        int num_rows = 0;
        int row_len = 0;
        std::vector<float> h_r0_rows;
        float *d_r0_rows = nullptr;
        double q0_sum = 0.0;
    };
    bool scalable_inited = false;
    bool scalable_retract_cached = true;
    int scalable_q0_cnt = 0;
    std::vector<ScalableLayerState> scalable_layers;
    double *d_scalable_q = nullptr;

    void scalable_init_layers(bool retract);
    void scalable_free_state();
    void compute_input_output_size();
};

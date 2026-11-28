#pragma once
#include <iostream>
#include <memory>
#include <vector>

#include "base_layer.h"
#include "custom_logger.h"
#include "data_struct_cuda.cuh"

__global__ void fill_bwd_states_on_device(float const *mu_a_in,
                                          float const *jcb_in, int size,
                                          float *mu_a, float *jcb);

__global__ void fill_output_states_on_device(int size, float *jcb);
__global__ void capfree_add_cuda(float const *x, int size, float *y);
__global__ void capfree_add_jcb_cuda(float const *x, float const *jcb,
                                     int power, int size, float *y);

void capfree_cuda_energy_reset();
double capfree_cuda_energy_total();
double *capfree_cuda_energy_vec_reset(size_t n);
void capfree_cuda_energy_vec_read(double *d_vec, std::vector<double> &out);
void capfree_cuda_set_extras(float wd, float wd_bn, float bn_mult,
                             float prec_forget, float prec_temp,
                             float prec_forget_head, float prec_temp_head,
                             float head_alpha_cap = -1.0f,
                             float head_prior_frac = 0.0f);
extern thread_local bool conv_recalibration_forward;

class BaseLayerCuda : public BaseLayer {
   public:
    float *d_mu_w = nullptr;
    float *d_var_w = nullptr;
    float *d_mu_b = nullptr;
    float *d_var_b = nullptr;
    float *d_delta_mu_w = nullptr;
    float *d_delta_var_w = nullptr;
    float *d_delta_mu_b = nullptr;
    float *d_delta_var_b = nullptr;
    int *d_neg_var_count = nullptr;
    unsigned int num_cuda_threads = 16;

    float *d_cf_mu_w = nullptr, *d_cf_var_w = nullptr, *d_cf_floor_w = nullptr;
    float *d_cf_mu_b = nullptr, *d_cf_var_b = nullptr, *d_cf_floor_b = nullptr;
    float *d_cf_v0_w = nullptr, *d_cf_v0_b = nullptr;
    float cf_norm0 = 0.0f;
    float *d_cf_ch_norm0 = nullptr;

    BaseLayerCuda();

    ~BaseLayerCuda();

    // Delete copy constructor and copy assignment
    BaseLayerCuda(const BaseLayerCuda &) = delete;
    BaseLayerCuda &operator=(const BaseLayerCuda &) = delete;

    // Optionally implement move constructor and move assignment
    BaseLayerCuda(BaseLayerCuda &&) = default;
    BaseLayerCuda &operator=(BaseLayerCuda &&) = default;

    using BaseLayer::forward;

    void update_weights() override;

    void update_biases() override;

    void raw_update_weights() override;

    void raw_update_biases() override;

    void apply_var_decay() override;

    virtual void set_cuda_threads(int);

    virtual std::unique_ptr<BaseLayer> to_host();

    // CUDA allocation
    virtual void params_to_device();
    void allocate_param_delta() override;
    virtual void params_to_host();
    virtual void delta_params_to_host();
    virtual void delta_params_to_device();
    void to(int device_idx) override;

    void save(std::ofstream &file) override;
    void load(std::ifstream &file) override;

    // Get Parameters
    ParameterMap get_parameters_as_map(std::string suffix = "") override;
    void load_parameters_from_map(const ParameterMap &param_map,
                                  const std::string &suffix = "") override;
    std::vector<ParameterTuple> parameters() override;

    void copy_params_from(const BaseLayer &source);

    void forward_movable_var(BaseHiddenStates &input_states,
                             BaseHiddenStates &output_states,
                             BaseTempStates &temp_states,
                             BaseHiddenStates &nu_in,
                             BaseHiddenStates &nu_out) override;
    void capfree_begin_fused() override;
    void capfree_hold_fused() override;
    void capfree_hold_deltas() override;
    void capfree_store_floor() override;
    float capfree_energy() override;
    void capfree_energy_into(double *d_slot) override;
    void capfree_apply(float alpha, float var_scale = 1.0f) override;
    void capfree_norm_project(int mode, std::vector<float> &norms) override;
    void capfree_allocate_buffers();
    void capfree_movable_var_by_forward(BaseHiddenStates &input_states,
                                        BaseTempStates &temp_states,
                                        BaseHiddenStates &nu_in,
                                        BaseHiddenStates &nu_out,
                                        bool linear_in_input);

   protected:
    virtual void allocate_param_memory();
    virtual void store_states_for_training_cuda(HiddenStateCuda &input_states,
                                                HiddenStateCuda &output_states);
    // Same update as update_weights / update_biases, on the listed rows only.
    void update_weight_rows(const int *d_rows, int num_rows, size_t row_size);
    void update_bias_rows(const int *d_rows, int num_rows);
};

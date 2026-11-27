#pragma once
#include <cmath>
#include <string>
#include <vector>

#include "base_layer.h"

// Global switches for exact low-rank normalization Jacobians (default ON) and
// Conv2d TF32 Tensor Cores (default OFF for exact FP32 parity).
bool cutagi_lowrank_norm_enabled();
void cutagi_set_lowrank_norm(bool on);

// True for activation layers that act elementwise (nu_out = J^2 nu_in).
bool capfree_is_pointwise_activation(const BaseLayer& layer);

// Forward pass of one layer; with nu buffers, also propagates movable variance.
void capfree_forward_layer(BaseLayer& layer, BaseHiddenStates& input_states,
                           BaseHiddenStates& output_states,
                           BaseTempStates& temp_states, BaseHiddenStates* nu_in,
                           BaseHiddenStates* nu_out);

struct CapFreeMessage {
    std::vector<float> mu_z, var_z, jcb, nu, y, var_v;
    int batch_size = 0, num_outputs = 0;

    std::vector<float> u;        // r / (var_z + var_v)
    std::vector<float> psi;      // max(var_z - nu, 0)
    std::vector<float> s;        // 1 / (var_z + var_v)
    std::vector<float> s_floor;  // 1 / var_v
    std::vector<bool> valid;

    void compute();

    float r_dot_u = 0.0f, noise_energy = 0.0f;
};

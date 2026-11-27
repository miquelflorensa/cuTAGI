#include "../include/capfree.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace {
int g_lowrank_norm = -1;  // -1: init from env/default(true); 0: off; 1: on
}

bool cutagi_lowrank_norm_enabled() {
    if (g_lowrank_norm < 0) {
        const char* env = std::getenv("CUTAGI_LOWRANK_NORM");
        g_lowrank_norm = (env != nullptr && env[0] == '0') ? 0 : 1;
    }
    return g_lowrank_norm == 1;
}

void cutagi_set_lowrank_norm(bool on) { g_lowrank_norm = on ? 1 : 0; }

bool capfree_is_pointwise_activation(const BaseLayer& layer) {
    if (layer.get_layer_type() != LayerType::Activation) return false;
    std::string name = layer.get_layer_name();
    if (name.find("ClosedFormSoftmax") != std::string::npos) return true;
    for (const char* excluded : {"Softmax", "EvenExp"}) {
        if (name.find(excluded) != std::string::npos) return false;
    }
    return true;
}

void capfree_forward_layer(BaseLayer& layer, BaseHiddenStates& input_states,
                           BaseHiddenStates& output_states,
                           BaseTempStates& temp_states, BaseHiddenStates* nu_in,
                           BaseHiddenStates* nu_out) {
    layer.cf_nu_in = nu_in;
    layer.cf_nu_out = nu_out;
    layer.forward(input_states, output_states, temp_states);
    layer.cf_nu_in = nullptr;
    layer.cf_nu_out = nullptr;
    if (nu_in != nullptr) {
        layer.forward_movable_var(input_states, output_states, temp_states,
                                  *nu_in, *nu_out);
    }
}

void CapFreeMessage::compute() {
    int n = this->batch_size * this->num_outputs;
    this->u.assign(n, 0.0f);
    this->psi.assign(n, 0.0f);
    this->s.assign(n, 0.0f);
    this->s_floor.assign(n, 0.0f);
    this->valid.assign(n, false);

    double r_dot_u = 0.0, noise_energy = 0.0;
    for (int i = 0; i < n; i++) {
        float nu_i = std::max(this->nu[i], 0.0f);
        this->psi[i] = std::max(this->var_z[i] - nu_i, 0.0f);
        double d_i = static_cast<double>(this->var_z[i]) + this->var_v[i];
        bool ok = std::isfinite(this->y[i]) && std::isfinite(this->mu_z[i]) &&
                  std::isfinite(this->var_z[i]) && std::isfinite(this->nu[i]) &&
                  std::isfinite(this->jcb[i]) && std::isfinite(this->var_v[i]) &&
                  this->var_v[i] >= 0.0f && d_i > 0.0 && std::isfinite(d_i);
        this->valid[i] = ok;
        if (!ok) continue;
        double r_i = static_cast<double>(this->y[i]) - this->mu_z[i];
        double u_i = r_i / d_i;
        this->u[i] = static_cast<float>(u_i);
        this->s[i] = static_cast<float>(1.0 / d_i);
        this->s_floor[i] = 1.0f / this->var_v[i];
        r_dot_u += r_i * u_i;
        noise_energy += (this->psi[i] + this->var_v[i]) * u_i * u_i;
    }
    this->r_dot_u = static_cast<float>(r_dot_u);
    this->noise_energy = static_cast<float>(noise_energy);
}

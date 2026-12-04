#include "../include/custom_logger.h"
#include "../include/output_updater_cuda.cuh"
__global__ void update_delta_z_using_indices_cuda(
    float const* mu_a, float const* var_a, float const* jcb, float const* obs,
    float const* var_obs, int const* selected_idx, int n_obs, int n_enc,
    int size, float* delta_mu, float* delta_var)
/* Update output layer based on selected indices.
 */
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float zero_pad = 0.0f;
    float tmp = 0.0f;
    int idx;
    if (col < size) {
        // minus 1 because the encoder index starts at 1
        idx = selected_idx[col] + (col / n_enc) * n_obs - 1;
        tmp = jcb[idx] / (var_a[idx] + var_obs[col]);
        if (isinf(tmp) || isnan(tmp)) {
            delta_mu[idx] = zero_pad;
            delta_var[idx] = zero_pad;
        } else {
            delta_mu[idx] = tmp * (obs[col] - mu_a[idx]);
            delta_var[idx] = -tmp * jcb[idx];
        }
    }
}
__global__ void update_delta_z_cuda(float const* mu_a, float const* var_a,
                                    float const* jcb, float const* obs,
                                    float const* var_obs, int size,
                                    float* delta_mu, float* delta_var) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float zero_pad = 0;
    float tmp = 0;
    if (col < size) {
        tmp = jcb[col] / (var_a[col] + var_obs[col]);
        if (isinf(tmp) || isnan(tmp) || isnan(obs[col])) {
            delta_mu[col] = zero_pad;
            delta_var[col] = zero_pad;
        } else {
            delta_mu[col] = tmp * (obs[col] - mu_a[col]);
            delta_var[col] = -tmp * jcb[col];
        }
    }
}

__global__ void update_delta_z_cuda_heteros(float const* mu_a,
                                            float const* var_a,
                                            float const* jcb, float const* obs,
                                            int size, float* delta_mu,
                                            float* delta_var) {
    /*
    Compute delta hidden states for output layer with learned heteroscedastic
    noise. This function receives a vector of observations and the twice
    output hidden states. Using AGVI, we can infere the posterior for
    observation noise v and use it to update the hidden states Z_out.

    Terminology:
    - V: Gaussian random variable describing the error variance sigma^2. N(0,
    sqrt(V))
    - V2: Square of the error (V^2)
    - V2_bar: Gaussian random variable describing the expected value of V2
    (mu_V2)
    - V2_bar_tilde: Gaussian random variable describing V2 after passing through
    an exponential activation function to restrict values to the positive domain

    */
    const float zero_pad = 0.0f;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // Output layer will have twice the size of the common one because one is
    // representing the mean and the other the variance
    int obs_col = col * 2;

    if (col < size) {
        // mean of the Gaussian distribution for the output
        float var_a_col = var_a[obs_col];
        float mu_a_col = mu_a[obs_col];
        float jcb_col = jcb[obs_col];

        // V2_bar_tilde
        float mu_v2_bar_tilde = mu_a[obs_col + 1];
        float var_v2_bar_tilde = var_a[obs_col + 1];
        float cov_v2_bar_tilde = jcb[obs_col + 1];

        // Compute the prior predictive PDF for v2
        float mu_v2 = mu_v2_bar_tilde;
        float var_v2 =
            3.0f * var_v2_bar_tilde + 2.0f * mu_v2_bar_tilde * mu_v2_bar_tilde;
        float cov_y_v = mu_v2;

        // Variance of the output
        float var_sum = var_a_col + mu_v2;

        // Compute updating quantities for the mean of the output
        float tmp = jcb_col / var_sum;
        if (std::isinf(tmp) || std::isnan(tmp) || std::isnan(obs[col]) ||
            std::isinf(obs[col])) {
            delta_mu[obs_col] = zero_pad;
            delta_var[obs_col] = zero_pad;
        } else {
            float obs_diff = obs[col] - mu_a_col;
            delta_mu[obs_col] = tmp * obs_diff;
            delta_var[obs_col] = -tmp * jcb_col;
        }

        if (std::isinf(obs[col]) || std::isnan(obs[col])) {
            delta_mu[obs_col + 1] = zero_pad;
            delta_var[obs_col + 1] = zero_pad;
        } else {
            // Compute the posterior mean and variance for V
            float mu_v_post = cov_y_v / var_sum * (obs[col] - mu_a_col);
            float var_v_post = mu_v2 - cov_y_v / var_sum * cov_y_v;

            // Compute the posterior mean and variance for V2
            float mu_v2_post = mu_v_post * mu_v_post + var_v_post;
            float var_v2_post = 2.0f * var_v_post * var_v_post +
                                4.0f * var_v_post * mu_v_post * mu_v_post;

            // Compute the posterior mean and variance for V2_bar_tilde
            float tmp_ratio = var_v2_bar_tilde / var_v2;
            float mu_v2_bar_tilde_post =
                mu_v2_bar_tilde + tmp_ratio * (mu_v2_post - mu_v2);
            float var_v2_bar_tilde_post =
                var_v2_bar_tilde +
                tmp_ratio * tmp_ratio * (var_v2_post - var_v2);

            // Compute update for V2_bar
            float jv = cov_v2_bar_tilde / var_v2_bar_tilde;
            if (std::isinf(jv) || std::isnan(jv)) jv = 0.0f;
            delta_mu[obs_col + 1] =
                jv * (mu_v2_bar_tilde_post - mu_v2_bar_tilde);
            delta_var[obs_col + 1] =
                jv * jv * (var_v2_bar_tilde_post - var_v2_bar_tilde);
        }
    }
}

__global__ void categorical_output_update_cuda(
    float const* __restrict__ mu_a, float const* __restrict__ var_z,
    int const* __restrict__ labels, double tau, int num_tokens,
    int num_classes, float* __restrict__ delta_mu,
    float* __restrict__ delta_var) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(num_tokens) * num_classes;
    if (idx >= total) return;

    int row = static_cast<int>(idx / num_classes);
    int col = static_cast<int>(idx - static_cast<size_t>(row) * num_classes);
    int lbl = labels[row];
    if (lbl < 0 || lbl >= num_classes) {
        delta_mu[idx] = 0.0f;
        delta_var[idx] = 0.0f;
        return;
    }

    double y = (col == lbl) ? 1.0 : 0.0;
    double p = fmin(fmax(static_cast<double>(mu_a[idx]), 0.0), 1.0);
    double vz = fmax(static_cast<double>(var_z[idx]), 0.0);
    double h = p * (1.0 - p) / tau;
    double denom = 1.0 + vz * h;
    delta_mu[idx] = static_cast<float>((y - p) / (tau * denom));
    delta_var[idx] = static_cast<float>(-h / denom);
}

OutputUpdaterCuda::OutputUpdaterCuda(int device_idx) {
    this->device_idx = device_idx;
    cudaSetDevice(device_idx);
}

OutputUpdaterCuda::~OutputUpdaterCuda() {
    if (this->d_labels != nullptr) {
        cudaFree(this->d_labels);
        this->d_labels = nullptr;
        this->d_labels_cap = 0;
    }
}

void OutputUpdaterCuda::set_num_cuda_threads(unsigned int num_threads) {
    this->num_cuda_threads = num_threads;
}

void OutputUpdaterCuda::update_output_delta_z(BaseHiddenStates& output_states,
                                              BaseObservation& obs,
                                              BaseDeltaStates& delta_states)
/*
 */
{
    // Cast to cuda object
    HiddenStateCuda* cu_output_states =
        dynamic_cast<HiddenStateCuda*>(&output_states);
    ObservationCuda* cu_obs = dynamic_cast<ObservationCuda*>(&obs);
    DeltaStateCuda* cu_delta_states =
        dynamic_cast<DeltaStateCuda*>(&delta_states);

    if (cu_obs->d_mu_obs == nullptr) {
        cu_obs->allocate_memory();
    }

    cu_obs->to_device();

    // Only the region the next backward reads: tokens x actual_size.
    size_t num_delta = cu_output_states->block_size *
                       cu_output_states->seq_len *
                       cu_output_states->actual_size;
    cudaMemset(cu_delta_states->d_delta_mu, 0, num_delta * sizeof(float));
    cudaMemset(cu_delta_states->d_delta_var, 0, num_delta * sizeof(float));

    // Kernel
    int THREADS_PER_BLOCK = 256;
    int num_states = cu_obs->size;
    int blocks = (num_states + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    update_delta_z_cuda<<<blocks, this->num_cuda_threads>>>(
        cu_output_states->d_mu_a, cu_output_states->d_var_a,
        cu_output_states->d_jcb, cu_obs->d_mu_obs, cu_obs->d_var_obs,
        num_states, cu_delta_states->d_delta_mu, cu_delta_states->d_delta_var);
}

void OutputUpdaterCuda::update_selected_output_delta_z(
    BaseHiddenStates& output_states, BaseObservation& obs,
    BaseDeltaStates& delta_states)
/*
 */
{
    // Cast to cuda object
    HiddenStateCuda* cu_output_states =
        dynamic_cast<HiddenStateCuda*>(&output_states);
    ObservationCuda* cu_obs = dynamic_cast<ObservationCuda*>(&obs);
    DeltaStateCuda* cu_delta_states =
        dynamic_cast<DeltaStateCuda*>(&delta_states);

    if (cu_obs->d_mu_obs == nullptr) {
        cu_obs->allocate_memory();
    }

    cu_obs->to_device();

    // check if device index match
    if (cu_obs->device_idx != cu_output_states->device_idx &&
        cu_obs->device_idx != cu_delta_states->device_idx) {
        std::string message =
            "Device index mismatch: " + std::to_string(cu_obs->device_idx) +
            " vs " + std::to_string(cu_output_states->device_idx) + " vs " +
            std::to_string(cu_delta_states->device_idx);
        LOG(LogLevel::ERROR, message);
    }

    // Reset delta to zero
    cu_delta_states->reset_zeros();

    // Kernel
    int num_states = cu_obs->idx_size;
    int num_tokens = cu_output_states->block_size * cu_output_states->seq_len;
    int num_enc = cu_obs->idx_size / num_tokens;
    int num_outputs = cu_output_states->actual_size;
    unsigned int blocks =
        (num_states + this->num_cuda_threads - 1) / this->num_cuda_threads;

    update_delta_z_using_indices_cuda<<<blocks, this->num_cuda_threads>>>(
        cu_output_states->d_mu_a, cu_output_states->d_var_a,
        cu_output_states->d_jcb, cu_obs->d_mu_obs, cu_obs->d_var_obs,
        cu_obs->d_selected_idx, num_outputs, num_enc, num_states,
        cu_delta_states->d_delta_mu, cu_delta_states->d_delta_var);
}

void OutputUpdaterCuda::update_output_delta_z_heteros(
    BaseHiddenStates& output_states, BaseObservation& obs,
    BaseDeltaStates& delta_states)
/*
 */
{
    // Cast to cuda object
    HiddenStateCuda* cu_output_states =
        dynamic_cast<HiddenStateCuda*>(&output_states);
    ObservationCuda* cu_obs = dynamic_cast<ObservationCuda*>(&obs);
    DeltaStateCuda* cu_delta_states =
        dynamic_cast<DeltaStateCuda*>(&delta_states);

    if (cu_obs->d_mu_obs == nullptr) {
        cu_obs->allocate_memory();
    }

    cu_obs->to_device();

    // check if device index match
    if (cu_obs->device_idx != cu_output_states->device_idx &&
        cu_obs->device_idx != cu_delta_states->device_idx) {
        std::string message =
            "Device index mismatch: " + std::to_string(cu_obs->device_idx) +
            " vs " + std::to_string(cu_output_states->device_idx) + " vs " +
            std::to_string(cu_delta_states->device_idx);
        LOG(LogLevel::ERROR, message);
    }

    // Reset delta to zero
    cu_delta_states->reset_zeros();

    // Kernel
    int num_states = cu_obs->size;
    int blocks =
        (num_states + this->num_cuda_threads - 1) / this->num_cuda_threads;

    update_delta_z_cuda_heteros<<<blocks, this->num_cuda_threads>>>(
        cu_output_states->d_mu_a, cu_output_states->d_var_a,
        cu_output_states->d_jcb, cu_obs->d_mu_obs, num_states,
        cu_delta_states->d_delta_mu, cu_delta_states->d_delta_var);
}

__device__ __forceinline__ double ou_warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__global__ void categorical_rank1_output_update_cuda(
    const float* __restrict__ d_p, const float* __restrict__ d_vz,
    const int* __restrict__ d_labels, double tau, int num_tokens,
    int num_classes, float* __restrict__ d_delta_mu,
    float* __restrict__ d_delta_var) {
    int row = blockIdx.x;
    if (row >= num_tokens) return;
    constexpr int T = 256;
    __shared__ double sm_alpha[T / 32];
    __shared__ double sm_S[T / 32];
    __shared__ double sh_alpha;
    __shared__ double sh_S;

    int lbl = d_labels[row];
    size_t base = static_cast<size_t>(row) * num_classes;
    if (lbl < 0 || lbl >= num_classes) {
        for (int col = threadIdx.x; col < num_classes; col += blockDim.x) {
            d_delta_mu[base + col] = 0.0f;
            d_delta_var[base + col] = 0.0f;
        }
        return;
    }

    double l_alpha = 0.0;
    double l_S = 0.0;
    for (int col = threadIdx.x; col < num_classes; col += blockDim.x) {
        size_t idx = base + col;
        double y = (col == lbl) ? 1.0 : 0.0;
        double p = fmin(fmax(static_cast<double>(d_p[idx]), 0.0), 1.0);
        double vz = fmax(static_cast<double>(d_vz[idx]), 0.0);
        double vp_tau = vz * p / tau;
        double a = 1.0 / (1.0 + vp_tau);
        l_alpha += a * p;
        l_S += vp_tau * a * (y - p);
    }

    l_alpha = ou_warp_sum_d(l_alpha);
    l_S = ou_warp_sum_d(l_S);
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) {
        sm_alpha[warp] = l_alpha;
        sm_S[warp] = l_S;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = T / 32;
        double va = (lane < NW) ? sm_alpha[lane] : 0.0;
        double vs = (lane < NW) ? sm_S[lane] : 0.0;
        va = ou_warp_sum_d(va);
        vs = ou_warp_sum_d(vs);
        if (lane == 0) {
            sh_alpha = fmax(va, 1e-12);
            sh_S = vs;
        }
    }
    __syncthreads();

    double alpha = sh_alpha;
    double S_over_ta = sh_S / (tau * alpha);
    for (int col = threadIdx.x; col < num_classes; col += blockDim.x) {
        size_t idx = base + col;
        double y = (col == lbl) ? 1.0 : 0.0;
        double p = fmin(fmax(static_cast<double>(d_p[idx]), 0.0), 1.0);
        double vz = fmax(static_cast<double>(d_vz[idx]), 0.0);
        double a = 1.0 / (1.0 + vz * p / tau);
        double ap = a * p;
        double u = a * ((y - p) / tau + S_over_ta * p);
        double dv = -(ap / tau) * fmax(1.0 - ap / alpha, 0.0);
        d_delta_mu[idx] = static_cast<float>(u);
        d_delta_var[idx] = static_cast<float>(dv);
    }
}

void OutputUpdaterCuda::update_output_delta_z_categorical(
    BaseHiddenStates& output_states, BaseHiddenStates& pre_softmax_states,
    const std::vector<int>& labels, BaseDeltaStates& delta_states, float tau,
    bool exact_rank1) {
    cudaSetDevice(this->device_idx);
    auto* cu_out = dynamic_cast<HiddenStateCuda*>(&output_states);
    auto* cu_pre = dynamic_cast<HiddenStateCuda*>(&pre_softmax_states);
    auto* cu_delta = dynamic_cast<DeltaStateCuda*>(&delta_states);

    int num_tokens =
        static_cast<int>(cu_out->block_size * cu_out->seq_len);
    int num_classes = static_cast<int>(cu_out->actual_size);
    if (num_tokens <= 0 || num_classes <= 0) return;

    size_t n_lbl = static_cast<size_t>(num_tokens);
    if (n_lbl > this->d_labels_cap) {
        if (this->d_labels != nullptr) cudaFree(this->d_labels);
        cudaMalloc(&this->d_labels, n_lbl * sizeof(int));
        this->d_labels_cap = n_lbl;
    }
    std::vector<int> padded_labels(n_lbl, -1);
    size_t copy_n = std::min(n_lbl, labels.size());
    for (size_t i = 0; i < copy_n; ++i) padded_labels[i] = labels[i];
    cudaMemcpy(this->d_labels, padded_labels.data(), n_lbl * sizeof(int),
               cudaMemcpyHostToDevice);

    double tau_d = std::max(static_cast<double>(tau), 1e-12);
    if (exact_rank1) {
        categorical_rank1_output_update_cuda<<<num_tokens, 256>>>(
            cu_out->d_mu_a, cu_pre->d_var_a, this->d_labels, tau_d, num_tokens,
            num_classes, cu_delta->d_delta_mu, cu_delta->d_delta_var);
    } else {
        size_t total = n_lbl * static_cast<size_t>(num_classes);
        unsigned int blocks = static_cast<unsigned int>(
            (total + this->num_cuda_threads - 1) / this->num_cuda_threads);
        categorical_output_update_cuda<<<blocks, this->num_cuda_threads>>>(
            cu_out->d_mu_a, cu_pre->d_var_a, this->d_labels, tau_d, num_tokens,
            num_classes, cu_delta->d_delta_mu, cu_delta->d_delta_var);
    }
}

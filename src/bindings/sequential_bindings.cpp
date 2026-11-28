#include "../include/bindings/sequential_bindings.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <tuple>
#include <unordered_map>

#include "../include/attention.h"
#include "../include/base_layer.h"
#include "../include/data_struct.h"
#include "../include/sequential.h"

void bind_sequential(pybind11::module_& m) {
    pybind11::class_<Sequential, std::shared_ptr<Sequential>>(m, "Sequential")
        .def(pybind11::init<>())
        .def(pybind11::init(
            [](const std::vector<std::shared_ptr<BaseLayer>>& layers) {
                auto seq = std::make_shared<Sequential>();
                for (const auto& layer : layers) {
                    seq->add_layer(layer);
                }

                // Perform the pre-computation of the network's parameters
                seq->add_layers();
                return seq;
            }))
        .def_readwrite("layers", &Sequential::layers)
        .def_readwrite("output_z_buffer", &Sequential::output_z_buffer)
        .def_readwrite("input_delta_z_buffer",
                       &Sequential::input_delta_z_buffer)
        .def_readwrite("output_delta_z_buffer",
                       &Sequential::output_delta_z_buffer)
        .def_readwrite("z_buffer_size", &Sequential::z_buffer_size)
        .def_readwrite("z_buffer_block_size", &Sequential::z_buffer_block_size)
        .def_readwrite("input_size", &Sequential::input_size)
        .def_readwrite("num_samples", &Sequential::num_samples)
        .def_readwrite("training", &Sequential::training)
        .def_readwrite("param_update", &Sequential::param_update)
        .def_readwrite("device", &Sequential::device)
        .def_readwrite("input_state_update", &Sequential::input_state_update)
        .def_readwrite("num_threads", &Sequential::num_threads)
        .def_readwrite("device", &Sequential::device)
        .def("to_device", &Sequential::to_device)
        .def("params_to_host", &Sequential::params_to_host)
        .def("params_to_device", &Sequential::params_to_device)
        .def("set_threads", &Sequential::set_threads)
        .def("set_cap_factor", &Sequential::set_cap_factor,
             pybind11::arg("cap_factor"))
        .def("set_tf32", &Sequential::set_tf32, pybind11::arg("on"))
        .def("set_lowrank_norm", &Sequential::set_lowrank_norm,
             pybind11::arg("on"))
        .def("set_var_decay", &Sequential::set_var_decay, pybind11::arg("tau"),
             pybind11::arg("min_gain") = 0.0f)
        .def("train", &Sequential::train)
        .def("eval", &Sequential::eval)
        .def("forward",
             [](Sequential& self, pybind11::object arg1,
                pybind11::object arg2, bool propagate_movable_variance) {
                 if (pybind11::isinstance<BaseHiddenStates>(arg1)) {
                     BaseHiddenStates& input_states =
                         arg1.cast<BaseHiddenStates&>();
                     self.forward(input_states);
                 } else {
                     pybind11::array_t<float> mu_a_np =
                         arg1.cast<pybind11::array_t<float>>();
                     pybind11::array_t<float> var_a_np =
                         arg2.is_none() ? pybind11::array_t<float>()
                                        : arg2.cast<pybind11::array_t<float>>();
                     self.forward_py(mu_a_np, var_a_np,
                                     propagate_movable_variance);
                 }
             },
             pybind11::arg("mu_a"), pybind11::arg("var_a") = pybind11::none(),
             pybind11::arg("propagate_movable_variance") = true)
        .def("forward_recalibrate_bn", &Sequential::forward_recalibrate_bn,
             pybind11::arg("mu_a"),
             pybind11::arg("var_a") = pybind11::array_t<float>())
        .def("backward", &Sequential::backward)
        .def("smoother", &Sequential::smoother)
        .def("step", &Sequential::step)
        .def(
            "set_output_indices",
            [](Sequential& self,
               pybind11::array_t<int, pybind11::array::c_style |
                                          pybind11::array::forcecast>
                   unit_idx,
               int n_obs) {
                std::vector<int> idx(unit_idx.data(),
                                     unit_idx.data() + unit_idx.size());
                self.set_output_indices(idx, n_obs);
            },
            pybind11::arg("unit_idx"), pybind11::arg("n_obs"))
        .def_property(
            "batch_update",
            [](const Sequential& self) { return self.batch_update; },
            &Sequential::set_batch_update)
        .def_property(
            "capfree_obs_mode",
            [](const Sequential& self) { return self.capfree_obs_mode; },
            &Sequential::set_capfree_obs_mode)
        .def_readonly("capfree_stats", &Sequential::capfree_stats)
        .def_readwrite("capfree_step_scale", &Sequential::capfree_step_scale)
        .def_readwrite("capfree_wd", &Sequential::capfree_wd)
        .def_readwrite("capfree_wd_bn", &Sequential::capfree_wd_bn)
        .def_readwrite("capfree_bn_mult", &Sequential::capfree_bn_mult)
        .def_readwrite("capfree_prec_forget", &Sequential::capfree_prec_forget)
        .def_readwrite("capfree_prec_temp", &Sequential::capfree_prec_temp)
        .def_readwrite("capfree_prec_forget_head",
                       &Sequential::capfree_prec_forget_head)
        .def_readwrite("capfree_prec_temp_head",
                       &Sequential::capfree_prec_temp_head)
        .def_readwrite("capfree_head_alpha_cap",
                       &Sequential::capfree_head_alpha_cap)
        .def_readwrite("capfree_head_prior_frac",
                       &Sequential::capfree_head_prior_frac)
        .def_readwrite("capfree_layer_alpha_mode",
                       &Sequential::capfree_layer_alpha_mode)
        .def_readwrite("capfree_layer_alpha_p",
                       &Sequential::capfree_layer_alpha_p)
        .def_readwrite("capfree_layer_alpha_clip",
                       &Sequential::capfree_layer_alpha_clip)
        .def(
            "capfree_update",
            [](Sequential& self,
               pybind11::array_t<float, pybind11::array::c_style |
                                            pybind11::array::forcecast>
                   mu_obs,
               pybind11::object var_obs, pybind11::object selected_idx) {
                std::vector<float> mu(mu_obs.data(),
                                      mu_obs.data() + mu_obs.size());
                std::vector<float> var;
                if (!var_obs.is_none()) {
                    auto var_np = var_obs.cast<pybind11::array_t<
                        float, pybind11::array::c_style |
                                   pybind11::array::forcecast>>();
                    var.assign(var_np.data(), var_np.data() + var_np.size());
                }
                std::vector<int> idx;
                if (!selected_idx.is_none()) {
                    auto idx_np = selected_idx.cast<pybind11::array_t<
                        int, pybind11::array::c_style |
                                 pybind11::array::forcecast>>();
                    idx.assign(idx_np.data(), idx_np.data() + idx_np.size());
                }
                self.capfree_update(mu, var, idx);
            },
            pybind11::arg("mu_obs"), pybind11::arg("var_obs") = pybind11::none(),
            pybind11::arg("selected_idx") = pybind11::none())
        .def(
            "capfree_update_categorical",
            [](Sequential& self,
               pybind11::array_t<int, pybind11::array::c_style |
                                          pybind11::array::forcecast>
                   labels,
               float tau) {
                std::vector<int> lbl(labels.data(),
                                     labels.data() + labels.size());
                self.capfree_update_categorical(lbl, tau);
            },
            pybind11::arg("labels"), pybind11::arg("tau") = 1.0f)
        .def(
            "categorical_metrics",
            [](Sequential& self,
               pybind11::array_t<int, pybind11::array::c_style |
                                          pybind11::array::forcecast>
                   labels) {
                std::vector<int> lbl(labels.data(),
                                     labels.data() + labels.size());
                return self.categorical_metrics(lbl);
            },
            pybind11::arg("labels"))
        .def("capfree_norm_project", &Sequential::capfree_norm_project,
             pybind11::arg("mode") = 0)
        .def("reset_lstm_states", &Sequential::reset_lstm_states)
        .def("output_to_host", &Sequential::output_to_host)
        .def("delta_z_to_host", &Sequential::delta_z_to_host)
        .def(
            "set_delta_z",
            [](Sequential& self, pybind11::object arg1, pybind11::object arg2) {
                pybind11::array_t<float> mu_np =
                    arg1.cast<pybind11::array_t<float>>();
                pybind11::array_t<float> var_np =
                    arg2.cast<pybind11::array_t<float>>();
                std::vector<float> mu_vec(mu_np.size());
                std::memcpy(mu_vec.data(), mu_np.data(),
                            mu_np.size() * sizeof(float));
                std::vector<float> var_vec(var_np.size());
                std::memcpy(var_vec.data(), var_np.data(),
                            var_np.size() * sizeof(float));
                self.set_delta_z(mu_vec, var_vec);
            },
            pybind11::arg("delta_mu"), pybind11::arg("delta_var"))
        .def("get_layer_stack_info", &Sequential::get_layer_stack_info)
        .def("preinit_layer", &Sequential::preinit_layer)
        .def("get_neg_var_w_counter", &Sequential::get_neg_var_w_counter)
        .def("save", &Sequential::save)
        .def("load", &Sequential::load)
        .def("save_csv", &Sequential::save_csv)
        .def("load_csv", &Sequential::load_csv)
        .def("params_from", &Sequential::params_from)
        .def("parameters", &Sequential::parameters)
        .def("state_dict", &Sequential::state_dict)
        .def("load_state_dict", &Sequential::load_state_dict)
        .def("state_dict_arrays",
             [](Sequential& self) {
                 auto sd = self.state_dict();
                 pybind11::dict out;
                 for (const auto& kv : sd) {
                     const auto& t = kv.second;
                     const auto& mw = std::get<0>(t);
                     const auto& vw = std::get<1>(t);
                     const auto& mb = std::get<2>(t);
                     const auto& vb = std::get<3>(t);
                     out[kv.first.c_str()] = pybind11::make_tuple(
                         pybind11::array_t<float>(mw.size(), mw.data()),
                         pybind11::array_t<float>(vw.size(), vw.data()),
                         pybind11::array_t<float>(mb.size(), mb.data()),
                         pybind11::array_t<float>(vb.size(), vb.data()));
                 }
                 return out;
             })
        .def("load_state_dict_arrays",
             [](Sequential& self, pybind11::dict d) {
                 ParameterMap sd;
                 for (auto item : d) {
                     std::string key = item.first.cast<std::string>();
                     auto tup = item.second.cast<pybind11::tuple>();
                     auto to_vec = [](pybind11::handle h) {
                         auto a = h.cast<pybind11::array_t<
                             float, pybind11::array::c_style |
                                        pybind11::array::forcecast>>();
                         return std::vector<float>(a.data(),
                                                   a.data() + a.size());
                     };
                     sd[key] = std::make_tuple(to_vec(tup[0]), to_vec(tup[1]),
                                               to_vec(tup[2]), to_vec(tup[3]));
                 }
                 self.load_state_dict(sd);
             })
        .def("get_outputs", &Sequential::get_outputs)
        .def("get_outputs_smoother", &Sequential::get_outputs_smoother)
        .def("get_input_states", &Sequential::get_input_states)
        .def("get_norm_mean_var",
             [](Sequential& self) {
                 auto cpp_norm_mean_var = self.get_norm_mean_var();
                 pybind11::dict py_norm_mean_var;
                 for (const auto& pair : cpp_norm_mean_var) {
                     pybind11::list mu_ra;
                     pybind11::list var_ra;
                     pybind11::list mu_norm;
                     pybind11::list var_norm;
                     for (size_t i = 0; i < std::get<0>(pair.second).size();
                          i++) {
                         mu_ra.append(std::get<0>(pair.second)[i]);
                         var_ra.append(std::get<1>(pair.second)[i]);
                         mu_norm.append(std::get<2>(pair.second)[i]);
                         var_norm.append(std::get<3>(pair.second)[i]);
                     }
                     py_norm_mean_var[pair.first.c_str()] =
                         std::make_tuple(mu_ra, var_ra, mu_norm, var_norm);
                 }
                 return py_norm_mean_var;
             })
        .def(
            "get_lstm_states",
            [](Sequential& self, int time_step) {
                // Get the C++ unordered_map of states.
                auto states = self.get_lstm_states(time_step);
                // Convert it into a Python dict.
                pybind11::dict py_states;
                for (const auto& pair : states) {
                    // Wrap the int key as a pybind11::int_ so it can be used
                    // in the dict.
                    py_states[pybind11::int_(pair.first)] = pair.second;
                }
                return py_states;
            },
            pybind11::arg("time_step"))
        .def("get_attention_scores",
             [](Sequential& self) {
                 auto scores = self.get_attention_scores();
                 pybind11::dict py_scores;
                 for (size_t i = 0; i < scores.size(); i++) {
                     py_scores[pybind11::int_(i)] = scores[i];
                 }
                 return py_scores;
             })
        .def("set_lstm_states", [](Sequential& self, pybind11::dict py_states) {
            // Convert the Python dict to the required unordered_map.
            std::unordered_map<
                int, std::tuple<std::vector<float>, std::vector<float>,
                                std::vector<float>, std::vector<float>>>
                states;
            for (auto item : py_states) {
                int key = item.first.cast<int>();
                auto value = item.second.cast<
                    std::tuple<std::vector<float>, std::vector<float>,
                               std::vector<float>, std::vector<float>>>();
                states[key] = value;
            }
            self.set_lstm_states(states);
        });
}

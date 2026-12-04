"""Unit tests for Diagonal-plus-Low-Rank Cross-Covariance and Categorical Observation Model."""

import unittest

import numpy as np

import pytagi
from pytagi.nn import (
    AvgPool2d,
    BatchNorm2d,
    ClosedFormSoftmax,
    Conv2d,
    LayerNorm,
    Linear,
    MixtureReLU,
    MultiheadAttention,
    OutputUpdater,
    RMSNorm,
    Sequential,
)


def _has_cuda() -> bool:
    return pytagi.cuda.is_available()


class TestLowRankCovAndCategorical(unittest.TestCase):
    def test_shifted_closed_form_softmax_overflow_and_cpu_cuda_parity(self):
        rng = np.random.default_rng(0)
        B, C = 8, 64
        x = rng.normal(0.0, 5.0, size=(B, C)).astype(np.float32)
        x[0, 3] = 200.0  # would overflow unshifted exp(z)
        x[1, :] = -150.0
        var_x = rng.uniform(0.01, 15.0, size=(B, C)).astype(np.float32)

        # Identity Linear -> ClosedFormSoftmax feeds exact (x, var_x) into softmax
        lin_cpu = Linear(C, C, bias=False)
        net_cpu = Sequential(lin_cpu, ClosedFormSoftmax())
        sd = net_cpu.state_dict()
        k = list(sd.keys())[0]
        I = np.eye(C, dtype=np.float32).ravel().tolist()
        Z = np.zeros(C * C, dtype=np.float32).tolist()
        net_cpu.load_state_dict({k: (I, Z, [], [])})

        mu_cpu, var_cpu = net_cpu(x.ravel(), var_x.ravel())
        mu_cpu = mu_cpu.reshape(B, C)
        var_cpu = var_cpu.reshape(B, C)
        self.assertTrue(np.all(np.isfinite(mu_cpu)))
        self.assertTrue(np.all(np.isfinite(var_cpu)))
        np.testing.assert_allclose(mu_cpu.sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(mu_cpu >= 0.0) and np.all(mu_cpu <= 1.0))
        self.assertTrue(np.all(var_cpu >= 0.0))
        self.assertTrue(np.all(var_cpu <= mu_cpu * (1.0 - mu_cpu) + 1e-6))

        if _has_cuda():
            net_gpu = Sequential(Linear(C, C, bias=False), ClosedFormSoftmax())
            net_gpu.load_state_dict({k: (I, Z, [], [])})
            net_gpu.to_device("cuda")
            mu_gpu, var_gpu = net_gpu(x.ravel(), var_x.ravel())
            mu_gpu = mu_gpu.reshape(B, C)
            var_gpu = var_gpu.reshape(B, C)
            np.testing.assert_allclose(mu_gpu, mu_cpu, atol=1e-5)
            np.testing.assert_allclose(var_gpu, var_cpu, atol=1e-5)

    def test_categorical_output_updater_exact_values_and_masking(self):
        devices = ["cpu", "cuda"] if _has_cuda() else ["cpu"]
        for device in devices:
            for tau in (1.0, 0.5):
                pytagi.manual_seed(0)
                B, C = 6, 10
                x = np.random.default_rng(1).normal(0, 1, size=(B, 8)).astype(np.float32)
                labels = np.array([0, 3, -100, 9, -1, 5], dtype=np.int32)

                net = Sequential(Linear(8, C), ClosedFormSoftmax())
                if device == "cuda":
                    net.to_device("cuda")
                mu_a, _ = net(x.ravel())
                mu_a = mu_a.reshape(B, C)

                var_z = np.asarray(
                    net.input_z_buffer.var_a[: B * C], dtype=np.float64
                ).reshape(B, C)

                updater = OutputUpdater(net.device)
                # 1) Default Exact Rank-1 Multinomial Sherman-Morrison vs dense inverse
                updater.update_categorical(
                    net.output_z_buffer,
                    net.input_z_buffer,
                    labels,
                    net.input_delta_z_buffer,
                    tau=tau,
                )
                net.delta_z_to_host()
                dmu = np.asarray(
                    net.input_delta_z_buffer.delta_mu[: B * C]
                ).reshape(B, C)
                dvar = np.asarray(
                    net.input_delta_z_buffer.delta_var[: B * C]
                ).reshape(B, C)

                p = mu_a.astype(np.float64)
                vz = var_z.astype(np.float64)
                for row in range(B):
                    lbl = int(labels[row])
                    if lbl < 0 or lbl >= C:
                        np.testing.assert_allclose(dmu[row], 0.0, atol=1e-7)
                        np.testing.assert_allclose(dvar[row], 0.0, atol=1e-7)
                    else:
                        y = np.zeros(C, dtype=np.float64)
                        y[lbl] = 1.0
                        J = (np.diag(p[row]) - np.outer(p[row], p[row])) / tau
                        Sigma_post = np.linalg.inv(np.diag(1.0 / vz[row]) + J)
                        exp_dmu = (Sigma_post @ ((y - p[row]) / tau)) / vz[row]
                        exp_dvar = (np.diag(Sigma_post) - vz[row]) / (vz[row] ** 2)
                        np.testing.assert_allclose(dmu[row], exp_dmu, atol=1e-5)
                        np.testing.assert_allclose(dvar[row], exp_dvar, atol=1e-5)
                        self.assertLess(abs(float(dmu[row].sum())), 1e-5)

                # 2) Diagonal truncation ablation (exact_rank1=False)
                updater.update_categorical(
                    net.output_z_buffer,
                    net.input_z_buffer,
                    labels,
                    net.input_delta_z_buffer,
                    tau=tau,
                    exact_rank1=False,
                )
                net.delta_z_to_host()
                dmu_d = np.asarray(
                    net.input_delta_z_buffer.delta_mu[: B * C]
                ).reshape(B, C)
                dvar_d = np.asarray(
                    net.input_delta_z_buffer.delta_var[: B * C]
                ).reshape(B, C)
                for row in range(B):
                    lbl = int(labels[row])
                    if lbl < 0 or lbl >= C:
                        np.testing.assert_allclose(dmu_d[row], 0.0, atol=1e-7)
                        np.testing.assert_allclose(dvar_d[row], 0.0, atol=1e-7)
                    else:
                        y = np.zeros(C, dtype=np.float64)
                        y[lbl] = 1.0
                        h = p[row] * (1.0 - p[row]) / tau
                        denom = 1.0 + vz[row] * h
                        np.testing.assert_allclose(
                            dmu_d[row], (y - p[row]) / (tau * denom), atol=1e-5
                        )
                        np.testing.assert_allclose(
                            dvar_d[row], -h / denom, atol=1e-5
                        )

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_rmsnorm_lowrank_cov_scale_invariance(self):
        pytagi.manual_seed(0)
        B, D = 4, 32
        rng = np.random.default_rng(2)
        x = rng.normal(0.5, 1.2, size=(B, D)).astype(np.float32)

        net = Sequential(RMSNorm([D]))
        net.input_state_update = True
        net.to_device("cuda")
        net.set_lowrank_cov(True)
        net.train()
        net(x.ravel())

        updater = OutputUpdater(net.device)
        mu_obs = rng.normal(0.0, 1.0, size=(B * D,)).astype(np.float32)
        var_obs = np.full((B * D,), 0.5, dtype=np.float32)
        updater.update(
            net.output_z_buffer, mu_obs, var_obs, net.input_delta_z_buffer
        )
        net.backward()
        net.delta_z_to_host()
        d_in = np.asarray(net.output_delta_z_buffer.delta_mu[: B * D]).reshape(B, D)

        # Scale invariance: x . delta_mu_in == 0 for every row
        dots = np.sum(x * d_in, axis=1)
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(d_in, axis=1)
        self.assertTrue(np.all(np.abs(dots) / np.maximum(norms, 1e-8) < 1e-4))

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_layernorm_lowrank_cov_shift_and_scale_invariance(self):
        pytagi.manual_seed(0)
        B, D = 4, 32
        rng = np.random.default_rng(3)
        x = rng.normal(0.5, 1.2, size=(B, D)).astype(np.float32)

        net = Sequential(LayerNorm([D]))
        net.input_state_update = True
        net.to_device("cuda")
        net.set_lowrank_cov(True)
        net.train()
        net(x.ravel())

        updater = OutputUpdater(net.device)
        mu_obs = rng.normal(0.0, 1.0, size=(B * D,)).astype(np.float32)
        var_obs = np.full((B * D,), 0.5, dtype=np.float32)
        updater.update(
            net.output_z_buffer, mu_obs, var_obs, net.input_delta_z_buffer
        )
        net.backward()
        net.delta_z_to_host()
        d_in = np.asarray(net.output_delta_z_buffer.delta_mu[: B * D]).reshape(B, D)

        # Shift invariance: sum(d_in) == 0 per row
        row_sums = np.abs(np.sum(d_in, axis=1))
        row_l1 = np.sum(np.abs(d_in), axis=1)
        self.assertTrue(np.all(row_sums / np.maximum(row_l1, 1e-8) < 1e-5))

        # Scale invariance: (x - mean(x)) . d_in == 0 per row
        xc = x - x.mean(axis=1, keepdims=True)
        dots = np.abs(np.sum(xc * d_in, axis=1))
        norms = np.linalg.norm(xc, axis=1) * np.linalg.norm(d_in, axis=1)
        self.assertTrue(np.all(dots / np.maximum(norms, 1e-8) < 1e-4))

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_batchnorm2d_lowrank_cov_shift_and_scale_invariance(self):
        pytagi.manual_seed(0)
        B, C, H, W = 4, 8, 6, 6
        rng = np.random.default_rng(4)
        x = rng.normal(0.3, 1.1, size=(B, C, H, W)).astype(np.float32)

        # Conv1x1 with identity weights -> BatchNorm2d verifies full 2D BN invariance
        net = Sequential(
            Conv2d(C, C, 1, bias=False, in_width=W, in_height=H),
            BatchNorm2d(C),
        )
        net.input_state_update = True
        net.to_device("cuda")
        net.set_lowrank_cov(True)
        net.train()
        net(x.ravel())
        sd = net.state_dict()
        conv_k = [k for k in sd if "Conv" in k][0]
        I = np.eye(C, dtype=np.float32).ravel().tolist()
        Z = np.zeros(C * C, dtype=np.float32).tolist()
        sd[conv_k] = (I, Z, [], [])
        net.load_state_dict(sd)
        net.params_to_device()
        net(x.ravel())

        updater = OutputUpdater(net.device)
        n = B * C * H * W
        mu_obs = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
        var_obs = np.full((n,), 0.5, dtype=np.float32)
        updater.update(
            net.output_z_buffer, mu_obs, var_obs, net.input_delta_z_buffer
        )
        net.backward()
        net.delta_z_to_host()
        # After Conv1x1(I) -> BN2d backward, output_delta_z_buffer holds BN2d delta_mu_in
        d_in = np.asarray(net.output_delta_z_buffer.delta_mu[:n]).reshape(
            B, C, H, W
        )

        # Exact per-channel shift invariance: sum_{b,h,w} d_in == 0
        ch_sums = np.abs(d_in.sum(axis=(0, 2, 3)))
        ch_l1 = np.abs(d_in).sum(axis=(0, 2, 3))
        self.assertTrue(np.all(ch_sums / np.maximum(ch_l1, 1e-8) < 1e-5))

        # Exact per-channel scale invariance: sum_{b,h,w} (x - mean_ch(x)) * d_in == 0
        xc = x - x.mean(axis=(0, 2, 3), keepdims=True)
        dots = np.abs((xc * d_in).sum(axis=(0, 2, 3)))
        norms = np.sqrt((xc ** 2).sum(axis=(0, 2, 3))) * np.sqrt(
            (d_in ** 2).sum(axis=(0, 2, 3))
        )
        self.assertTrue(np.all(dots / np.maximum(norms, 1e-8) < 1e-4))

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_attention_lowrank_cov_and_categorical_sequence_step(self):
        for use_cfsoftmax in (False, True):
            for use_causal_mask in (False, True):
                pytagi.manual_seed(0)
                B, T, D, V = 2, 6, 16, 12
                rng = np.random.default_rng(5)
                x = rng.normal(0.0, 0.5, size=(B, T, D)).astype(np.float32)
                labels = rng.integers(0, V, size=(B * T,), dtype=np.int32)
                labels[-1] = -100

                net = Sequential(
                    RMSNorm([D]),
                    MultiheadAttention(
                        embed_dim=D,
                        num_heads=2,
                        num_kv_heads=2,
                        seq_len=T,
                        use_causal_mask=use_causal_mask,
                    ),
                    Linear(D, V, gain_weight=0.5, gain_bias=0.5),
                    ClosedFormSoftmax(),
                )
                net.to_device("cuda")
                net.set_lowrank_cov(True)
                net.set_attn_cfsoftmax(use_cfsoftmax)
                net.train()

                updater = OutputUpdater(net.device)
                losses = []
                for _ in range(6):
                    mu_a, var_a = net(x)
                    probs = mu_a.reshape(B * T, V)
                    self.assertTrue(np.all(np.isfinite(probs)))
                    self.assertTrue(np.all(np.isfinite(var_a)))
                    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

                    valid = labels >= 0
                    ce = -np.mean(
                        np.log(np.clip(probs[valid, labels[valid]], 1e-7, 1.0))
                    )
                    losses.append(ce)

                    updater.update_categorical(
                        net.output_z_buffer,
                        net.input_z_buffer,
                        labels,
                        net.input_delta_z_buffer,
                        tau=1.0,
                    )
                    net.backward()
                    net.step()

                self.assertTrue(np.all(np.isfinite(losses)))
                self.assertLess(losses[-1], losses[0])

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_conv_bn_categorical_end_to_end_step(self):
        pytagi.manual_seed(0)
        B, C_in, H, W, K = 4, 3, 8, 8, 5
        rng = np.random.default_rng(6)
        x = rng.normal(0.0, 1.0, size=(B, C_in, H, W)).astype(np.float32)
        labels = np.array([0, 2, 4, 1], dtype=np.int32)

        net = Sequential(
            Conv2d(C_in, 8, 3, padding=1, bias=False, in_width=W, in_height=H),
            BatchNorm2d(8),
            MixtureReLU(),
            AvgPool2d(8),
            Linear(8, K),
            ClosedFormSoftmax(),
        )
        net.to_device("cuda")
        net.set_lowrank_cov(True)
        net.train()

        updater = OutputUpdater(net.device)
        losses = []
        for _ in range(4):
            mu_a, var_a = net(x.ravel())
            probs = mu_a.reshape(B, K)
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all(np.isfinite(var_a)))
            ce = -np.mean(
                np.log(np.clip(probs[np.arange(B), labels], 1e-7, 1.0))
            )
            losses.append(ce)
            updater.update_categorical(
                net.output_z_buffer,
                net.input_z_buffer,
                labels,
                net.input_delta_z_buffer,
            )
            net.backward()
            net.step()

        self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()

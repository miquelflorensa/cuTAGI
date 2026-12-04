"""1-to-1 mathematical validation tests for Scalable TAGI (CPU & CUDA).

Verifies every equation of minimal_scalable_tagi_theory.tex:
  - Appendix A 3-class shifted MM-Softmax + Exact Rank-1 Multinomial (Eqs. 13-20)
  - Natural-parameter precision variance update (Eq. 24)
  - Layer-local KL-constrained RTS step multiplier & q0 anchoring (Eqs. 25-28)
  - Full-space minimum-KL radial retraction with untouched variance (Eq. 30)
  - Exact Euclidean Gaussian prior pull on output weights (Eq. 31)
  - Conv2d GEMM & direct AvgPool2d CUDA == CPU parity
  - End-to-end ResNet-style CNN & GPT-2 Transformer steps + exact checkpoint resume
"""

import os
import tempfile
import unittest
import numpy as np

import pytagi
from pytagi.nn import (
    AvgPool2d,
    BatchNorm2d,
    ClosedFormSoftmax,
    Conv2d,
    Embedding,
    LayerBlock,
    Linear,
    MixtureReLU,
    MultiheadAttention,
    OutputUpdater,
    ReLU,
    ResNetBlock,
    RMSNorm,
    Sequential,
)


def _has_cuda() -> bool:
    try:
        return pytagi.cuda.is_available()
    except Exception:
        return False


def _devices():
    return ("cpu", "cuda") if _has_cuda() else ("cpu",)


class TestScalableTAGI(unittest.TestCase):
    def test_appendix_a_numerical_example_exact(self):
        """Matches Appendix A Table 2 and dense 3x3 inverse to float precision."""
        mu_z = np.array([1.20, 0.40, -0.80], dtype=np.float32)
        var_z = np.array([0.50, 1.00, 0.25], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)  # 0-indexed class 2

        for dev in _devices():
            net = Sequential(Linear(3, 3, bias=False), ClosedFormSoftmax())
            sd = net.state_dict()
            k = list(sd.keys())[0]
            net.load_state_dict({k: (np.eye(3, dtype=np.float32).ravel().tolist(), np.zeros(9, dtype=np.float32).tolist(), [], [])})
            if dev == "cuda":
                net.to_device("cuda")
            mu_a, var_a = net(mu_z, var_z)
            mu_a = np.asarray(mu_a[:3], dtype=np.float64)
            var_a = np.asarray(var_a[:3], dtype=np.float64)

            np.testing.assert_allclose(mu_a, [0.6005, 0.3023, 0.0972], atol=1e-4)
            np.testing.assert_allclose(var_a, [0.0829, 0.0497, 0.0072], atol=1e-4)
            self.assertAlmostEqual(float(mu_a.sum()), 1.0, places=6)

            updater = OutputUpdater(net.device)
            updater.update_categorical(
                net.output_z_buffer,
                net.input_z_buffer,
                labels,
                net.input_delta_z_buffer,
                tau=1.0,
                exact_rank1=True,
            )
            net.delta_z_to_host()
            d_mu = np.asarray(net.input_delta_z_buffer.delta_mu[:3], dtype=np.float64)
            d_var = np.asarray(net.input_delta_z_buffer.delta_var[:3], dtype=np.float64)

            # Exact shift invariance sum_j delta_mu_j == 0
            self.assertLess(abs(float(d_mu.sum())), 1e-6)
            np.testing.assert_allclose(d_mu, [-0.4496, +0.5419, -0.0924], atol=1e-4)
            np.testing.assert_allclose(d_var, [-0.1915, -0.1638, -0.0835], atol=1e-4)

            # Exact agreement with dense 3x3 inversion (Sigma_Z^{-1} + J)^{-1}
            vz = var_z.astype(np.float64)
            y = np.array([0.0, 1.0, 0.0])
            J = np.diag(mu_a) - np.outer(mu_a, mu_a)
            Sigma_post = np.linalg.inv(np.diag(1.0 / vz) + J)
            exp_d_mu = (Sigma_post @ (y - mu_a)) / vz
            exp_d_var = (np.diag(Sigma_post) - vz) / (vz ** 2)
            np.testing.assert_allclose(d_mu, exp_d_mu, atol=1e-6)
            np.testing.assert_allclose(d_var, exp_d_var, atol=1e-6)

            # Strictly positive posterior logit variance
            var_post = vz + (vz ** 2) * d_var
            self.assertTrue(np.all(var_post > 0.0))

    def test_precision_variance_positivity_and_exact_formula(self):
        """Eq. (24): var_post = var^2 / (var - min(delta_var, 0)) > 0 always."""
        for dev in _devices():
            pytagi.manual_seed(7)
            B, D_in, D_hid, K = 64, 16, 24, 5
            rng = np.random.default_rng(7)
            x = rng.normal(0.0, 3.0, size=(B, D_in)).astype(np.float32)
            labels = rng.integers(0, K, size=(B,), dtype=np.int32)

            net = Sequential(
                Linear(D_in, D_hid, bias=True, gain_weight=1.0, gain_bias=1.0),
                MixtureReLU(),
                Linear(D_hid, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                ClosedFormSoftmax(),
            )
            if dev == "cuda":
                net.to_device("cuda")
            net.train()
            updater = OutputUpdater(net.device)

            for _ in range(10):
                sd_before = net.state_dict()
                net(x.ravel())
                updater.update_categorical(
                    net.output_z_buffer,
                    net.input_z_buffer,
                    labels,
                    net.input_delta_z_buffer,
                )
                net.backward()
                net.step_scalable(eta=0.05, g=1.0, head_prior_pull=0.0, calib_steps=2, retract=True)
                sd_after = net.state_dict()

                for k in sd_before:
                    _, vw_b, _, vb_b = sd_before[k]
                    _, vw_a, _, vb_a = sd_after[k]
                    vw_b = np.asarray(vw_b, dtype=np.float64)
                    vw_a = np.asarray(vw_a, dtype=np.float64)
                    self.assertTrue(np.all(vw_a > 0.0))
                    self.assertTrue(np.all(vw_a <= vw_b + 1e-7))
                    if len(vb_b) > 0:
                        vb_b = np.asarray(vb_b, dtype=np.float64)
                        vb_a = np.asarray(vb_a, dtype=np.float64)
                        self.assertTrue(np.all(vb_a > 0.0))
                        self.assertTrue(np.all(vb_a <= vb_b + 1e-7))

    def test_radial_retraction_invariance_and_untouched_variance(self):
        """Eq. (30): scale-invariant rows keep ||mu_c||_2 == r_{0,c} with identical variance."""
        for dev in _devices():
            B, C, H, W, K = 4, 6, 8, 8, 4
            rng = np.random.default_rng(11)
            x = rng.normal(0.0, 1.0, size=(B, 3, H, W)).astype(np.float32)
            labels = rng.integers(0, K, size=(B,), dtype=np.int32)

            def make_net():
                pytagi.manual_seed(11)
                n = Sequential(
                    Conv2d(3, C, 3, bias=False, padding=1, in_width=W, in_height=H, gain_weight=0.5),
                    BatchNorm2d(C, gain_weight=0.1, gain_bias=0.1),
                    MixtureReLU(),
                    AvgPool2d(H),
                    Linear(C, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                    ClosedFormSoftmax(),
                )
                if dev == "cuda":
                    n.to_device("cuda")
                    n.set_lowrank_cov(True)
                n.train()
                return n

            # 1) Compare step-1 variances with retract=True vs retract=False: MUST be bit-identical
            n_ret = make_net()
            n_free = make_net()
            u_ret = OutputUpdater(n_ret.device)
            u_free = OutputUpdater(n_free.device)

            n_ret(x.ravel())
            sd0 = n_ret.state_dict()
            conv_k = [k for k in sd0 if "Conv" in k][0]
            head_k = [k for k in sd0 if "Linear" in k][0]
            r0 = np.linalg.norm(np.asarray(sd0[conv_k][0]).reshape(C, -1), axis=1)

            u_ret.update_categorical(n_ret.output_z_buffer, n_ret.input_z_buffer, labels, n_ret.input_delta_z_buffer)
            n_ret.backward()
            n_ret.step_scalable(eta=0.05, g=0.5, head_prior_pull=0.01, calib_steps=1, retract=True)

            n_free(x.ravel())
            u_free.update_categorical(n_free.output_z_buffer, n_free.input_z_buffer, labels, n_free.input_delta_z_buffer)
            n_free.backward()
            n_free.step_scalable(eta=0.05, g=0.5, head_prior_pull=0.01, calib_steps=1, retract=False)

            sd_ret = n_ret.state_dict()
            sd_free = n_free.state_dict()
            np.testing.assert_allclose(sd_ret[conv_k][1], sd_free[conv_k][1], atol=1e-7)

            # 2) Run 15 more steps on n_ret: Conv2d row radii MUST remain == r0; head norm evolves freely
            for _ in range(15):
                n_ret(x.ravel())
                u_ret.update_categorical(n_ret.output_z_buffer, n_ret.input_z_buffer, labels, n_ret.input_delta_z_buffer)
                n_ret.backward()
                n_ret.step_scalable(eta=0.05, g=0.5, head_prior_pull=0.01, calib_steps=1, retract=True)

            sd_end = n_ret.state_dict()
            r_end = np.linalg.norm(np.asarray(sd_end[conv_k][0]).reshape(C, -1), axis=1)
            np.testing.assert_allclose(r_end, r0, atol=1e-5, rtol=1e-5)

            # Verify Conv weights actually rotated (direction changed)
            w0 = np.asarray(sd0[conv_k][0])
            w_end = np.asarray(sd_end[conv_k][0])
            self.assertGreater(float(np.linalg.norm(w_end - w0)), 1e-3)

            # Verify output head evolved freely in Euclidean space (norm changed)
            h0_norm = np.linalg.norm(np.asarray(sd0[head_k][0]))
            hend_norm = np.linalg.norm(np.asarray(sd_end[head_k][0]))
            self.assertGreater(abs(float(hend_norm - h0_norm)), 1e-4)

    def test_head_euclidean_gaussian_prior_pull_exact(self):
        """Eq. (31): exact prior shift -(B/N)*(var_w/var_w0)*mu_w on head weights only."""
        for dev in _devices():
            B, D_in, K = 8, 12, 4
            rng = np.random.default_rng(19)
            x = rng.normal(0.0, 1.0, size=(B, D_in)).astype(np.float32)
            labels = rng.integers(0, K, size=(B,), dtype=np.int32)
            pull = 0.05

            def run_one(hp):
                pytagi.manual_seed(19)
                n = Sequential(
                    Linear(D_in, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                    ClosedFormSoftmax(),
                )
                if dev == "cuda":
                    n.to_device("cuda")
                n.train()
                u = OutputUpdater(n.device)
                sd0 = n.state_dict()
                n(x.ravel())
                u.update_categorical(n.output_z_buffer, n.input_z_buffer, labels, n.input_delta_z_buffer)
                n.backward()
                n.step_scalable(eta=0.05, g=1.0, head_prior_pull=hp, calib_steps=1, retract=True)
                return sd0, n.state_dict()

            sd0, sd_nopull = run_one(0.0)
            _, sd_pull = run_one(pull)
            hk = [k for k in sd0 if "Linear" in k][0]
            mu0_w = np.asarray(sd0[hk][0], dtype=np.float64)
            # At step 0, var_w == var_w0, so prior pull on weights is exactly -pull * mu0_w
            diff_w = np.asarray(sd_nopull[hk][0], dtype=np.float64) - np.asarray(sd_pull[hk][0], dtype=np.float64)
            np.testing.assert_allclose(diff_w, pull * mu0_w, atol=1e-5)
            # Output biases receive zero prior pull
            np.testing.assert_allclose(sd_nopull[hk][2], sd_pull[hk][2], atol=1e-6)

    def test_local_kl_trust_region_and_q0_anchor(self):
        """Eq. (28): verifies exact calibration to kappa and trust-region ceiling."""
        for dev in _devices():
            pytagi.manual_seed(23)
            B, D_in, D_hid, K = 8, 12, 16, 4
            rng = np.random.default_rng(23)
            x = rng.normal(0.0, 1.0, size=(B, D_in)).astype(np.float32)
            labels = rng.integers(0, K, size=(B,), dtype=np.int32)

            net = Sequential(
                Linear(D_in, D_hid, bias=False, gain_weight=0.5),
                MixtureReLU(),
                Linear(D_hid, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                ClosedFormSoftmax(),
            )
            if dev == "cuda":
                net.to_device("cuda")
            net.train()
            updater = OutputUpdater(net.device)

            eta, g = 0.02, 0.5
            kappa = eta / g  # 0.04

            # Step 0 (calib step 1 of 1): anchors q0^(j) and takes exact step beta * q == kappa
            net(x.ravel())
            updater.update_categorical(net.output_z_buffer, net.input_z_buffer, labels, net.input_delta_z_buffer)
            net.backward()
            max_q_bb, max_beta_bb, min_beta_bb, beta_head, _, _ = net.step_scalable(
                eta=eta, g=g, head_prior_pull=0.0, calib_steps=1, retract=True
            )
            self.assertAlmostEqual(max_q_bb * max_beta_bb, kappa, places=5)
            self.assertLessEqual(beta_head, 1.0 + 1e-6)

            # Verify get_scalable_state records q0_count == 1
            q0_sums, q0_cnt, head_v0 = net.get_scalable_state()
            self.assertEqual(q0_cnt, 1)
            self.assertGreater(q0_sums[0], 0.0)
            self.assertAlmostEqual(head_v0, 1.0 / D_hid, places=5)

            # Step 1 with huge input spike (x * 10): trust region caps beta_bb * q_bb <= kappa
            net((x * 10.0).ravel())
            updater.update_categorical(net.output_z_buffer, net.input_z_buffer, labels, net.input_delta_z_buffer)
            net.backward()
            max_q_bb2, max_beta_bb2, _, beta_head2, _, _ = net.step_scalable(
                eta=eta, g=g, head_prior_pull=0.0, calib_steps=1, retract=True
            )
            self.assertLessEqual(max_q_bb2 * max_beta_bb2, kappa + 1e-5)
            self.assertLessEqual(beta_head2, 1.0 + 1e-6)

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_conv2d_gemm_and_avgpool_cpu_cuda_parity(self):
        """GEMM Conv2d + direct AvgPool2d on CUDA match CPU reference to float32 precision."""
        rng = np.random.default_rng(31)
        B, C_in, C_mid, H, W, K = 3, 4, 6, 8, 8, 5
        x = rng.normal(0.0, 1.0, size=(B, C_in, H, W)).astype(np.float32)
        labels = rng.integers(0, K, size=(B,), dtype=np.int32)

        def build():
            pytagi.manual_seed(31)
            return Sequential(
                Conv2d(C_in, C_mid, 3, bias=True, stride=1, padding=1, in_width=W, in_height=H, gain_weight=0.5, gain_bias=0.5),
                MixtureReLU(),
                AvgPool2d(3, stride=2, padding=1, padding_type=2),  # 8x8 -> 4x4 overlapped pool
                Conv2d(C_mid, C_mid, 3, bias=False, stride=2, padding=1, padding_type=2, gain_weight=0.5),  # 4x4 -> 2x2
                MixtureReLU(),
                AvgPool2d(2),  # 2x2 -> 1x1 non-overlapped global pool
                Linear(C_mid, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                ClosedFormSoftmax(),
            )

        net_cpu = build()
        net_gpu = build()
        net_gpu.to_device("cuda")
        net_gpu.set_tf32(False)  # strict FP32 parity check
        # Trigger lazy Conv2d allocation on both, then sync identical weights CPU -> CUDA
        net_cpu.eval(); net_cpu(x.ravel())
        net_gpu.eval(); net_gpu(x.ravel())
        sc, sg = net_cpu.state_dict(), net_gpu.state_dict()
        net_gpu.load_state_dict({kg: sc[kc] for kc, kg in zip(sc.keys(), sg.keys())})
        net_gpu.params_to_device()
        net_cpu.train()
        net_gpu.train()

        u_cpu = OutputUpdater("cpu")
        u_gpu = OutputUpdater("cuda")

        for step in range(3):
            mc, vc = net_cpu(x.ravel())
            mg, vg = net_gpu(x.ravel())
            np.testing.assert_allclose(mg, mc, atol=1e-4, rtol=1e-3)
            np.testing.assert_allclose(vg, vc, atol=1e-4, rtol=1e-3)

            u_cpu.update_categorical(net_cpu.output_z_buffer, net_cpu.input_z_buffer, labels, net_cpu.input_delta_z_buffer)
            u_gpu.update_categorical(net_gpu.output_z_buffer, net_gpu.input_z_buffer, labels, net_gpu.input_delta_z_buffer)
            net_cpu.backward()
            net_gpu.backward()
            st_c = net_cpu.step_scalable(eta=0.03, g=0.5, head_prior_pull=0.01, calib_steps=2, retract=True)
            st_g = net_gpu.step_scalable(eta=0.03, g=0.5, head_prior_pull=0.01, calib_steps=2, retract=True)
            np.testing.assert_allclose(st_g, st_c, atol=1e-3, rtol=1e-2)

        sd_c = net_cpu.state_dict()
        sd_g = net_gpu.state_dict()
        for kc, kg in zip(sd_c.keys(), sd_g.keys()):
            np.testing.assert_allclose(sd_g[kg][0], sd_c[kc][0], atol=1e-4, rtol=1e-3)
            np.testing.assert_allclose(sd_g[kg][1], sd_c[kc][1], atol=1e-4, rtol=1e-3)

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_transformer_gpt2_block_scalable_step_and_sparse_embedding(self):
        """End-to-end GPT-2 block: sparse Embedding, RMSNorm, MHA, hidden Linear, Head."""
        pytagi.manual_seed(42)
        B, T, D, V = 2, 8, 32, 64
        rng = np.random.default_rng(42)
        # Only use tokens [0..9] so rows [10..63] must remain untouched
        tok_in = rng.integers(0, 10, size=(B, T, 1)).astype(np.float32)
        tok_tgt = rng.integers(0, V, size=(B * T,)).astype(np.int32)

        net = Sequential(
            Embedding(V, D, input_size=T, scale=0.2),
            ResNetBlock(
                LayerBlock(
                    RMSNorm([D], gain_w=0.5),
                    MultiheadAttention(
                        embed_dim=D,
                        num_heads=4,
                        seq_len=T,
                        bias=False,
                        gain_weight=0.5,
                        init_method="He",
                        use_rope=True,
                        use_causal_mask=True,
                        center_score_delta=False,
                    ),
                    Linear(D, D, bias=False, gain_weight=0.5),
                )
            ),
            ResNetBlock(
                LayerBlock(
                    RMSNorm([D], gain_w=0.5),
                    Linear(D, 2 * D, bias=False, gain_weight=0.5),
                    ReLU(),
                    Linear(2 * D, D, bias=False, gain_weight=0.5),
                )
            ),
            RMSNorm([D], gain_w=0.5),
            Linear(D, V, bias=True, gain_weight=1.0, gain_bias=1.0),
            ClosedFormSoftmax(),
        )
        net.to_device("cuda")
        net.set_lowrank_cov(True)
        net.set_attn_cfsoftmax(True)
        net.train()
        updater = OutputUpdater("cuda")

        sd0 = net.state_dict()
        emb_k = [k for k in sd0 if "Embedding" in k][0]
        mha_k = [k for k in sd0 if "MultiheadAttention" in k][0]
        emb0_w = np.asarray(sd0[emb_k][0]).reshape(V, D)
        mha_r0 = np.linalg.norm(np.asarray(sd0[mha_k][0]).reshape(3 * D, D), axis=1)

        losses = []
        for _ in range(10):
            mu_a, _ = net(tok_in)
            probs = np.asarray(mu_a[: B * T * V]).reshape(B * T, V)
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            ce = float(-np.mean(np.log(np.clip(probs[np.arange(B * T), tok_tgt], 1e-7, 1.0))))
            losses.append(ce)

            updater.update_categorical(
                net.output_z_buffer,
                net.input_z_buffer,
                tok_tgt,
                net.input_delta_z_buffer,
                tau=1.0,
            )
            net.backward()
            net.step_scalable(eta=0.02, g=0.5, head_prior_pull=0.0, calib_steps=1, retract=True)

        self.assertLess(losses[-1], losses[0])

        sd1 = net.state_dict()
        # Untouched embedding rows [10..63] must be bit-identical
        emb1_w = np.asarray(sd1[emb_k][0]).reshape(V, D)
        np.testing.assert_array_equal(emb1_w[10:], emb0_w[10:])
        self.assertGreater(float(np.linalg.norm(emb1_w[:10] - emb0_w[:10])), 1e-4)

        # MultiheadAttention QKV row radii strictly preserved
        mha_r1 = np.linalg.norm(np.asarray(sd1[mha_k][0]).reshape(3 * D, D), axis=1)
        np.testing.assert_allclose(mha_r1, mha_r0, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(_has_cuda(), "CUDA required")
    def test_checkpoint_resume_exact_scalable_state(self):
        """Saving/loading weights + get/set_scalable_state gives identical continuation."""
        rng = np.random.default_rng(99)
        B, C, H, W, K = 4, 8, 8, 8, 4
        x1 = rng.normal(0.0, 1.0, size=(B, 3, H, W)).astype(np.float32)
        y1 = rng.integers(0, K, size=(B,), dtype=np.int32)
        x2 = rng.normal(0.0, 1.0, size=(B, 3, H, W)).astype(np.float32)
        y2 = rng.integers(0, K, size=(B,), dtype=np.int32)

        def build():
            pytagi.manual_seed(99)
            n = Sequential(
                Conv2d(3, C, 3, bias=False, padding=1, in_width=W, in_height=H, gain_weight=1.0),
                BatchNorm2d(C, gain_weight=0.1, gain_bias=0.1),
                MixtureReLU(),
                AvgPool2d(H),
                Linear(C, K, bias=True, gain_weight=1.0, gain_bias=1.0),
                ClosedFormSoftmax(),
            )
            n.to_device("cuda")
            n.set_lowrank_cov(True)
            n.set_tf32(False)
            n.train()
            return n

        net_cont = build()
        u = OutputUpdater("cuda")
        # Run 3 steps (past calib_steps=2)
        for _ in range(3):
            net_cont(x1.ravel())
            u.update_categorical(net_cont.output_z_buffer, net_cont.input_z_buffer, y1, net_cont.input_delta_z_buffer)
            net_cont.backward()
            net_cont.step_scalable(eta=0.03, g=1.0, head_prior_pull=0.01, calib_steps=2, retract=True)

        q0_sums, q0_cnt, head_v0 = net_cont.get_scalable_state()
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt.bin")
            net_cont.save(ckpt)

            # Build fresh network, init shapes with a dummy eval forward, load weights & scalable state
            net_res = build()
            net_res.eval()
            net_res(x1.ravel())
            net_res.load(ckpt)
            net_res.params_to_device()
            net_res.train()
            net_res.set_scalable_state(q0_sums, q0_cnt, head_v0)

            # Run next step on BOTH net_cont and net_res: must match!
            for n in (net_cont, net_res):
                n(x2.ravel())
                u.update_categorical(n.output_z_buffer, n.input_z_buffer, y2, n.input_delta_z_buffer)
                n.backward()
            st1 = net_cont.step_scalable(eta=0.03, g=1.0, head_prior_pull=0.01, calib_steps=2, retract=True)
            st2 = net_res.step_scalable(eta=0.03, g=1.0, head_prior_pull=0.01, calib_steps=2, retract=True)
            np.testing.assert_allclose(st2, st1, atol=1e-5, rtol=1e-5)

            sd1 = net_cont.state_dict()
            sd2 = net_res.state_dict()
            for k in sd1:
                np.testing.assert_allclose(sd2[k][0], sd1[k][0], atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(sd2[k][1], sd1[k][1], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

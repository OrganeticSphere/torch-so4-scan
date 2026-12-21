"""Standalone test suite for `torch-so4-scan` (zero external repository dependencies).

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import unittest

import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if (PKG_ROOT / "src" / "torch_so4_scan").is_dir():
    sys.path.insert(0, str(PKG_ROOT / "src"))

import torch_so4_scan as tss  # noqa: E402


class TestTorchSO4Scan(unittest.TestCase):
    def test_01_quaternion_sandwich_matches_so4_matrix_fp64(self) -> None:
        torch.manual_seed(101)
        raw_l = torch.randn(4, 9, 4, dtype=torch.float64)
        raw_r = torch.randn(4, 9, 4, dtype=torch.float64)
        ql = raw_l / torch.linalg.vector_norm(raw_l, dim=-1, keepdim=True)
        qr = raw_r / torch.linalg.vector_norm(raw_r, dim=-1, keepdim=True)
        x = torch.randn(4, 9, 4, dtype=torch.float64)

        y_quat = tss.qsandwich(ql, x, qr, right_identity=False)
        mat = tss.so4_matrix_from_quaternions(ql, qr, right_identity=False)
        y_mat = torch.matmul(mat, x.unsqueeze(-1)).squeeze(-1)
        self.assertLessEqual(float((y_quat - y_mat).abs().max().item()), 1e-15)

        eye4 = torch.eye(4, dtype=torch.float64)
        self.assertLessEqual(float((mat.mT @ mat - eye4).abs().max().item()), 1e-14)
        self.assertLessEqual(float((torch.linalg.det(mat) - 1.0).abs().max().item()), 1e-14)

        # Verify SU(2)_L fast path (`right_identity=True`)
        y_su2 = tss.qsandwich(ql, x, None, right_identity=True)
        mat_su2 = tss.so4_matrix_from_quaternions(ql, None, right_identity=True)
        y_mat_su2 = torch.matmul(mat_su2, x.unsqueeze(-1)).squeeze(-1)
        self.assertLessEqual(float((y_su2 - y_mat_su2).abs().max().item()), 1e-15)

        # Verify Cartan (theta L_1 + phi R_1) quaternion decomposition
        th = torch.randn(5, 3, dtype=torch.float64)
        ph = torch.randn(5, 3, dtype=torch.float64)
        ql_c, qr_c = tss.cartan_angles_to_quaternions(th, ph)
        mat_c = tss.so4_matrix_from_quaternions(ql_c, qr_c)
        cp, sp = torch.cos(th + ph), torch.sin(th + ph)
        cm, sm = torch.cos(th - ph), torch.sin(th - ph)
        z = torch.zeros_like(cp)
        ref_c = torch.stack((cp, -sp, z, z, sp, cp, z, z, z, z, cm, -sm, z, z, sm, cm), dim=-1).unflatten(-1, (4, 4))
        self.assertLessEqual(float((mat_c - ref_c).abs().max().item()), 1e-15)

    def test_02_parallel_and_analytical_scan_parity_across_odd_lengths(self) -> None:
        torch.manual_seed(202)
        for right_id in (False, True):
            for seq_l in (1, 17, 64, 256, 513):
                raw_l = torch.randn(2, seq_l, 3, 4, dtype=torch.float64)
                ql = (raw_l / torch.linalg.vector_norm(raw_l, dim=-1, keepdim=True)).requires_grad_(True)
                if right_id:
                    qr = None
                else:
                    raw_r = torch.randn(2, seq_l, 3, 4, dtype=torch.float64)
                    qr = (raw_r / torch.linalg.vector_norm(raw_r, dim=-1, keepdim=True)).requires_grad_(True)
                alpha = torch.sigmoid(torch.randn(2, seq_l, 3, dtype=torch.float64)).requires_grad_(True)
                c = (0.15 * torch.randn(2, seq_l, 3, 4, dtype=torch.float64)).requires_grad_(True)
                x0 = (0.35 * torch.randn(2, 3, 4, dtype=torch.float64)).requires_grad_(True)

                ql_a = ql.detach().clone().requires_grad_(True)
                qr_a = None if qr is None else qr.detach().clone().requires_grad_(True)
                al_a = alpha.detach().clone().requires_grad_(True)
                c_a = c.detach().clone().requires_grad_(True)
                x0_a = x0.detach().clone().requires_grad_(True)

                y_seq = tss.so4_scan(ql, qr, alpha, c, x_init=x0, right_identity=right_id, backend="sequential")
                y_ana = tss.so4_scan(ql_a, qr_a, al_a, c_a, x_init=x0_a, right_identity=right_id, backend="pytorch_analytical")
                self.assertLessEqual(float((y_seq - y_ana).abs().max().item()), 1e-12)

                w = torch.randn_like(y_seq)
                (y_seq * w).sum().backward()
                (y_ana * w).sum().backward()
                self.assertLessEqual(float((ql.grad - ql_a.grad).abs().max().item()), 1e-12)
                self.assertLessEqual(float((alpha.grad - al_a.grad).abs().max().item()), 1e-12)
                self.assertLessEqual(float((c.grad - c_a.grad).abs().max().item()), 1e-12)
                self.assertLessEqual(float((x0.grad - x0_a.grad).abs().max().item()), 1e-12)
                if not right_id:
                    assert qr is not None and qr_a is not None
                    self.assertLessEqual(float((qr.grad - qr_a.grad).abs().max().item()), 1e-12)

    def test_03_fp64_gradcheck_analytical_adjoint(self) -> None:
        torch.manual_seed(303)
        for right_id in (False, True):
            ql = (0.5 * torch.randn(2, 6, 2, 4, dtype=torch.float64)).requires_grad_(True)
            al = torch.sigmoid(torch.randn(2, 6, 2, dtype=torch.float64)).requires_grad_(True)
            c = (0.2 * torch.randn(2, 6, 2, 4, dtype=torch.float64)).requires_grad_(True)
            x0 = (0.3 * torch.randn(2, 2, 4, dtype=torch.float64)).requires_grad_(True)
            if right_id:
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda q_l, a, cc, xi: tss.so4_scan_analytical(
                            q_l, None, a, cc, x_init=xi, right_identity=True
                        ),
                        (ql, al, c, x0),
                        eps=1e-6,
                        atol=1e-5,
                        rtol=1e-4,
                    )
                )
            else:
                qr = (0.5 * torch.randn(2, 6, 2, 4, dtype=torch.float64)).requires_grad_(True)
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda q_l, q_r, a, cc, xi: tss.so4_scan_analytical(
                            q_l, q_r, a, cc, x_init=xi, right_identity=False
                        ),
                        (ql, qr, al, c, x0),
                        eps=1e-6,
                        atol=1e-5,
                        rtol=1e-4,
                    )
                )

    def test_04_triton_cuda_parity_if_available(self) -> None:
        if not (tss.TRITON_AVAILABLE and torch.cuda.is_available()):
            self.skipTest("CUDA with Triton required")
        torch.manual_seed(404)
        dev = torch.device("cuda")
        for right_id in (False, True):
            for seq_l in (17, 256, 513, 1024):
                raw_l = torch.randn(2, seq_l, 4, 4, device=dev, dtype=torch.float64)
                ql64 = (raw_l / torch.linalg.vector_norm(raw_l, dim=-1, keepdim=True)).requires_grad_(True)
                qr64 = (
                    None
                    if right_id
                    else (
                        torch.randn(2, seq_l, 4, 4, device=dev, dtype=torch.float64)
                    )
                )
                if qr64 is not None:
                    qr64 = (qr64 / torch.linalg.vector_norm(qr64, dim=-1, keepdim=True)).requires_grad_(True)
                a64 = torch.sigmoid(torch.randn(2, seq_l, 4, device=dev, dtype=torch.float64)).requires_grad_(True)
                c64 = (0.1 * torch.randn(2, seq_l, 4, 4, device=dev, dtype=torch.float64)).requires_grad_(True)
                x0_64 = (0.4 * torch.randn(2, 4, 4, device=dev, dtype=torch.float64)).requires_grad_(True)

                ql32 = ql64.detach().to(torch.float32).requires_grad_(True)
                qr32 = None if qr64 is None else qr64.detach().to(torch.float32).requires_grad_(True)
                a32 = a64.detach().to(torch.float32).requires_grad_(True)
                c32 = c64.detach().to(torch.float32).requires_grad_(True)
                x0_32 = x0_64.detach().to(torch.float32).requires_grad_(True)

                y_ref = tss.so4_scan(ql64, qr64, a64, c64, x_init=x0_64, right_identity=right_id, backend="sequential")
                y_tri = tss.so4_scan(ql32, qr32, a32, c32, x_init=x0_32, right_identity=right_id, backend="triton")
                tol = 1e-4 * math.sqrt(seq_l / 64.0)
                self.assertLessEqual(float((y_tri.to(torch.float64) - y_ref).abs().max().item()), tol)

                w64 = torch.randn_like(y_ref)
                (y_ref * w64).sum().backward()
                (y_tri * w64.to(torch.float32)).sum().backward()
                self.assertLessEqual(float((ql32.grad.to(torch.float64) - ql64.grad).abs().max().item()), tol)
                self.assertLessEqual(float((a32.grad.to(torch.float64) - a64.grad).abs().max().item()), tol)
                self.assertLessEqual(float((c32.grad.to(torch.float64) - c64.grad).abs().max().item()), tol)
                self.assertLessEqual(float((x0_32.grad.to(torch.float64) - x0_64.grad).abs().max().item()), tol)
                if not right_id:
                    assert qr32 is not None and qr64 is not None
                    self.assertLessEqual(float((qr32.grad.to(torch.float64) - qr64.grad).abs().max().item()), tol)

    def test_05_nonsolvable_groups_2i_a5_and_quadratic_readout(self) -> None:
        aut_2i = tss.build_binary_icosahedral_automaton()
        info_2i = tss.verify_perfect_nonsolvable_group(aut_2i)
        self.assertEqual(info_2i["order"], 120)
        self.assertEqual(info_2i["a2"], 1)   # state 1 == -1 in 2I
        self.assertEqual(info_2i["b3"], 1)   # state 1 == -1 in 2I
        self.assertEqual(info_2i["ab5"], 1)  # state 1 == -1 in 2I
        self.assertEqual(info_2i["derived_order"], 120)
        self.assertTrue(bool(info_2i["is_perfect"]))
        self.assertEqual(info_2i["center"], [0, 1])

        aut_a5 = tss.build_a5_automaton()
        info_a5 = tss.verify_perfect_nonsolvable_group(aut_a5)
        self.assertEqual(info_a5["order"], 60)
        self.assertEqual(info_a5["a2"], 0)   # state 0 == identity e in A_5
        self.assertEqual(info_a5["b3"], 0)
        self.assertEqual(info_a5["ab5"], 0)
        self.assertEqual(info_a5["derived_order"], 60)
        self.assertTrue(bool(info_a5["is_perfect"]))
        self.assertEqual(info_a5["center"], [0])

        pairs = tss.generate_early_swap_pairs(aut_a5, num_pairs=16, seq_len=64, seed=901)
        for i in range(16):
            tb = int(pairs["swap_tb"][i].item())
            self.assertTrue(bool((pairs["targets_plus"][i, tb:] != pairs["targets_minus"][i, tb:]).all()))

        quad = tss.SignInvariantQuadraticReadout(num_heads=4, d_out=16).to(torch.float64)
        x = torch.randn(3, 7, 4, 4, dtype=torch.float64)
        self.assertLessEqual(float((quad(x) - quad(-x)).abs().max().item()), 1e-15)

    def test_06_package_isolation_no_cpu_calls_or_external_deps(self) -> None:
        src_dir = Path(tss.__file__).resolve().parent
        allowed_roots = set(getattr(sys, "stdlib_module_names", ("collections", "dataclasses", "fractions", "math", "typing"))) | {
            "__future__",
            "torch",
            "triton",
            "torch_so4_scan",
        }
        for py_file in sorted(src_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=py_file.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in ("cpu", "numpy"):
                    self.fail(f"Forbidden .{node.attr}() call inside {py_file.name}:{node.lineno}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        self.assertIn(root_mod, allowed_roots, f"Unexpected import {alias.name} in {py_file.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    root_mod = node.module.split(".")[0]
                    self.assertIn(root_mod, allowed_roots, f"Unexpected import {node.module} in {py_file.name}")


    def test_07_custom_head_and_invalid_options(self):
        legacy = tss.TwoGenQuatLayer(8, 2, "quat2g", None, None, False, 3., .9, 6., -1., .8, "auto")
        self.assertEqual((legacy.r_max, legacy.dt_max, legacy.readout), (3., .9, "linear"))
        u = torch.randn(2, 17, 8)
        for alpha in (1., .999):
            layer = tss.TwoGenQuatLayer(8, 2, fixed_alpha=alpha, use_quad_readout=True)
            states, _ = layer.forward_states(u)
            projected, last = layer(u)
            torch.testing.assert_close(projected, layer.quad_out(states))
            torch.testing.assert_close(last, states[:, -1])
            torch.testing.assert_close(projected, layer.quad_out(-states))
        with self.assertRaises(ValueError):
            tss.generate_early_swap_pairs(tss.build_q8_automaton(), 1, 16, 1, p_noop=1.)
        for opts in (dict(chunk_size=1), dict(chunk_size=17), dict(backend="triton")):
            q = states.double()
            with self.assertRaises(ValueError):
                tss.so4_scan(q, None, q[...,0], q, **opts)

    def test_08_high_retention_linear_quad_out_of_box(self) -> None:
        self.assertEqual(tss.__version__, "0.1.1")
        torch.manual_seed(202612)
        layer = tss.HighRetentionSO4Layer(d_model=24, num_heads=6, readout="linear_quad", alpha_init=(0.995, 0.999))
        # Zero input exposes initial log-odds retention bias strictly inside [0.995, 0.999]
        u_zero = torch.zeros(2, 64, 24)
        y0, last0, diag0 = layer(u_zero, return_state_stats=True)
        self.assertEqual(tuple(y0.shape), (2, 64, 24))
        self.assertEqual(tuple(last0.shape), (2, 6, 4))
        alpha0 = diag0["alpha"]
        self.assertGreaterEqual(float(alpha0.min().item()), 0.9949)
        self.assertLessEqual(float(alpha0.max().item()), 0.9991)
        self.assertLessEqual(float(diag0["max_block_norm"].item()), 1.0 + 1e-5)

        # Learned unit-ball initial state is strictly non-zero and inside the open unit ball
        x_m1 = layer.initial_unit_state(2, torch.float32, torch.device("cpu"))
        assert x_m1 is not None
        x_m1_norms = torch.sqrt(x_m1.square().sum(dim=-1))
        self.assertTrue(bool(((x_m1_norms > 0.5) & (x_m1_norms < 1.0)).all()))

        # Input-driven reset impulse drives alpha_t -> 0 cleanly
        with torch.no_grad():
            layer.damping_proj.weight.fill_(1.0)
        u_reset = torch.zeros(1, 8, 24)
        u_reset[:, 4, :] = -1.0  # strong negative impulse -> logit ~ 6 - 24 = -18 -> alpha ~ 1.5e-8
        _, _, diag_rst = layer(u_reset, return_state_stats=True)
        self.assertLess(float(diag_rst["alpha"][0, 4].max().item()), 1e-4)
        self.assertGreater(float(diag_rst["alpha"][0, 3].min().item()), 0.994)

        # LinearQuadraticReadout distinguishes +x vs -x via linear part while quad part is sign-invariant
        lq = tss.LinearQuadraticReadout(num_heads=4, d_out=12).to(torch.float64)
        x = torch.randn(2, 5, 4, 4, dtype=torch.float64)
        feats_p = tss.LinearQuadraticReadout.features(x)
        feats_m = tss.LinearQuadraticReadout.features(-x)
        self.assertEqual(tuple(feats_p.shape), (2, 5, 4, 14))
        self.assertLessEqual(float((feats_p[..., 4:] - feats_m[..., 4:]).abs().max().item()), 1e-15)
        self.assertGreater(float((feats_p[..., :4] - feats_m[..., :4]).abs().max().item()), 0.1)
        self.assertGreater(float((lq(x) - lq(-x)).abs().max().item()), 1e-3)

        # FP64 autograd check on HighRetentionSO4Layer
        layer64 = tss.HighRetentionSO4Layer(d_model=12, num_heads=3, readout="linear_quad").to(torch.float64)
        u64 = torch.randn(2, 19, 12, dtype=torch.float64, requires_grad=True)
        out64, _ = layer64(u64)
        out64.square().mean().backward()
        assert u64.grad is not None and torch.isfinite(u64.grad).all()
        for p in layer64.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all()

        # CUDA / Triton parity if running on GPU (used inside wheel_cuda_gate on L40S)
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            layer_cu = tss.HighRetentionSO4Layer(d_model=16, num_heads=4, readout="linear_quad", backend="auto").to(dev)
            u_cu = torch.randn(2, 129, 16, device=dev, requires_grad=True)
            y_auto, _, d_auto = layer_cu(u_cu, backend="auto", return_state_stats=True)
            y_ref, _, _ = layer_cu(u_cu.detach().clone(), backend="pytorch_parallel", return_state_stats=True)
            self.assertLessEqual(float((y_auto - y_ref).abs().max().item()), 5e-5)
            self.assertLessEqual(float(d_auto["max_block_norm"].item()), 1.0 + 1e-5)
            y_auto.square().mean().backward()
            assert u_cu.grad is not None and torch.isfinite(u_cu.grad).all()


if __name__ == "__main__":
    unittest.main()

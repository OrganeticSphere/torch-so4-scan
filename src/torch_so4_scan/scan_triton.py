"""Two-level hierarchical SRAM associative quaternion scan in Triton (13-scalar SO(4) & 9-scalar SU(2)).

SPDX-License-Identifier: MIT OR Apache-2.0

Implements a Blelloch / GPU Gems Ch. 39 two-level SRAM scan over `[B, L, H, 4]` quaternion streams:
  * Level 1 (`L <= CHUNK_SIZE = 256`): single-launch register/SRAM `tl.associative_scan` with zero
    intermediate global-memory buffers.
  * Level 1 + 2 (`L > CHUNK_SIZE`): parallel intra-chunk SRAM scan emitting compact chunk summaries
    (`13` or `9` scalars per chunk), SRAM scan over chunk summaries to obtain exact chunk-entry
    states `x_{chunk_start} in R^4`, and parallel intra-chunk SRAM emission.
  * Analytical reverse-time backward: reuses the exact same two-level SRAM scan on time-reversed
    conjugated quaternions `delta_t = alpha_{t+1} (conj(q_{L,t+1}) delta_{t+1} q_{R,t+1}) + g_{x,t}`,
    followed by a single fused pointwise quaternion gradient kernel (zero `4 x 4` matrices and zero
    saved scan trees).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from .scan_ref import (
    qconj,
    so4_scan_analytical,
    so4_scan_parallel_tree,
    so4_scan_sequential_reference,
)

TRITON_AVAILABLE: bool = False
try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

DEFAULT_CHUNK_SIZE: int = 256


if TRITON_AVAILABLE:

    @triton.jit
    def _tl_qmul(p0, p1, p2, p3, q0, q1, q2, q3):
        r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
        r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
        r2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1
        r3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0
        return r0, r1, r2, r3

    @triton.jit
    def _combine_so4_13(
        # Earlier prefix g_1 (`left_prev`)
        ql1_0, ql1_1, ql1_2, ql1_3,
        qr1_0, qr1_1, qr1_2, qr1_3,
        a1,
        c1_0, c1_1, c1_2, c1_3,
        # Later transition g_2 (`right_curr`)
        ql2_0, ql2_1, ql2_2, ql2_3,
        qr2_0, qr2_1, qr2_2, qr2_3,
        a2,
        c2_0, c2_1, c2_2, c2_3,
    ):
        """Return `g_2 o g_1` (`g_1` applied first, then `g_2`)."""
        ql_0, ql_1, ql_2, ql_3 = _tl_qmul(ql2_0, ql2_1, ql2_2, ql2_3, ql1_0, ql1_1, ql1_2, ql1_3)
        qr_0, qr_1, qr_2, qr_3 = _tl_qmul(qr2_0, qr2_1, qr2_2, qr2_3, qr1_0, qr1_1, qr1_2, qr1_3)
        a_out = a2 * a1
        t0, t1, t2, t3 = _tl_qmul(ql2_0, ql2_1, ql2_2, ql2_3, c1_0, c1_1, c1_2, c1_3)
        rc0, rc1, rc2, rc3 = _tl_qmul(t0, t1, t2, t3, qr2_0, -qr2_1, -qr2_2, -qr2_3)
        c_0 = a2 * rc0 + c2_0
        c_1 = a2 * rc1 + c2_1
        c_2 = a2 * rc2 + c2_2
        c_3 = a2 * rc3 + c2_3
        return ql_0, ql_1, ql_2, ql_3, qr_0, qr_1, qr_2, qr_3, a_out, c_0, c_1, c_2, c_3

    @triton.jit
    def _combine_su2_9(
        # Earlier prefix g_1 (`left_prev`)
        ql1_0, ql1_1, ql1_2, ql1_3,
        a1,
        c1_0, c1_1, c1_2, c1_3,
        # Later transition g_2 (`right_curr`)
        ql2_0, ql2_1, ql2_2, ql2_3,
        a2,
        c2_0, c2_1, c2_2, c2_3,
    ):
        """9-scalar fast path (`q_R == 1`): return `g_2 o g_1`."""
        ql_0, ql_1, ql_2, ql_3 = _tl_qmul(ql2_0, ql2_1, ql2_2, ql2_3, ql1_0, ql1_1, ql1_2, ql1_3)
        a_out = a2 * a1
        rc0, rc1, rc2, rc3 = _tl_qmul(ql2_0, ql2_1, ql2_2, ql2_3, c1_0, c1_1, c1_2, c1_3)
        c_0 = a2 * rc0 + c2_0
        c_1 = a2 * rc1 + c2_1
        c_2 = a2 * rc2 + c2_2
        c_3 = a2 * rc3 + c2_3
        return ql_0, ql_1, ql_2, ql_3, a_out, c_0, c_1, c_2, c_3

    @triton.jit
    def _so4_chunk_scan_kernel(
        ql_ptr,
        qr_ptr,
        a_ptr,
        c_ptr,
        x_start_ptr,
        out_x_ptr,
        sum_ql_ptr,
        sum_qr_ptr,
        sum_a_ptr,
        sum_c_ptr,
        seq_len,
        n_heads,
        num_chunks,
        HAS_X_START: tl.constexpr,
        X_START_PER_CHUNK: tl.constexpr,
        WRITE_OUTPUT: tl.constexpr,
        WRITE_SUMMARY: tl.constexpr,
        RIGHT_IDENTITY: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_chunk = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // n_heads
        h_idx = pid_bh % n_heads

        offs_local = tl.arange(0, BLOCK_L)
        t_idx = pid_chunk * BLOCK_L + offs_local.to(tl.int64)
        valid = t_idx < seq_len

        base_vec = ((b_idx * seq_len + t_idx) * n_heads + h_idx) * 4
        base_scl = (b_idx * seq_len + t_idx) * n_heads + h_idx

        ql0 = tl.load(ql_ptr + base_vec + 0, mask=valid, other=1.0).to(tl.float32)
        ql1 = tl.load(ql_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
        ql2 = tl.load(ql_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
        ql3 = tl.load(ql_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)

        av = tl.load(a_ptr + base_scl, mask=valid, other=1.0).to(tl.float32)

        c0 = tl.load(c_ptr + base_vec + 0, mask=valid, other=0.0).to(tl.float32)
        c1 = tl.load(c_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
        c2 = tl.load(c_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
        c3 = tl.load(c_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)

        if not RIGHT_IDENTITY:
            qr0 = tl.load(qr_ptr + base_vec + 0, mask=valid, other=1.0).to(tl.float32)
            qr1 = tl.load(qr_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
            qr2 = tl.load(qr_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
            qr3 = tl.load(qr_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)

        # Fold initial or chunk-start state into local lane 0
        if HAS_X_START:
            apply_fold = (offs_local == 0) & valid
            z_off64 = offs_local.to(tl.int64) * 0
            if X_START_PER_CHUNK:
                xs_base = (pid_bh * num_chunks + pid_chunk) * 4 + z_off64
                should_load = apply_fold
            else:
                xs_base = pid_bh * 4 + z_off64
                should_load = apply_fold & (pid_chunk == 0)
            xs0 = tl.load(x_start_ptr + xs_base + 0, mask=should_load, other=0.0).to(tl.float32)
            xs1 = tl.load(x_start_ptr + xs_base + 1, mask=should_load, other=0.0).to(tl.float32)
            xs2 = tl.load(x_start_ptr + xs_base + 2, mask=should_load, other=0.0).to(tl.float32)
            xs3 = tl.load(x_start_ptr + xs_base + 3, mask=should_load, other=0.0).to(tl.float32)

            if RIGHT_IDENTITY:
                rx0, rx1, rx2, rx3 = _tl_qmul(ql0, ql1, ql2, ql3, xs0, xs1, xs2, xs3)
            else:
                tx0, tx1, tx2, tx3 = _tl_qmul(ql0, ql1, ql2, ql3, xs0, xs1, xs2, xs3)
                rx0, rx1, rx2, rx3 = _tl_qmul(tx0, tx1, tx2, tx3, qr0, -qr1, -qr2, -qr3)
            c0 = tl.where(should_load, c0 + av * rx0, c0)
            c1 = tl.where(should_load, c1 + av * rx1, c1)
            c2 = tl.where(should_load, c2 + av * rx2, c2)
            c3 = tl.where(should_load, c3 + av * rx3, c3)

        if RIGHT_IDENTITY:
            s_ql0, s_ql1, s_ql2, s_ql3, s_a, s_c0, s_c1, s_c2, s_c3 = tl.associative_scan(
                (ql0, ql1, ql2, ql3, av, c0, c1, c2, c3),
                axis=0,
                combine_fn=_combine_su2_9,
            )
        else:
            (
                s_ql0, s_ql1, s_ql2, s_ql3,
                s_qr0, s_qr1, s_qr2, s_qr3,
                s_a,
                s_c0, s_c1, s_c2, s_c3,
            ) = tl.associative_scan(
                (ql0, ql1, ql2, ql3, qr0, qr1, qr2, qr3, av, c0, c1, c2, c3),
                axis=0,
                combine_fn=_combine_so4_13,
            )

        if WRITE_OUTPUT:
            tl.store(out_x_ptr + base_vec + 0, s_c0, mask=valid)
            tl.store(out_x_ptr + base_vec + 1, s_c1, mask=valid)
            tl.store(out_x_ptr + base_vec + 2, s_c2, mask=valid)
            tl.store(out_x_ptr + base_vec + 3, s_c3, mask=valid)

        if WRITE_SUMMARY:
            is_last = offs_local == (BLOCK_L - 1)
            z_off = offs_local.to(tl.int64) * 0
            sum_idx = pid_bh * num_chunks + pid_chunk
            sum_vec = sum_idx * 4 + z_off
            sum_scl = sum_idx + z_off

            tl.store(sum_ql_ptr + sum_vec + 0, s_ql0, mask=is_last)
            tl.store(sum_ql_ptr + sum_vec + 1, s_ql1, mask=is_last)
            tl.store(sum_ql_ptr + sum_vec + 2, s_ql2, mask=is_last)
            tl.store(sum_ql_ptr + sum_vec + 3, s_ql3, mask=is_last)
            tl.store(sum_a_ptr + sum_scl, s_a, mask=is_last)
            tl.store(sum_c_ptr + sum_vec + 0, s_c0, mask=is_last)
            tl.store(sum_c_ptr + sum_vec + 1, s_c1, mask=is_last)
            tl.store(sum_c_ptr + sum_vec + 2, s_c2, mask=is_last)
            tl.store(sum_c_ptr + sum_vec + 3, s_c3, mask=is_last)
            if not RIGHT_IDENTITY:
                tl.store(sum_qr_ptr + sum_vec + 0, s_qr0, mask=is_last)
                tl.store(sum_qr_ptr + sum_vec + 1, s_qr1, mask=is_last)
                tl.store(sum_qr_ptr + sum_vec + 2, s_qr2, mask=is_last)
                tl.store(sum_qr_ptr + sum_vec + 3, s_qr3, mask=is_last)

    @triton.jit
    def _so4_interchunk_scan_kernel(
        sum_ql_ptr,
        sum_qr_ptr,
        sum_a_ptr,
        sum_c_ptr,
        x_init_ptr,
        chunk_start_ptr,
        num_chunks,
        HAS_X_INIT: tl.constexpr,
        RIGHT_IDENTITY: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Level-2 SRAM scan over `[BH, num_chunks]` chunk summaries producing `x_chunk_start[BH, num_chunks, 4]`."""
        pid_bh = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        valid = offs < num_chunks

        vec_off = (pid_bh * num_chunks + offs.to(tl.int64)) * 4
        scl_off = pid_bh * num_chunks + offs.to(tl.int64)

        ql0 = tl.load(sum_ql_ptr + vec_off + 0, mask=valid, other=1.0).to(tl.float32)
        ql1 = tl.load(sum_ql_ptr + vec_off + 1, mask=valid, other=0.0).to(tl.float32)
        ql2 = tl.load(sum_ql_ptr + vec_off + 2, mask=valid, other=0.0).to(tl.float32)
        ql3 = tl.load(sum_ql_ptr + vec_off + 3, mask=valid, other=0.0).to(tl.float32)
        av = tl.load(sum_a_ptr + scl_off, mask=valid, other=1.0).to(tl.float32)
        c0 = tl.load(sum_c_ptr + vec_off + 0, mask=valid, other=0.0).to(tl.float32)
        c1 = tl.load(sum_c_ptr + vec_off + 1, mask=valid, other=0.0).to(tl.float32)
        c2 = tl.load(sum_c_ptr + vec_off + 2, mask=valid, other=0.0).to(tl.float32)
        c3 = tl.load(sum_c_ptr + vec_off + 3, mask=valid, other=0.0).to(tl.float32)

        if not RIGHT_IDENTITY:
            qr0 = tl.load(sum_qr_ptr + vec_off + 0, mask=valid, other=1.0).to(tl.float32)
            qr1 = tl.load(sum_qr_ptr + vec_off + 1, mask=valid, other=0.0).to(tl.float32)
            qr2 = tl.load(sum_qr_ptr + vec_off + 2, mask=valid, other=0.0).to(tl.float32)
            qr3 = tl.load(sum_qr_ptr + vec_off + 3, mask=valid, other=0.0).to(tl.float32)

        if RIGHT_IDENTITY:
            _, _, _, _, _, sc0, sc1, sc2, sc3 = tl.associative_scan(
                (ql0, ql1, ql2, ql3, av, c0, c1, c2, c3),
                axis=0,
                combine_fn=_combine_su2_9,
            )
        else:
            _, _, _, _, _, _, _, _, _, sc0, sc1, sc2, sc3 = tl.associative_scan(
                (ql0, ql1, ql2, ql3, qr0, qr1, qr2, qr3, av, c0, c1, c2, c3),
                axis=0,
                combine_fn=_combine_so4_13,
            )

        # Exclusive shift: chunk 0 starts at `x_init` (or 0); chunk `k + 1` starts at `sc[k]`
        if HAS_X_INIT:
            is_zero = offs == 0
            x0_base = pid_bh * 4 + offs.to(tl.int64) * 0
            xi0 = tl.load(x_init_ptr + x0_base + 0, mask=is_zero, other=0.0).to(tl.float32)
            xi1 = tl.load(x_init_ptr + x0_base + 1, mask=is_zero, other=0.0).to(tl.float32)
            xi2 = tl.load(x_init_ptr + x0_base + 2, mask=is_zero, other=0.0).to(tl.float32)
            xi3 = tl.load(x_init_ptr + x0_base + 3, mask=is_zero, other=0.0).to(tl.float32)
            tl.store(chunk_start_ptr + vec_off + 0, xi0, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 1, xi1, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 2, xi2, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 3, xi3, mask=is_zero)
        else:
            is_zero = offs == 0
            z_blk = tl.zeros([BLOCK_C], dtype=tl.float32)
            tl.store(chunk_start_ptr + vec_off + 0, z_blk, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 1, z_blk, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 2, z_blk, mask=is_zero)
            tl.store(chunk_start_ptr + vec_off + 3, z_blk, mask=is_zero)

        valid_next = (offs + 1) < num_chunks
        next_vec_off = (pid_bh * num_chunks + (offs + 1).to(tl.int64)) * 4
        tl.store(chunk_start_ptr + next_vec_off + 0, sc0, mask=valid_next)
        tl.store(chunk_start_ptr + next_vec_off + 1, sc1, mask=valid_next)
        tl.store(chunk_start_ptr + next_vec_off + 2, sc2, mask=valid_next)
        tl.store(chunk_start_ptr + next_vec_off + 3, sc3, mask=valid_next)

    @triton.jit
    def _so4_bwd_pointwise_kernel(
        delta_ptr,
        ql_ptr,
        qr_ptr,
        a_ptr,
        x_out_ptr,
        x_init_ptr,
        grad_ql_ptr,
        grad_qr_ptr,
        grad_a_ptr,
        grad_x_init_ptr,
        seq_len,
        n_heads,
        HAS_X_INIT: tl.constexpr,
        RIGHT_IDENTITY: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Fused elementwise quaternion backward gradients from `(delta_t, x_{t-1})`."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_chunk = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // n_heads
        h_idx = pid_bh % n_heads

        offs_local = tl.arange(0, BLOCK_L)
        t_idx = pid_chunk * BLOCK_L + offs_local.to(tl.int64)
        valid = t_idx < seq_len

        base_vec = ((b_idx * seq_len + t_idx) * n_heads + h_idx) * 4
        base_scl = (b_idx * seq_len + t_idx) * n_heads + h_idx

        d0 = tl.load(delta_ptr + base_vec + 0, mask=valid, other=0.0).to(tl.float32)
        d1 = tl.load(delta_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
        d2 = tl.load(delta_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
        d3 = tl.load(delta_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)

        ql0 = tl.load(ql_ptr + base_vec + 0, mask=valid, other=1.0).to(tl.float32)
        ql1 = tl.load(ql_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
        ql2 = tl.load(ql_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
        ql3 = tl.load(ql_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)
        av = tl.load(a_ptr + base_scl, mask=valid, other=0.0).to(tl.float32)

        if not RIGHT_IDENTITY:
            qr0 = tl.load(qr_ptr + base_vec + 0, mask=valid, other=1.0).to(tl.float32)
            qr1 = tl.load(qr_ptr + base_vec + 1, mask=valid, other=0.0).to(tl.float32)
            qr2 = tl.load(qr_ptr + base_vec + 2, mask=valid, other=0.0).to(tl.float32)
            qr3 = tl.load(qr_ptr + base_vec + 3, mask=valid, other=0.0).to(tl.float32)

        # Load x_{t-1} for t >= 1, or x_init for t == 0
        is_gt0 = valid & (t_idx > 0)
        prev_t = tl.maximum(t_idx - 1, 0)
        prev_vec = ((b_idx * seq_len + prev_t) * n_heads + h_idx) * 4
        xp0 = tl.load(x_out_ptr + prev_vec + 0, mask=is_gt0, other=0.0).to(tl.float32)
        xp1 = tl.load(x_out_ptr + prev_vec + 1, mask=is_gt0, other=0.0).to(tl.float32)
        xp2 = tl.load(x_out_ptr + prev_vec + 2, mask=is_gt0, other=0.0).to(tl.float32)
        xp3 = tl.load(x_out_ptr + prev_vec + 3, mask=is_gt0, other=0.0).to(tl.float32)

        if HAS_X_INIT:
            is_t0 = valid & (t_idx == 0)
            x0_base = (b_idx * n_heads + h_idx) * 4 + offs_local * 0
            xi0 = tl.load(x_init_ptr + x0_base + 0, mask=is_t0, other=0.0).to(tl.float32)
            xi1 = tl.load(x_init_ptr + x0_base + 1, mask=is_t0, other=0.0).to(tl.float32)
            xi2 = tl.load(x_init_ptr + x0_base + 2, mask=is_t0, other=0.0).to(tl.float32)
            xi3 = tl.load(x_init_ptr + x0_base + 3, mask=is_t0, other=0.0).to(tl.float32)
            xp0 = tl.where(is_t0, xi0, xp0)
            xp1 = tl.where(is_t0, xi1, xp1)
            xp2 = tl.where(is_t0, xi2, xp2)
            xp3 = tl.where(is_t0, xi3, xp3)

        if RIGHT_IDENTITY:
            u0, u1, u2, u3 = _tl_qmul(ql0, ql1, ql2, ql3, xp0, xp1, xp2, xp3)
            gql0, gql1, gql2, gql3 = _tl_qmul(d0, d1, d2, d3, xp0, -xp1, -xp2, -xp3)
        else:
            t0, t1, t2, t3 = _tl_qmul(ql0, ql1, ql2, ql3, xp0, xp1, xp2, xp3)
            u0, u1, u2, u3 = _tl_qmul(t0, t1, t2, t3, qr0, -qr1, -qr2, -qr3)
            dq0, dq1, dq2, dq3 = _tl_qmul(d0, d1, d2, d3, qr0, qr1, qr2, qr3)
            gql0, gql1, gql2, gql3 = _tl_qmul(dq0, dq1, dq2, dq3, xp0, -xp1, -xp2, -xp3)

            dl0, dl1, dl2, dl3 = _tl_qmul(d0, -d1, -d2, -d3, ql0, ql1, ql2, ql3)
            gqr0, gqr1, gqr2, gqr3 = _tl_qmul(dl0, dl1, dl2, dl3, xp0, xp1, xp2, xp3)
            tl.store(grad_qr_ptr + base_vec + 0, av * gqr0, mask=valid)
            tl.store(grad_qr_ptr + base_vec + 1, av * gqr1, mask=valid)
            tl.store(grad_qr_ptr + base_vec + 2, av * gqr2, mask=valid)
            tl.store(grad_qr_ptr + base_vec + 3, av * gqr3, mask=valid)

        ga = d0 * u0 + d1 * u1 + d2 * u2 + d3 * u3
        tl.store(grad_a_ptr + base_scl, ga, mask=valid)
        tl.store(grad_ql_ptr + base_vec + 0, av * gql0, mask=valid)
        tl.store(grad_ql_ptr + base_vec + 1, av * gql1, mask=valid)
        tl.store(grad_ql_ptr + base_vec + 2, av * gql2, mask=valid)
        tl.store(grad_ql_ptr + base_vec + 3, av * gql3, mask=valid)

        if HAS_X_INIT:
            is_t0 = valid & (t_idx == 0)
            x0_base = (b_idx * n_heads + h_idx) * 4 + offs_local * 0
            cd0, cd1, cd2, cd3 = _tl_qmul(ql0, -ql1, -ql2, -ql3, d0, d1, d2, d3)
            if not RIGHT_IDENTITY:
                cd0, cd1, cd2, cd3 = _tl_qmul(cd0, cd1, cd2, cd3, qr0, qr1, qr2, qr3)
            tl.store(grad_x_init_ptr + x0_base + 0, av * cd0, mask=is_t0)
            tl.store(grad_x_init_ptr + x0_base + 1, av * cd1, mask=is_t0)
            tl.store(grad_x_init_ptr + x0_base + 2, av * cd2, mask=is_t0)
            tl.store(grad_x_init_ptr + x0_base + 3, av * cd3, mask=is_t0)


def _ensure_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _triton_hierarchical_scan_forward(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor],
    right_identity: bool,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Two-level hierarchical Blelloch SRAM scan on CUDA."""
    assert TRITON_AVAILABLE and q_left.is_cuda
    bsz, seq_len, n_heads, _ = q_left.shape
    bh = bsz * n_heads
    use_ri = bool(right_identity or (q_right is None))

    ql_c = _ensure_contig(q_left)
    a_c = _ensure_contig(alpha)
    c_c = _ensure_contig(c)
    qr_c = ql_c if use_ri else _ensure_contig(q_right)  # type: ignore[arg-type]
    has_x0 = x_init is not None
    x0_c = _ensure_contig(x_init) if has_x0 else ql_c  # type: ignore[arg-type]

    out_x = torch.empty_like(c_c)

    if seq_len <= chunk_size:
        block_l = max(16, triton.next_power_of_2(seq_len))
        _so4_chunk_scan_kernel[(bh, 1)](
            ql_c, qr_c, a_c, c_c, x0_c, out_x,
            ql_c, qr_c, a_c, c_c,  # unused summary pointers
            seq_len, n_heads, 1,
            HAS_X_START=has_x0,
            X_START_PER_CHUNK=False,
            WRITE_OUTPUT=True,
            WRITE_SUMMARY=False,
            RIGHT_IDENTITY=use_ri,
            BLOCK_L=block_l,
        )
        return out_x

    block_l = chunk_size
    num_chunks = (seq_len + block_l - 1) // block_l

    sum_ql = torch.empty((bh, num_chunks, 4), dtype=torch.float32, device=q_left.device)
    sum_qr = sum_ql if use_ri else torch.empty((bh, num_chunks, 4), dtype=torch.float32, device=q_left.device)
    sum_a = torch.empty((bh, num_chunks), dtype=torch.float32, device=q_left.device)
    sum_c = torch.empty((bh, num_chunks, 4), dtype=torch.float32, device=q_left.device)

    # Level 1: parallel intra-chunk SRAM scan emitting compact chunk summaries
    _so4_chunk_scan_kernel[(bh, num_chunks)](
        ql_c, qr_c, a_c, c_c, x0_c, out_x,
        sum_ql, sum_qr, sum_a, sum_c,
        seq_len, n_heads, num_chunks,
        HAS_X_START=has_x0,
        X_START_PER_CHUNK=False,
        WRITE_OUTPUT=False,
        WRITE_SUMMARY=True,
        RIGHT_IDENTITY=use_ri,
        BLOCK_L=block_l,
    )

    # Level 2a: scan chunk summaries to obtain exact chunk-entry states `x_chunk_start[bh, num_chunks, 4]`
    chunk_starts = torch.empty((bh, num_chunks, 4), dtype=torch.float32, device=q_left.device)
    if num_chunks <= 256:
        block_c = max(16, triton.next_power_of_2(num_chunks))
        _so4_interchunk_scan_kernel[(bh,)](
            sum_ql, sum_qr, sum_a, sum_c, x0_c, chunk_starts,
            num_chunks,
            HAS_X_INIT=has_x0,
            RIGHT_IDENTITY=use_ri,
            BLOCK_C=block_c,
        )
    else:
        # Recursive multi-level summary scan for L > 65,536
        sum_x0 = x0_c.reshape(bh, 1, 4)[:, 0, :] if has_x0 else None
        scanned_sum = _triton_hierarchical_scan_forward(
            sum_ql.unsqueeze(2),
            None if use_ri else sum_qr.unsqueeze(2),
            sum_a.unsqueeze(2),
            sum_c.unsqueeze(2),
            x_init=None,
            right_identity=use_ri,
            chunk_size=chunk_size,
        ).squeeze(2)
        if sum_x0 is not None:
            chunk_starts[:, 0, :] = sum_x0.to(torch.float32)
        else:
            chunk_starts[:, 0, :].zero_()
        chunk_starts[:, 1:, :] = scanned_sum[:, :-1, :]

    # Level 2b: parallel intra-chunk SRAM scan propagating `chunk_starts` to every token
    _so4_chunk_scan_kernel[(bh, num_chunks)](
        ql_c, qr_c, a_c, c_c, chunk_starts, out_x,
        sum_ql, sum_qr, sum_a, sum_c,
        seq_len, n_heads, num_chunks,
        HAS_X_START=True,
        X_START_PER_CHUNK=True,
        WRITE_OUTPUT=True,
        WRITE_SUMMARY=False,
        RIGHT_IDENTITY=use_ri,
        BLOCK_L=block_l,
    )
    return out_x


class _SO4TritonScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_left: torch.Tensor,
        q_right: Optional[torch.Tensor],
        alpha: torch.Tensor,
        c: torch.Tensor,
        x_init: Optional[torch.Tensor],
        right_identity: bool,
        chunk_size: int,
    ) -> torch.Tensor:
        use_ri = bool(right_identity or (q_right is None))
        x_out = _triton_hierarchical_scan_forward(
            q_left, None if use_ri else q_right, alpha, c, x_init,
            right_identity=use_ri, chunk_size=chunk_size,
        )
        ctx.use_ri = use_ri
        ctx.has_q_right = (q_right is not None) and (not use_ri)
        ctx.has_x_init = x_init is not None
        ctx.chunk_size = int(chunk_size)
        ctx.save_for_backward(
            q_left,
            q_right if ctx.has_q_right else q_left.new_empty(0),
            alpha,
            x_init if ctx.has_x_init else q_left.new_empty(0),
            x_out,
        )
        return x_out

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        q_left, q_right_buf, alpha, x_init_buf, x_out = ctx.saved_tensors
        use_ri = ctx.use_ri
        q_right = q_right_buf if ctx.has_q_right else None
        x_init = x_init_buf if ctx.has_x_init else None

        bsz, seq_len, n_heads, _ = q_left.shape
        bh = bsz * n_heads

        if seq_len == 1:
            delta = _ensure_contig(grad_x)
        else:
            c_rev = _ensure_contig(torch.flip(grad_x, dims=[1]))
            a_rev = _ensure_contig(
                torch.cat((alpha.new_zeros((bsz, 1, n_heads)), torch.flip(alpha[:, 1:], dims=[1])), dim=1)
            )
            id_q = q_left.new_zeros((bsz, 1, n_heads, 4))
            id_q[..., 0] = 1.0
            ql_rev = _ensure_contig(
                torch.cat((id_q, qconj(torch.flip(q_left[:, 1:], dims=[1]))), dim=1)
            )
            if use_ri:
                qr_rev = None
            else:
                assert q_right is not None
                qr_rev = _ensure_contig(
                    torch.cat((id_q, qconj(torch.flip(q_right[:, 1:], dims=[1]))), dim=1)
                )
            delta_rev = _triton_hierarchical_scan_forward(
                ql_rev, qr_rev, a_rev, c_rev, x_init=None,
                right_identity=use_ri, chunk_size=ctx.chunk_size,
            )
            del c_rev, a_rev, ql_rev, qr_rev
            delta = _ensure_contig(torch.flip(delta_rev, dims=[1]))
            del delta_rev

        ql_c = _ensure_contig(q_left)
        qr_c = ql_c if use_ri else _ensure_contig(q_right)  # type: ignore[arg-type]
        a_c = _ensure_contig(alpha)
        xo_c = _ensure_contig(x_out)
        x0_c = _ensure_contig(x_init) if ctx.has_x_init else ql_c  # type: ignore[arg-type]

        grad_ql = torch.empty_like(ql_c)
        grad_qr = ql_c if use_ri else torch.empty_like(qr_c)
        grad_a = torch.empty_like(a_c)
        grad_x0 = torch.empty_like(x0_c) if ctx.has_x_init else ql_c

        block_l = min(ctx.chunk_size, max(16, triton.next_power_of_2(seq_len))) if seq_len <= ctx.chunk_size else ctx.chunk_size
        num_chunks = (seq_len + block_l - 1) // block_l

        _so4_bwd_pointwise_kernel[(bh, num_chunks)](
            delta, ql_c, qr_c, a_c, xo_c, x0_c,
            grad_ql, grad_qr, grad_a, grad_x0,
            seq_len, n_heads,
            HAS_X_INIT=ctx.has_x_init,
            RIGHT_IDENTITY=use_ri,
            BLOCK_L=block_l,
        )

        return (
            grad_ql,
            grad_qr if (q_right is not None and not use_ri) else None,
            grad_a,
            delta,
            grad_x0 if ctx.has_x_init else None,
            None,
            None,
        )


def so4_scan(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor] = None,
    right_identity: bool = False,
    backend: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Unified 4D quaternion associative scan (`auto | triton | pytorch_analytical | pytorch_parallel | sequential`).

    Args:
        q_left: `[B, L, H, 4]` left quaternion factor `(1, i, j, k)`.
        q_right: `[B, L, H, 4]` right quaternion factor `(1, i, j, k)`, or `None` if `right_identity=True`.
        alpha: `[B, L, H]` scalar retention factor.
        c: `[B, L, H, 4]` additive input vector.
        x_init: Optional `[B, H, 4]` pre-sequence state `x_{-1}`.
        right_identity: If `True`, uses the 9-scalar `SU(2)_L` fast path (`q_right = 1`).
        backend: Dispatch policy (`"auto"` selects Triton on CUDA for `FP32/BF16/FP16`, else analytical PyTorch).
        chunk_size: Power-of-2 SRAM tile length for two-level hierarchical Triton scan (`default = 256`).
    """
    if q_left.ndim != 4 or q_left.shape[-1] != 4:
        raise ValueError(f"Expected q_left shape [B, L, H, 4], got {tuple(q_left.shape)}")
    bsz, seq_len, n_heads, _ = q_left.shape
    if seq_len < 1:
        raise ValueError("Sequence length L must be >= 1")
    if alpha.shape != (bsz, seq_len, n_heads):
        raise ValueError(f"Expected alpha shape {(bsz, seq_len, n_heads)}, got {tuple(alpha.shape)}")
    if c.shape != (bsz, seq_len, n_heads, 4):
        raise ValueError(f"Expected c shape {(bsz, seq_len, n_heads, 4)}, got {tuple(c.shape)}")
    use_ri = bool(right_identity or (q_right is None))
    if not use_ri:
        assert q_right is not None
        if q_right.shape != (bsz, seq_len, n_heads, 4):
            raise ValueError(f"Expected q_right shape {(bsz, seq_len, n_heads, 4)}, got {tuple(q_right.shape)}")
    if x_init is not None and x_init.shape != (bsz, n_heads, 4):
        raise ValueError(f"Expected x_init shape {(bsz, n_heads, 4)}, got {tuple(x_init.shape)}")

    if not isinstance(chunk_size, int) or chunk_size < 16 or chunk_size & (chunk_size - 1):
        raise ValueError("chunk_size must be a power of two >= 16")
    if backend == "auto":
        if (
            TRITON_AVAILABLE
            and q_left.is_cuda
            and q_left.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ):
            eff_backend = "triton"
        else:
            eff_backend = "pytorch_analytical"
    else:
        eff_backend = backend

    if eff_backend == "triton":
        if q_left.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Triton computes in float32. Use backend='auto' for float64.")
        for t in (alpha, c, x_init, None if use_ri else q_right):
            if t is not None and (t.device != q_left.device or not t.is_floating_point()):
                raise ValueError("Triton requires floating inputs on one CUDA device")
        if not TRITON_AVAILABLE or not q_left.is_cuda:
            raise RuntimeError("Triton backend requires CUDA tensor and installed `triton` package")
        orig_dtype = q_left.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            out32 = _SO4TritonScanFn.apply(
                q_left.to(torch.float32),
                None if use_ri else q_right.to(torch.float32),  # type: ignore[union-attr]
                alpha.to(torch.float32),
                c.to(torch.float32),
                None if x_init is None else x_init.to(torch.float32),
                use_ri,
                int(chunk_size),
            )
            return out32.to(orig_dtype)
        return _SO4TritonScanFn.apply(q_left, q_right, alpha, c, x_init, use_ri, int(chunk_size))
    if eff_backend == "pytorch_analytical":
        return so4_scan_analytical(q_left, q_right, alpha, c, x_init=x_init, right_identity=use_ri)
    if eff_backend == "pytorch_parallel":
        return so4_scan_parallel_tree(q_left, q_right, alpha, c, x_init=x_init, right_identity=use_ri)
    if eff_backend == "sequential":
        return so4_scan_sequential_reference(q_left, q_right, alpha, c, x_init=x_init, right_identity=use_ri)
    raise ValueError(f"Unknown so4_scan backend {backend!r}")

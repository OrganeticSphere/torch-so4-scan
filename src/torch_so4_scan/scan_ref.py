"""Reference PyTorch quaternion algebra, parallel tree scan, and analytical reverse-scan autograd.

SPDX-License-Identifier: MIT OR Apache-2.0

Quaternion basis convention: `x = (x_0, x_1, x_2, x_3)` corresponds to `x_0 + x_1 i + x_2 j + x_3 k`
with `i^2 = j^2 = k^2 = i j k = -1`. For unit quaternions `q_L, q_R in S^3`, the 4D sandwich action
`x -> q_L * x * conj(q_R)` matches `L(q_L) @ R(q_R^{-1}) in SO(4)` to `<= 1e-15` in `float64`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def qconj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate `(q_0, -q_1, -q_2, -q_3)` along the last dimension."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack((w, -x, -y, -z), dim=-1)


def qmul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton quaternion product `p * q` in `(1, i, j, k)` coordinates."""
    p0, p1, p2, p3 = p.unbind(dim=-1)
    q0, q1, q2, q3 = q.unbind(dim=-1)
    r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
    r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
    r2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1
    r3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0
    return torch.stack((r0, r1, r2, r3), dim=-1)


def qsandwich(
    q_left: torch.Tensor,
    x: torch.Tensor,
    q_right: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Evaluate `q_left * x` if `right_identity` else `q_left * x * conj(q_right)`."""
    lx = qmul(q_left, x)
    if right_identity or q_right is None:
        return lx
    return qmul(lx, qconj(q_right))


def qsandwich_adjoint(
    q_left: torch.Tensor,
    delta: torch.Tensor,
    q_right: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Adjoint action `conj(q_left) * delta * q_right` (transpose of `x -> q_left * x * conj(q_right)`)."""
    ld = qmul(qconj(q_left), delta)
    if right_identity or q_right is None:
        return ld
    return qmul(ld, q_right)


def math_sinc_from_sq(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(cos(r), sin(r) / r)` from `s = r^2 >= 0` with analytic Taylor series for `r < 1e-4`."""
    small = s < 1e-8
    r_safe = s.clamp_min(1e-8).sqrt()
    s2 = s * s
    cos_r = torch.where(small, 1.0 - 0.5 * s + s2 / 24.0, torch.cos(r_safe))
    sinc_r = torch.where(small, 1.0 - s / 6.0 + s2 / 120.0, torch.sin(r_safe) / r_safe)
    return cos_r, sinc_r


def qexp_pure(v: torch.Tensor) -> torch.Tensor:
    """Exact unit quaternion exponential `exp(v_1 i + v_2 j + v_3 k)` of a pure 3-vector `v`."""
    s = v.square().sum(dim=-1, keepdim=True)
    cos_r, sinc_r = math_sinc_from_sq(s)
    return torch.cat((cos_r, sinc_r * v), dim=-1)


def radial_bound(v: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Isotropic smooth open-ball contraction `scale * v / sqrt(||v||_2^2 + 1)`."""
    denom = torch.sqrt(v.square().sum(dim=-1, keepdim=True) + 1.0)
    return (scale * v) / denom


def quat2g_angles_to_quaternion(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Map `(theta, phi)` to unit quaternion `exp(theta i + phi j) in SU(2)_L` (`q_R = 1`)."""
    s = theta.square() + phi.square()
    cos_r, sinc_r = math_sinc_from_sq(s)
    return torch.stack(
        (cos_r, sinc_r * theta, sinc_r * phi, torch.zeros_like(cos_r)),
        dim=-1,
    )


def cartan_angles_to_quaternions(
    theta: torch.Tensor,
    phi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map `(theta, phi)` of `exp(theta L_1 + phi R_1)` to `(q_L, q_R)` for `x -> q_L x conj(q_R)`.

    Because `R_1 x == x * i` in `(1, i, j, k)`, `exp(phi R_1) x == x * exp(phi i) == x * conj(q_R)`
    with `q_R = (cos(phi), -sin(phi), 0, 0)` and `q_L = (cos(theta), sin(theta), 0, 0)`.
    """
    z = torch.zeros_like(theta)
    q_left = torch.stack((torch.cos(theta), torch.sin(theta), z, z), dim=-1)
    q_right = torch.stack((torch.cos(phi), -torch.sin(phi), z, z), dim=-1)
    return q_left, q_right


def planar_angles_to_quaternions(
    phi_1: torch.Tensor,
    phi_2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map independent planar rotations `R_rot(phi_1) (+) R_rot(phi_2)` to `(q_L, q_R)`."""
    half_sum = 0.5 * (phi_1 + phi_2)
    half_diff = 0.5 * (phi_1 - phi_2)
    return cartan_angles_to_quaternions(half_sum, half_diff)


def so4_matrix_from_quaternions(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Explicit `4 x 4` orthogonal matrix `L(q_left) @ R(conj(q_right))` for reference checks."""
    a, b, c, d = q_left.unbind(dim=-1)
    left = torch.stack(
        (a, -b, -c, -d, b, a, -d, c, c, d, a, -b, d, -c, b, a),
        dim=-1,
    ).unflatten(-1, (4, 4))
    if right_identity or q_right is None:
        return left
    ar, br, cr, dr = q_right.unbind(dim=-1)
    right_inv = torch.stack(
        (ar, br, cr, dr, -br, ar, -dr, cr, -cr, dr, ar, -br, -dr, -cr, br, ar),
        dim=-1,
    ).unflatten(-1, (4, 4))
    return left @ right_inv


def fold_x_init_step0(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor],
    right_identity: bool = False,
) -> torch.Tensor:
    """Fold `x_{-1}` `[B, H, 4]` into step-0 bias: `c'_0 = c_0 + alpha_0 * (q_{L,0} x_{-1} conj(q_{R,0}))`."""
    if x_init is None:
        return c
    qr0 = None if (right_identity or q_right is None) else q_right[:, 0]
    rot_x0 = qsandwich(q_left[:, 0], x_init, qr0, right_identity=right_identity)
    c0 = c[:, 0] + alpha[:, 0].unsqueeze(-1) * rot_x0
    if c.shape[1] == 1:
        return c0.unsqueeze(1)
    return torch.cat((c0.unsqueeze(1), c[:, 1:]), dim=1)


def so4_scan_sequential_reference(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Ground-truth sequential PyTorch autograd recurrence (`O(L)` steps)."""
    bsz, seq_len, n_heads, _ = q_left.shape
    if x_init is None:
        state = q_left.new_zeros((bsz, n_heads, 4))
    else:
        state = x_init
    outputs = []
    for t_idx in range(seq_len):
        qr_t = None if (right_identity or q_right is None) else q_right[:, t_idx]
        rot = qsandwich(q_left[:, t_idx], state, qr_t, right_identity=right_identity)
        state = alpha[:, t_idx].unsqueeze(-1) * rot + c[:, t_idx]
        outputs.append(state)
    return torch.stack(outputs, dim=1)


def compose_monoid_tuples(
    ql_prev: torch.Tensor,
    qr_prev: Optional[torch.Tensor],
    a_prev: torch.Tensor,
    c_prev: torch.Tensor,
    ql_curr: torch.Tensor,
    qr_curr: Optional[torch.Tensor],
    a_curr: torch.Tensor,
    c_curr: torch.Tensor,
    right_identity: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Associative monoid composition `g_curr o g_prev` (`g_prev` applied first, then `g_curr`)."""
    ql_out = qmul(ql_curr, ql_prev)
    if right_identity or qr_prev is None or qr_curr is None:
        qr_out = None
        rot_c = qmul(ql_curr, c_prev)
    else:
        qr_out = qmul(qr_curr, qr_prev)
        rot_c = qmul(qmul(ql_curr, c_prev), qconj(qr_curr))
    a_out = a_curr * a_prev
    c_out = a_curr.unsqueeze(-1) * rot_c + c_curr
    return ql_out, qr_out, a_out, c_out


def so4_scan_parallel_tree(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch `O(log L)` associative prefix scan over 13-scalar or 9-scalar quaternion tuples."""
    seq_len = q_left.shape[1]
    c_cur = fold_x_init_step0(q_left, q_right, alpha, c, x_init, right_identity=right_identity)
    ql_cur = q_left
    qr_cur = None if (right_identity or q_right is None) else q_right
    a_cur = alpha

    step = 1
    while step < seq_len:
        ql_prev = ql_cur[:, :-step]
        a_prev = a_cur[:, :-step]
        c_prev = c_cur[:, :-step]
        qr_prev = None if qr_cur is None else qr_cur[:, :-step]

        ql_hi = ql_cur[:, step:]
        a_hi = a_cur[:, step:]
        c_hi = c_cur[:, step:]
        qr_hi = None if qr_cur is None else qr_cur[:, step:]

        ql_m, qr_m, a_m, c_m = compose_monoid_tuples(
            ql_prev, qr_prev, a_prev, c_prev,
            ql_hi, qr_hi, a_hi, c_hi,
            right_identity=(qr_cur is None),
        )
        ql_cur = torch.cat((ql_cur[:, :step], ql_m), dim=1)
        a_cur = torch.cat((a_cur[:, :step], a_m), dim=1)
        c_cur = torch.cat((c_cur[:, :step], c_m), dim=1)
        if qr_cur is not None and qr_m is not None:
            qr_cur = torch.cat((qr_cur[:, :step], qr_m), dim=1)
        step <<= 1

    return c_cur


def _analytical_backward_pytorch(
    grad_x: torch.Tensor,
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    x_init: Optional[torch.Tensor],
    x_out: torch.Tensor,
    right_identity: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact reverse-scan quaternion adjoint without `4 x 4` matrices or saved scan trees."""
    bsz, seq_len, n_heads, _ = q_left.shape
    use_ri = right_identity or (q_right is None)

    if seq_len == 1:
        delta = grad_x.clone()
    else:
        # Build reversed transitions r = 0..L-1 (corresponding to t = L-1-r):
        # r = 0: alpha_rev = 0, c_rev = grad_x[:, L-1]
        # r >= 1: alpha_rev[r] = alpha[L-r], ql_rev[r] = conj(ql[L-r]),
        #         qr_rev[r] = conj(qr[L-r]) (so forward conj(qr_rev) == qr[L-r]), c_rev[r] = grad_x[L-1-r]
        c_rev = torch.flip(grad_x, dims=[1])
        a_shift = torch.flip(alpha[:, 1:], dims=[1])
        a_rev = torch.cat((alpha.new_zeros((bsz, 1, n_heads)), a_shift), dim=1)

        id_q = q_left.new_zeros((bsz, 1, n_heads, 4))
        id_q[..., 0] = 1.0
        ql_shift = qconj(torch.flip(q_left[:, 1:], dims=[1]))
        ql_rev = torch.cat((id_q, ql_shift), dim=1)

        if use_ri:
            qr_rev = None
        else:
            assert q_right is not None
            qr_shift = qconj(torch.flip(q_right[:, 1:], dims=[1]))
            qr_rev = torch.cat((id_q, qr_shift), dim=1)

        delta_rev = so4_scan_parallel_tree(
            ql_rev, qr_rev, a_rev, c_rev, x_init=None, right_identity=use_ri
        )
        delta = torch.flip(delta_rev, dims=[1])

    if x_init is None:
        x_0 = q_left.new_zeros((bsz, 1, n_heads, 4))
    else:
        x_0 = x_init.unsqueeze(1)
    if seq_len > 1:
        x_prev = torch.cat((x_0, x_out[:, :-1]), dim=1)
    else:
        x_prev = x_0

    u_rot = qsandwich(q_left, x_prev, q_right, right_identity=use_ri)
    grad_alpha = (delta * u_rot).sum(dim=-1)
    grad_c = delta

    a_exp = alpha.unsqueeze(-1)
    if use_ri:
        grad_q_left = a_exp * qmul(delta, qconj(x_prev))
        grad_q_right = None
    else:
        assert q_right is not None
        grad_q_left = a_exp * qmul(qmul(delta, q_right), qconj(x_prev))
        grad_q_right = a_exp * qmul(qmul(qconj(delta), q_left), x_prev)

    if x_init is not None:
        qr0 = None if use_ri else q_right[:, 0]  # type: ignore[index]
        grad_x_init = alpha[:, 0].unsqueeze(-1) * qsandwich_adjoint(
            q_left[:, 0], delta[:, 0], qr0, right_identity=use_ri
        )
    else:
        grad_x_init = None

    return grad_q_left, grad_q_right, grad_alpha, grad_c, grad_x_init


class SO4AnalyticalScanFn(torch.autograd.Function):
    """Custom autograd scan storing only `(q_left, q_right, alpha, c, x_init, x_out)`."""

    @staticmethod
    def forward(
        ctx,
        q_left: torch.Tensor,
        q_right: Optional[torch.Tensor],
        alpha: torch.Tensor,
        c: torch.Tensor,
        x_init: Optional[torch.Tensor],
        right_identity: bool,
    ) -> torch.Tensor:
        use_ri = bool(right_identity or (q_right is None))
        x_out = so4_scan_parallel_tree(
            q_left, None if use_ri else q_right, alpha, c, x_init=x_init, right_identity=use_ri
        )
        ctx.use_ri = use_ri
        ctx.has_q_right = (q_right is not None) and (not use_ri)
        ctx.has_x_init = x_init is not None
        saved = [
            q_left,
            q_right if ctx.has_q_right else q_left.new_empty(0),
            alpha,
            x_init if ctx.has_x_init else q_left.new_empty(0),
            x_out,
        ]
        ctx.save_for_backward(*saved)
        return x_out

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        q_left, q_right_buf, alpha, x_init_buf, x_out = ctx.saved_tensors
        q_right = q_right_buf if ctx.has_q_right else None
        x_init = x_init_buf if ctx.has_x_init else None
        g_ql, g_qr, g_a, g_c, g_x0 = _analytical_backward_pytorch(
            grad_x, q_left, q_right, alpha, x_init, x_out, right_identity=ctx.use_ri
        )
        return (
            g_ql,
            g_qr if (q_right is not None) else None,
            g_a,
            g_c,
            g_x0 if ctx.has_x_init else None,
            None,
        )


def so4_scan_analytical(
    q_left: torch.Tensor,
    q_right: Optional[torch.Tensor],
    alpha: torch.Tensor,
    c: torch.Tensor,
    x_init: Optional[torch.Tensor] = None,
    right_identity: bool = False,
) -> torch.Tensor:
    """Execute PyTorch associative scan with exact analytical reverse-scan backward."""
    return SO4AnalyticalScanFn.apply(q_left, q_right, alpha, c, x_init, bool(right_identity))

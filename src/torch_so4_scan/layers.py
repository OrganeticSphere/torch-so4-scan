"""Device-agnostic selective 4D `SO(4)` / `SU(2)` layers and sign-invariant quadratic readouts.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
from torch import nn

from .scan_ref import (
    cartan_angles_to_quaternions,
    planar_angles_to_quaternions,
    qexp_pure,
    quat2g_angles_to_quaternion,
    radial_bound,
)
from .scan_triton import so4_scan


class RMSNorm(nn.Module):
    """Root-mean-square feature normalization without mean subtraction."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SignInvariantQuadraticReadout(nn.Module):
    """Projective `S^2(R^4)` quadratic readout `x_{t,h,i} * x_{t,h,j}` (`10` invariants per 4D block).

    Satisfies `phi(-x) == phi(+x)` identically (`||phi(+x) - phi(-x)||_inf == 0`) and preserves
    the inner product `<phi(x), phi(y)> == (<x, y>)^2`, mapping antipodal pairs `{+q, -q} in 2I`
    bijectively onto the 60 distinct cosets of `2I / {+-1} ~= A_5`.
    """

    def __init__(self, num_heads: int, d_out: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.d_out = int(d_out)
        self.proj = nn.Linear(self.num_heads * 10, self.d_out)

    @staticmethod
    def monomials(x: torch.Tensor) -> torch.Tensor:
        """Compute `10` orthonormalized quadratic invariants per `[..., H, 4]` block."""
        x0, x1, x2, x3 = x.unbind(dim=-1)
        s2 = math.sqrt(2.0)
        return torch.stack(
            (
                x0 * x0,
                x1 * x1,
                x2 * x2,
                x3 * x3,
                s2 * x0 * x1,
                s2 * x0 * x2,
                s2 * x0 * x3,
                s2 * x1 * x2,
                s2 * x1 * x3,
                s2 * x2 * x3,
            ),
            dim=-1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quad = self.monomials(x)
        return self.proj(quad.flatten(-2))


class LinearQuadraticReadout(nn.Module):
    """Combined `[x, Phi(x)]` readout (`4 + 10 = 14` features per 4D block).

    Concatenates the signed quaternion state `x_{t,h} in R^4` (preserving double-cover
    sign structure on `S^3`, e.g. `2I`, `Q_8`, `Z_2`) with the `10` orthonormalized
    Veronese quadratic invariants `Phi(x_{t,h}) in S^2(R^4)` (resolving antipodal
    quotients `SO(3) ~= S^3 / {+-1}`, e.g. `A_5` and 3D orientation).
    """

    def __init__(self, num_heads: int, d_out: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.d_out = int(d_out)
        self.proj = nn.Linear(self.num_heads * 14, self.d_out)

    @staticmethod
    def features(x: torch.Tensor) -> torch.Tensor:
        """Compute `14 = 4 + 10` combined linear and quadratic features per `[..., H, 4]` block."""
        return torch.cat((x, SignInvariantQuadraticReadout.monomials(x)), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x).flatten(-2))


class SO4ScanLayer(nn.Module):
    """Full 6-generator `SO(4)` or 3-generator `SU(2)_L` ZOH layer backed by `so4_scan`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        mode: str = "so4",
        dt_max: float = 1.0,
        gamma_max: float = 6.0,
        dt_bias_init: float = -1.0,
        alpha_init: float = 0.80,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if mode not in ("so4", "su2", "so2"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'so4', 'su2', or 'so2'")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.mode = mode
        self.rotation_dim = 6 if mode == "so4" else (3 if mode == "su2" else 2)
        self.dt_max = float(dt_max)
        self.gamma_max = float(gamma_max)
        self.backend = backend

        self.controls = nn.Linear(self.d_model, self.num_heads * (6 + self.rotation_dim))
        self.in_proj = nn.Linear(self.d_model, self.num_heads * 4, bias=False)
        self.out_proj = nn.Linear(self.num_heads * 4, self.d_model)

        dt0 = self.dt_max / (1.0 + math.exp(-float(dt_bias_init)))
        gamma0 = -math.log(float(alpha_init)) / dt0
        p_g = min(max(gamma0 / self.gamma_max, 1e-4), 1.0 - 1e-4)
        g_bias = math.log(p_g / (1.0 - p_g))
        with torch.no_grad():
            b = self.controls.bias.view(self.num_heads, 6 + self.rotation_dim)
            b[:, 0] = float(dt_bias_init)
            b[:, 1] = float(g_bias)
            b[:, 2:] = 0.0

    def forward(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.controls(u).unflatten(-1, (self.num_heads, 6 + self.rotation_dim))
        clock, damping, gate, omega_raw = raw.split([1, 1, 4, self.rotation_dim], dim=-1)
        dt = self.dt_max * torch.sigmoid(clock)
        gamma = self.gamma_max * torch.sigmoid(damping)
        neg_g_dt = -gamma * dt
        alpha = torch.exp(neg_g_dt).squeeze(-1)
        beta = -torch.expm1(neg_g_dt)

        v = self.in_proj(u).unflatten(-1, (self.num_heads, 4))
        c = beta * (torch.sigmoid(gate) * radial_bound(v, scale=1.0))

        if self.mode == "so4":
            omega = radial_bound(omega_raw.unflatten(-1, (2, 3)), scale=math.pi)
            q_pair = qexp_pure(0.5 * dt.unsqueeze(-1) * omega)
            q_left, q_right = q_pair[..., 0, :], q_pair[..., 1, :]
            use_ri = False
        elif self.mode == "su2":
            omega = radial_bound(omega_raw, scale=math.pi)
            q_left = qexp_pure(0.5 * dt * omega)
            q_right = None
            use_ri = True
        else:
            omega = radial_bound(omega_raw.unsqueeze(-1), scale=math.pi).squeeze(-1)
            phi = dt * omega
            q_left, q_right = planar_angles_to_quaternions(phi[..., 0], phi[..., 1])
            use_ri = False

        x = so4_scan(
            q_left,
            q_right,
            alpha,
            c,
            x_init=state,
            right_identity=use_ri,
            backend=backend or self.backend,
        )
        return self.out_proj(x.flatten(-2)), x[:, -1]


class TwoGenQuatLayer(nn.Module):
    """2-generator selective ZOH / PureRot layer (`quat2g | cartan2g | hybrid2g`) backed by `so4_scan`."""

    rotation_dim: int = 2

    def __init__(
        self,
        d_model: int,
        num_heads: int = 10,
        mode: str = "quat2g",
        fixed_alpha: Optional[float] = None,
        use_learned_init_state: Optional[bool] = None,
        use_quad_readout: bool = False,
        r_max: float = 1.25 * math.pi,
        dt_max: float = 1.0,
        gamma_max: float = 6.0,
        dt_bias_init: float = -1.0,
        alpha_init: float = 0.80,
        backend: str = "auto",
        *,
        readout: Optional[str] = None,
        retention_param: str = "gamma_dt",
        alpha_init_range: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        if mode not in ("quat2g", "cartan2g", "hybrid2g"):
            raise ValueError(f"Unsupported mode {mode!r}")
        if mode == "hybrid2g" and (num_heads % 2 != 0):
            raise ValueError("hybrid2g requires an even num_heads")
        if fixed_alpha is not None and not (0.0 <= float(fixed_alpha) <= 1.0):
            raise ValueError(f"fixed_alpha must lie in [0, 1], got {fixed_alpha}")
        if retention_param not in ("gamma_dt", "log_odds"):
            raise ValueError(f"Unsupported retention_param {retention_param!r}; expected 'gamma_dt' or 'log_odds'")
        eff_readout = ("quad" if use_quad_readout else "linear") if readout is None else str(readout)
        if eff_readout not in ("linear", "quad", "linear_quad"):
            raise ValueError(f"Unsupported readout {eff_readout!r}; expected 'linear', 'quad', or 'linear_quad'")
        if alpha_init_range is not None:
            a_lo, a_hi = float(alpha_init_range[0]), float(alpha_init_range[1])
            if not (0.0 < a_lo <= a_hi < 1.0):
                raise ValueError(f"alpha_init_range must satisfy 0 < lo <= hi < 1, got {alpha_init_range}")

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.mode = mode
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        self.is_pure_rot = self.fixed_alpha is not None and self.fixed_alpha >= 1.0 - 1e-15
        self.use_learned_init_state = (
            (self.fixed_alpha is not None or retention_param == "log_odds")
            if use_learned_init_state is None
            else bool(use_learned_init_state)
        )
        self.readout = eff_readout
        self.use_quad_readout = self.readout == "quad"
        self.retention_param = retention_param
        self.r_max = float(r_max)
        self.dt_max = float(dt_max)
        self.gamma_max = float(gamma_max)
        self.backend = backend

        self.clock_omega_proj = nn.Linear(self.d_model, self.num_heads * (1 + self.rotation_dim))
        self.damping_proj = nn.Linear(self.d_model, self.num_heads)
        self.gate_proj = nn.Linear(self.d_model, self.num_heads * 4)
        self.in_proj = nn.Linear(self.d_model, self.num_heads * 4, bias=False)
        if self.readout == "linear_quad":
            self.lin_quad_out: Optional[LinearQuadraticReadout] = LinearQuadraticReadout(
                self.num_heads, self.d_model
            )
            self.quad_out: Optional[SignInvariantQuadraticReadout] = None
            self.out_proj: Optional[nn.Linear] = None
        elif self.readout == "quad":
            self.lin_quad_out = None
            self.quad_out = SignInvariantQuadraticReadout(self.num_heads, self.d_model)
            self.out_proj = None
        else:
            self.lin_quad_out = None
            self.quad_out = None
            self.out_proj = nn.Linear(self.num_heads * 4, self.d_model)

        with torch.no_grad():
            cb = self.clock_omega_proj.bias.view(self.num_heads, 1 + self.rotation_dim)
            cb[:, 0] = float(dt_bias_init)
            cb[:, 1:] = 0.0
            if self.retention_param == "log_odds":
                if alpha_init_range is not None:
                    a_lo, a_hi = float(alpha_init_range[0]), float(alpha_init_range[1])
                    logit_lo = math.log(a_lo / (1.0 - a_lo))
                    logit_hi = math.log(a_hi / (1.0 - a_hi))
                    if self.num_heads == 1:
                        biases = torch.tensor([0.5 * (logit_lo + logit_hi)])
                    else:
                        biases = torch.linspace(logit_lo, logit_hi, self.num_heads)
                    self.damping_proj.bias.copy_(biases)
                else:
                    a0 = min(max(float(alpha_init), 1e-6), 1.0 - 1e-6)
                    self.damping_proj.bias.fill_(math.log(a0 / (1.0 - a0)))
            else:
                dt0 = self.dt_max / (1.0 + math.exp(-float(dt_bias_init)))
                gamma0 = -math.log(float(alpha_init)) / dt0
                p_g = min(max(gamma0 / self.gamma_max, 1e-4), 1.0 - 1e-4)
                g_bias = math.log(p_g / (1.0 - p_g))
                self.damping_proj.bias.fill_(float(g_bias))
            self.gate_proj.bias.zero_()

        if self.use_learned_init_state:
            v0 = torch.zeros(self.num_heads, 4)
            for h_i in range(self.num_heads):
                v0[h_i, h_i % 4] = 2.0
            self.v_init = nn.Parameter(v0)
        else:
            self.register_parameter("v_init", None)

        if self.fixed_alpha is not None:
            self.damping_proj.requires_grad_(False)
        if self.is_pure_rot:
            self.gate_proj.requires_grad_(False)
            self.in_proj.requires_grad_(False)

    def initial_unit_state(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
        if self.v_init is None:
            return None
        v = self.v_init.to(dtype=dtype, device=device)
        x_m1 = radial_bound(v, scale=1.0)
        return x_m1.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    def quaternions_from_angles(
        self,
        theta: torch.Tensor,
        phi: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
        if self.mode == "quat2g":
            return quat2g_angles_to_quaternion(theta, phi), None, True
        if self.mode == "cartan2g":
            ql, qr = cartan_angles_to_quaternions(theta, phi)
            return ql, qr, False
        half = self.num_heads // 2
        ql_c, qr_c = cartan_angles_to_quaternions(theta[..., :half], phi[..., :half])
        ql_q = quat2g_angles_to_quaternion(theta[..., half:], phi[..., half:])
        qr_id = torch.zeros_like(ql_q)
        qr_id[..., 0] = 1.0
        return torch.cat((ql_c, ql_q), dim=-2), torch.cat((qr_c, qr_id), dim=-2), False

    def forward(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
        return_state_stats: bool = False,
    ):
        x, diag = self.forward_states(u, state, backend, return_state_stats)
        if self.lin_quad_out is not None:
            y = self.lin_quad_out(x)
        elif self.quad_out is not None:
            y = self.quad_out(x)
        else:
            assert self.out_proj is not None
            y = self.out_proj(x.flatten(-2))
        if return_state_stats:
            return y, x[:, -1], diag
        return y, x[:, -1]

    def forward_states(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
        return_state_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return all unprojected states [B, L, H, 4] and optional diagnostics for a custom head."""
        co = self.clock_omega_proj(u).unflatten(-1, (self.num_heads, 1 + self.rotation_dim))
        clock, omega_raw = co.split([1, self.rotation_dim], dim=-1)
        dt = self.dt_max * torch.sigmoid(clock)
        angles = dt * radial_bound(omega_raw, scale=self.r_max)
        theta, phi = angles.unbind(dim=-1)
        q_left, q_right, use_ri = self.quaternions_from_angles(theta, phi)

        if self.fixed_alpha is None:
            if self.retention_param == "log_odds":
                logits = self.damping_proj(u)
                alpha = torch.sigmoid(logits)
                beta = torch.sigmoid(-logits).unsqueeze(-1)
            else:
                gamma = self.gamma_max * torch.sigmoid(self.damping_proj(u))
                neg_g_dt = -gamma * dt.squeeze(-1)
                alpha = torch.exp(neg_g_dt)
                beta = (-torch.expm1(neg_g_dt)).unsqueeze(-1)
        else:
            alpha = u.new_full((u.shape[0], u.shape[1], self.num_heads), self.fixed_alpha)
            beta = u.new_full((u.shape[0], u.shape[1], self.num_heads, 1), 1.0 - self.fixed_alpha)

        if self.is_pure_rot:
            c = u.new_zeros((u.shape[0], u.shape[1], self.num_heads, 4))
        else:
            gate = self.gate_proj(u).unflatten(-1, (self.num_heads, 4))
            v = self.in_proj(u).unflatten(-1, (self.num_heads, 4))
            c = beta * (torch.sigmoid(gate) * radial_bound(v, scale=1.0))

        x0 = state if state is not None else self.initial_unit_state(u.shape[0], u.dtype, u.device)
        x = so4_scan(
            q_left,
            q_right,
            alpha,
            c,
            x_init=x0,
            right_identity=use_ri,
            backend=backend or self.backend,
        )
        if return_state_stats:
            max_norm = torch.sqrt(x.square().sum(dim=-1)).amax()
            if x0 is not None:
                max_norm = torch.maximum(max_norm, torch.sqrt(x0.square().sum(dim=-1)).amax())
            diag: Dict[str, torch.Tensor] = {
                "max_block_norm": max_norm,
                "alpha": alpha,
                "q_left": q_left,
            }
            if q_right is not None:
                diag["q_right"] = q_right
            return x, diag
        return x, {}


class HighRetentionSO4Layer(TwoGenQuatLayer):
    """Out-of-the-box high-retention `SU(2)_L` layer with `[x, Quad(x)]` readout.

    Combines logarithmic log-odds retention initialization (`alpha_init in [0.995, 0.999]`),
    a learned non-zero unit-ball initial state `||x_{-1,h}||_2 < 1`, selective input-driven
    state reset (`alpha_t -> 0`), and the combined `14`-feature linear-quadratic readout
    `[x_{t,h}, Phi(x_{t,h})]` on top of the 9-scalar `so4_scan` kernel.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 12,
        mode: str = "quat2g",
        readout: str = "linear_quad",
        alpha_init: Union[float, Tuple[float, float]] = (0.995, 0.999),
        r_max: float = 1.25 * math.pi,
        dt_max: float = 1.0,
        dt_bias_init: float = -1.0,
        backend: str = "auto",
    ) -> None:
        if isinstance(alpha_init, (tuple, list)):
            a_range: Optional[Tuple[float, float]] = (float(alpha_init[0]), float(alpha_init[1]))
            a_scalar = 0.5 * (a_range[0] + a_range[1])
        else:
            a_range = None
            a_scalar = float(alpha_init)
        super().__init__(
            d_model=d_model,
            num_heads=num_heads,
            mode=mode,
            fixed_alpha=None,
            use_learned_init_state=True,
            readout=readout,
            retention_param="log_odds",
            alpha_init_range=a_range,
            r_max=r_max,
            dt_max=dt_max,
            dt_bias_init=dt_bias_init,
            alpha_init=a_scalar,
            backend=backend,
        )

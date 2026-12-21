"""Hierarchical SRAM associative quaternion scan for 4D SO(4) and SU(2) layers.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from .groups import (
    GroupAutomaton,
    build_a5_automaton,
    build_binary_icosahedral_automaton,
    build_c6xc10_automaton,
    build_q8_automaton,
    generate_early_swap_pairs,
    generate_group_word_trajectories,
    verify_perfect_nonsolvable_group,
)
from .layers import (
    HighRetentionSO4Layer,
    LinearQuadraticReadout,
    RMSNorm,
    SO4ScanLayer,
    SignInvariantQuadraticReadout,
    TwoGenQuatLayer,
)
from .scan_ref import (
    SO4AnalyticalScanFn,
    cartan_angles_to_quaternions,
    fold_x_init_step0,
    math_sinc_from_sq,
    planar_angles_to_quaternions,
    qconj,
    qexp_pure,
    qmul,
    qsandwich,
    quat2g_angles_to_quaternion,
    radial_bound,
    so4_matrix_from_quaternions,
    so4_scan_analytical,
    so4_scan_parallel_tree,
    so4_scan_sequential_reference,
)
from .scan_triton import TRITON_AVAILABLE, so4_scan

__version__ = "0.1.1"

__all__ = [
    "GroupAutomaton",
    "HighRetentionSO4Layer",
    "LinearQuadraticReadout",
    "RMSNorm",
    "SO4AnalyticalScanFn",
    "SO4ScanLayer",
    "SignInvariantQuadraticReadout",
    "TRITON_AVAILABLE",
    "TwoGenQuatLayer",
    "__version__",
    "build_a5_automaton",
    "build_binary_icosahedral_automaton",
    "build_c6xc10_automaton",
    "build_q8_automaton",
    "cartan_angles_to_quaternions",
    "fold_x_init_step0",
    "generate_early_swap_pairs",
    "generate_group_word_trajectories",
    "math_sinc_from_sq",
    "planar_angles_to_quaternions",
    "qconj",
    "qexp_pure",
    "qmul",
    "qsandwich",
    "quat2g_angles_to_quaternion",
    "radial_bound",
    "so4_matrix_from_quaternions",
    "so4_scan",
    "so4_scan_analytical",
    "so4_scan_parallel_tree",
    "so4_scan_sequential_reference",
    "verify_perfect_nonsolvable_group",
]

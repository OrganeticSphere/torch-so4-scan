"""Exact algebraic finite-group automata (`Q_8`, `2I`, `A_5`, `C_6 x C_10`) and counterfactual swaps.

SPDX-License-Identifier: MIT OR Apache-2.0

Constructs the binary icosahedral group `2I` (`|2I| = 120`, `2I / {+-1} ~= A_5`) using exact
rational arithmetic in `Q(sqrt(5))` (`fractions.Fraction`, zero floating-point rounding drift),
groups elements into `60` canonical antipodal pairs `(2*k = +q_k, 2*k + 1 = -q_k)`, and verifies
non-solvability (`[2I, 2I] == 2I`, `[A_5, A_5] == A_5`, `Z(A_5) == {e}`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch


@dataclass(frozen=True)
class QSqrt5:
    """Exact algebraic number `a + b * sqrt(5)` with `a, b in Q`."""

    a: Fraction
    b: Fraction = Fraction(0, 1)

    @staticmethod
    def from_frac(num: int, den: int = 1) -> "QSqrt5":
        return QSqrt5(Fraction(num, den), Fraction(0, 1))

    def __add__(self, other: "QSqrt5") -> "QSqrt5":
        return QSqrt5(self.a + other.a, self.b + other.b)

    def __sub__(self, other: "QSqrt5") -> "QSqrt5":
        return QSqrt5(self.a - other.a, self.b - other.b)

    def __neg__(self) -> "QSqrt5":
        return QSqrt5(-self.a, -self.b)

    def __mul__(self, other: "QSqrt5") -> "QSqrt5":
        return QSqrt5(
            self.a * other.a + Fraction(5, 1) * self.b * other.b,
            self.a * other.b + self.b * other.a,
        )

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def sign(self) -> int:
        """Exact sign in `{-1, 0, +1}` without floating-point approximation."""
        if self.a == 0 and self.b == 0:
            return 0
        if self.b == 0:
            return 1 if self.a > 0 else -1
        if self.a == 0:
            return 1 if self.b > 0 else -1
        if self.a > 0 and self.b > 0:
            return 1
        if self.a < 0 and self.b < 0:
            return -1
        # Opposite signs: compare a^2 vs 5 * b^2 in exact rationals
        cmp_sq = self.a * self.a - Fraction(5, 1) * self.b * self.b
        if self.a > 0:  # b < 0
            return 1 if cmp_sq > 0 else -1
        return -1 if cmp_sq > 0 else 1

    def to_float(self) -> float:
        return float(self.a) + float(self.b) * math.sqrt(5.0)


ExactQuat = Tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]


def _eq_qmul(p: ExactQuat, q: ExactQuat) -> ExactQuat:
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return (
        p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
        p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
        p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
        p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
    )


def _eq_qneg(q: ExactQuat) -> ExactQuat:
    return (-q[0], -q[1], -q[2], -q[3])


def _eq_is_canonical_positive(q: ExactQuat) -> bool:
    """True iff the first non-zero component of `q` is strictly positive."""
    for comp in q:
        s = comp.sign()
        if s != 0:
            return s > 0
    raise ValueError("Zero quaternion encountered")


@dataclass(frozen=True)
class GroupAutomaton:
    """Finite group word-problem automaton with `5` input tokens (`0 = NO_OP`, `1..4` generators)."""

    name: str
    order: int
    vocab_size: int
    cayley_full: torch.Tensor        # [order, order] int64: `table[g_left, g_right] = g_left * g_right`
    transition_table: torch.Tensor   # [order, 5] int64: `next_state = transition_table[prev_state, token]`
    token_elements: Tuple[int, ...]  # length 5: group element index for tokens 0..4
    inverses: torch.Tensor           # [order] int64: `cayley_full[g, inverses[g]] == 0`
    has_antipodal_quotient: bool
    unit_quaternions: Optional[torch.Tensor] = None  # [order, 4] float64 for 2I / Q8


def _build_automaton_from_exact_quats(
    name: str,
    gen_a: ExactQuat,
    gen_a_inv: ExactQuat,
    gen_b: ExactQuat,
    gen_b_inv: ExactQuat,
    expected_order: int,
) -> GroupAutomaton:
    zero = QSqrt5.from_frac(0)
    one = QSqrt5.from_frac(1)
    q_id: ExactQuat = (one, zero, zero, zero)
    q_neg_id: ExactQuat = _eq_qneg(q_id)
    gens = (gen_a, gen_a_inv, gen_b, gen_b_inv)

    visited: Set[ExactQuat] = {q_id, q_neg_id}
    queue: deque[ExactQuat] = deque([q_id, q_neg_id])
    while queue and len(visited) <= expected_order * 2:
        cur = queue.popleft()
        for g in gens:
            for nxt in (_eq_qmul(g, cur), _eq_qmul(cur, g)):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    if len(visited) != expected_order:
        raise RuntimeError(f"{name} closure produced {len(visited)} elements, expected {expected_order}")

    # Partition into canonical antipodal pairs `{2*k: +q_k, 2*k+1: -q_k}` with `0: +1, 1: -1`
    pos_reps: List[ExactQuat] = [q_id]
    other_pos = [
        q for q in visited if q != q_id and q != q_neg_id and _eq_is_canonical_positive(q)
    ]
    other_pos.sort(
        key=lambda q: tuple(round(c.to_float(), 12) for c in q),
        reverse=True,
    )
    pos_reps.extend(other_pos)
    assert 2 * len(pos_reps) == expected_order

    elements: List[ExactQuat] = []
    idx_of: Dict[ExactQuat, int] = {}
    for q_pos in pos_reps:
        q_neg = _eq_qneg(q_pos)
        assert q_neg in visited
        idx_of[q_pos] = len(elements)
        elements.append(q_pos)
        idx_of[q_neg] = len(elements)
        elements.append(q_neg)

    order = len(elements)
    cayley = torch.zeros((order, order), dtype=torch.long)
    inverses = torch.zeros(order, dtype=torch.long)
    for i, qi in enumerate(elements):
        qi_conj = (qi[0], -qi[1], -qi[2], -qi[3])
        inverses[i] = idx_of[qi_conj]
        for j, qj in enumerate(elements):
            cayley[i, j] = idx_of[_eq_qmul(qi, qj)]

    tok_elems = (0, idx_of[gen_a], idx_of[gen_a_inv], idx_of[gen_b], idx_of[gen_b_inv])
    trans = torch.zeros((order, 5), dtype=torch.long)
    for s_prev in range(order):
        for tok, g_tok in enumerate(tok_elems):
            # Left multiplication law `g_t = op(u_t) * g_{t-1}`
            trans[s_prev, tok] = cayley[g_tok, s_prev]

    quat_fp64 = torch.tensor(
        [[c.to_float() for c in q] for q in elements],
        dtype=torch.float64,
    )
    return GroupAutomaton(
        name=name,
        order=order,
        vocab_size=5,
        cayley_full=cayley,
        transition_table=trans,
        token_elements=tok_elems,
        inverses=inverses,
        has_antipodal_quotient=True,
        unit_quaternions=quat_fp64,
    )


_CACHED_AUTOMATA: Dict[str, GroupAutomaton] = {}


def build_q8_automaton() -> GroupAutomaton:
    """Quaternion group `Q_8` (`|Q_8| = 8`, `0:+1, 1:-1`, generators `+-i, +-j`)."""
    if "q8" in _CACHED_AUTOMATA:
        return _CACHED_AUTOMATA["q8"]
    z = QSqrt5.from_frac(0)
    one = QSqrt5.from_frac(1)
    a = (z, one, z, z)
    a_inv = (z, -one, z, z)
    b = (z, z, one, z)
    b_inv = (z, z, -one, z)
    aut = _build_automaton_from_exact_quats("q8", a, a_inv, b, b_inv, expected_order=8)
    _CACHED_AUTOMATA["q8"] = aut
    return aut


def build_binary_icosahedral_automaton() -> GroupAutomaton:
    """Binary icosahedral group `2I` (`|2I| = 120`, `a = i`, `b = (1 - phi i + phi^{-1} j) / 2`)."""
    if "2i" in _CACHED_AUTOMATA:
        return _CACHED_AUTOMATA["2i"]
    z = QSqrt5.from_frac(0)
    one = QSqrt5.from_frac(1)
    half = QSqrt5.from_frac(1, 2)
    # phi = (1 + sqrt(5)) / 2 => -phi / 2 = -1/4 - (1/4)*sqrt(5)
    neg_half_phi = QSqrt5(Fraction(-1, 4), Fraction(-1, 4))
    pos_half_phi = -neg_half_phi
    # phi^{-1} = (-1 + sqrt(5)) / 2 => +phi^{-1} / 2 = -1/4 + (1/4)*sqrt(5)
    pos_half_inv_phi = QSqrt5(Fraction(-1, 4), Fraction(1, 4))
    neg_half_inv_phi = -pos_half_inv_phi

    a: ExactQuat = (z, one, z, z)
    a_inv: ExactQuat = (z, -one, z, z)
    b: ExactQuat = (half, neg_half_phi, pos_half_inv_phi, z)
    b_inv: ExactQuat = (half, pos_half_phi, neg_half_inv_phi, z)

    aut = _build_automaton_from_exact_quats("2i", a, a_inv, b, b_inv, expected_order=120)
    _CACHED_AUTOMATA["2i"] = aut
    return aut


def build_a5_automaton() -> GroupAutomaton:
    """Simple icosahedral rotation group `A_5 ~= 2I / {+-1}` (`|A_5| = 60`, `state_A5 = state_2I // 2`)."""
    if "a5" in _CACHED_AUTOMATA:
        return _CACHED_AUTOMATA["a5"]
    aut_2i = build_binary_icosahedral_automaton()
    order = 60
    cayley_a5 = torch.zeros((order, order), dtype=torch.long)
    for k1 in range(order):
        for k2 in range(order):
            prod_pos = int(aut_2i.cayley_full[2 * k1, 2 * k2].item()) // 2
            prod_neg = int(aut_2i.cayley_full[2 * k1 + 1, 2 * k2].item()) // 2
            assert prod_pos == prod_neg, "Quotient by {+-1} failed well-definedness"
            cayley_a5[k1, k2] = prod_pos

    inverses_a5 = aut_2i.inverses[0::2] // 2
    tok_a5 = tuple(g // 2 for g in aut_2i.token_elements)
    trans_a5 = aut_2i.transition_table[0::2] // 2
    aut = GroupAutomaton(
        name="a5",
        order=order,
        vocab_size=5,
        cayley_full=cayley_a5,
        transition_table=trans_a5,
        token_elements=tok_a5,
        inverses=inverses_a5,
        has_antipodal_quotient=False,
        unit_quaternions=None,
    )
    _CACHED_AUTOMATA["a5"] = aut
    return aut


def build_c6xc10_automaton() -> GroupAutomaton:
    """Matched-order abelian control `C_6 x C_10 = Z_6 x Z_10` (`60` states, `5` tokens)."""
    if "c6xc10" in _CACHED_AUTOMATA:
        return _CACHED_AUTOMATA["c6xc10"]
    order = 60

    def enc(u: int, v: int) -> int:
        return (u % 6) * 10 + (v % 10)

    def dec(idx: int) -> Tuple[int, int]:
        return idx // 10, idx % 10

    cayley = torch.zeros((order, order), dtype=torch.long)
    inverses = torch.zeros(order, dtype=torch.long)
    for i in range(order):
        u1, v1 = dec(i)
        inverses[i] = enc(-u1, -v1)
        for j in range(order):
            u2, v2 = dec(j)
            cayley[i, j] = enc(u1 + u2, v1 + v2)

    tok_elems = (enc(0, 0), enc(1, 0), enc(-1, 0), enc(0, 1), enc(0, -1))
    trans = torch.zeros((order, 5), dtype=torch.long)
    for s_prev in range(order):
        for tok, g_tok in enumerate(tok_elems):
            trans[s_prev, tok] = cayley[g_tok, s_prev]

    aut = GroupAutomaton(
        name="c6xc10",
        order=order,
        vocab_size=5,
        cayley_full=cayley,
        transition_table=trans,
        token_elements=tok_elems,
        inverses=inverses,
        has_antipodal_quotient=False,
        unit_quaternions=None,
    )
    _CACHED_AUTOMATA["c6xc10"] = aut
    return aut


def commutator_subgroup(aut: GroupAutomaton) -> Set[int]:
    """Compute exact derived subgroup `[G, G] = < g h g^{-1} h^{-1} >` by closure."""
    c = aut.cayley_full
    inv = aut.inverses
    comm_gens: Set[int] = set()
    for g in range(aut.order):
        gi = int(inv[g].item())
        for h in range(aut.order):
            hi = int(inv[h].item())
            gh = int(c[g, h].item())
            gh_gi = int(c[gh, gi].item())
            comm = int(c[gh_gi, hi].item())
            comm_gens.add(comm)

    sub: Set[int] = {0}
    q: deque[int] = deque([0])
    while q:
        cur = q.popleft()
        for cg in comm_gens:
            nxt = int(c[cg, cur].item())
            if nxt not in sub:
                sub.add(nxt)
                q.append(nxt)
    return sub


def group_center(aut: GroupAutomaton) -> Set[int]:
    """Return center `Z(G) = { z in G : z * g == g * z for all g in G }`."""
    c = aut.cayley_full
    center: Set[int] = set()
    for z in range(aut.order):
        if bool(torch.equal(c[z, :], c[:, z])):
            center.add(z)
    return center


def verify_perfect_nonsolvable_group(aut: GroupAutomaton) -> Dict[str, object]:
    """Verify `a^2 = b^3 = (a b)^5` presentation, center `Z(G)`, and `[G, G] == G`."""
    c = aut.cayley_full
    _, ga, _, gb, _ = aut.token_elements

    def power(elem: int, k: int) -> int:
        acc = 0
        for _ in range(k):
            acc = int(c[elem, acc].item())
        return acc

    ab = int(c[ga, gb].item())
    a2 = power(ga, 2)
    b3 = power(gb, 3)
    ab5 = power(ab, 5)
    derived = commutator_subgroup(aut)
    center = group_center(aut)
    return {
        "order": aut.order,
        "a2": a2,
        "b3": b3,
        "ab5": ab5,
        "derived_order": len(derived),
        "is_perfect": len(derived) == aut.order,
        "center": sorted(center),
    }


def _rollout_automaton(trans_table: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    bsz, seq_len = inputs.shape
    targets = torch.zeros((bsz, seq_len), dtype=torch.long)
    state = torch.zeros(bsz, dtype=torch.long)
    for t_step in range(seq_len):
        state = trans_table[state, inputs[:, t_step]]
        targets[:, t_step] = state
    return targets


def generate_group_word_trajectories(
    aut: GroupAutomaton,
    num_sequences: int,
    seq_len: int,
    seed: int,
    p_noop: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample `(inputs [N, L], targets [N, L])` with `g_t = op(u_t) * g_{t-1}`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    probs = torch.rand((num_sequences, seq_len), generator=gen)
    active = probs >= float(p_noop)
    choices = torch.randint(1, 5, (num_sequences, seq_len), generator=gen)
    inputs = torch.where(active, choices, torch.zeros_like(choices))
    targets = _rollout_automaton(aut.transition_table, inputs)
    return inputs, targets


def generate_early_swap_pairs(
    aut: GroupAutomaton,
    num_pairs: int,
    seq_len: int,
    seed: int,
    p_noop: float = 0.75,
) -> Dict[str, torch.Tensor]:
    """Generate counterfactual twin pairs `(u_plus, u_minus)` swapping an early `(a^{+-1}, b^{+-1})` pair."""
    if seq_len < 16 or (seq_len % 4 != 0):
        raise ValueError(f"seq_len must be a multiple of 4 >= 16, got {seq_len}")
    if not 0.0 <= p_noop < 1.0:
        raise ValueError("Early swaps require 0 <= p_noop < 1")
    q_len = seq_len // 4
    suff_len = seq_len - q_len

    gen_pref = torch.Generator(device="cpu")
    gen_pref.manual_seed(int(seed))
    gen_suff = torch.Generator(device="cpu")
    gen_suff.manual_seed(int(seed) + 1000003)

    u_plus = torch.zeros((num_pairs, seq_len), dtype=torch.long)
    u_minus = torch.zeros((num_pairs, seq_len), dtype=torch.long)
    ta_out = torch.zeros(num_pairs, dtype=torch.long)
    tb_out = torch.zeros(num_pairs, dtype=torch.long)

    for i in range(num_pairs):
        while True:
            act_p = torch.rand(q_len, generator=gen_pref) >= float(p_noop)
            ch_p = torch.randint(1, 5, (q_len,), generator=gen_pref)
            pref = torch.where(act_p, ch_p, torch.zeros_like(ch_p))
            nz = torch.nonzero(pref != 0, as_tuple=False).squeeze(-1).tolist()
            cand: List[Tuple[int, int]] = []
            for k in range(len(nz) - 1):
                ta, tb = int(nz[k]), int(nz[k + 1])
                ua, ub = int(pref[ta].item()), int(pref[tb].item())
                if (ua in (1, 2)) != (ub in (1, 2)):
                    cand.append((ta, tb))
            if cand:
                pick = int(torch.randint(0, len(cand), (1,), generator=gen_pref).item())
                ta, tb = cand[pick]
                break

        act_s = torch.rand(suff_len, generator=gen_suff) >= float(p_noop)
        ch_s = torch.randint(1, 5, (suff_len,), generator=gen_suff)
        suff = torch.where(act_s, ch_s, torch.zeros_like(ch_s))

        rp = torch.cat((pref, suff), dim=0)
        rm = rp.clone()
        rm[ta] = rp[tb]
        rm[tb] = rp[ta]
        u_plus[i] = rp
        u_minus[i] = rm
        ta_out[i] = ta
        tb_out[i] = tb

    g_plus = _rollout_automaton(aut.transition_table, u_plus)
    g_minus = _rollout_automaton(aut.transition_table, u_minus)
    return {
        "inputs_plus": u_plus,
        "inputs_minus": u_minus,
        "targets_plus": g_plus,
        "targets_minus": g_minus,
        "swap_ta": ta_out,
        "swap_tb": tb_out,
    }

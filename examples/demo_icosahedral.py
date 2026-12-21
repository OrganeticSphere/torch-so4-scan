"""Minimal demonstration of `torch-so4-scan` on the non-solvable icosahedral group `A_5`.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
import torch
from torch import nn

PKG_ROOT = Path(__file__).resolve().parents[1]
if (PKG_ROOT / "src" / "torch_so4_scan").is_dir():
    sys.path.insert(0, str(PKG_ROOT / "src"))

from torch_so4_scan import (  # noqa: E402
    RMSNorm,
    TwoGenQuatLayer,
    SignInvariantQuadraticReadout,
    build_a5_automaton,
    build_binary_icosahedral_automaton,
    generate_group_word_trajectories,
    verify_perfect_nonsolvable_group,
)


class A5Classifier(nn.Module):
    """Direct quadratic classification of the two lifts of each A5 element."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, 48)
        self.quad_norm_in = RMSNorm(48)
        self.quad_rot = TwoGenQuatLayer(48, 12, fixed_alpha=1.0)
        self.quad_rot.out_proj.requires_grad_(False)  # unused by forward_states
        self.quad_head = SignInvariantQuadraticReadout(12, 60)

    def forward(self, tokens):
        states, _ = self.quad_rot.forward_states(self.quad_norm_in(self.embed(tokens)))
        return self.quad_head(states)


def train(net, group, seed, device):
    def data(n, length, offset):
        return [t.to(device) for t in generate_group_word_trajectories(group, n, length, 1230100 + offset)]

    @torch.no_grad()
    def correct(x, y):
        net.eval()
        return sum(int((net(u).argmax(-1) == v).sum()) for u,v in zip(x.split(256),y.split(256)))

    x,y = data(6144, 64, 1)
    val = data(512, 64, 2)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=48*48)
    rng = torch.Generator().manual_seed(seed + 500009)
    best = -1
    for epoch in range(48):
        net.train()
        for ix in torch.randperm(len(x), generator=rng).to(device).split(128):
            opt.zero_grad(set_to_none=True)
            logits = net(x.index_select(0, ix))
            loss = nn.functional.cross_entropy(logits.flatten(0,1), y.index_select(0, ix).flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        score = correct(*val)
        if score > best:
            best, weights = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(weights)
    for n,length,offset in [(1024,256,13),(512,512,14)]:
        print(f"seed={seed} L={length} accuracy={100*correct(*data(n,length,offset))/(n*length):.4f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    group = build_a5_automaton()
    for g in (build_binary_icosahedral_automaton(), group):
        print(g.name, verify_perfect_nonsolvable_group(g))
    net = A5Classifier().to(device)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 9360
    if args.train:
        train(net, group, args.seed, device)
    else:
        inputs, _ = generate_group_word_trajectories(group, 4, 128, 42)
        print("Untrained logits", tuple(net(inputs.to(device)).shape))


if __name__ == "__main__":
    main()

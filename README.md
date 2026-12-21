# `torch-so4-scan`

Hierarchical `SRAM` associative quaternion prefix scan for 4D `SO(4)` and `SU(2)` selective state-space layers in PyTorch, with automatic two-level Triton acceleration on CUDA and exact analytical reverse-scan gradients.

## Mathematical Formulation

Given unit-quaternion left and right factors $q_{L,t,h}, q_{R,t,h} \in \mathbb{H} \cong \mathbb{R}^4$ in the basis $(1, \mathbf{i}, \mathbf{j}, \mathbf{k})$, scalar retention $\alpha_{t,h} \in [0, 1]$, additive input $c_{t,h} \in \mathbb{R}^4$, and optional pre-sequence state $x_{-1,h} \in \mathbb{R}^4$, `so4_scan` evaluates the 4D affine-orthogonal recurrence:

$$x_{t,h} = \alpha_{t,h}\big(q_{L,t,h}\, x_{t-1,h}\, \bar{q}_{R,t,h}\big) + c_{t,h}, \qquad t = 0, \dots, L - 1.$$

Instead of materializing $4 \times 4$ matrices ($20$ scalars per step with affine bias) and storing $\lceil\log_2 L\rceil$ intermediate global-memory scan levels for autograd, `torch-so4-scan` represents each transition compactly by:

- **13 scalars (`SO(4)` full double rotation):** $(q_L, q_R, \alpha, c) \in \mathbb{H} \times \mathbb{H} \times \mathbb{R} \times \mathbb{H}$,
- **9 scalars (`SU(2)_L` fast path, `right_identity=True`):** $(q_L, \alpha, c) \in \mathbb{H} \times \mathbb{R} \times \mathbb{H}$ when $q_R \equiv 1$,

under the exact associative monoid law ($g_1$ followed by $g_2$):

$$g_2 \circ g_1 = \Big(q_{L,2} q_{L,1},\;\; q_{R,2} q_{R,1},\;\; \alpha_2 \alpha_1,\;\; \alpha_2\big(q_{L,2}\, c_1\, \bar{q}_{R,2}\big) + c_2\Big).$$

### Analytical Reverse-Time Adjoint (Zero $4 \times 4$ Matrices, Zero Saved Scan Tree)

During the backward pass, only the inputs and final trajectory $x_t \in \mathbb{R}^4$ are retained. The adjoint $\delta_t = d\mathcal{L}/dx_t$ satisfies the conjugate reverse-time scan ($t = L - 1 \to 0$, $\delta_{L-1} = \partial\mathcal{L}/\partial x_{L-1}$):

$$\delta_t = \alpha_{t+1}\big(\bar{q}_{L,t+1}\, \delta_{t+1}\, q_{R,t+1}\big) + \frac{\partial\mathcal{L}}{\partial x_t},$$

yielding closed-form quaternion parameter gradients:

$$\frac{\partial\mathcal{L}}{\partial c_t} = \delta_t, \qquad \frac{\partial\mathcal{L}}{\partial x_{-1}} = \alpha_0\big(\bar{q}_{L,0}\, \delta_0\, q_{R,0}\big), \qquad \frac{\partial\mathcal{L}}{\partial \alpha_t} = \langle \delta_t,\; q_{L,t} x_{t-1} \bar{q}_{R,t}\rangle_{\mathbb{R}^4},$$

$$\frac{\partial\mathcal{L}}{\partial q_{L,t}} = \alpha_t\, \delta_t\, q_{R,t}\, \bar{x}_{t-1}, \qquad \frac{\partial\mathcal{L}}{\partial q_{R,t}} = \alpha_t\, \bar{\delta}_t\, q_{L,t}\, x_{t-1}.$$

## Installation

```bash
pip install -e .
```

Only `torch>=2.0` is required on CPU or CUDA; when `triton` is present on CUDA, `so4_scan(..., backend="auto")` dispatches automatically to the two-level hierarchical `SRAM` Triton kernels.

## Quick Start

```python
import torch
from torch_so4_scan import SO4ScanLayer, HighRetentionSO4Layer, so4_scan

B, L, H = 4, 513, 8
raw_l = torch.randn(B, L, H, 4, device="cpu")
q_left = raw_l / torch.linalg.vector_norm(raw_l, dim=-1, keepdim=True)
alpha = torch.sigmoid(torch.randn(B, L, H))
c = 0.1 * torch.randn(B, L, H, 4)
x_init = 0.5 * torch.randn(B, H, 4)

# 9-scalar SU(2)_L associative scan (q_right = 1)
states = so4_scan(q_left, None, alpha, c, x_init=x_init, right_identity=True)

# Drop-in selective 4D state-space layer
layer = SO4ScanLayer(d_model=64, num_heads=8, mode="su2")
out, last_state = layer(torch.randn(B, L, 64))

# Out-of-the-box high-retention SU(2) layer with combined [x, Quad(x)] readout (v0.1.1)
hr_layer = HighRetentionSO4Layer(d_model=48, num_heads=12, readout="linear_quad", alpha_init=(0.995, 0.999))
out_hr, last_hr = hr_layer(torch.randn(B, L, 48))
```

## Unified High-Retention Layer (`v0.1.1`)

The default layer learns a bounded nonzero initial state and a separate
retention gate per head. At initialization, zero input yields retention
between 0.995 and 0.999. The trained gate can leave this range. Only the
ten quadratic features in each 14-feature head are invariant under a sign
flip. The four linear features keep the sign available to the classifier.

### What the benchmarks support

Token accuracy averaged over 16 paired training seeds on one L40S, with
75% identity inputs and training length 64. Depth counts recurrent blocks.

| Task | Model | Depth | 1024 | 2048 |
|---|---|---:|---:|---:|
| A5 | High retention + linear and quadratic | 1 | 89.76% | 87.33% |
| A5 | High retention + linear only | 1 | 11.53% | 6.61% |
| S5 | High retention + linear and quadratic | 2 | 23.14% | 12.10% |
| S5 | Signed diagonal SSD | 2 | 8.99% | 4.74% |
| S5 | RoPE Transformer | 2 | 4.91% | 2.87% |

On A5 the direct heads use 17,484 and 17,448 trainable parameters (0.206%
difference). At 1024 the gain is 78.225 percentage points. At 2048 the
one-block model exceeds the two-block signed SSD by 81.560 points with
fewer parameters (17,484 vs 52,212). This SSD is a local diagonal model.
The A5 reference implementation uses the states before the layer's output
projection and a direct classifier.

On S5 both long-horizon means exceed the other tested baselines, including
GatedDeltaNet and GRU (10 seeds each). Accuracy still falls sharply. In a
single frozen checkpoint, disabling the inter-block SwiGLU reduced accuracy
at length 2048 from 11.12% to 2.14%. Accumulated mixing errors remain a
hypothesis. This intervention cannot isolate the cause of drift.

**3D IMU limitation.** On simulated biased gyroscope data at 200 Hz with
2% sparse orientation updates, mean error over steps [2048, 4096) was
93.43° for this two-block model, 14.59° for signed SSD, 11.99° for GRU
and 10.17° for GatedDeltaNet (10 seeds, lower is better). Each head uses
two direct rotation generators. Write strength is coupled to forgetting
through β = 1 − α. In one checkpoint the median β on updates was below
0.002 in both blocks, although some values exceeded 0.10. Testing a third
generator and an independent correction gate requires new experiments.
This configuration is unsuitable for precise orientation tracking.

Recurrent FP32 storage per head is 16 bytes, compared with 1024 for a
16 × 16 fast-weight matrix. At two layers with 12 vs 3 heads the totals
are 384 vs 6144 bytes per sequence. Peak training memory also includes
activations, workspaces and gradients.

## Rotation memory and quotient labels

Use `TwoGenQuatLayer(48, 12, fixed_alpha=1.0)` for PureRot with a learned
initial state and zero additive input. Set `fixed_alpha=0.999` for high
retention with an affine write. The default learns retention from the input.
For A5 the two states q and -q have one label. A direct quadratic readout
removes this ambiguity. For the full binary group 2I keep the sign.

```python
import torch
from torch_so4_scan import TwoGenQuatLayer, SignInvariantQuadraticReadout
rot = TwoGenQuatLayer(48, 12, fixed_alpha=1.0)
rot.out_proj.requires_grad_(False)
head = SignInvariantQuadraticReadout(12, 60)
states, _ = rot.forward_states(torch.randn(4, 256, 48))
logits = head(states)
```

For a projection back to the model width use `use_quad_readout=True`.
Run `python -B examples/demo_icosahedral.py` for a shape check. Add
`--train --seed 3001` to train the 9,360-parameter A5 classifier for 48 epochs
on length 64 and select by validation accuracy. This can be slow on CPU.
The mean over seeds 3001 through 3010 on one L40S was 98.04% at length 256
and 93.95% at length 512. Individual runs and devices can differ.

## L40S measurements

Forward plus backward for the full layer in FP32, batch 32, PyTorch
2.16.0+cu132 and Triton 3.9.0. Times in ms, lower is better.

| Heads | Length | SU2 | SO4 | PyTorch parallel SO4 | cuDNN GRU |
|---:|---:|---:|---:|---:|---:|
| 8 | 4096 | 3.424 | 5.501 | 52.201 | 5.220 |
| 8 | 8192 | 8.692 | 14.916 | 195.604 | 11.584 |
| 32 | 4096 | 22.331 | 38.301 | 632.196 | 11.068 |
| 32 | 8192 | 52.651 | 85.694 | 1667.671 | 22.901 |

Only the smaller SU2 layer beats the GRU at 8 heads on these long sequences.
At 32 heads the GRU is 2.02–2.30 times faster than SU2 and 3.46–3.74 times
faster than SO4. Better utilization of dense matrix operations is a plausible
explanation. No hardware counters were collected. GRU matches SO4 parameters
within 1%. SU2 uses about 15% fewer. The GRU also uses less incremental peak
memory in these four cases. These are point measurements on one GPU.

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

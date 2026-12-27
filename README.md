<div align="center">

<h1>ChronoPath</h1>

<p>
  <strong>Find the fastest timing for a robot path. Differentiate travel time back to the path itself.</strong>
</p>

<p>
  <a href="Cargo.toml"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="bindings/pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="#benchmarks"><img alt="CUDA FP32" src="https://img.shields.io/badge/CUDA-FP32-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="#installation"><img alt="Apple Silicon Metal" src="https://img.shields.io/badge/Apple_Silicon-Metal-111827?style=flat-square&labelColor=1f2937"></a>
</p>

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

</div>

---

ChronoPath is a pure-Rust differentiable counterpart to TOPP-RA.
Give it a path and joint limits. It solves for squared path speeds, accelerations
and traversal time **T** on a fixed grid. Exact implicit differentiation of the
stationary barrier equations gives first-order gradients at fixed μ > 0.

| Workflow | What runs where |
|---|---|
| **Train on CUDA** | PyTorch autograd on the current stream or JAX via native XLA FFI on CUDA PJRT. Inputs, solves and gradients stay on the GPU. |
| **Optimize geometry** | Connect [rtgeomdl](https://github.com/kye9216789/rtgeomdl) to ChronoPath in one GPU-resident graph. Backpropagate T into NURBS control points and weights. |
| **Work locally** | Use Apple Silicon Metal with PyTorch MPS (`audit=False`) for resident execution. Use CPU FP64 for reference solves or `audit=True` for synchronous host checks and FP64 replay. |

## Benchmarks

**64 stages × 256 paths** · RTX 4090 and Ryzen 7 7800X3D · median inference time per batch

| Backend | Time | Speedup vs CPU |
|---|---:|---:|
| Rust CPU via NumPy · FP64 | 48.86 ms | 1× |
| **PyTorch CUDA · FP32** | **4.94 ms** | **9.9×** |
| **JAX CUDA PJRT · FP32** | **5.50 ms** | **8.9×** |

CPU won at batches of 1 and 8. Warm resident traces recorded **0 host copies**
and **0 stream synchronizations**. JAX compiled with **0 Python callbacks**.
PyTorch captured and replayed inference, backward and SGD with CUDA Graphs.
Live PyTorch allocations changed by **0 bytes** over 200 additional SGD steps.

**Path optimization** reduced mean travel time by **8.69–10.07% in 60 steps**
at μ = 0.004. The largest initial absolute gradient error against FP64 finite
differences was **1.61e−7** across the checked control points and weights.
The peak joint velocity or acceleration ratio was **0.980842** across 65 samples
per interval. Sampled limits do not certify continuous feasibility.

## Installation

From the repository root in an active Python 3.12 environment with Rust installed,
choose one build.

```sh
python -m pip install "maturin>=1.10,<2" "numpy>=1.26"
maturin develop --release --locked -m bindings/Cargo.toml --features cuda   # Linux
# maturin develop --release --locked -m bindings/Cargo.toml --features metal  # macOS
# maturin develop --release --locked -m bindings/Cargo.toml                   # CPU
```

CUDA loads `libcuda.so.1` and `libnvrtc` dynamically. No `nvcc` required.
Set `CHRONOPATH_NVRTC_PATH` if NVRTC is outside the library search path.
Use a CUDA build of PyTorch or JAX with CUDA PJRT in separate processes.

## Quickstart

### Define a rest-to-rest path

Run this setup before either framework example. Each stage has one row
`[a, b, lower, upper]` enforcing `lower ≤ a·u + b·x ≤ upper`.
Here acceleration u is bounded by ±1 and squared speed x is zero at both ends.

```python
from chronopath import Problem, has_cuda

assert has_cuda()
n = 64
nodes = tuple(i / n for i in range(n + 1))
kinds = ("stop",) + ("free",) * (n - 1) + ("stop",)
rows = tuple((i, False) for i in range(n))
spec = Problem(nodes, kinds, rows, mu=0.02, backend="cuda")
params = [1., 0., -1., 1.] * n
```

### PyTorch CUDA

```python
import torch
from chronopath.torch import solve

p = torch.tensor(params, device="cuda", dtype=torch.float32, requires_grad=True)
result = solve(spec, p, audit=False)  # packed [x, u, T]
loss = result[-1]
loss.backward()
gradient = p.grad
```

### JAX CUDA PJRT

```python
import jax
import jax.numpy as jnp
from chronopath.jax import solve

p = jax.device_put(jnp.asarray(params, dtype=jnp.float32), jax.devices("gpu")[0])
time_and_grad = jax.jit(jax.value_and_grad(lambda row: solve(spec, row)[-1]))
time, gradient = time_and_grad(p)
```

### Optimize a NURBS path with rtgeomdl

With rtgeomdl 0.4.1 and CUDA PyTorch, take one step on a batch of cubic paths.
Keep the endpoints fixed and update the interior controls and all weights.

```python
import numpy as np
import torch
from rtgeomdl.torch import NurbsCurveLayer
from chronopath.kinematics import joint_parameters, rest_to_rest
from chronopath.torch import solve

spec = rest_to_rest(np.linspace(0, 1, 16), 3, backend="cuda", mu=0.004)
knots = (0.,) * 4 + (1.,) * 4
layer = NurbsCurveLayer(knots, 3, spec.nodes, deriv_order=2,
                        dtype=torch.float32, device="cuda")
rng = np.random.default_rng(51)
points = rng.uniform(-0.6, 0.6, (8, 4, 3)).astype("f")
points[:, :, :2] = [[0, 0], [0.15, 1.1], [0.8, -0.6], [1, 0.4]]
points[:, 1:3] += rng.uniform(-0.02, 0.02, (8, 2, 3))
ctrl = torch.tensor(points, device="cuda", requires_grad=True)
w = torch.tensor(rng.uniform(0.85, 1.15, (8, 4)), device="cuda",
                 dtype=torch.float32, requires_grad=True)
v_max = ctrl.new_tensor([0.95, 1.125, 1.3])
a_max = ctrl.new_tensor([3., 3.5, 4.])

jet = layer(ctrl, w)
p = joint_parameters(jet[..., 1, :], jet[..., 2, :], v_max, a_max, xp=torch)
times = solve(spec, p)[..., -1]
loss = times.sum() + 0.01 * (w - 1).square().sum()
loss.backward()
with torch.no_grad():
    ctrl[:, 1:-1] -= 0.005 * ctrl.grad[:, 1:-1]
    w -= 0.005 * w.grad
```

> [!IMPORTANT]
> Failed resident solves or gradients can return NaNs. Check each lane’s time
> and gradient before reducing a new batch. Validate between nodes before execution.

Stagewise robust constraints
----------------------------

`chronopath.cone` accepts mixed affine and Lorentz rows. The following example
bounds acceleration under uncertainty in both acceleration and squared speed.

```python
from chronopath.cone import solve_cone_barrier, solve_cone_reachability

nodes = [0., .5, 1., 1.5]
linear = [(i, "right", 1., .1, -2., 2.) for i in range(3)]
P = [[1., .1, 0.], [0., .4, .2], [0., 0., .1], [.1, 0., 0.]]
cones = [(i, "left", .05, .15, 1.3, P) for i in range(3)]
r = solve_cone_reachability(nodes, linear, cones, .3, .4)
s = solve_cone_barrier(nodes, linear, cones, .3, .4, mu=.01)
d_seconds = s.vjp([0.] * (2 * len(nodes) - 1) + [1.])
```

Each tuple starts with a stage index and placement. With
`span = 2 * (nodes[i+1] - nodes[i])`, use `u = (x[i+1] - x[i]) / span`
and select the left or right squared speed as `v`. Linear rows supply
`a, b, lower, upper` for bounds on `a*u + b*v`. Cone rows supply
`a, b, rhs, P` for `a*u + b*v + norm(P @ [u, v, 1]) <= rhs`.
Terminal rows use the last speed and require zero acceleration coefficients.
CUDA reduces matrices taller than three rows by Givens QR.

The backend is `cpu`, `cuda64` or `cuda32`. Reachability accepts scalar or
interval endpoints. `solve_cone_reachability_batch(nodes, lanes)` takes
`(linear, cones, start, end)` tuples. Inspect `status` before using the
greedy profile. Projection endpoints are floating-point estimates. The owned
solver checks exported profiles against the original rows. CUDA lanes that
need CPU replay set `escalated`. Greedy selection gives minimum time under
monotone successor bounds. General cones can violate monotonicity.

The barrier requires fixed scalar endpoints and strict slack. It raises
`ValueError` if it cannot certify the requested scaled residual. Products
differentiate the stationary point at fixed μ. The input order is start,
end, then each stage's linear rows followed by its cone rows in insertion
order, with P flattened row-major. Zero stops have masked derivatives.
The output order is all x, all u, then seconds. Use `s.jvp(direction)`
and `s.vjp(cotangent)`. The CUDA path uses host Phase I, mixed partials and
FP64 auditing, with Newton iterations and retained triangular solves on device.

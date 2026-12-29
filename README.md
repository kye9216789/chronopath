<div align="center">

<h1>ChronoPath</h1>

<p>
  <strong>Retime a robot path under physical limits. Differentiate travel time back to the path itself.</strong>
</p>

<p>
  <a href="Cargo.toml"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="bindings/pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="#benchmarks"><img alt="CUDA FP32 and FP64" src="https://img.shields.io/badge/CUDA-FP32%20%2B%20FP64-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="#installation"><img alt="Apple Silicon Metal" src="https://img.shields.io/badge/Apple_Silicon-Metal-111827?style=flat-square&labelColor=1f2937"></a>
</p>

<p>
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

</div>
ChronoPath gives a geometric path a clock. Given joint or robot limits on a grid,
its Rust core solves for squared path speed, path acceleration and travel time.
Use exact reachability (`mu=0`) to retime a path, or a smooth barrier (`mu>0`)
to differentiate travel time with respect to geometry, limits and costs.

| Workflow | Interface |
|---|---|
| Retime or request a duration | `chronopath.retime`, `chronopath.duration`, `TOPPRA` and `TOPPRAsd` |
| Train on CUDA | FP32 and FP64 PyTorch autograd or JAX CUDA PJRT with device buffers passed directly to native kernels |
| Model a robot | URDF or MJCF, recursive Newton–Euler dynamics (RNEA), joint torque and Cartesian frame speeds |
| Add uncertainty or costs | Robust second-order cones and stagewise positive semidefinite (PSD) quadratic costs |
| Work on Apple Silicon | PyTorch MPS with a Metal build, or CPU FP64 for reference calculations |

## Installation

The core package `chronopath` requires only NumPy (>=1.26) at runtime.
It exposes `chronopath.toppra` and leaves the top-level `toppra` namespace
untouched. The spline examples below also use SciPy.

From this checkout, use an active Python 3.12 virtual environment and a Rust
toolchain that supports the 2024 edition. Install the Python dependencies first.

```sh
python -m pip install "maturin>=1.10,<2" numpy scipy
```

On macOS arm64, choose Metal or CPU. For Metal, run

```sh
MACOSX_DEPLOYMENT_TARGET=15.0 CARGO_PROFILE_RELEASE_STRIP=none maturin develop --release --locked -m bindings/Cargo.toml --features metal
```

For CPU only on macOS arm64, run

```sh
MACOSX_DEPLOYMENT_TARGET=15.0 CARGO_PROFILE_RELEASE_STRIP=none maturin develop --release --locked -m bindings/Cargo.toml
```

On Linux x86-64, omit `--features cuda` for CPU only. For CUDA, run

```sh
maturin develop --release --locked -m bindings/Cargo.toml --features cuda
```

CUDA loads the driver and NVRTC dynamically. Set `CHRONOPATH_NVRTC_PATH` to the
absolute NVRTC library path if discovery fails. Use separate environments for
CUDA PyTorch (cu132, NVRTC 13) and JAX (CUDA 12, NVRTC 12). Install
`rtgeomdl` in each for the NURBS examples. For JAX set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` before starting Python.

The optional `chronopath-toppra-compat` package requires `chronopath==0.1.0`
and SciPy. It provides `toppra` with `SplineInterpolator`, `SimplePath`,
`UnivariateSpline`, `ParametrizeConstAccel` and `ParametrizeSpline`, plus
`TOPPRA` and `TOPPRAsd` under `toppra.algorithm`. Install it after the core
in a **clean environment without upstream toppra**.

```sh
python -m pip install ./compat
python -c "import toppra; assert toppra.__chronopath_compat__"
```

## Quickstart

### Retime a two-joint spline

The path coordinate runs from 0 to 1. For revolute joints use radians, rad/s
and rad/s². Supply a strictly increasing grid including both endpoints.

```python
import numpy as np
import chronopath as cp
import chronopath.toppra as ta

grid = np.linspace(0, 1, 33)
path = ta.SplineInterpolator([0, .5, 1], [[0, 0], [.5, .2], [1, .6]])
velocity = ta.constraint.JointVelocityConstraint([1., 1.2])
acceleration = ta.constraint.JointAccelerationConstraint([2., 2.4])
limits = [velocity, acceleration]
result = cp.retime(path, limits, gridpoints=grid)
if result.trajectory is None:
    raise RuntimeError(result.diagnostics)
print(result.profile.T, result.trajectory(result.profile.T / 2))
```

With the drop-in wheel you can replace the `ta` import above with
`import toppra as ta`. Omit the solver name or select `"chronopath"`.

```python
algo = ta.algorithm.TOPPRA(limits, path, gridpoints=grid, solver_wrapper="chronopath")
trajectory = algo.compute_trajectory(0, 0)
print(trajectory.duration)
```

### Check between nodes

```python
import chronopath as cp
import chronopath.toppra as ta
path = ta.PolynomialPath([0., 1., 2., -4/3])
limits = [ta.constraint.JointVelocityConstraint([1.9])]
report = cp.verify_between_nodes(path, ([0., 1.], [1., 1.]), limits)
print(report.verdict, report.witness)
```

The pair holds gridpoints and squared speeds. For constant acceleration,
`retime(..., certify="enclose")` attaches the report to `diagnostics.internode`.
Stage `i` uses `u[i]` on `[s[i], s[i+1])`. The last stage also includes
the terminal point. At a switch the outgoing stage supplies the acceleration.
`proven` covers each stage under the polynomial model or supplied
remainder bounds. `sampled` means samples passed without a proof, including
general paths and torque callbacks without enclosures. `violated` gives a
counterexample. A stage retains `exact_witness` even when its coordinate
cannot be represented as a float and `witness` is absent. Margins are sampled.
Packed trajectories must match the cumulative constant-acceleration clock.
When a solver rounds squared speeds and accelerations independently, the
verifier checks that their rounding intervals admit a common profile with
the given endpoints. Use `cp.refine_grid` for polynomial joint limits and
check its time-gap budget separately from physical feasibility.

For SciPy `PPoly` and native `PiecewisePolynomialPath`, verification compares
one-sided positions exactly at every crossed knot, including knots inside a
stage. Acceleration and torque limits also require matching tangents wherever
speed is positive. A stop permits a corner. Clear jumps give a witness on the
outgoing stage (the last stage at the endpoint). Differences consistent with
coefficient rounding leave the stage `sampled`. Supplied `remainders` certify
derivative bounds under the caller’s continuity assumption. They do not
bypass these polynomial join checks. Certification requires real polynomial
pieces on strictly increasing knots, with no periodic wrapping or evaluation
outside the knot domain. Unsupported representations remain `sampled` unless
a violation is observed. For trajectories and timed profiles, the verifier
also checks knots that clock rounding could reach beyond a stage endpoint.
A possible jump there leaves the stage `sampled` because the enclosure alone
does not establish that the clock crossed it.

### Request a duration or add uncertainty

Reuse the path and constraints above. A requested time must be attainable.
For direct access to the duration bracket use `chronopath.duration.solve_duration`.

```python
timed = ta.algorithm.TOPPRAsd(limits, path, gridpoints=grid)
timed.set_desired_duration(3.)
print(timed.compute_trajectory(0, 0).duration)

robust = ta.constraint.RobustLinearConstraint(acceleration, [1e-4, 1e-4, 5e-4], 1)
safe = cp.retime(path, [velocity, robust], gridpoints=grid)
print(safe.status)
```

The three radii describe ellipsoidal uncertainty in the acceleration,
squared-speed and constant coefficients of each inequality. The robust
solver enforces the resulting cones on the discretized path.

### Optimize a cubic NURBS on CUDA

Run this shared setup in either framework environment. `joint_parameters`
packs first and second path derivatives into fixed-grid constraints. The
last output is physical time. Both examples update only interior controls.

```python
import numpy as np
from chronopath.kinematics import joint_parameters, rest_to_rest

spec = rest_to_rest(np.linspace(0, 1, 16), 2, backend="cuda", mu=.004)
knots = (0.,) * 4 + (1.,) * 4
points = [[[0., 0.], [.15, 1.1], [.8, -.6], [1., .4]]]
```

**PyTorch** uses the current CUDA stream. Choose `torch.float32` or `torch.float64`.

```python
import torch
from rtgeomdl.torch import NurbsCurveLayer
from chronopath.torch import solve

dtype = torch.float64
layer = NurbsCurveLayer(knots, 3, spec.nodes, deriv_order=2, dtype=dtype, device="cuda")
p = torch.tensor(points, device="cuda", dtype=dtype, requires_grad=True)
w = p.new_ones((1, 4), requires_grad=True)
jet = layer(p, w)
rows = joint_parameters(jet[..., 1, :], jet[..., 2, :],
                        p.new_tensor([.95, 1.3]), p.new_tensor([3., 4.]), xp=torch)
time = solve(spec, rows)[..., -1]
time.sum().backward()
assert torch.isfinite(time).all() and torch.isfinite(p.grad).all()
with torch.no_grad():
    p[:, 1:-1] -= .005 * p.grad[:, 1:-1]
```

**JAX** uses XLA FFI. Choose `jnp.float32` or enable x64 before creating FP64 inputs.

```python
import jax
import jax.numpy as jnp
from rtgeomdl.jax import make_curve_eval_fn
from chronopath.jax import solve

jax.config.update("jax_enable_x64", True)
p = jax.device_put(jnp.asarray(points, dtype=jnp.float64), jax.devices("gpu")[0])
w = jnp.ones((1, 4), dtype=p.dtype)
layer = make_curve_eval_fn(knots, 3, spec.nodes, deriv_order=2)

def loss(p, w):
    jet = layer(p, w)
    rows = joint_parameters(jet[..., 1, :], jet[..., 2, :],
                            jnp.array([.95, 1.3], p.dtype), jnp.array([3., 4.], p.dtype), xp=jnp)
    return solve(spec, rows)[..., -1].sum()

time, (dp, dw) = jax.jit(jax.value_and_grad(loss, (0, 1)))(p, w)
assert jnp.isfinite(time) & jnp.isfinite(dp).all()
p = p.at[:, 1:-1].add(-.005 * dp[:, 1:-1])
```

### Differentiate a moving sample time

Use PyTorch on CUDA or Metal, or JAX in a separate environment (CUDA or CPU).
For the path `q(s) = s`, the second lane requires positive acceleration throughout
a rest-to-rest move. It fails, so its raw profile contains NaNs. Use `duration`
(zero on failure) to form query times and check both masks before reducing.

```python
from importlib.util import find_spec
from chronopath import resident

nodes = tuple(i / 8 for i in range(9))
if find_spec("torch"):
    import torch as xp
    backend = "cuda" if xp.cuda.is_available() else "metal"
    grid = xp.tensor(nodes, device="cuda" if backend == "cuda" else "mps")
    fraction = grid.new_tensor([0.317, 0.317], requires_grad=True)
else:
    import jax
    import jax.numpy as xp
    jax.config.update("jax_enable_x64", True)
    backend = "cuda" if jax.default_backend() == "gpu" else "cpu"
    grid = xp.array(nodes)
    fraction = xp.array([0.317, 0.317])

def path(s):
    return s, xp.ones_like(s), xp.zeros_like(s)

a = xp.ones_like(grid)[:, None]
lo = xp.stack((-2 * a, a))
result = resident.retime(nodes, linear=(xp.ones_like(lo), 0., 0., lo, 2.),
                         backend=backend, mu=0.004)
assert result.feasible.tolist() == [True, False]
assert xp.isfinite(result.duration).all() and result.duration[1] == 0

def sample_at(f):
    return result.evaluate(path, grid, (f * result.duration)[:, None])

def loss(f):
    sample = sample_at(f)
    return xp.where(sample.valid, sample.q, 0.).sum()

assert sample_at(fraction).valid.tolist() == [[True], [False]]
if xp.__name__ == "torch":
    grad, = xp.autograd.grad(loss(fraction), fraction)
else:
    grad = jax.grad(loss)(fraction)
assert xp.isfinite(grad).all() and grad[0] > 0 and grad[1] == 0
print(result.duration.tolist(), grad.tolist())
```

### Combine RNEA torque and frame speed

This CPU example uses a bundled two-link arm. For your own fixed-base model
use `RobotModel.from_urdf(filename)` or `RobotModel.from_mjcf(filename)` and
match the control columns and limits to the robot’s joint order.

```python
import numpy as np
import torch
from chronopath import dynamics, rnea, trajectory
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import RobotModel, example_urdf

robot = RobotModel.from_urdf_string(example_urdf("planar2"))
nodes = tuple(np.linspace(0, 1, 9))
grid = torch.tensor(nodes, dtype=torch.float64)
ctrl = grid.new_tensor([[0, 0], [.12, .2], [.3, .52], [.42, .72]])
path = DynamicNurbsPath(grid.new_tensor([0.] * 4 + [1.] * 4), 3, ctrl, grid.new_ones(4))
q, qs, qss = path.jets(grid, 2)
tau = grid.new_full((2,), 30.)
rows = rnea.torque_rows(robot, q, qs, qss, -tau, tau)
tool = rnea.frame_velocity_rows(robot, q, qs, robot.links[-1].name,
                                grid.new_tensor(.8), p_local=(.3, 0, 0))
spec, params = dynamics.tensor_problem(nodes, rows, tool, backend="cpu", mu=.003)
profile, ok = trajectory.solve_with_status(spec, params)
assert ok.all()
print(profile[..., -1])
```

### Add a PSD stage cost

Each row packs `(a, b, lower, upper)` for a bound on `a u + b x`, with path
acceleration `u` and squared path speed `x`. Append the time weight and one
`(q_uu, q_ux, q_xx, c_u, c_x)` block per stage. Here both Hessians are diagonal.

```python
import numpy as np
from chronopath import Problem

spec = Problem((0., .5, 1.), ("stop", "free", "stop"),
               ((0, False), (1, False)), mu=.01, quadratic=True)
params = np.array([1., 0., -2., 2.] * 2 + [1.] + [.1, 0., .1, 0., 0.] * 2)
print(spec.solve(params).require()[-1])
```

## Benchmarks

Timings below are warm medians in milliseconds on a GeForce RTX 4090
(24 GB, driver 610.88, Linux x86-64 under WSL2) and Ryzen 7 7800X3D.
PyTorch 2.16.0+cu132 and JAX 0.12.2 used separate CUDA environments.

**Resident CUDA** · 64 independent paths × 64 intervals, one bounded acceleration
row per interval, μ = 0.02, five synchronized samples. Gradient includes forward
and reverse execution. Graph columns time PyTorch CUDA Graph replay.

| Precision | Torch forward | Torch gradient | Graph forward | Graph gradient | JAX forward | JAX gradient |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 4.489 | 8.958 | 4.128 | 4.412 | 6.620 | 9.861 |
| FP64 | 23.770 | 23.152 | 14.458 | 26.275 | 16.090 | 27.079 |

Across six workload sizes in both precisions, Torch allocated bytes and JAX
bytes in use each changed by **0 bytes** over 200 warm updates. These counters
exclude some driver memory. JAX lowering contained no host callbacks.

**End-to-end retiming** · 17 grid points, two joints, prebuilt splines and
limits, three samples. Exact ChronoPath batches use one call. Upstream
`toppra` 0.6.2 Seidel and the smooth barriers loop over paths. The barrier
(μ = 0.004) solves a different objective and produces different travel times.

| Paths | Seidel CPU | Exact CPU FP64 | Exact CUDA FP64 | CUDA barrier FP32 | CUDA barrier FP64 | Seidel / exact CUDA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.782 | 8.182 | 6.323 | 4.376 | 17.548 | 0.12× |
| 32 | 24.744 | 263.807 | 26.219 | 240.091 | 501.685 | 0.94× |
| 256 | 166.427 | 1971.965 | 153.863 | 1709.543 | 4220.188 | 1.08× |

Seidel was faster for 1 and 32 paths. At 256 paths, exact CUDA was 1.08× as fast.
Treat small differences cautiously on this shared host. These wall times include Python setup and
trajectory construction. They depend on path geometry, hardware and batch size.

In 60-step NURBS runs with rtgeomdl 0.5.1 at μ = 0.004, mean travel time per batch
fell by at least 8.68% across the sampled shapes. At μ = 0.001, each framework
produced a nonfinite FP32 lane in each of two stress batches. Both FP64 batches
remained finite.

Reproduce with [the workflow benchmark](validation/bench_cuda_workflow.py)
using `--dtypes float32,float64`, `--torch-python`, `--jax-python` and
`--toppra-python`. Supply a separate official Seidel environment created with
[setup_toppra.sh](validation/setup_toppra.sh).

## Scope, Limitations & Non-Goals

- The drop-in covers Python path, constraint and retiming APIs. It supplies
  no C++ or Cython ABI. Explicit unavailable solvers such as Seidel, ECOS,
  qpOASES, hotqpOASES, CVXPY and GLPK raise `SolverNotFound`. Auxiliary
  variables (`v_vec`) and conic constraints with `TOPPRAsd` are unsupported.
- CPU linear reachability and prescribed-duration solves use FP64 on the
  discrete grid. Intervals can close gaps up to `1e-12 * max(1, |lo|, |hi|)`.
  Physical row checks allow `1e-9 * max(1, |a u|, |b x|)`. Rounded boundaries
  and subnormal inputs have no exact feasibility guarantee. A material
  mismatch or ambiguous numerical result can return `UnresolvedPredicate`.
  Use `certify="enclose"` for separate inter-node validation.
  A greedy rollout on nonmonotone
  constraints need not minimize time. Sampled replay cannot certify continuous
  feasibility. Check between nodes and validate on the target robot.
- Implicit gradients describe a converged stationary solution at fixed positive
  μ. Inspect failed lanes before reduction. Resident functions can return NaNs.
  Use CUDA FP64 or CPU FP64 for `mu <= 1e-5`, narrow feasible regions or
  cancellation. FP32 can fail to converge or return `RetimeStatus.SolverFailure`
  with `diagnostics.message == "Unsupported"`. In a separate sweep with one
  linear joint, 58 of 256 CUDA FP32 spline solves reported this message at
  μ = 0.004. Extreme scaling can exhaust even FP64 precision.
- Robot models are fixed-base trees. Floating bases, closed loops and viscous
  friction proportional to the square root of squared speed are outside this
  model. Verify friction assumptions at joint reversals.
- Quadratic costs target CPU and CUDA. JAX on macOS uses CPU, with no Apple
  Metal PJRT backend. PyTorch MPS requires a Metal wheel and shader support.

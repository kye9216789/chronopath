<div align="center">

<h1>ChronoPath</h1>

<p>
  <strong>Retime a robot path under physical limits. Differentiate travel time back to the path itself.</strong>
</p>

<p>
  <a href="Cargo.toml"><img alt="Rust 1.90" src="https://img.shields.io/badge/Rust-1.90-111827?style=flat-square&labelColor=1f2937"></a>
  <a href="bindings/pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-111827?style=flat-square&labelColor=1f2937"></a>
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
Use FP64 reachability (`mu=0`) to retime a path, or a smooth barrier (`mu>0`)
to differentiate travel time with respect to geometry, limits and costs.
Ordinary CPU and CUDA reachability use floating-point arithmetic. On the
[benchmark splines](#benchmarks), FP64 durations agreed with Seidel to
tens of nanoseconds. Use `certify="enclose"` for separate offline verification.

| Workflow | Interface |
|---|---|
| Retime or request a duration | `chronopath.retime`, `chronopath.duration`, `TOPPRA` and `TOPPRAsd` |
| Train on CUDA | FP32 and FP64 PyTorch autograd or JAX CUDA PJRT with device buffers passed directly to native kernels |
| Model a robot | URDF or MJCF, recursive Newton–Euler dynamics (RNEA), joint torque and Cartesian frame speeds |
| Add uncertainty or costs | Robust second-order cones and stagewise positive semidefinite (PSD) quadratic costs |
| Work on Apple Silicon | PyTorch MPS with a Metal build, or CPU FP64 for reference calculations |

## Installation

In a fresh CPython 3.12 environment without upstream `toppra`, install the
downloaded wheels for your platform. For Linux x86-64, run

```sh
python3.12 -m pip install ./chronopath-0.2.0-cp312-cp312-manylinux_2_28_x86_64.whl
```

Both Linux wheels require glibc 2.28 or later. For CPU-only Linux Arm64,
use `chronopath-0.2.0-cp312-cp312-manylinux_2_28_aarch64.whl`. On Apple
Silicon with macOS 15 or later, use
`chronopath-0.2.0-cp312-cp312-macosx_15_0_arm64.whl` for CPU and Metal.
Linux x86-64 supports CPU and CUDA. CUDA requires an NVIDIA driver and
NVRTC at runtime. Keep PyTorch cu132 and JAX CUDA 12 in separate environments.

After publication, install from PyPI with the first command. Add the second
for the optional drop-in API and SciPy spline support.

```sh
python3.12 -m pip install chronopath==0.2.0
python3.12 -m pip install chronopath-toppra-compat==0.2.0
```

The core package `chronopath` requires only NumPy (>=1.26) at runtime.
It exposes `chronopath.toppra` and leaves the top-level `toppra` namespace
untouched. The spline examples below also use SciPy.

### Build from source

Both packages require CPython 3.12. This checkout pins Rust 1.90.0 and uses
edition 2021 with a minimum Rust version of 1.86. In a fresh virtual
environment, install the build and spline dependencies first.

```sh
python -m pip install "maturin>=1.7,<2.0" "numpy>=1.26" "scipy>=1.13"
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

The PyTorch extra requires PyTorch 2.4 or later on CPU and CUDA. Metal (MPS)
requires PyTorch 2.7 or later for `torch.mps.compile_shader`.
The JAX extra requires
JAX 0.12.0 or later and limits jaxlib to 0.12.0 through 0.12.2. The native
bindings accept XLA FFI 0.5 and 0.6. Earlier jaxlib 0.11.2 exposes FFI 0.4.

CUDA loads the driver and NVRTC dynamically. Set `CHRONOPATH_NVRTC_PATH` to the
absolute NVRTC library path if discovery fails. Use separate environments for
CUDA PyTorch (cu132, NVRTC 13) and JAX (CUDA 12, NVRTC 12). Install
`rtgeomdl` in each for the NURBS examples. For JAX set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` before starting Python.

The optional `chronopath-toppra-compat` package requires `chronopath==0.2.0`
and SciPy 1.13 or later. It provides `toppra` with `SplineInterpolator`, `SimplePath`,
`UnivariateSpline`, `ParametrizeConstAccel` and `ParametrizeSpline`, plus
`TOPPRA` and `TOPPRAsd` under `toppra.algorithm`. Install it after the core
in a **clean environment without upstream toppra**.

```sh
python -m pip install ./compat
python -c "import toppra; assert toppra.__chronopath_compat__"
```

## Switch in 5 Minutes

Each example runs independently with the core wheel. Joint angles are in
radians, velocity in rad/s, acceleration in rad/s² and time in seconds.
These examples use sampled constraints. Check between nodes before execution.

### From `toppra`

Install SciPy for spline interpolation. The namespaced import works alongside
upstream `toppra`. The optional drop-in wheel is only needed to keep
`import toppra`. To keep the algorithm interface too, see the
[`TOPPRA.compute_trajectory` example](#retime-a-two-joint-spline).

```python
import chronopath.toppra as ta
import chronopath as cp

path = ta.SplineInterpolator([0., 1.], [[0.], [1.]])
limits = [ta.constraint.JointVelocityConstraint([2.]),
          ta.constraint.JointAccelerationConstraint([3.])]
result = cp.retime(path, limits, gridpoints=[i / 32 for i in range(33)])
if result.status != cp.RetimeStatus.Ok:
    raise RuntimeError(result.diagnostics)
print(result.profile.T)
```

### From MoveIt 2 / ROS 2

Two waypoints need neither ROS nor SciPy. The final sample lands at the
end of the move even when the duration is not a multiple of `dt`.

```python
from chronopath.ros2 import retime_waypoints

samples = retime_waypoints([[0.], [1.]], joint_names=["j1"],
                           velocity_limits=[2.], acceleration_limits=[3.], dt=0.1)
print(samples.duration, (samples.sec[-1], samples.nanosec[-1]))
```

For a MoveIt plan, call `chronopath.ros2.retime_joint_trajectory(plan.joint_trajectory,
velocity_limits=v, acceleration_limits=a, dt=0.1)` with effective limits in
message joint order. Install SciPy for three or more distinct waypoints.
The returned copy preserves the header. Set the intended start stamp and
recheck collisions along the interpolated motion before sending it.

### To 1,024-Env GPU Batched Policy Training

Install PyTorch and a CUDA-enabled ChronoPath wheel for GPU execution.
This gradient check also runs on CPU. Each lane has seven joints and
17 grid nodes. The [training script](examples/batched_policy.py) learns
interior control offsets with fixed endpoints, reuses one problem and
freezes updates if any lane fails.

```python
import torch
import chronopath as cp
from chronopath.kinematics import joint_parameters, rest_to_rest
from chronopath.nurbs import DynamicNurbsPath

device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
nodes = tuple(i / 16 for i in range(17))
spec = rest_to_rest(nodes, 7, backend=device, mu=.004)
grid = torch.tensor(nodes, dtype=torch.float64, device=device)
scale = torch.linspace(.9, 1.1, 1024, dtype=grid.dtype, device=device)
ctrl = (scale[:, None, None] * grid.new_tensor([0., .17, .43, .6])[None, :, None]).repeat(1, 1, 7)
path = DynamicNurbsPath(grid.new_tensor([0.] * 4 + [1.] * 4), 3, ctrl.requires_grad_())
_, qs, qss = path.jets(grid, 2)
p = joint_parameters(qs, qss, grid.new_full((7,), 2.), grid.new_full((7,), 3.), xp=torch)
result = cp.resident.solve(spec, p)
assert result.feasible.all()
result.duration.mean().backward()
assert ctrl.grad.isfinite().all() and ctrl.grad.abs().max() > 0
```

For Isaac Lab or a vision-language-action policy, replace the synthetic
observations with resident features. On CUDA, call `obs.copy_(features)`
before replay on the same stream, waiting for the producer stream first.
Clone any outputs you need to keep before the next replay. Check `healthy`
after the loop, outside graph capture.

## Quickstart

Use `chronopath.__version__` to record the installed release.
`chronopath.retime` stays callable even after a dotted import. It also exposes
`retime`, `Profile`, `RetimeResult`, `RetimeStatus` and `Diagnostics`. For the
full module, use `from chronopath import retime_module as rt`.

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

`v_start` and `v_end` are path speeds (ds/dt), each defaulting to zero.
For example, `cp.retime(path, limits, v_start=0.2, v_end=(0., 0.5))` starts
at a measured speed and lets the solver choose a finish up to 0.5.
Use `(lo, None)` for no upper bound or `"free"` for `(0., None)`.
All constraints still apply. Smooth interval solves support linear and conic
constraints on FP64 CPU and CUDA tensors. Use a fixed host grid for first-order
Torch or JAX derivatives and check `result.diagnostics.converged` per lane.
`TOPPRAsd` accepts the same speed bounds for exact linear problems.

```python
import numpy as np
import chronopath as cp
import chronopath.toppra as ta

grid = np.linspace(0, 1, 33)
path = ta.SplineInterpolator([0, .5, 1], [[0, 0], [.5, .2], [1, .6]])
limits = [ta.constraint.JointVelocityConstraint([1., 1.2]),
          ta.constraint.JointAccelerationConstraint([2., 2.4])]
smooth = cp.retime(path, limits, gridpoints=grid, mu=0.01,
                   v_start=(0.1, 0.4), v_end="free", safety_margin=0.05)
print(smooth.diagnostics.converged, smooth.profile.T)
```

For exact and smooth solves, `safety_margin=m` with `0 <= m < 1` scales both sides of
joint velocity (including varying) and acceleration limits by `1 - m`.
A nonzero margin requires unmodified limits containing zero. Certification
checks the original limits. Headroom alone gives no inter-node guarantee.

With the drop-in wheel you can replace the `ta` import above with
`import toppra as ta`. Omit the solver name or select `"chronopath"`.

```python
import numpy as np
import chronopath.toppra as ta

grid = np.linspace(0, 1, 33)
path = ta.SplineInterpolator([0, .5, 1], [[0, 0], [.5, .2], [1, .6]])
velocity = ta.constraint.JointVelocityConstraint([1., 1.2])
acceleration = ta.constraint.JointAccelerationConstraint([2., 2.4])
limits = [velocity, acceleration]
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

For canonical `LinearConstraint` and `ConicConstraint` rows, supply
`continuous_params(path, s)` on custom constraints to evaluate the original
unpaired fields at arbitrary points (seven linear fields or six conic fields).
For enclosure of varying fields, `continuous_bounds(path, a, b)` must give
an outward (lower, upper) pair per field over the entire interval, without
the node axis, and `None` for absent fields. Constant linear rows need no
callback. For `JointVelocityConstraintVarying(vlim_func, vlim_interval=bounds)`,
`bounds(a, b)` returns two `(dof, 2)` arrays L and U enclosing both columns
of the limits, including jumps. The caller guarantees these bounds. Point
samples alone cannot prove a varying limit safe.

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

Call `set_desired_duration` before solving. `TOPPRAsd` selects both endpoint
speeds on one profile. Outside a verified duration range it returns the
nearest attainable duration. Check the actual duration and
`problem_data.sd_vec` for the selected speeds. `return_data=True` includes
the full controllable sets in squared speed units for the requested end bound.
If the extrema cannot form a feasible bracket, the solve can return `None`.
When both endpoints permit rest, a stopped profile may still meet the target
without establishing a minimum duration. The default spline interpolates
the discrete profile and does not guarantee continuous feasibility.
For direct access to the duration bracket use `chronopath.duration.solve_duration`.

```python
import numpy as np
import chronopath as cp
import chronopath.toppra as ta

grid = np.linspace(0, 1, 33)
path = ta.SplineInterpolator([0, .5, 1], [[0, 0], [.5, .2], [1, .6]])
velocity = ta.constraint.JointVelocityConstraint([1., 1.2])
acceleration = ta.constraint.JointAccelerationConstraint([2., 2.4])
limits = [velocity, acceleration]
timed = ta.algorithm.TOPPRAsd(limits, path, gridpoints=grid)
timed.set_desired_duration(3.)
curve = timed.compute_trajectory((0., 0.5), "free")
print(curve.duration if curve is not None else timed.problem_data.return_code)

robust = ta.constraint.RobustLinearConstraint(acceleration, [1e-4, 1e-4, 5e-4], 1)
safe = cp.retime(path, [velocity, robust], gridpoints=grid)
print(safe.status)
```

The three radii describe ellipsoidal uncertainty in the acceleration,
squared-speed and constant coefficients of each inequality. The robust
solver enforces the resulting cones on the discretized path.

### Optimize a cubic NURBS on CUDA

`joint_parameters` packs first and second path derivatives into fixed-grid
constraints. The last output is physical time. Both examples update only interior controls
and fall back to CPU when CUDA is unavailable.

**PyTorch** uses the current CUDA stream. Choose `torch.float32` or `torch.float64`.

```python
import chronopath as cp
import torch
from rtgeomdl.torch import NurbsCurveLayer
from chronopath.torch import solve
import numpy as np
from chronopath.kinematics import joint_parameters, rest_to_rest

device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
spec = rest_to_rest(np.linspace(0, 1, 16), 2, backend=device, mu=.004)
knots = (0.,) * 4 + (1.,) * 4
points = [[[0., 0.], [.15, 1.1], [.8, -.6], [1., .4]]]

dtype = torch.float64
layer = NurbsCurveLayer(knots, 3, spec.nodes, deriv_order=2, dtype=dtype, device=device)
p = torch.tensor(points, device=device, dtype=dtype, requires_grad=True)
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
import chronopath as cp
import jax
import jax.numpy as jnp
from rtgeomdl.jax import make_curve_eval_fn
from chronopath.jax import solve
import numpy as np
from chronopath.kinematics import joint_parameters, rest_to_rest

device = "cuda" if jax.default_backend() == "gpu" and cp.has_cuda() else "cpu"
spec = rest_to_rest(np.linspace(0, 1, 16), 2, backend=device, mu=.004)
knots = (0.,) * 4 + (1.,) * 4
points = [[[0., 0.], [.15, 1.1], [.8, -.6], [1., .4]]]

jax.config.update("jax_enable_x64", True)
p = jax.device_put(jnp.asarray(points, dtype=jnp.float64), jax.devices("gpu" if device == "cuda" else "cpu")[0])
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

### Cache a fixed grid for training

[Run the complete example](examples/cached_training.py) with
`python examples/cached_training.py`. This FP64 cubic uses 29 nodes, six
joints and fixed stops. Each stage packs six acceleration rows at the left
node followed by six at the right. The loop builds fresh coefficients for
one immutable `Problem` and makes zero calls to `compile_constraints`.

```python
import numpy as np
import torch
import chronopath as cp
import chronopath.torch as ct
from chronopath.nurbs import DynamicNurbsPath

device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
ctrl = torch.nn.Parameter(
    torch.linspace(.05, .85, 24, device=device, dtype=torch.float64).reshape(4, 6)
)
knots = ctrl.new_tensor([0.] * 4 + [1.] * 4)
path = DynamicNurbsPath(knots, 3, ctrl)
optimizer = torch.optim.SGD([ctrl], lr=1e-4)
nodes = tuple(np.linspace(0., 1., 29))
grid = ctrl.new_tensor(nodes)
kinds = ("stop",) + ("free",) * 27 + ("stop",)
rows = tuple((i, right) for i in range(28) for right in (False, True) for _ in range(6))
spec = cp.Problem(nodes, kinds, rows, mu=.004, backend=device)

for _ in range(50):
    optimizer.zero_grad(set_to_none=True)
    _, a, b = path.jets(grid, 2)
    limits = torch.stack((a, b, torch.full_like(a, -2.), torch.full_like(a, 2.)), -1)
    p = torch.cat((limits[:-1], limits[1:]), 1).reshape(-1)
    y, ok = ct.solve_with_status(spec, p)
    loss = torch.where(ok, y[..., -1], 0.).sum()
    loss.backward()
    if ok.item():
        optimizer.step()
```

`DynamicNurbsPath` holds the leaf `ctrl` by reference. SGD updates it in place,
so recompute the jets and autograd graph each step. Rebuild the path too if
controls are derived tensors. This demo moves every control. Fix the task
endpoints in real training. Mask failed lanes before nonlinear loss operations
so their cotangent is zero. The single-lane `ok.item()` synchronizes on CUDA.
Use `resident.solve` for extra batch axes or terminal masks. In JAX, enable
x64 and close over `spec` inside a `jax.jit` function.

### Reuse a Problem with changing constraints

Compile once with static stops or positive endpoint speeds. This CPU example
changes joint velocity and acceleration limits and a squared path-speed cap.
The illustrative torque coefficients define `lo <= a*u + b*x + c <= hi`.
Use `rnea.torque_coefficients` with your friction model for a real robot.
`linear_margin="keep"` leaves all torque terms unchanged. The margin scales
joint bands containing zero by 0.97 and the cap's upper side by 0.97².

```python
import torch
import chronopath as cp
from chronopath.constraints import compile_constraints

nodes = tuple(i / 16 for i in range(17))
qs = torch.ones((8, 17, 2), dtype=torch.float64)
qss = torch.zeros_like(qs)

def fields(scale):
    v, a = 1.5 * scale, 2.0 * scale
    cap = torch.stack((qss[..., 0], 2.0 * scale * qs[..., 0]), -1)
    torque = (1.2 * qs, 0.1 * qs, 0.3 * qs, -3., 3.)
    return dict(velocity=(qs, -v, v), acceleration=(qs, qss, -a, a),
                linear=torque, linear_margin="keep", xbound=cap,
                xbound_margin="speed_cap", safety_margin=.03)

spec, _, _ = compile_constraints(nodes, xp=torch, backend="cpu", mu=.004,
                                 check_terminal=True, **fields(1.0))
for scale in (1.0, .9):
    result = cp.resident.solve(spec, *cp.pack_constraints(spec, **fields(scale)))
    assert result.feasible.all()
    print(result.duration)
```

Supply matching floating-point arrays on one device. Each first coefficient
has shape `(*batch, nodes, rows)`. Other fields broadcast to it. Give
`xbound` as a pair array, a node table, or a batched node table. Keep endpoint
kinds, row order and discretization fixed. Layout checks cannot detect changes
in physical units. For collocation, prescribe the end speed so all final
affine rows can be tested against one common acceleration.

Always consume both packed outputs. For NumPy CPU FP64, unpack `params, terminal`,
call `r = spec.solve(params.reshape(-1, spec.inputs))` and use
`terminal & np.isin(r.status, ("Converged", "Ok")).reshape(terminal.shape)`.
This mask does not certify motion between nodes. Keep callbacks, bounded
endpoints and conic constraints on `cp.retime`.

For Torch CUDA graphs, warm up the layout and derivative modes, retain input
buffers and refresh their contents in place before replay. For JAX, enable
x64 for CPU or FP64, close over the Problem and policies, and pass arrays
on the selected device at the JIT boundary. The packer creates tensor
temporaries. The warmed driver allocation check in
`validation/bench_pack_constraints.py` covers graph replay and compiled scans.

### Differentiate a moving sample time

Use PyTorch on CPU, CUDA or Metal, or JAX in a separate environment (CUDA or CPU).
For the path `q(s) = s`, the second lane requires positive acceleration throughout
a rest-to-rest move. It fails, so its raw profile contains NaNs. Use `duration`
(zero on failure) to form query times and check both masks before reducing.

```python
from importlib.util import find_spec
from chronopath import has_cuda, has_metal, resident

nodes = tuple(i / 8 for i in range(9))
if find_spec("torch"):
    import torch as xp
    device = "cuda" if xp.cuda.is_available() and has_cuda() else (
        "mps" if xp.backends.mps.is_available() and has_metal() else "cpu"
    )
    backend = "metal" if device == "mps" else device
    grid = xp.tensor(nodes, device=device, dtype=xp.float64 if device == "cpu" else xp.float32)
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

## Differentiable jerk

Use a positive barrier parameter `mu` to differentiate a sampled retiming
problem on a fixed grid. The default model `"A"` uses a conservative convex
jerk bound. Model `"B"` solves the sampled nonlinear problem locally.
`"C->B"` warms the same problem with convex subproblems. Both nonlinear
selectors differentiate the final B solution. Neither guarantees a global
optimum.

```python
import numpy as np
import chronopath as cp
from chronopath.paths import PolynomialPath

line = PolynomialPath([0, 1])
limits = cp.JerkConstraint(2.0, 3.0, 20.0)
result = cp.retime_jerk(line, limits, gridpoints=np.linspace(0, 1, 13))
assert result.feasible and result.sensitivities is not None
d_duration = result.sensitivities.jvp(np.array([0., 0., 1., 0., 0., 0., 0.]))[0]
print(result.duration, result.sample, d_duration)
```

For continuous-time retiming use `cp.retime_jerk(line, limits, gridpoints=np.linspace(0, 1, 13), model="D")`.
This CPU FP64 solver optimizes a C² quintic Hermite clock with free span
durations. It verifies motion between nodes with outward-rounded FP64
Bernstein bounds. A feasible result certifies the limits for the supplied
polynomial geometry. Global time optimality is not guaranteed.

Use a C² polynomial or piecewise polynomial of degree 1–3, including cubic
splines with fixed knots and unit weights. Supply an odd uniform grid on
[0, 1], no internal stops and a fixed positive `mu`. Unsupported grids and
stops return `Unresolved`. Torque constraints and GPU execution are unsupported.
Resident CUDA support is planned.

On success, `result.traj(t, order=0)` evaluates the path coordinate in seconds.
The clock knots, local coefficients and selected sides are metadata. The
differentiable outputs are duration, squared speed `x`, acceleration `u`,
joint jerk `j` and the joint position `sample`. The state arrays sample both
half-times inclusively, so the midpoint appears twice. At knots the products
use the selected side. PyTorch and JAX (x64 enabled) support first-order
products only. Host products use the original limit shapes, four boundary
entries and flattened spline controls. Keep fixed rest boundaries constant
when perturbing the inputs.

For tuning-free sampled control, pass `mu="auto"` to `cp.retime_jerk` or
`cp.jerk.Spec` with model `"A"`, `"B"` or `"C->B"`. Packed arrays and
tensor inputs require float64 (enable JAX x64). Legacy host geometry is widened
to float64. Auto selects a positive barrier per path and rejects AD and
`backward=True`. For training, choose a positive fixed `mu` (default 0.01).

A feasible auto result may retain the last safe iterate before convergence.
Check `result.diagnostics["converged"]`. Tensor diagnostics append
`mu_final`, `continuation_steps`, `attempts`, `gap_ratio`, `last_rel_dt`,
`min_physical_margin`, `converged` and `stop_code` at indices 16–23.
Stop codes 0–7 mean target reached, conditioning, Newton failure, replay
failure, duration regression, barrier floor, attempt limit or no checkpoint.
The gap ratio estimates a sampled duration bound only for A. For B and
C→B it measures complementarity. Sampled feasibility gives no continuous
S-curve guarantee.

For sampled models, limits may be scalars or per-joint vectors. The boundary is
`(v0, a0, v1, a1)`. Zero acceleration entries are placeholders. Nonzero
accelerations, adjacent fixed nodes and paths without established C² joins
return `Unresolved`. Stops are sorted interior node indices. At a knot the
third derivative uses the right piece. The sample is the joint position at
`fraction * duration` (default 0.37), including the moving-time derivative.

Each sampled speed accepts a scalar, `"free"`, a finite `(lo, hi)` pair or
`(lo, None)` for a lower bound. A static positive infinity also means no upper
bound. Use float64 for these extensions and for node velocity limits. A tied
pair pins the speed and splits its gradient equally. Model D requires fixed
speeds and constant limits.

```python
import numpy as np
import chronopath as cp
from chronopath.paths import PolynomialPath

grid = np.linspace(0., 1., 25)
velocity = (1.6 - 0.6 * np.exp(-((grid - 0.5) / 0.12)**2))[:, None]
limits = cp.JerkConstraint(velocity, 3., 20., velocity_layout="node")
result = cp.retime_jerk(PolynomialPath([0., 1.]), limits, gridpoints=grid,
                        boundary=((0.3, 0.8), 0, "free", 0))
assert result.feasible and 0.3**2 < result.x[0] < 0.8**2
```

The default `velocity_layout="auto"` prefers constant limits if both
`(..., d)` and `(..., n, d)` broadcast to the path batch. Select `"node"`
for a shared grid when the batch size equals the node count. Host paths
also accept a symmetric `JointVelocityConstraintVarying` as the first limit.

Host JVP inputs follow the original velocity, acceleration and jerk limit
shapes, then start payload, zero acceleration slot, end payload, zero
acceleration slot and, for a `DynamicNurbsPath`, flattened
control points with fixed weights. Outputs follow duration, squared speeds
`x`, segment accelerations `u`, interior joint jerks `j` and sample, in row-major
order. VJP reverses these layouts. Check `diagnostics["reason"]` on failure.
Sensitivities can be unavailable at a tied cap or with poor conditioning.

For resident arrays use `cp.jerk.solve(spec, params)`. Leading axes batch
independent paths. Use `spec.pack(limits, start, end, (Q, R, S))` with matching
`endpoint_kinds` and `velocity_layout` on the spec. Each of `fixed`, `box`,
`lower` and `free` packs 1, 2, 1 and 0 speeds respectively. The last axis
packs velocity limits, length-d acceleration and jerk vectors, both endpoint
payloads and three flattened (n, d) arrays of path derivatives of
orders 1 through 3. Supplying jets asserts C² regularity. The last packed
output is the scalar path coordinate `sigma`. Evaluate the path there or
pass a tensor-backed path to `retime_jerk` for automatic sample gradients.

```python
import chronopath as cp
import numpy as np
import torch
from chronopath import jerk

grid = np.linspace(0, 1, 13)
device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
spec = jerk.Spec(grid, 1, backend=device)
row = np.r_[2., 3., 20., .1, .1, np.ones(13), np.zeros(26)]
p = torch.tensor(row, device=device, requires_grad=True)
r = jerk.solve(spec, p)
assert r.feasible.item()
print(torch.autograd.grad(r.duration, p)[0][:3])
```

With JAX, put `spec` in the closure of the compiled function.

```python
import chronopath as cp
import numpy as np
import jax
import jax.numpy as jnp
from chronopath import jerk

jax.config.update("jax_enable_x64", True)
device = "cuda" if jax.default_backend() == "gpu" and cp.has_cuda() else "cpu"
spec = jerk.Spec(np.linspace(0, 1, 13), 1, backend=device)
p = jnp.asarray(np.r_[2., 3., 20., .1, .1, np.ones(13), np.zeros(26)])
duration = jax.jit(lambda row: jerk.solve(spec, row).duration)
print(jax.grad(duration)(p)[:3])
```

PyTorch supports `torch.autograd.grad`, `torch.autograd.forward_ad` and
`torch.vmap` of the solve. `torch.func.grad` and `torch.func.jvp` are unsupported.

Torch and JAX support first derivatives on CPU and CUDA. Enable JAX x64
even for FP32 I/O. Solves use FP64 internally. Warm the Torch layout before
CUDA Graph capture. Tensor status codes 0–4 mean Ok, InvalidInput,
Infeasible, Unresolved and InsufficientAccuracy. Failed lanes have zero
outputs and products. A product error on a successful lane raises in eager
execution or produces a nonfinite product during CUDA graph replay or
compiled CUDA execution. Check gradients before applying updates.

The bounds apply only to the sampled stencil. Segment acceleration can
jump and the stencil loses launch jerk at rest. This does not certify
continuous motion, intersample limits, smooth stops or torque feasibility.
Metal is unavailable for jerk.


### Sampled jerk timings

Median milliseconds for 256 identical one-joint lines on 49 uniform nodes.
Each entry lists forward, saved JVP and saved VJP in that order.

| Model | M1 Pro CPU | RTX 4090 Torch graph | RTX 4090 JAX jit |
|---|---:|---:|---:|
| A | 11.887 / 0.929 / 1.075 | 4.728 / 0.499 / 0.387 | 4.490 / 1.264 / 1.238 |
| C->B | 227.873 / 1.246 / 1.308 | 72.308 / 0.239 / 0.231 | 71.654 / 1.229 / 1.234 |

These are five warmed, synchronized FP64 measurements on the installed
wheels. Limits were (2, 3, 100000), both endpoint speeds were 0.1 and
`mu=0.01`. This loose jerk limit exercises the solver with little jerk
pressure. Timings exclude compilation, uploads and path evaluation. Run
`python validation/bench_jerk.py cpu`, or select `torch --trace` or
`jax --trace` on CUDA for driver checks. Use separate framework environments.

## Benchmarks

Release wheels built from `14c225a7`. Times are wall-clock milliseconds per
batch, shown as median / p95. Each timing discards one warm-up call. With
only three samples, p95 is close to the slowest run. Treat small differences
on these shared hosts cautiously.

### CPU retiming against official toppra

Both solvers ran in the same interpreter with NumPy 1.26.4, SciPy 1.13.1
and upstream `toppra` 0.6.2 (Seidel, constant acceleration). Splines and
limits were prebuilt. Timings include Python calls and trajectory construction.
ChronoPath batches paths in one call. Seidel loops over them. Speedup divides
Seidel’s median by ChronoPath’s. Single paths use 11 samples, batches use three.

- Apple M1 Pro, macOS 27.3 arm64, Python 3.11.11, Metal build.
- AMD Ryzen 7 7800X3D, Ubuntu 24.04.5 x86-64 on WSL2, Python 3.11.18, CUDA build.

| Joints × intervals × paths | M1 Pro FP64 | Seidel | Speedup | Ryzen FP64 | Seidel | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 16 × 1 | 0.145 / 0.201 | 0.356 / 0.401 | 2.46× | 0.198 / 0.222 | 0.411 / 0.463 | 2.08× |
| 2 × 16 × 32 | 0.843 / 0.846 | 10.501 / 11.117 | 12.45× | 1.065 / 1.116 | 13.062 / 13.410 | 12.26× |
| 2 × 16 × 256 | 4.994 / 5.011 | 82.237 / 86.203 | 16.47× | 4.958 / 4.986 | 104.445 / 104.809 | 21.07× |
| 7 × 64 × 1 | 0.319 / 0.350 | 0.899 / 0.914 | 2.81× | 0.378 / 0.394 | 1.103 / 1.138 | 2.92× |

All paths succeeded. The largest absolute duration difference from Seidel
was 6.96e-8 s. Maximum positive limit excess was 2.22e-15, checking velocity
at nodes and acceleration at both ends of each interval in the input units.
These are sampled FP64 results. For offline inter-node checks,
`certify="enclose"` uses exact rational arithmetic on supported models.

### End-to-end retiming on Ryzen and GeForce RTX 4090

Two joints, 16 intervals, three samples. Seidel used the Python 3.11
environment above. ChronoPath used Python 3.12.3, NumPy 2.6.0 and SciPy
1.18.1. CPU and CUDA FP64 reachability (`mu=0`) batch paths. CUDA barriers
(`mu=0.004`) loop over paths and optimize a different objective.

| Paths | Seidel | CPU FP64 | CUDA FP64 | Barrier FP32 | Barrier FP64 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.523 / 0.708 | 0.190 / 0.208 | 5.508 / 5.528 | 2.649 / 2.651 | 11.295 / 11.336 |
| 32 | 13.049 / 13.055 | 0.961 / 1.007 | 16.096 / 16.453 | 80.004 / 83.482 | 386.088 / 386.198 |
| 256 | 105.625 / 108.229 | 4.087 / 4.599 | 96.880 / 104.502 | 656.922 / 658.531 | 3190.102 / 3191.775 |

CPU reachability was fastest at all three sizes. Both FP64 reachability
modes agreed with Seidel within 5.23e-8 s. A separate replay using SciPy
spline derivatives found maximum row excesses of 1.33e-15 on CPU and
8.88e-16 on CUDA.

### Resident CUDA and training

The RTX 4090 (24 GB, driver 610.88) ran separate PyTorch 2.16.0+cu132 and
Torch-free JAX 0.12.2 (CUDA 12.9) processes, both using the Python 3.12
stack above. Resident solves use 64 paths × 64 intervals, one acceleration
row per interval and `mu=0.02`. Five synchronized samples exclude compilation
and graph capture. Gradients include forward and reverse passes.

| Precision | Torch forward | Torch gradient | Graph replay forward | Graph replay gradient | JAX JIT forward | JAX JIT gradient |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 4.209 / 4.227 | 4.541 / 4.584 | 4.095 / 4.108 | 4.401 / 4.812 | 4.455 / 5.314 | 4.562 / 4.598 |
| FP64 | 14.823 / 14.909 | 16.273 / 16.552 | 14.797 / 14.808 | 16.198 / 16.604 | 15.136 / 16.011 | 16.443 / 17.277 |

Across six sizes per precision and framework, Torch allocated bytes and
JAX bytes in use showed zero net change over 200 warm updates. These
counters exclude some driver memory.

In separate 60-step NURBS runs with rtgeomdl 0.5.1 and `mu=0.004`,
mean travel time fell by at least 8.68% in each tested batch. At
`mu=0.001`, both frameworks produced one nonfinite FP32 lane in each
of two stress batches. Both FP64 batches stayed finite. Prefer FP64
for small barriers or narrow feasible regions.

For Serial7 NURBS training with torque limits and moving sample times
(`mu=0.004`), each case warmed up with 20 steps, then timed 20 synchronized
single updates from the initial controls. Separate 20-step traces checked
feasibility, gradients and loss reduction.

| Paths × intervals | Torch FP32 | Torch FP64 | JAX JIT FP32 | JAX JIT FP64 |
|---|---:|---:|---:|---:|
| 1 × 16 | 40.478 / 58.389 | 60.189 / 84.865 | 5.470 / 6.001 | 30.992 / 32.120 |
| 1 × 64 | 47.680 / 63.445 | 175.197 / 193.751 | 20.031 / 21.192 | 144.942 / 145.833 |
| 64 × 16 | 42.099 / 50.690 | 65.010 / 98.984 | 9.182 / 10.309 | 38.239 / 39.224 |
| 64 × 64 | 78.164 / 94.351 | 219.597 / 236.711 | 37.170 / 38.147 | 182.243 / 182.405 |

All 16 traces reduced loss with no failed lanes or nonfinite gradients.

<details>
<summary>Reproduce the benchmarks</summary>

The measurements above retain their original interpreter versions. To rerun
on CPython 3.12, use maturin 1.17.3 and uv to build for the host and install
alongside official Seidel.

```sh
REF=$(mktemp -d)
case "$(uname -s)" in
  Darwin) feature=metal; export MACOSX_DEPLOYMENT_TARGET=15.0 CARGO_PROFILE_RELEASE_STRIP=none ;;
  Linux) feature=cuda ;;
esac
maturin build --release --locked -m bindings/Cargo.toml --features "$feature" \
  -i "$(uv python find 3.12)" -o "$REF/wheels"
bash validation/setup_toppra.sh "$REF" 0.6.2
uv pip install --python "$REF/env/bin/python" "$REF"/wheels/*cp312*.whl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONSAFEPATH=1
"$REF/env/bin/python" validation/bench_cuda_workflow.py --cpu-only
```

On Linux, set `TORCH` and `JAX` to absolute Python executable paths in separate
3.12 environments with the framework versions above (including CUPTI and
NVRTC). Set `NVRTC13` and `NVRTC12` to their respective absolute paths to
`libnvrtc.so.13` and `libnvrtc.so.12`.

```sh
for py in "$TORCH" "$JAX"; do
  uv pip install --python "$py" "$REF"/wheels/*cp312*.whl numpy==2.6.0 scipy==1.18.1 pytest==9.2.0 rtgeomdl==0.5.1
done
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$TORCH" validation/bench_cuda_workflow.py --dtypes float32,float64 \
  --torch-python "$TORCH" --jax-python "$JAX" --toppra-python "$REF/env/bin/python"
for framework in torch jax; do
  case "$framework" in
    torch) py=$TORCH; export CHRONOPATH_NVRTC_PATH="$NVRTC13" ;;
    jax) py=$JAX; export CHRONOPATH_NVRTC_PATH="$NVRTC12" ;;
  esac
  for b in 1 64; do
    for n in 16 64; do
      "$py" validation/bench_cuda_workflow.py --training "$framework" --batch "$b" --intervals "$n"
    done
  done
done
```

</details>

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
  with `diagnostics.message == "Unsupported"`. Extreme scaling can exhaust
  even FP64 precision.
- Robot models are fixed-base trees. Floating bases, closed loops and viscous
  friction proportional to the square root of squared speed are outside this
  model. Verify friction assumptions at joint reversals.
- Quadratic costs target CPU and CUDA. JAX on macOS uses CPU, with no Apple
  Metal PJRT backend. PyTorch MPS requires a Metal wheel and shader support.

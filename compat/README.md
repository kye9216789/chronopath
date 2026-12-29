ChronoPath compatibility for toppra
===================================

Install `chronopath-toppra-compat` in a fresh CPython 3.12 environment without upstream
`toppra` because both packages write to the same namespace. Installation
requires `chronopath==0.1.0` and pulls in SciPy 1.13 or later for spline interpolation.
The core wheel alone requires only NumPy 1.26 or later and exposes `chronopath.toppra`.
Its torch and jax extras are optional.

Use `import toppra` with the default solver or `solver_wrapper="chronopath"`.
Explicit requests for other solvers raise `SolverNotFound`. The cvxpy and ecos
extras install those libraries for client code only. Use the matplotlib
extra for plotting.

This targets the 0.6.11 Python API. It provides no C++ or Cython ABI, OpenRAVE
integration, independent stage optimizer, auxiliary variables or conic duration
control. Custom conic callbacks supply node inequalities. Interpolation
evaluates them at both segment ends unless the callback declares
`interpolation_rows_paired = True`. Robust interpolation already pairs
both nominal endpoint rows in left-node variables and evaluates both
uncertainty norms there.
The terminal speed interval projects all terminal rows and bounds together
over one free terminal acceleration. The duration backend controls solve precision
and accepts the upstream atol argument for compatibility.

For nonmonotone stop-to-stop problems where coordinate maxima cannot be
certified, TOPPRAsd can still certify a requested duration by uniformly
scaling a reachable profile. This requires that rest satisfy every row
and the target be at least the duration of that profile. On curved splines
without a certified extremal envelope, moving endpoints and saturation to a
shorter duration can therefore return `None` with `ErrForwardPassFail`.
The scaled states and accelerations are checked against the original rows.
In this case `diagnostics.t_min` is unknown (`None`) and the reported
interpolation derivatives describe only that profile family.

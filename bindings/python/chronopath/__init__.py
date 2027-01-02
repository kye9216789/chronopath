"""Host arrays for fixed-grid ChronoPath."""
import importlib.metadata
from dataclasses import dataclass
from numbers import Real
import numpy as np
from . import _native
from .jerk import JerkConstraint as JerkConstraint, JerkResult as JerkResult, retime_jerk as retime_jerk
from . import clock as clock
from . import resident as resident
from .refinement import refine_constraints as refine_constraints, RefinementResult as RefinementResult

from .retime import RetimeResult as RetimeResult, RetimeStatus as RetimeStatus, retime as retime

from .enclosed import EnclosedPath as EnclosedPath
from .validation import (
    InterNodeReport as InterNodeReport,
    verify_between_nodes as verify_between_nodes,
    refine_grid as refine_grid,
)


def _package_version():
    try:
        return importlib.metadata.version("chronopath")
    except importlib.metadata.PackageNotFoundError:
        import tomllib
        from pathlib import Path

        try:
            with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as f:
                project = tomllib.load(f).get("project")
        except (OSError, ValueError):
            return "0+unknown"
        if isinstance(project, dict) and project.get("name") == "chronopath":
            version = project.get("version")
            if isinstance(version, str) and version.strip():
                return version
        return "0+unknown"


__version__ = _package_version()
retime_module = importlib.import_module(".retime", __name__)
retime.retime = retime
retime.Profile = retime_module.Profile
retime.RetimeResult = RetimeResult
retime.RetimeStatus = RetimeStatus
retime.Diagnostics = retime_module.Diagnostics

has_metal = _native.has_metal
stats = _native.stats


def has_cuda():
    if _native.has_cuda():
        return True
    from importlib.util import find_spec
    from pathlib import Path
    import sys

    if sys.platform != "linux":
        return False
    for module, version in (("nvidia.cu13", 13), ("nvidia.cuda_nvrtc", 12)):
        try:
            spec = find_spec(module)
        except ModuleNotFoundError:
            continue
        if spec is not None:
            for root in spec.submodule_search_locations or ():
                path = Path(root) / "lib" / f"libnvrtc.so.{version}"
                if path.is_file() and _native.load_nvrtc(str(path)):
                    return True
    return False


@dataclass(frozen=True)
class Result:
    values: np.ndarray
    status: tuple
    diagnostics: tuple
    budget: tuple

    def require(self):
        """Raise on unsuccessful lanes, including finite early iterates."""
        failed = [(i, s) for i, s in enumerate(self.status) if s not in ("Converged", "Ok")]
        if failed:
            raise RuntimeError(f"ChronoPath failed lanes {failed}")
        return self.values


def _positive(v):
    return isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) and v > 0


@dataclass(frozen=True)
class Problem:
    """Immutable topology. Kinds are free, stop or fixed. Rows are (stage, right).

    With quadratic=True append time_weight then (q_uu, q_ux, q_xx, c_u, c_x)
    for each stage to the input. The last output remains physical time.
    """
    nodes: tuple
    kinds: tuple
    rows: tuple
    mu: float = .001
    backend: str = "cpu"
    tolerance: float = 1e-9
    iterations: int = 100
    quadratic: bool = False

    def __post_init__(self):
        if type(self.quadratic) is not bool or (self.quadratic and self.backend == "metal"):
            raise ValueError("quadratic costs require CPU or CUDA")
        nodes, kinds = tuple(self.nodes), tuple(self.kinds)
        rows = tuple(tuple(r) for r in self.rows)
        if (len(nodes) < 2 or len(kinds) != len(nodes)
                or any(isinstance(v, bool) or not isinstance(v, Real) for v in nodes)
                or not np.isfinite(nodes).all()
                or any(float(a) >= float(b) for a, b in zip(nodes, nodes[1:]))
                or any(k not in ("free", "stop", "fixed") for k in kinds)):
            raise ValueError("invalid grid")
        if any(len(r) != 2 or type(r[0]) is not int or type(r[1]) is not bool
               or not 0 <= r[0] < len(nodes)-1 for r in rows) or any(
                    a[0] > b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError("expected stage-ordered (int, bool) rows")
        if (self.backend not in ("cpu", "metal", "cuda") or not _positive(self.mu)
                or not _positive(self.tolerance) or self.tolerance >= 1
                or type(self.iterations) is not int or self.iterations < 0):
            raise ValueError("invalid solver options")
        if self.backend != "cpu" and (self.tolerance != 1e-9 or self.iterations != 100):
            raise ValueError(f"{self.backend} has fixed convergence settings")
        object.__setattr__(self, "nodes", tuple(map(float, nodes)))
        object.__setattr__(self, "kinds", kinds)
        object.__setattr__(self, "rows", rows)

    @property
    def dtype(self):
        return np.dtype("float64" if self.backend == "cpu" else "float32")

    @property
    def inputs(self):
        return self.kinds.count("fixed") + 4*len(self.rows) + self.cost_inputs

    @property
    def cost_inputs(self):
        return 1 + 5*(len(self.nodes)-1) if self.quadratic else 0

    @property
    def outputs(self):
        return 2*len(self.nodes)

    def _array(self, a, width, dtype=None):
        allowed = (dtype,) if dtype is not None else (
            (np.float32, np.float64) if self.backend == "cuda" else (self.dtype,)
        )
        if not isinstance(a, np.ndarray) or a.dtype not in allowed:
            raise TypeError(f"expected host numpy dtype in {allowed}")
        if a.ndim not in (1, 2) or a.shape[-1] != width or (a.ndim == 2 and not len(a)):
            raise ValueError(f"expected ({width},) or (batch,{width})")
        return a[None, :] if a.ndim == 1 else a

    def _prepare(self, p, budget=None, scale_mu=False):
        if budget is not None and not _positive(budget):
            raise ValueError("budget must be positive and finite")
        a = self._array(p, self.inputs)
        if self.quadratic and budget is not None:
            costs = a[:, -self.cost_inputs:]
            identity = (costs[:, 0] == 1) & (costs[:, 1:] == 0).all(axis=1)
            if not identity.any():
                raise ValueError("time budget requires the minimum-time objective")
        if self.backend == "cuda" and not has_cuda():
            raise RuntimeError("CUDA unavailable, check the driver, device and NVRTC")
        backend = ("cpu", "metal", "cuda").index(self.backend)
        if self.backend == "cuda" and a.dtype == np.float64:
            backend = 3
        if self.quadratic:
            backend += 4
        lanes, handle = _native.prepare(
            self.nodes, tuple(("free", "stop", "fixed").index(k) for k in self.kinds),
            self.rows, a.tolist(), (self.mu, self.tolerance, self.iterations),
            backend, budget, scale_mu)
        return Prepared(self, self._result(lanes, p.ndim, self.outputs, a.dtype), handle)

    def prepare(self, p):
        """Solve once and retain the state for repeated fixed-mu products."""
        return self._prepare(p)

    def _result(self, lanes, ndim, width, dtype):
        values = np.full((len(lanes), width),
                         np.nan, dtype=dtype)
        statuses, diagnostics, budgets = [], [], []
        for i, (status, y, info, flag) in enumerate(lanes):
            if y:
                if any(not np.isfinite(t) or abs(t) > float(np.finfo(dtype).max) for t in y):
                    status, flag = "Range", "Unverified"
                else:
                    values[i] = y
            statuses.append(status)
            diagnostics.append(info)
            budgets.append(flag)
        return Result(values if ndim == 2 else values[0].copy(),
                      tuple(statuses), tuple(diagnostics), tuple(budgets))

    def solve(self, p, *, budget=None):
        """Solve at fixed mu and optionally audit the time gap in seconds."""
        return self._prepare(p, budget).result

    def solve_budget(self, p, *, target):
        """Choose mu per lane and audit a target time gap in seconds.

        Check budget for certification independently of solver status. PrecisionLimit
        retains a finite profile but cannot supply derivatives. For fixed-mu products
        use a Problem with the lane's reported mu_used.
        """
        return self._prepare(p, target, scale_mu=True).result

    def jvp(self, p, direction):
        return self.prepare(p).jvp(direction)

    def vjp(self, p, loss):
        return self.prepare(p).vjp(loss)

@dataclass(frozen=True)
class Prepared:
    """Owned forward result and reusable first-order products."""
    spec: Problem
    result: Result
    _handle: object

    def _product(self, mode, arg):
        spec = self.spec
        v = spec._array(arg, spec.inputs if mode == 1 else spec.outputs, self.result.values.dtype)
        if arg.ndim != self.result.values.ndim or len(v) != len(self.result.status):
            raise ValueError("batch mismatch")
        lanes = self._handle.product(mode, v.tolist())
        return spec._result(lanes, arg.ndim, spec.outputs if mode == 1 else spec.inputs, v.dtype)

    def jvp(self, direction):
        return self._product(1, direction)

    def vjp(self, loss):
        return self._product(2, loss)

constraints = importlib.import_module(".constraints", __name__)
PackedConstraints = constraints.PackedConstraints
pack_constraints = constraints.pack_constraints

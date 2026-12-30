from functools import lru_cache
import torch
from . import _native
from .jerk import _CPU, _FP64, _NO_AD, _array_like, _fp64


def guard(value, *, static=False):
    ft = torch._C._functorch
    while ft.is_functorch_wrapped_tensor(value):
        if value.requires_grad or ft.is_gradtrackingtensor(value):
            raise ValueError(_NO_AD)
        value = ft.get_unwrapped(value)
    if (
        value.requires_grad
        or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
    ):
        raise ValueError(_NO_AD)
    if not static and value.dtype != torch.float64:
        raise ValueError(_FP64)


@lru_cache(maxsize=64)
def _grid(points, device, dtype):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up jerk CUDA before capture")
    return torch.tensor(points, dtype=dtype, device=device)


@lru_cache(maxsize=64)
def _layout(spec, device):
    from . import has_cuda

    if torch.cuda.is_current_stream_capturing() or not has_cuda():
        raise RuntimeError("warm up jerk CUDA before capture")
    return _grid(spec.gridpoints, device, torch.float64), torch.tensor(
        spec.fixed, dtype=torch.int32, device=device
    )


def _retain(*items):
    from . import _cuda

    stream = torch.cuda.current_stream()
    for item in items:
        item.record_stream(stream)
    capture = _native.cuda_capture_info()
    if capture is not None:
        graph = _cuda._active_graphs.get(capture)
        for item in items:
            if graph is None:
                _cuda._unmanaged_layouts[item.data_ptr()] = item
            else:
                graph.retain_object(item, synchronize_before_release=True)


def _path_grid(points, device, dtype):
    with torch.cuda.device(device):
        grid = _grid(points, device, dtype)
        _retain(grid)
        return grid


def _launch(spec, mode, seed, *saved):
    if spec.auto and mode != 4:
        raise ValueError(_NO_AD)
    with torch.cuda.device(seed.device):
        seed = seed.detach().contiguous().reshape(-1, seed.shape[-1])
        b = len(seed)

        def empty(w, dtype=torch.float64):
            return torch.empty((b, w), device=seed.device, dtype=dtype)

        y = empty(spec.p if mode == 2 else spec.y, seed.dtype)
        scratch = empty(14 * spec.n + 2 * spec.p)
        code = empty(1, torch.int32)
        if mode in (1, 2):
            args = [seed, *saved, y, code, empty(1), scratch]
        else:
            grid, fixed = _layout(spec, seed.device)
            _retain(grid, fixed)
            state = empty(spec.p + 7 * spec.n + 1)
            diag = empty(spec.diagnostics_width)
            args = [seed, grid, fixed, y, state, code, diag, scratch]
        _native.jerk_cuda_launch(
            (mode, b, spec.n),
            spec.settings,
            seed.dtype == torch.float32,
            args,
            spec.flags,
        )
        if mode in (1, 2):
            if torch.cuda.is_current_stream_capturing():
                return torch.where(code == 0, y, torch.nan)
            if code.any().item():
                raise ValueError("invalid jerk product or unavailable sensitivities")
            return y
        return y, state, code, diag


def _product(ctx, seed, mode):
    if ctx.spec.auto:
        raise ValueError(_NO_AD)
    if ctx.spec.flags:
        _fp64(seed)
    ad = torch.autograd.forward_ad
    probe = getattr(ctx, "dual_probe", None)
    if (
        mode == 2
        and (
            torch.is_grad_enabled()
            or ad.unpack_dual(seed).tangent is not None
            or (probe is not None and ad.unpack_dual(probe).tangent is not None)
        )
        or (mode == 1 and seed.requires_grad and ctx.spec.model != "D")
    ):
        raise NotImplementedError("jerk supports first-order differentiation only")
    if ctx.spec.backend == "cuda":
        return _launch(ctx.spec, mode, seed, *ctx.saved_tensors[-2:])
    out = ctx.batch.product(
        "jvp" if mode == 1 else "vjp", seed.detach().double().numpy()
    )
    result = torch.from_numpy(out).to(seed.dtype)
    if not result.isfinite().all():
        raise ValueError("jerk product overflow")
    return result


class _FirstOrder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, result, primal, tangent):
        return result.detach()

    @staticmethod
    def backward(ctx, grad):
        raise NotImplementedError("jerk supports first-order differentiation only")


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(params, spec):
        if params.is_cuda:
            return _launch(spec, spec.mode, params)
        batch = _CPU(spec, params.detach().double().numpy())
        y = torch.from_numpy(batch.y).to(params.dtype)
        state = torch.empty(0, device="cpu")
        state.batch = batch
        return (
            y,
            state,
            torch.from_numpy(batch.status[:, None]),
            torch.from_numpy(batch.diag),
        )

    @staticmethod
    def setup_context(ctx, inputs, outputs):
        ctx.spec = inputs[1]
        _, state, status, diag = outputs
        if ctx.spec.backend == "cpu":
            ctx.batch = state.batch
        ctx.mark_non_differentiable(state, status, diag)
        ctx.save_for_backward(state, status)
        ctx.save_for_forward(inputs[0], state, status)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, w, *unused):
        return _product(ctx, w, 2), None

    @staticmethod
    def jvp(ctx, v, unused):
        zero = torch.zeros((), dtype=torch.float64, device="cpu")
        ctx.dual_probe = torch.autograd.forward_ad.make_dual(zero, zero)
        primal = ctx.saved_tensors[0]
        result = _product(ctx, v, 1)
        if torch.is_grad_enabled() and (primal.requires_grad or v.requires_grad):
            result = _FirstOrder.apply(result, primal, v)
        return result, None, None, None

    @staticmethod
    def vmap(info, dims, params, spec):
        if spec.auto:
            guard(params)
        p = params.movedim(dims[0], 0)
        values = _Solve.apply(p.reshape(-1, spec.p), spec)
        return tuple(
            a.reshape(info.batch_size, -1, a.shape[-1]) if a.numel() else a
            for a in values
        ), (0, 0 if p.is_cuda else None, 0, 0)


def apply(spec, params):
    spec._guard_auto_options()
    if spec.flags:
        _fp64(params)
    if spec.auto:
        guard(params)
    if params.device.type != spec.backend or params.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("expected matching device and float32 or float64")
    shape = params.shape[:-1]
    y, _, status, diag = _Solve.apply(params.reshape(-1, spec.p), spec)
    return (
        y.reshape(*shape, spec.y),
        status.reshape(shape),
        diag.reshape(*shape, spec.diagnostics_width),
    )


class Products:
    def __init__(self, spec, params):
        self.spec = spec
        self.params = torch.tensor(
            params, device=spec.backend, requires_grad=not spec.auto
        )
        self.values, status, diag = apply(spec, self.params)
        self.y, self.status, self.diag = (
            a.detach().cpu().numpy() for a in (self.values, status, diag)
        )

    def product(self, mode, seed):
        if self.spec.auto:
            raise ValueError(_NO_AD)
        if self.spec.flags:
            _fp64(seed)
            w = _array_like(self.params, seed)
        else:
            w = torch.as_tensor(seed, device=self.params.device)
        if mode == "vjp":
            out = torch.autograd.grad(self.values, self.params, w, retain_graph=True)[0]
        else:
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(self.params, w)
                out = torch.autograd.forward_ad.unpack_dual(
                    apply(self.spec, dual)[0]
                ).tangent
        return out.detach().cpu().numpy()

"""Run with both optional extras installed."""

import numpy as np
import torch
import jax
import jax.numpy as jnp
from chronopath import Problem
from chronopath.torch import solve as torch_solve
from chronopath.jax import solve as jax_solve

jax.config.update("jax_enable_x64", True)
spec = Problem((0.0, 0.5, 1.0), ("stop", "free", "stop"), ((0, False), (1, False)))
p = np.array([1.0, 0.0, -1.0, 1.0] * 2)
tensor = torch.tensor(p, requires_grad=True)
torch_solve(spec, tensor)[-1].backward()
derivative = jax.jit(jax.grad(lambda a: jax_solve(spec, a)[-1]))(jnp.array(p))
np.testing.assert_array_equal(derivative, tensor.grad.numpy())
print("time gradient", derivative)

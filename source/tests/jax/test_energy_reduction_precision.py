# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy accumulation must retain small residuals between large atomic terms."""

from types import SimpleNamespace

import numpy as np
import pytest

from deepmd.dpmodel.output_def import FittingOutputDef, OutputVariableDef
from deepmd.jax.env import jax, jnp
from deepmd.jax.model.base_model import forward_common_atomic


@pytest.mark.parametrize("derivatives", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_energy_cancellation_and_loss_gradient(derivatives, precision):
    dtype = getattr(jnp, precision)
    coord = jnp.zeros((1, 3, 3), dtype=dtype).at[0, 1, 0].set(2)
    atype = jnp.zeros((1, 3), dtype=jnp.int32)
    nlist = jnp.full((1, 3, 1), -1, dtype=jnp.int32)
    definition = FittingOutputDef(
        [
            OutputVariableDef(
                "energy",
                [1],
                reducible=True,
                r_differentiable=derivatives,
                r_hessian=derivatives,
            )
        ]
    )

    def evaluate(theta):
        def atomic(cc, *args, **kwargs):
            middle = theta + dtype(0.5) * cc[:, 1, 0] ** 2
            energy = jnp.stack(
                [jnp.full_like(middle, -1e8), middle, jnp.full_like(middle, 1e8)],
                axis=1,
            )
            return {"energy": energy[..., None]}

        model = SimpleNamespace(
            global_ener_float_precision=np.float64,
            atomic_output_def=lambda: definition,
            atomic_model=SimpleNamespace(forward_common_atomic=atomic),
        )
        return forward_common_atomic(model, coord, atype, nlist)

    result = jax.jit(evaluate)(dtype(1))
    assert result["energy"].dtype == dtype
    assert result["energy_redu"].dtype == jnp.float64
    np.testing.assert_array_equal(result["energy_redu"], [[3.0]])
    gradient = jax.jit(
        jax.grad(lambda theta: evaluate(theta)["energy_redu"].sum() ** 2)
    )
    np.testing.assert_array_equal(gradient(dtype(1)), 6.0)
    if derivatives:
        expected_force = np.zeros((1, 3, 1, 3))
        expected_force[0, 1, 0, 0] = -2
        np.testing.assert_array_equal(result["energy_derv_r"], expected_force)
        expected_hessian = np.zeros((1, 1, 3, 3, 3, 3))
        expected_hessian[0, 0, 1, 0, 1, 0] = 1
        np.testing.assert_array_equal(result["energy_derv_r_derv_r"], expected_hessian)

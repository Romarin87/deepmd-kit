# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regressions for Hessian training at very small cutoff envelopes."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.attention import (
    segment_envelope_gated_softmax,
)
from deepmd.jax.env import jax, jnp


def scalar_attention(envelope, logit):
    return segment_envelope_gated_softmax(
        logit.reshape(1, 1, 1),
        envelope.reshape(1, 1),
        jnp.array([0]),
        1,
        jnp.zeros((1, 1), dtype=logit.dtype),
        1e-7,
    ).sum()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_tiny_envelope_mixed_third_derivative(dtype):
    """d/dlogit of the envelope Hessian approaches 2 exp(logit)/null_mass."""
    hessian = jax.grad(jax.grad(scalar_attention, 0), 0)
    mixed = jax.grad(hessian, 1)
    weights = jnp.array([1e-5, 1e-10, 1e-15, 1e-20, 1e-25, 1e-30], dtype=dtype)
    logit = dtype(0.3)
    expected = 2 * np.exp(float(logit)) / (np.log(2) + 1e-7)
    for fn in (hessian, mixed):
        actual = np.asarray(jax.jit(jax.vmap(fn, in_axes=(0, None)))(weights, logit))
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0)


def test_masked_and_empty_destinations_with_extreme_logits():
    logits = jnp.array([1000.0, -1000.0, 0.3, 1000.0], jnp.float32).reshape(-1, 1, 1)
    weights = jnp.array([1e-30, 1.0, 0.4, 1.0], jnp.float32)
    dst = jnp.array([1, 1, 0, 0])
    mask = jnp.array([1, 1, 1, 0])

    def evaluate(x):
        return segment_envelope_gated_softmax(
            x, weights, dst, 3, jnp.zeros((1, 1), jnp.float32), 1e-7, mask
        )

    actual = np.asarray(jax.jit(evaluate)(logits)).ravel()
    mass = float(weights[2]) ** 2 * np.exp(float(logits[2, 0, 0]))
    expected = [1.0, 0.0, mass / (mass + np.log(2) + 1e-7), 0.0]
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0)
    derivative = jax.jit(jax.jacfwd(evaluate))(logits)
    assert np.isfinite(derivative).all()


def test_forward_and_derivatives_match_physical_mass_formula():
    weights = jnp.array([0.2, 0.0, 0.8, 1e-8], jnp.float64)
    dst = jnp.array([1, 0, 1, 0])

    def tested(logits):
        return segment_envelope_gated_softmax(
            logits.reshape(-1, 1, 1), weights, dst, 3, jnp.zeros((1, 1)), 1e-7
        ).reshape(-1)

    def reference(logits):
        mass = weights**2 * jnp.exp(logits)
        denominator = jnp.zeros(3).at[dst].add(mass) + jnp.log(2.0) + 1e-7
        return mass / denominator[dst]

    logits = jnp.array([0.3, -0.5, 1.2, 0.8], jnp.float64)
    for _ in range(4):
        np.testing.assert_allclose(
            jax.jit(tested)(logits), jax.jit(reference)(logits), rtol=1e-10, atol=1e-12
        )
        tested, reference = jax.jacfwd(tested), jax.jacfwd(reference)

# SPDX-License-Identifier: LGPL-3.0-or-later
"""Envelope attention with finite higher derivatives near the cutoff."""

from typing import Any

from deepmd.jax.env import jax, jnp


def segment_envelope_gated_softmax(
    logits: Any,
    edge_env: Any,
    dst: Any,
    n_nodes: int,
    z_bias_raw: Any,
    eps: float,
    edge_mask: Any = None,
) -> Any:
    """Normalize physical edge masses without differentiating log envelopes.

    The ratio is invariant under a common scale for each destination. Its
    detached log scale controls exponent range, while the differentiable path
    evaluates the squared envelope directly. Float64 intermediates retain tiny
    masses from float32 envelopes and avoid overflow in their scale factors.
    The result retains the input logits' dtype.
    """
    n_edge, n_focus, n_head = logits.shape
    n_channel = n_focus * n_head
    values = logits.reshape(n_edge, n_channel).astype(jnp.float64)
    envelope = edge_env.reshape(n_edge).astype(jnp.float64)
    active = envelope > 0
    if edge_mask is not None:
        active = active & (edge_mask.reshape(n_edge) > 0)
    null_mass = (
        jax.nn.softplus(z_bias_raw.astype(jnp.float64)).reshape(1, n_channel) + eps
    )
    null_logit = jnp.log(null_mass)
    log_weight = 2 * jnp.log(jnp.where(active, envelope, 1.0))
    effective = jnp.where(active[:, None], values + log_weight[:, None], -jnp.inf)
    shift = jnp.broadcast_to(null_logit, (n_nodes, n_channel)).at[dst].max(effective)
    shift = jax.lax.stop_gradient(shift)
    exponent = jnp.where(active[:, None], 0.5 * (values - shift[dst]), 0.0)
    weighted = jnp.where(active, envelope, 0.0)[:, None] * jnp.exp(exponent)
    mass = weighted * weighted
    denominator = jnp.zeros_like(shift).at[dst].add(mass) + jnp.exp(null_logit - shift)
    return (mass / denominator[dst]).reshape(logits.shape).astype(logits.dtype)

"""Metropolis-adjusted discrete Langevin sampling on categorical PyTrees.

The proposal follows equations (2) and (3) of :cite:t:`zhang2022langevin` for variables
that are represented by one-hot vectors. :mod:`blackjax.mcmc.dmala` is the version for
binary variables.
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp

from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.mcmc import dmala
from blackjax.mcmc.dmala import DMALAInfo, DMALAState
from blackjax.mcmc.proposal import safe_energy_diff, static_binomial_sampling
from blackjax.types import Array, ArrayLikeTree, ArrayTree, Numeric, PRNGKey

__all__ = ["DMALAState", "DMALAInfo", "init", "build_kernel", "as_top_level_api"]


def init(
    position: ArrayLikeTree, logdensity_fn: Callable[[ArrayTree], Numeric]
) -> DMALAState:
    """Initialise a categorical chain, converting positions to floating-point arrays.

    Parameters
    ----------
    position
        PyTree of one-hot arrays. The last axis of each leaf runs over the categories,
        the other axes over the variables, so leaves may differ in their number of
        categories. Behaviour is undefined for vectors that are not one-hot.
    logdensity_fn
        Scalar differentiable extension of the target log probability to real inputs.
        Its values on one-hot positions define the target distribution.

    Returns
    -------
    state
        Position, log density and gradient cached for the first transition.
    """
    return dmala.init(position, logdensity_fn)


def _category_logits(
    position: ArrayTree, gradient: ArrayTree, step_size: Numeric
) -> ArrayTree:
    """Logits of the proposal, one categorical distribution per variable.

    Two different one-hot vectors are at squared distance 2, so the term
    ``-|y - x|^2 / (2 * alpha)`` of the paper is ``-1 / alpha`` for every category but
    the current one. The term ``-gradient @ x / 2`` is the same for all categories and
    drops out of the softmax.
    """
    return jax.tree.map(
        lambda x, g: 0.5 * g - (1 - x) / jnp.asarray(step_size, dtype=x.dtype),
        position,
        gradient,
    )


def _proposal_logprob(
    source: DMALAState, destination: DMALAState, step_size: Numeric
) -> Array:
    logits = _category_logits(source.position, source.logdensity_grad, step_size)
    terms = jax.tree.map(
        lambda y, logit: jnp.sum(
            jnp.where(y > 0, jax.nn.log_softmax(logit, axis=-1), 0)
        ),
        destination.position,
        logits,
    )
    return jax.tree.reduce(operator.add, terms)


def build_kernel() -> Callable:
    """Build a Metropolis-adjusted categorical Langevin transition.

    Returns
    -------
    kernel
        Callable taking a random key, state, log-density extension and positive finite
        scalar step size, and returning a state and ``DMALAInfo``.
    """

    def kernel(
        rng_key: PRNGKey,
        state: DMALAState,
        logdensity_fn: Callable[[ArrayTree], Numeric],
        step_size: Numeric,
    ) -> tuple[DMALAState, DMALAInfo]:
        proposal_key, accept_key = jax.random.split(rng_key)
        leaves, treedef = jax.tree.flatten(
            _category_logits(state.position, state.logdensity_grad, step_size)
        )
        keys = jax.random.split(proposal_key, len(leaves))
        proposed_position = jax.tree.unflatten(
            treedef,
            [
                jax.nn.one_hot(
                    jax.random.categorical(key, logits, axis=-1),
                    logits.shape[-1],
                    dtype=logits.dtype,
                )
                for key, logits in zip(keys, leaves)
            ],
        )
        proposed_state = init(proposed_position, logdensity_fn)
        log_forward = _proposal_logprob(state, proposed_state, step_size)
        log_reverse = _proposal_logprob(proposed_state, state, step_size)
        log_accept = safe_energy_diff(
            proposed_state.logdensity + log_reverse, state.logdensity + log_forward
        )
        new_state, (accepted, probability, _) = static_binomial_sampling(
            accept_key, log_accept, state, proposed_state
        )
        return new_state, DMALAInfo(probability, accepted, proposed_state)

    return kernel


def as_top_level_api(
    logdensity_fn: Callable[[ArrayTree], Numeric], step_size: Numeric
) -> SamplingAlgorithm:
    """Construct the categorical discrete Metropolis-adjusted Langevin algorithm.

    Positions are PyTrees of one-hot arrays whose last axis runs over the categories.
    Every variable can change its category in a single transition. The gradient of the
    log-density extension guides the proposal; the Metropolis correction uses its values
    on one-hot positions. The extension need not be normalised.

    Examples
    --------

    .. code::

        sampler = blackjax.categorical_dmala(logdensity_fn, step_size=1.0)
        state = sampler.init(jax.nn.one_hot(categories, num_categories))
        new_state, info = sampler.step(rng_key, state)
        new_categories = new_state.position.argmax(axis=-1)

    Parameters
    ----------
    logdensity_fn
        Differentiable scalar extension of the target log probability.
    step_size
        Positive finite scalar alpha in the paper's proposal: for a variable at category
        j, category k has logit ``gradient[k] / 2 - (k != j) / alpha``.

    Returns
    -------
    algorithm
        ``SamplingAlgorithm`` with ``init`` and ``step`` functions. These are compatible
        with ``jax.jit`` and ``jax.vmap``.
    """
    return build_sampling_algorithm(
        build_kernel(), init, logdensity_fn, kernel_args=(step_size,)
    )

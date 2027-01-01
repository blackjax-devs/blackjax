from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random
from jax._src.flatten_util import ravel_pytree

from blackjax import SamplingAlgorithm, smc
from blackjax.smc.base import SMCInfo, update_and_take_last
from blackjax.smc.from_mcmc import build_kernel as smc_from_mcmc
from blackjax.smc.from_mcmc import unshared_parameters_and_step_fn
from blackjax.smc.inner_kernel_tuning import StateWithParameterOverride
from blackjax.smc.resampling import stratified
from blackjax.types import Array, ArrayLikeTree, ArrayTree, PRNGKey
from blackjax.util import generate_gaussian_noise


class SMCInfoWithParameterDistribution(NamedTuple):
    """Stores both the sampling status and also a dictionary
    with parameter names as keys and ``(n_particles, *)`` arrays as values.
    The latter represents a parameter per chain for the next mutation step.
    """

    smc_info: SMCInfo
    parameter_override: dict[str, ArrayTree]


def esjd(m):
    """Implements ESJD (expected squared jumping distance): the squared norm
    ``d' M d`` of a jump ``d``, times its acceptance probability.

    ``M`` is a symmetric positive definite matrix, for example the inverse mass
    matrix of Hamiltonian Monte Carlo.
    """

    def measure(previous_position, next_position, acceptance_probability):
        difference = ravel_pytree(previous_position)[0] - ravel_pytree(next_position)[0]
        return acceptance_probability * (difference @ m @ difference)

    return jax.vmap(measure)


def update_parameter_distribution(
    key: PRNGKey,
    previous_param_samples: ArrayLikeTree,
    previous_particles: ArrayLikeTree,
    latest_particles: ArrayLikeTree,
    measure_of_chain_mixing: Callable,
    alpha: float,
    sigma_parameters: ArrayLikeTree,
    acceptance_probability: Array,
):
    """Given an existing parameter distribution that was used to mutate previous_particles
    into latest_particles, updates that parameter distribution by resampling from previous_param_samples and then
    adding noise to each resampled value. The weights used are a linear function of the measure of chain mixing.
    Only works with float parameters, not integers.
    See Equation 4 in https://arxiv.org/pdf/1005.1193.pdf

    Parameters
    ----------
    previous_param_samples:
        samples of the parameters of SMC inner MCMC chains. To be updated.
    previous_particles:
        particles from which the kernel step started
    latest_particles:
        particles after the step was performed
    measure_of_chain_mixing: Callable
        a callable that can compute a performance measure per chain
    alpha:
        a scalar to add to the weighting. See paper for details
    sigma_parameters:
        scale of the noise added to each parameter, in the structure of
        previous_param_samples: a scalar, an array with the shape of the parameter,
        a flat vector with one scale per element, or a square matrix that multiplies
        the flattened noise of all chains.
        With one scale per chain, the scale belongs to the chain after the resampling.
    acceptance_probability:
        the energy difference for each of the chains when taking a step from previous_particles
        into latest_particles.
    """
    noise_key, resampling_key = jax.random.split(key, 2)

    chain_mixing_measurement = measure_of_chain_mixing(
        previous_particles, latest_particles, acceptance_probability
    )
    weights = alpha + chain_mixing_measurement
    # With alpha = 0 and no chain that moved, the weights are 0 / 0. Equal weights
    # are the limit for a small alpha.
    weights = jnp.where(jnp.all(weights == 0), 1.0, weights)
    weights = weights / jnp.sum(weights)
    resampling_idx = stratified(resampling_key, weights, len(chain_mixing_measurement))
    resampled_params = jax.tree.map(
        lambda x: jnp.asarray(x)[resampling_idx], previous_param_samples
    )

    # One key per parameter, so that parameters of the same shape are not
    # perturbed by the same draw.
    leaves = jax.tree.leaves(previous_param_samples)
    noise_keys = jax.tree.unflatten(
        jax.tree.structure(previous_param_samples),
        jax.random.split(noise_key, len(leaves)),
    )

    def generate_noise(x, sigma, key):
        # A square sigma for all elements is a matrix to multiply the noise with. Any
        # other sigma with two or more dimensions holds one scale per element.
        if jnp.ndim(sigma) > 1 and jnp.shape(sigma) != (x.size, x.size):
            sigma = jnp.broadcast_to(sigma, x.shape).ravel()
        return generate_gaussian_noise(key, x.astype("float32"), sigma=sigma)

    noises = jax.tree.map(
        generate_noise,
        resampled_params,
        sigma_parameters,
        noise_keys,
    )
    new_samples = jax.tree.map(lambda x, y: x + y, noises, resampled_params)
    return new_samples, chain_mixing_measurement


def default_measure_factory(state):
    inverse_mass_matrix = state.parameter_override["inverse_mass_matrix"]
    if not (len(inverse_mass_matrix.shape) == 3 and inverse_mass_matrix.shape[0] == 1):
        raise ValueError("ESJD only works if chains share the inverse_mass_matrix.")

    return esjd(inverse_mass_matrix[0])


def build_pretune(
    mcmc_init_fn: Callable,
    mcmc_step_fn: Callable,
    alpha: float,
    sigma_parameters: ArrayLikeTree,
    n_particles: int,
    performance_of_chain_measure_factory: Callable = default_measure_factory,
    natural_parameters: list[str] | None = None,
    positive_parameters: list[str] | None = None,
    batch_size: int = 0,
):
    """Implements Buchholz et al https://arxiv.org/pdf/1808.07730 pretuning procedure.
    The goal is to maintain a probability distribution of parameters, in order
    to assign different values to each inner MCMC chain.
    To have performant parameters for the distribution at step t, it takes a single step, measures
    the chain mixing, and reweights the probability distribution of parameters accordingly.
    Note that although similar, this strategy is different than inner_kernel_tuning. The latter updates
    the parameters based on the particles and transition information after the SMC step is executed. This
    implementation runs a single MCMC step which gets discarded, to then proceed with the SMC step execution.

    ``batch_size > 0`` runs that step over the particles in sequential batches
    of that size (``jax.lax.map``) instead of one ``jax.vmap``, to bound memory.
    """
    if natural_parameters is None:
        round_to_integer_fn = lambda x: x
    else:

        def round_to_integer_fn(x):
            for k in natural_parameters:
                x[k] = jax.tree.map(
                    lambda a: jnp.maximum(jnp.abs(jnp.round(a)).astype(int), 1),
                    x[k],
                )
            return x

    if positive_parameters is None:
        make_positive_fn = lambda x: x
    else:

        def make_positive_fn(x):
            for k in positive_parameters:
                x[k] = jax.tree.map(jnp.abs, x[k])
            return x

    def pretune(key, state, logposterior):
        step_key, update_key = jax.random.split(key)
        unshared_mcmc_parameters, shared_mcmc_step_fn = unshared_parameters_and_step_fn(
            state.parameter_override, mcmc_step_fn
        )

        one_step_fn, _ = update_and_take_last(
            mcmc_init_fn,
            logposterior,
            shared_mcmc_step_fn,
            1,
            n_particles,
            batch_size,
        )

        new_state, info = one_step_fn(
            jax.random.split(step_key, n_particles),
            state.sampler_state.particles,
            unshared_mcmc_parameters,
        )

        performance_of_chain_measure = performance_of_chain_measure_factory(state)

        (
            new_parameter_distribution,
            chain_mixing_measurement,
        ) = update_parameter_distribution(
            update_key,
            previous_param_samples={
                key: state.parameter_override[key] for key in sigma_parameters
            },
            previous_particles=state.sampler_state.particles,
            latest_particles=new_state,
            measure_of_chain_mixing=performance_of_chain_measure,
            alpha=alpha,
            sigma_parameters=sigma_parameters,
            acceptance_probability=info.acceptance_rate,
        )

        return (
            make_positive_fn(round_to_integer_fn(new_parameter_distribution)),
            chain_mixing_measurement,
        )

    def pretune_and_update(key, state: StateWithParameterOverride, logposterior):
        """
        Updates the parameters that need to be pretuned and returns the rest.
        """
        new_parameter_distribution, _ = pretune(key, state, logposterior)
        return state.parameter_override | new_parameter_distribution

    return pretune_and_update


def build_kernel(
    smc_algorithm,
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    mcmc_step_fn: Callable,
    mcmc_init_fn: Callable,
    resampling_fn: Callable,
    pretune_fn: Callable,
    num_mcmc_steps: int = 10,
    update_strategy=update_and_take_last,
    batch_size: int = 0,
    **extra_parameters,
) -> Callable:
    """In the context of an SMC sampler (whose step_fn returning state has a .particles attribute), there's an inner
    MCMC that is used to perturbate/update each of the particles. This adaptation tunes some parameter of that MCMC,
    based on particles. The parameter type must be a valid JAX type.

    Parameters
    ----------
    smc_algorithm
        Either blackjax.adaptive_tempered_smc or blackjax.tempered_smc (or any other implementation of
        a sampling algorithm that returns an SMCState and SMCInfo pair).
    logprior_fn
        A function that computes the log density of the prior distribution
    loglikelihood_fn
        A function that returns the probability at a given position.
    mcmc_step_fn:
        The transition kernel, should take as parameters the dictionary output of mcmc_parameter_update_fn.
        ``mcmc_step_fn(rng_key, state, tempered_logposterior_fn, **mcmc_parameter_update_fn())``
    mcmc_init_fn
        A callable that initializes the inner kernel
    pretune_fn
        A callable that can update the probability distribution of parameters.
    batch_size
        Number of particles processed per sequential batch when batch_size > 0.
    extra_parameters
        Parameters to be used for the creation of the smc_algorithm.

    Returns
    -------
    A ``kernel(rng_key, state, **extra_step_parameters) -> (StateWithParameterOverride, SMCInfo)`` function.
    """
    delegate = smc_from_mcmc(
        mcmc_step_fn,
        mcmc_init_fn,
        resampling_fn,
        update_strategy,
        batch_size=batch_size,
    )

    def pretuned_step(
        rng_key: PRNGKey,
        state,
        num_mcmc_steps: int,
        mcmc_parameters: dict,
        logposterior_fn: Callable,
        log_weights_fn: Callable,
    ) -> tuple[smc.base.SMCState, SMCInfoWithParameterDistribution]:
        """Wraps the output of smc.from_mcmc.build_kernel into a pretuning + step method.
        This one should be a subtype of the former, in the sense that a usage of the former
        can be replaced with an instance of this one.
        """

        pretune_key, step_key = jax.random.split(rng_key, 2)
        pretuned_parameters = pretune_fn(
            pretune_key,
            StateWithParameterOverride(state, mcmc_parameters),
            logposterior_fn,
        )
        state, info = delegate(
            step_key,
            state,
            num_mcmc_steps,
            pretuned_parameters,
            logposterior_fn,
            log_weights_fn,
        )
        return state, SMCInfoWithParameterDistribution(info, pretuned_parameters)

    def kernel(
        rng_key: PRNGKey, state: StateWithParameterOverride, **extra_step_parameters
    ) -> tuple[StateWithParameterOverride, SMCInfo]:
        extra_parameters["update_particles_fn"] = pretuned_step
        step_fn = smc_algorithm(
            logprior_fn=logprior_fn,
            loglikelihood_fn=loglikelihood_fn,
            mcmc_step_fn=mcmc_step_fn,
            mcmc_init_fn=mcmc_init_fn,
            mcmc_parameters=state.parameter_override,
            resampling_fn=resampling_fn,
            num_mcmc_steps=num_mcmc_steps,
            batch_size=batch_size,
            **extra_parameters,
        ).step
        new_state, info = step_fn(rng_key, state.sampler_state, **extra_step_parameters)
        return (
            StateWithParameterOverride(new_state, info.parameter_override),
            info.smc_info,
        )

    return kernel


def init(alg_init_fn, position, initial_parameter_value):
    """Initialize a pretuning SMC state.

    Parameters
    ----------
    alg_init_fn
        The ``init`` function of the underlying SMC algorithm.
    position
        Initial particle positions (PyTree).
    initial_parameter_value
        Initial dict of MCMC parameters assigned to each chain.

    Returns
    -------
    A StateWithParameterOverride wrapping the SMC state and the initial
    parameter distribution.
    """
    return StateWithParameterOverride(alg_init_fn(position), initial_parameter_value)


def as_top_level_api(
    smc_algorithm,
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    mcmc_step_fn: Callable,
    mcmc_init_fn: Callable,
    resampling_fn: Callable,
    num_mcmc_steps: int,
    initial_parameter_value: ArrayLikeTree,
    pretune_fn: Callable,
    **extra_parameters,
):
    """In the context of an SMC sampler (whose step_fn returning state has a .particles attribute), there's an inner
    MCMC that is used to perturbate/update each of the particles. This adaptation tunes some parameter of that MCMC,
    based on particles. The parameter type must be a valid JAX type.

    Parameters
    ----------
    smc_algorithm
        Either ``blackjax.adaptive_tempered_smc`` or ``blackjax.tempered_smc``
        (or any implementation returning an SMCState/SMCInfo pair).
    logprior_fn
        A function that computes the log density of the prior distribution.
    loglikelihood_fn
        A function that returns the log-likelihood at a given position.
    mcmc_step_fn
        The transition kernel; takes parameters from ``mcmc_parameter_update_fn``.
        Signature: ``mcmc_step_fn(rng_key, state, tempered_logposterior_fn, **params)``.
    mcmc_init_fn
        A callable that initializes the inner MCMC kernel.
    resampling_fn
        Resampling function (from ``blackjax.smc.resampling``).
    num_mcmc_steps
        Number of MCMC steps per SMC iteration.
    initial_parameter_value
        Initial dict of MCMC parameters assigned to each chain.
    pretune_fn
        A callable that updates the probability distribution of parameters.
    extra_parameters
        Additional keyword arguments forwarded to the smc_algorithm.

    Returns
    -------
    A ``SamplingAlgorithm`` with ``init`` and ``step`` methods.
    """

    kernel = build_kernel(
        smc_algorithm,
        logprior_fn,
        loglikelihood_fn,
        mcmc_step_fn,
        mcmc_init_fn,
        resampling_fn,
        pretune_fn,
        num_mcmc_steps,
        **extra_parameters,
    )

    def init_fn(position, rng_key=None):
        del rng_key
        return init(smc_algorithm.init, position, initial_parameter_value)

    def step_fn(
        rng_key: PRNGKey, state, **extra_step_parameters
    ) -> tuple[StateWithParameterOverride, SMCInfo]:
        return kernel(rng_key, state, **extra_step_parameters)

    return SamplingAlgorithm(init_fn, step_fn)

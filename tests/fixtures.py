# Copyright 2020- The Blackjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared test utilities for BlackJAX tests."""

import datetime

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import norm


from jax.scipy.stats import multivariate_normal

import blackjax


class BlackJAXTest(chex.TestCase):
    """Base test case with date-based PRNG key management.

    Provides a fresh ``self.key`` for each test method, seeded from today's
    date so results are deterministic within a day and rotate automatically.

    Use ``self.next_key()`` to obtain a fresh subkey for each independent
    random operation — this advances ``self.key`` so no two calls share the
    same underlying key.

    Example
    -------

    .. code::

        class MyTest(BlackJAXTest):
            def test_something(self):
                state = init(self.next_key())
                new_state, info = kernel(self.next_key(), state, ...)
    """

    def setUp(self):
        super().setUp()
        seed = int(datetime.date.today().strftime("%Y%m%d"))
        self.key = jax.random.key(seed)

    def next_key(self):
        """Advance the key state and return a fresh subkey.

        Each call produces an independent subkey and mutates ``self.key`` so
        that successive calls yield different keys.
        """
        self.key, subkey = jax.random.split(self.key)
        return subkey


def std_normal_logdensity(x, scale=1.0):
    """Log density (unnormalised) of a zero-mean Gaussian.

    Default ``scale=1.0`` gives the standard isotropic normal — preserves the
    original signature for callers passing no ``scale``.  Supply a scalar to
    scale uniformly across all dimensions, or an array of shape matching
    ``ravel_pytree(x)[0].shape`` for an anisotropic per-element scale (i.e.
    the per-dim standard deviation of the target).

    The normalisation constants (``-d/2 * log(2*pi)`` and ``-sum log scale``)
    are dropped since they don't affect HMC sampling.

    Works with both array and PyTree positions.
    """
    if jnp.ndim(scale) == 0:
        leaves = jax.tree.leaves(x)
        return -0.5 / (scale**2) * sum(jnp.sum(leaf**2) for leaf in leaves)
    flat_x, _ = ravel_pytree(x)
    return -0.5 * jnp.sum((flat_x / scale) ** 2)


def neal_funnel_logdensity(x):
    """Neal's funnel (unnormalised): the canonical stress test for
    per-location step-size adaptation.

    ``x[0]`` is the "neck" variable ``y ~ N(0, 3**2)``; ``x[1:]`` are
    ``N(0, exp(y))`` i.i.d. given ``y``. A single global step size cannot
    work well here: the conditional scale of ``x[1:]`` ranges over
    ``exp(y / 2)`` as ``y`` sweeps its prior, from tiny near the neck
    (``y`` very negative) to huge in the mouth (``y`` very positive).

    Works with any array position of length >= 2 (one neck coordinate plus
    at least one funnel coordinate).
    """
    y = x[0]
    v = x[1:]
    logdensity_y = -0.5 * (y / 3.0) ** 2
    logdensity_v = -0.5 * jnp.exp(-y) * jnp.sum(v**2) - 0.5 * v.shape[0] * y
    return logdensity_y + logdensity_v


def smooth_skewed_logdensity(x):
    """A smooth, gradient-friendly asymmetric target: ``y = log(u)`` for
    ``u ~ Exponential(1)``, i.e. ``-y ~ Gumbel(0, 1)``.

    Unnormalised log density ``y - exp(y)``, defined and differentiable on
    all of ``R`` (gradient ``1 - exp(y)``, never zero/degenerate). A
    symmetric Gaussian target cannot detect a reversed-direction/sign bug in
    a leapfrog+flip or a forward-vs-reverse rollout, but an asymmetric one
    can (mirrors ``test_slice.py::test_multivariate_skewed_exponential``'s
    rationale) -- **without** the raw ``jnp.where(x > 0, ..., -inf)``
    representation of ``Exponential`` directly, whose *zero* gradient
    outside the support lets a leapfrog trajectory that crosses the
    boundary drift forever under a purely linear potential (no restoring
    force once ``logdensity_grad`` clamps to 0) -- pathologically
    degenerate for a gradient-based (HMC-family) sampler, even though it is
    perfectly fine for a density-evaluation-only sampler like slice
    sampling.

    Closed-form moments (per-coordinate, i.i.d.): mean ``-gamma`` (negative
    Euler-Mascheroni, approx -0.5772), variance ``pi**2 / 6`` (approx
    1.6449), skewness approx -1.1395 (left-skewed).
    """
    return jnp.sum(x - jnp.exp(x))


def gaussian_latent_model(y):
    """Latent Gaussian model whose Laplace approximation is exact.

    With ``sigma = exp(log_sigma)``, ``theta_i ~ N(0, sigma**2)`` and
    ``y_i ~ N(theta_i, 1)``. Given ``log_sigma``, ``theta`` has posterior mode
    ``s * y`` and variance ``s``, where ``s = sigma**2 / (sigma**2 + 1)``.

    Returns ``log_joint(theta, log_sigma)`` and the exact
    ``log_marginal(log_sigma)``, the log density of ``y``.
    """

    def log_joint(theta, log_sigma):
        log_prior_theta = norm.logpdf(theta, 0.0, jnp.exp(log_sigma)).sum()
        return log_prior_theta + norm.logpdf(y, theta, 1.0).sum()

    def log_marginal(log_sigma):
        scale = jnp.sqrt(jnp.exp(2.0 * log_sigma) + 1.0)
        return norm.logpdf(y, 0.0, scale).sum()

    return log_joint, log_marginal


def assert_grand_mean_within_robust_tolerance(
    samples: np.ndarray,
    expected_mean: float = 0.0,
    atol_floor: float = 1.0,
    k_sigma: float = 5.0,
):
    """Multi-chain robust grand-mean assertion for difficult hierarchical targets.

    Replaces the single-chain ESS-gated assertion (3rd MC-tolerance escape, issue #970;
    lineage #957 → #959 → #971 skip): single-chain AR-ESS both over-estimates ESS on
    poorly-mixing targets (~7× on the funnel) and the ``ess_min`` floor was a
    per-realization lottery — 6–17% of legitimate chains failed the gate not because the
    sampler was biased but because their individual ESS draw fell below the floor.

    Design rationale
    ----------------
    - **LOCATION = plain grand mean** over all K chains: trapped chains' rare deep
      excursions are physically real target visits that balance the finite-N bias, so
      median/robust location is deliberately NOT used — it centers on the biased bulk
      (+0.2 measured skew-bias on the funnel).

    - **SCALE = MAD of K chain-means** (breakdown point ~50%): a single stuck chain
      cannot inflate the threshold and hide a real bias.  A std/MCSE-based scale loses
      up to half its detection power to exactly that trap-inflation mechanism.
      The Gaussian consistency constant 1.4826 converts MAD to an asymptotically
      unbiased standard-deviation estimate.

    - **FLOOR = ``atol_floor``**: same-start chains share a common finite-N bias that
      any cross-chain dispersion is structurally blind to, and a collapsible robust scale
      can fall below it (measured false-fail without the floor). The asserted claim is
      therefore "no GROSS systematic bias" (≥ ``atol_floor``), not exact unbiased
      recovery.

    - **K ≈ 24 recommended**: large K shrinks one trapped chain's leverage on the grand
      mean below the floor (power) and concentrates the null grand mean well inside it
      (null-escape rate ≲ 1e-3 by bootstrap).

    Parameters
    ----------
    samples : np.ndarray
        Array of shape ``(K, T)`` — K independent post-burn chains' samples.
    expected_mean : float
        Target mean. Default 0.0.
    atol_floor : float
        Minimum threshold (absolute tolerance floor). Guards against a collapsing robust
        scale when all K chains happen to agree closely. Default 1.0.
    k_sigma : float
        Multiplier on the robust SE for the upper threshold. Default 5.0.

    Raises
    ------
    AssertionError
        If ``|grand_mean - expected_mean| >= max(atol_floor, k_sigma * robust_se)``.
    """
    chain_means = np.asarray(samples).mean(axis=1)
    n_chains = chain_means.shape[0]
    grand_mean = float(chain_means.mean())
    # 1.4826 = Gaussian consistency constant: 1.4826 * MAD estimates a std deviation.
    mad = float(np.median(np.abs(chain_means - np.median(chain_means))))
    robust_se = 1.4826 * mad / np.sqrt(n_chains)
    threshold = max(atol_floor, k_sigma * robust_se)
    assert abs(grand_mean - expected_mean) < threshold, (
        f"Grand mean {grand_mean:.6f} is inconsistent with expected {expected_mean:.6f} "
        f"(difference {abs(grand_mean - expected_mean):.6f} >= threshold {threshold:.6f}). "
        f"atol_floor={atol_floor:.3f}, robust_se={robust_se:.6f}, n_chains={n_chains:d}."
    )


def fill_metric_buffers(state, draws, grads):
    """Load a whole window of draws and gradients into a metric-core state.

    Works for single-chain ``(n, d)`` and multi-chain ``(n_chains, n, d)``
    blocks, bypassing ``update()``. Rows past the buffer capacity are cut off
    and unused rows are zero.
    """
    capacity = state.draws_buffer.shape[-2]
    n_fill = min(draws.shape[-2], capacity)

    def pad(block):
        padding = [(0, 0)] * block.ndim
        padding[-2] = (0, capacity - n_fill)
        return jnp.pad(block[..., :n_fill, :], padding)

    return state._replace(
        draws_buffer=pad(draws),
        grads_buffer=pad(grads),
        buffer_idx=jnp.array(n_fill, dtype=jnp.int32),
    )


def run_metric_windows(core, n_dims, scenarios):
    """Drive a metric core through whole windows, scenario by scenario.

    ``scenarios`` maps a name to its ``(draws, grads)`` windows. Returns, per
    name, the state after each window's ``final()``, as host arrays that
    outlive ``jax.clear_caches()``. Compiling ``final()`` dominates the cost, so
    pass a core with a jitted ``final`` and all scenarios of one shape at once.
    """
    initial = core.init(n_dims)
    outcomes = {}
    for name, windows in scenarios.items():
        state = initial
        history = []
        for draws, grads in windows:
            state = core.final(fill_metric_buffers(state, draws, grads))
            history.append(jax.device_get(state))
        outcomes[name] = history
    return outcomes


def run_chain(algorithm, position, rng_key, num_steps):
    """Positions and infos of ``num_steps`` steps from ``position``."""

    def one_step(state, key):
        state, info = algorithm.step(key, state)
        return state, (state.position, info)

    keys = jax.random.split(rng_key, num_steps)
    return jax.lax.scan(one_step, algorithm.init(position), keys)[1]


def run_from_draws(algorithm, positions, rng_key, num_steps):
    """Run one chain per row of ``positions``, e.g. exact draws from the target.

    Returns the final positions and the mean acceptance rate of each chain. A
    kernel that leaves the target invariant returns draws from it again.
    """

    def one_chain(position, key):
        path, infos = run_chain(algorithm, position, key, num_steps)
        return path[-1], jnp.mean(infos.acceptance_rate)

    keys = jax.random.split(rng_key, positions.shape[0])
    return jax.vmap(one_chain)(positions, keys)


def funnel_draws(rng_key, num_draws):
    """Exact draws from ``neal_funnel_logdensity`` with two funnel coordinates."""
    z = jax.random.normal(rng_key, (num_draws, 3))
    neck = 3.0 * z[:, :1]
    return jnp.concatenate([neck, z[:, 1:] * jnp.exp(neck / 2)], axis=1)


def assert_funnel_draws_stay_exact(algorithm, rng_key, num_steps):
    """Exact draws from Neal's funnel are still exact after ``num_steps`` steps.

    ``algorithm`` targets ``neal_funnel_logdensity`` with one neck and two
    funnel coordinates. No single step size fits the funnel, so the tuning
    parameter of an adaptive kernel really varies with the state. Exact starts
    need no mixing: the check does not depend on how fast a chain leaves the
    neck, and it is made on whitened, i.e. standard normal, coordinates.
    """
    init_key, step_key = jax.random.split(rng_key)
    starts = funnel_draws(init_key, 1500)

    final, acceptance_rate = run_from_draws(algorithm, starts, step_key, num_steps)

    neck = final[:, :1]
    whitened = jnp.concatenate([neck / 3.0, final[:, 1:] * jnp.exp(-neck / 2)], axis=1)
    # Standard errors: 0.026 on a mean, at most 0.037 on a covariance entry.
    np.testing.assert_allclose(jnp.mean(whitened, axis=0), 0.0, atol=0.15)
    np.testing.assert_allclose(jnp.cov(whitened.T), jnp.eye(3), atol=0.2)
    # A chain that never moves is stationary too.
    assert float(jnp.mean(acceptance_rate)) > 0.05


def random_walk_step(rng_key, state, logdensity_fn, scale):
    """Gaussian random walk: a cheap mutation kernel for tests of SMC itself.

    Pair it with ``blackjax.additive_step_random_walk.init``.
    """
    return blackjax.additive_step_random_walk.build_kernel()(
        rng_key,
        state,
        logdensity_fn,
        lambda key, position: scale * jax.random.normal(key, position.shape),
    )


def run_smc_schedule(step, rng_key, initial_state, schedule):
    """Run ``step(rng_key, state, tempering_param)`` over a fixed schedule."""

    def body(state, inputs):
        i, tempering_param = inputs
        state, _ = step(jax.random.fold_in(rng_key, i), state, tempering_param)
        return state, None

    schedule = jnp.asarray(schedule)
    inputs = (jnp.arange(len(schedule)), schedule)
    return jax.lax.scan(body, initial_state, inputs)[0]


def run_adaptive_smc(step, rng_key, initial_state):
    """Run ``step(rng_key, state)`` until the tempering parameter reaches 1.

    Accepts a tempered SMC state, or one wrapped with a parameter override.
    Returns the final state and the accumulated log evidence.
    """

    def cond(carry):
        _, state, _ = carry
        return getattr(state, "sampler_state", state).tempering_param < 1

    def body(carry):
        i, state, log_evidence = carry
        state, info = step(jax.random.fold_in(rng_key, i), state)
        return i + 1, state, log_evidence + info.log_likelihood_increment

    return jax.lax.while_loop(cond, body, (0, initial_state, 0.0))[1:]


def normal_mean_model(rng_key, true_mean, true_cov, num_observations):
    """Posterior of a Gaussian mean, with a standard normal prior and known covariance.

    Returns the unnormalized log density, the exact posterior mean and the exact
    posterior covariance, given ``num_observations`` simulated observations.
    """
    observed = jax.random.multivariate_normal(
        rng_key, true_mean, true_cov, shape=(num_observations,)
    )
    prior_mean, prior_cov = jnp.zeros_like(true_cov[0]), jnp.eye(len(true_cov))
    precision = jnp.linalg.inv(true_cov)
    posterior_cov = jnp.linalg.inv(prior_cov + num_observations * precision)
    posterior_mean = posterior_cov @ precision @ observed.sum(0)

    def logdensity(x):
        logprior = multivariate_normal.logpdf(x, prior_mean, prior_cov)
        return logprior + multivariate_normal.logpdf(observed, x, true_cov).sum()

    return logdensity, posterior_mean, posterior_cov


MCMC_DIM = 2

# Top-level MCMC algorithms that ``make_mcmc_algorithm`` can build.
MCMC_ALGORITHMS = [
    "hmc",
    "nuts",
    "mala",
    "dmala",
    "mclmc",
    "adjusted_mclmc",
    "adjusted_mclmc_dynamic",
    "barker",
    "dhmc",
    "mhmc",
    "dmhmc",
    "rmhmc",
    "ghmc",
    "elliptical_slice",
    "additive_step_random_walk",
    "rmh",
    "irmh",
    "slice_sampling",
    "coordinate_slice",
    "gist_step_size",
    "gist_trajectory_length",
]

# Algorithms whose init requires rng_key (not None)
MCMC_NEEDS_RNG_KEY = {"mclmc", "ghmc", "adjusted_mclmc_dynamic", "dhmc", "dmhmc"}


def make_mcmc_algorithm(name, logdensity_fn=std_normal_logdensity, dtype=None):
    """Instantiate a top-level ``SamplingAlgorithm`` for a public MCMC sampler.

    Targets positions of shape ``(MCMC_DIM,)``. ``dtype`` sets the dtype of
    every array parameter (default: JAX's default float). Returns ``None``
    for a name outside ``MCMC_ALGORITHMS``.
    """
    cov = jnp.eye(MCMC_DIM, dtype=dtype)
    inv_mass = jnp.ones(MCMC_DIM, dtype=dtype)

    factories = {
        "hmc": lambda: blackjax.hmc(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
            num_integration_steps=10,
        ),
        "nuts": lambda: blackjax.nuts(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
        ),
        "mala": lambda: blackjax.mala(logdensity_fn, step_size=0.1),
        "dmala": lambda: blackjax.dmala(logdensity_fn, step_size=0.1),
        "mclmc": lambda: blackjax.mclmc(
            logdensity_fn,
            L=1.0,
            step_size=0.1,
        ),
        "adjusted_mclmc": lambda: blackjax.adjusted_mclmc(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
            num_integration_steps=10,
        ),
        "adjusted_mclmc_dynamic": lambda: blackjax.adjusted_mclmc_dynamic(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
        ),
        "barker": lambda: blackjax.barker(logdensity_fn, step_size=0.1),
        "dhmc": lambda: blackjax.dhmc(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
        ),
        "mhmc": lambda: blackjax.mhmc(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
            num_integration_steps=10,
        ),
        "dmhmc": lambda: blackjax.dmhmc(
            logdensity_fn,
            step_size=0.1,
            inverse_mass_matrix=inv_mass,
        ),
        "rmhmc": lambda: blackjax.rmhmc(
            logdensity_fn,
            step_size=0.1,
            mass_matrix=cov,
            num_integration_steps=10,
        ),
        "ghmc": lambda: blackjax.ghmc(
            logdensity_fn,
            step_size=0.1,
            momentum_inverse_scale=inv_mass,
            alpha=0.5,
            delta=0.5,
        ),
        "elliptical_slice": lambda: blackjax.elliptical_slice(
            logdensity_fn,
            mean=jnp.zeros(MCMC_DIM, dtype=dtype),
            cov=cov,
        ),
        "additive_step_random_walk": lambda: (
            blackjax.additive_step_random_walk.normal_random_walk(
                logdensity_fn,
                sigma=0.1 * cov,
            )
        ),
        "rmh": lambda: blackjax.rmh(
            logdensity_fn,
            proposal_generator=lambda key, x: (
                x + 0.1 * jax.random.normal(key, x.shape, x.dtype)
            ),
        ),
        "irmh": lambda: blackjax.irmh(
            logdensity_fn,
            proposal_distribution=lambda key: jax.random.normal(
                key, (MCMC_DIM,), dtype
            ),
            proposal_logdensity_fn=lambda _, to: std_normal_logdensity(to.position),
        ),
        "slice_sampling": lambda: blackjax.slice_sampling(
            logdensity_fn,
        ),
        "coordinate_slice": lambda: blackjax.coordinate_slice(
            logdensity_fn,
            max_expansions=5,
        ),
        "gist_step_size": lambda: blackjax.gist_step_size(
            logdensity_fn,
            inverse_mass_matrix=inv_mass,
            initial_step_size=0.1,
        ),
        "gist_trajectory_length": lambda: blackjax.gist_trajectory_length(
            logdensity_fn,
            inverse_mass_matrix=inv_mass,
            step_size=0.1,
        ),
    }

    if name not in factories:
        return None
    return factories[name]()

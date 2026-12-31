import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import blackjax
import blackjax.adaptation.chees_adaptation as chees_module
from blackjax.adaptation import window_adaptation
from blackjax.adaptation.base import get_filter_adapt_info_fn
from blackjax.adaptation.chees_adaptation import (
    _LENGTH_FLOOR_POWER_ITERATIONS,
    _apply_length_floor,
    _diagonal_mass_matrix_or_fallback,
    _eig_state_init,
    _mass_matrix_engagement_threshold,
    _power_iteration_lambda_max,
    _recompute_eig_state,
)
from blackjax.adaptation.chees_adaptation import base as chees_base
from blackjax.adaptation.mass_matrix import WelfordAlgorithmState
from blackjax.adaptation.metric_buffers import MomentBlock
from blackjax.diagnostics import effective_sample_size
from blackjax.mcmc.dynamic_hmc import halton_sequence
from blackjax.util import run_inference_algorithm


@pytest.mark.parametrize(
    "num_steps, expected_schedule",
    [
        (19, [(0, False)] * 19),  # no mass matrix adaptation
        (
            100,
            [(0, False)] * 15 + [(1, False)] * 74 + [(1, True)] + [(0, False)] * 10,
        ),  # windows are resized
        (
            200,
            [(0, False)] * 75
            + [(1, False)] * 24
            + [(1, True)]
            + [(1, False)] * 49
            + [(1, True)]
            + [(0, False)] * 50,
        ),
    ],
)
def test_adaptation_schedule(num_steps, expected_schedule):
    adaptation_schedule = window_adaptation.build_schedule(num_steps)
    assert num_steps == len(adaptation_schedule)
    assert np.array_equal(adaptation_schedule, expected_schedule)


def test_filter_adapt_info_keeps_only_the_named_fields():
    state = WelfordAlgorithmState(mean=1, m2=2, sample_size=3)
    info = MomentBlock(count=4, mean=5, m2=6)

    nothing = get_filter_adapt_info_fn()(state, info, state)
    assert all(value is None for part in nothing for value in part)

    some = get_filter_adapt_info_fn({"mean"}, {"count", "m2"}, {"sample_size"})(
        state, info, state
    )
    assert some.state == state._replace(m2=None, sample_size=None)
    assert some.info == info._replace(mean=None)
    assert some.adaptation_state == state._replace(mean=None, m2=None)


def test_chees_adaptation():
    target_mean = jnp.array([0.0, 0.0])
    target_std = jnp.array([1.0, 10.0])
    logprob_fn = lambda x: jax.scipy.stats.norm.logpdf(
        x, loc=target_mean, scale=target_std
    ).sum(axis=-1)

    num_burnin_steps = 1000
    num_results = 500
    num_chains = 16
    step_size = 0.1
    target_acceptance_rate = 0.75

    init_key, warmup_key, inference_key = jax.random.split(jax.random.key(346), 3)

    kept = ({"logdensity"}, {"proposal"}, {"random_generator_arg", "step", "da_state"})
    warmup = blackjax.chees_adaptation(
        logprob_fn,
        num_chains=num_chains,
        target_acceptance_rate=target_acceptance_rate,
        adaptation_info_fn=get_filter_adapt_info_fn(*kept),
    )

    initial_positions = jax.random.normal(init_key, (num_chains, 2))
    (last_states, parameters), warmup_info = warmup.run(
        warmup_key,
        initial_positions,
        step_size=step_size,
        optim=optax.adam(learning_rate=0.5, b1=0, b2=0.95),
        num_steps=num_burnin_steps,
    )
    algorithm = blackjax.dhmc(logprob_fn, **parameters)
    chain_keys = jax.random.split(inference_key, num_chains)
    _, (states, infos) = jax.vmap(
        lambda key, state: run_inference_algorithm(
            rng_key=key,
            initial_state=state,
            inference_algorithm=algorithm,
            num_steps=num_results,
        )
    )(chain_keys, last_states)

    parts = (warmup_info.state, warmup_info.info, warmup_info.adaptation_state)
    for part, names in zip(parts, kept):
        present = {name for name, v in part._asdict().items() if v is not None}
        assert present == names, f"adaptation_info_fn was not applied to {type(part)}"

    harmonic_mean = 1.0 / jnp.mean(1.0 / infos.acceptance_rate, axis=0)
    assert harmonic_mean.shape == (num_results,)
    harmonic_mean = jnp.mean(harmonic_mean)

    # The harmonic mean of the acceptance rate should be close to the target acceptance rate
    np.testing.assert_allclose(harmonic_mean, target_acceptance_rate, atol=1e-1)

    # These are empirical values that should be roughly correct for this target distribution
    np.testing.assert_allclose(parameters["step_size"], 1.5, atol=0.3)
    np.testing.assert_allclose(infos.num_integration_steps.mean(), 9, atol=3)

    # Check that sample means and stds are close to target values
    draws = states.position.reshape(-1, states.position.shape[-1])
    empirical_mean = jnp.mean(draws, axis=0)
    empirical_std = jnp.std(draws, axis=0)
    np.testing.assert_allclose(empirical_mean, target_mean, atol=0.5)
    np.testing.assert_allclose(empirical_std, target_std, rtol=0.1)


def test_chees_info_is_a_pytree():
    """The info can be returned by a transformed function, and be unpacked."""
    warmup = blackjax.chees_adaptation(lambda x: -0.5 * jnp.sum(x**2), num_chains=4)

    def run(key):
        return warmup.run(key, jnp.ones((4, 2)), 0.1, optax.adam(0.1), num_steps=3)[1]

    info = jax.eval_shape(run, jax.random.key(0))
    assert info.floor_clipped_by_cap.shape == ()
    state, _, adaptation_state = info
    assert state.position.shape == info.state.position.shape == (3, 4, 2)
    assert adaptation_state.step_size.shape == (3,)


def _chees_gaussian_logdensity(target_std):
    def logdensity_fn(x):
        return jax.scipy.stats.norm.logpdf(x, scale=target_std).sum(axis=-1)

    return logdensity_fn


def test_chees_without_mass_matrix_estimation_ignores_the_length_floor():
    """mass_matrix_estimation=None must be numerically identical to omitting it,
    and the length floor must be fully inert there, not just a numerical no-op."""
    num_chains = 16
    logdensity_fn = _chees_gaussian_logdensity(jnp.array([1.0, 10.0]))
    positions = jax.random.normal(jax.random.key(7), (num_chains, 2))

    def run(**kwargs):
        warmup = blackjax.chees_adaptation(logdensity_fn, num_chains, **kwargs)
        (state, parameters), _ = warmup.run(
            jax.random.key(11),
            positions,
            step_size=0.1,
            optim=optax.adam(learning_rate=0.5, b1=0, b2=0.95),
            num_steps=5,
        )
        return (
            state.position,
            parameters["inverse_mass_matrix"],
            parameters["step_size"],
            parameters["integration_steps_params"][0],
        )

    default = run()
    without_floor = run(mass_matrix_estimation=None, _length_floor=False)
    for actual, expected in zip(default, without_floor):
        np.testing.assert_array_equal(actual, expected)


def _parameter_layouts(vectors):
    """The same (num_chains, 4) values as a vector, a matrix and scalars."""
    return {
        "vector": vectors,
        "matrix": vectors.reshape(-1, 2, 2),
        "scalars": {f"x{i}": vectors[:, i] for i in range(4)},
    }


def test_chees_update_does_not_depend_on_parameter_layout():
    """Only the chain that overflowed is left out of the mean of the proposals."""
    num_chains = 8
    init, update = chees_base(
        jitter_generator=lambda _: 1.0,
        next_random_arg_fn=lambda i: i + 1,
        optim=optax.adam(0.05),
        target_acceptance_rate=0.65,
        decay_rate=0.5,
        max_leapfrog_steps=1000,
    )
    keys = jax.random.split(jax.random.key(0), 3)
    proposals, momentums, initials = (
        10.0 + jax.random.normal(key, (num_chains, 4)) for key in keys
    )
    proposals = proposals.at[2, 1].set(jnp.inf)
    is_divergent = jnp.arange(num_chains) == 2
    acceptance = jnp.where(is_divergent, 0.0, jnp.linspace(0.3, 1.0, num_chains))

    def run(layout):
        return update(
            init(0, 0.1),
            _parameter_layouts(proposals)[layout],
            _parameter_layouts(momentums)[layout],
            _parameter_layouts(initials)[layout],
            acceptance,
            is_divergent,
            jnp.ones(4),
        )

    expected = jax.tree.leaves(run("vector"))
    for layout in ("matrix", "scalars"):
        for actual, reference in zip(
            jax.tree.leaves(run(layout)), expected, strict=True
        ):
            np.testing.assert_allclose(actual, reference, rtol=1e-5, err_msg=layout)


def test_chees_adaptation_with_other_parameter_layouts():
    """A run with the diagonal metric, which also flattens the positions."""
    target_std = jnp.array([1.0, 2.0, 0.5, 3.0])

    def logdensity_fn(position):
        flat, _ = jax.flatten_util.ravel_pytree(position)
        return -0.5 * jnp.sum((flat / target_std) ** 2)

    def run(layout):
        initial = jax.random.normal(jax.random.key(0), (16, 4))
        warmup = blackjax.chees_adaptation(
            logdensity_fn, num_chains=16, mass_matrix_estimation="diagonal"
        )
        (state, parameters), _ = warmup.run(
            jax.random.key(1),
            _parameter_layouts(initial)[layout],
            step_size=0.1,
            optim=optax.adam(0.05),
            num_steps=30,
        )
        positions = jax.vmap(lambda p: jax.flatten_util.ravel_pytree(p)[0])(
            state.position
        )
        return positions, parameters["step_size"], parameters["inverse_mass_matrix"]

    expected = run("vector")
    for layout in ("matrix", "scalars"):
        for actual, reference in zip(run(layout), expected):
            np.testing.assert_allclose(
                actual, reference, rtol=1e-2, atol=1e-2, err_msg=layout
            )


def test_chees_mass_matrix_estimation_invalid_value_raises():
    with pytest.raises(ValueError, match="mass_matrix_estimation"):
        blackjax.chees_adaptation(
            _chees_gaussian_logdensity(jnp.ones(2)),
            num_chains=4,
            mass_matrix_estimation="dense",
        )


def test_chees_mass_matrix_window_fraction_invalid_raises():
    with pytest.raises(ValueError, match="mass_matrix_window_fraction"):
        blackjax.chees_adaptation(
            _chees_gaussian_logdensity(jnp.ones(2)),
            num_chains=4,
            mass_matrix_estimation="diagonal",
            mass_matrix_window_fraction=1.5,
        )
    with pytest.raises(ValueError, match="mass_matrix_window_fraction"):
        blackjax.chees_adaptation(
            _chees_gaussian_logdensity(jnp.ones(2)),
            num_chains=4,
            mass_matrix_estimation="diagonal",
            mass_matrix_window_fraction=-0.1,
        )


def test_chees_whitened_criterion_reduces_to_raw_when_identity():
    """Unit-level, deterministic: with inverse_mass_matrix=ones, the whitened
    (_whiten_criterion=True) and raw (_whiten_criterion=False) code paths
    must produce bit-for-bit identical ChEESAdaptationState updates -- see
    the derivation comment in chees_adaptation.compute_parameters."""
    num_chains, dim = 8, 4
    keys = jax.random.split(jax.random.key(0), 4)
    proposed_positions = jax.random.normal(keys[0], (num_chains, dim))
    proposed_momentums = jax.random.normal(keys[1], (num_chains, dim))
    initial_positions = jax.random.normal(keys[2], (num_chains, dim))
    acceptance_probabilities = jax.random.uniform(keys[3], (num_chains,))
    is_divergent = jnp.zeros((num_chains,), dtype=bool)
    step_size = 0.1

    def run_update(whiten):
        init, update = chees_base(
            jitter_generator=lambda i: 0.5,
            next_random_arg_fn=lambda i: i + 1,
            optim=optax.adam(learning_rate=0.5),
            target_acceptance_rate=0.651,
            decay_rate=0.5,
            max_leapfrog_steps=1000,
            _whiten_criterion=whiten,
        )
        state0 = init(0, step_size)
        return update(
            state0,
            proposed_positions,
            proposed_momentums,
            initial_positions,
            acceptance_probabilities,
            is_divergent,
            jnp.ones(dim),
        )

    state_whitened = run_update(True)
    state_raw = run_update(False)

    equal_leaves = jax.tree.leaves(
        jax.tree.map(lambda a, b: jnp.array_equal(a, b), state_whitened, state_raw)
    )
    assert all(bool(leaf) for leaf in equal_leaves)


def test_chees_mass_matrix_engagement_gate():
    """One pooled sample below the engagement threshold the diagonal estimate must
    fall back to ones; at the threshold it is the sample variance."""
    variance = jnp.array([0.01, 1.0, 100.0, 4.0, 25.0])
    num_dim = variance.size
    threshold = _mass_matrix_engagement_threshold(num_dim)
    assert threshold >= 64

    for sample_size, expected in (
        (threshold - 1, jnp.ones(num_dim)),
        (threshold, variance),
    ):
        accumulator = WelfordAlgorithmState(
            mean=jnp.zeros(num_dim),
            m2=variance * (sample_size - 1),
            sample_size=sample_size,
        )
        actual = _diagonal_mass_matrix_or_fallback(accumulator, threshold, num_dim)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_chees_mass_matrix_estimation_correctness():
    """On a diagonal Gaussian with well-separated known variances, the
    engaged diagonal inverse_mass_matrix should approximate the true
    per-dimension variance (loose ratio tolerance, pinned seed -- no
    ESS-threshold assertions). The run is jitted: the adapted step size must
    stay traced."""
    target_std = jnp.array([0.1, 1.0, 10.0])
    num_chains, dim = 32, 3
    warmup = blackjax.chees_adaptation(
        _chees_gaussian_logdensity(target_std),
        num_chains=num_chains,
        mass_matrix_estimation="diagonal",
        mass_matrix_window_fraction=0.5,
    )
    optim = optax.adam(learning_rate=0.5, b1=0, b2=0.95)

    @jax.jit
    def run(rng_key):
        init_key, warmup_key = jax.random.split(rng_key)
        positions = jax.random.normal(init_key, (num_chains, dim)) * target_std
        (state, parameters), _ = warmup.run(
            warmup_key, positions, step_size=0.1, optim=optim, num_steps=300
        )
        return (
            state.position,
            parameters["step_size"],
            parameters["inverse_mass_matrix"],
        )

    positions, step_size, inverse_mass_matrix = run(jax.random.key(2026))
    np.testing.assert_allclose(inverse_mass_matrix / target_std**2, 1.0, rtol=0.6)
    assert jnp.isfinite(step_size) and step_size > 0
    assert jnp.all(jnp.isfinite(positions))


def test_chees_whiten_criterion_reaches_the_criterion(monkeypatch):
    """The seam that a validation study toggles must not silently be a no-op.
    What the flag does is tested in test_whitened_criterion_correctness."""

    class Reached(Exception):
        pass

    def fake_base(*args):
        raise Reached(args[-1])

    monkeypatch.setattr(chees_module, "base", fake_base)
    for kwargs, expected in (({}, True), ({"_whiten_criterion": False}, False)):
        warmup = blackjax.chees_adaptation(
            _chees_gaussian_logdensity(jnp.ones(3)),
            num_chains=4,
            mass_matrix_estimation="diagonal",
            **kwargs,
        )
        with pytest.raises(Reached) as reached:
            warmup.run(jax.random.key(0), jnp.zeros((4, 3)), 0.1, optax.adam(0.5), 10)
        assert reached.value.args == (expected,)


def _equicorrelated_block_logdensity(dim, block_k, rho, scale_span, scale_key):
    """dims 0..block_k-1: equicorrelated at rho (unit marginal variance,
    analytic top eigenvalue 1 + (block_k - 1) * rho -- a genuine residual
    correlation direction no diagonal metric can remove); remaining dims:
    independent, scale-separated (log-uniform std spanning
    10**-scale_span..10**scale_span) -- the severe scale separation is what
    makes a diagonal metric collapse ChEES's OWN adapted length well below what
    the block needs (see test_chees_length_floor_e2e_smoke_recovers_slow_direction)."""
    C_block = jnp.full((block_k, block_k), rho) + (1.0 - rho) * jnp.eye(block_k)
    precision_block = jnp.linalg.inv(C_block)
    n_rest = dim - block_k
    log_scales = jax.random.uniform(
        scale_key, (n_rest,), minval=-scale_span, maxval=scale_span
    )
    stds = 10.0**log_scales

    def logdensity_fn(x):
        block = x[:block_k]
        rest = x[block_k:]
        lp_block = -0.5 * block @ precision_block @ block
        lp_rest = -0.5 * jnp.sum((rest / stds) ** 2)
        return lp_block + lp_rest

    top_eigenvalue = 1.0 + (block_k - 1) * rho
    return logdensity_fn, top_eigenvalue, stds


def test_length_floor_recovers_planted_eigenvalue_of_whitened_covariance():
    """lambda_max of the covariance whitened by the diagonal metric.

    The covariance has very different scales and one planted correlation
    direction: a rank-1 correlation between dims 0-1 (rho=0.9). Whitening must
    remove the scales, which leaves the correlation matrix, whose top eigenvalue
    is 1 + rho with eigenvector (1, 1, 0, ..., 0) / sqrt(2). The accumulator
    itself is tested in test_metric_buffers.py (CGLUpdateBatchTest)."""
    d, rho, count = 10, 0.9, 1000.0
    std = jnp.logspace(-2.0, 2.0, d)
    correlation = jnp.eye(d).at[0, 1].set(rho).at[1, 0].set(rho)
    covariance = correlation * std[:, None] * std[None, :]
    block = MomentBlock(
        count=jnp.array(count), mean=jnp.zeros(d), m2=(count - 1.0) * covariance
    )

    eig_state = _eig_state_init(d)
    # Several recomputes, as the real run() would perform every
    # _LENGTH_FLOOR_RECOMPUTE_INTERVAL steps, warm-starting each time.
    for _ in range(5):
        eig_state = _recompute_eig_state(block, std**2, eig_state)

    np.testing.assert_allclose(eig_state.lambda_max, 1.0 + rho, rtol=1e-4)
    expected = jnp.zeros(d).at[:2].set(2**-0.5)
    np.testing.assert_allclose(eig_state.eigenvector, expected, atol=1e-3)


def test_length_floor_power_iteration_converges_from_warm_start():
    """Deterministic (no sampling noise): power iteration on the EXACT
    planted correlation matrix recovers its analytic top eigenvalue within
    a handful of iterations from a generic starting vector, and stays
    converged when warm-started again from the recovered eigenvector (the
    per-step "refresh every K steps" pattern `_recompute_eig_state` uses)."""
    d, rho = 10, 0.9
    analytic_lambda_max = 1.0 + rho
    C = jnp.eye(d).at[0, 1].set(rho).at[1, 0].set(rho)

    v0 = jnp.ones(d) / jnp.sqrt(d)
    lambda_max, v = _power_iteration_lambda_max(
        C, v0, num_iterations=_LENGTH_FLOOR_POWER_ITERATIONS
    )
    np.testing.assert_allclose(float(lambda_max), analytic_lambda_max, rtol=0.05)

    # Warm-starting from the converged eigenvector for just 1 more iteration
    # should stay converged (not regress) -- this is what makes refreshing
    # only every K steps (rather than every step) cheap without losing
    # accuracy once the estimate has locked on.
    lambda_max_2, _ = _power_iteration_lambda_max(C, v, num_iterations=1)
    np.testing.assert_allclose(float(lambda_max_2), analytic_lambda_max, rtol=1e-3)


def test_apply_length_floor_arithmetic():
    """The consumed length is min(max(adapted, floor), cap).

    The floor is (pi / 2) * sqrt(lambda_max), written out here so that a wrong
    CHEES_LENGTH_FLOOR_FACTOR fails, and the cap is max_leapfrog_steps * step_size.
    The flag tells that the cap is below the floor. The floor does nothing before
    the engagement gate, when lambda_max is not yet a meaningful estimate, and
    when it is disabled (the private _length_floor=False seam)."""
    lambda_max = 100.0
    floor = 5.0 * np.pi
    engaged = dict(engaged=True, enable=True)
    # (adapted length, max_leapfrog_steps, switches, consumed length, flag)
    cases = [
        (3.0, 1000, engaged, floor, False),
        (50.0, 1000, engaged, 50.0, False),
        (3.0, 8, engaged, 0.8, True),
        (3.0, 1000, dict(engaged=False, enable=True), 3.0, False),
        (3.0, 1000, dict(engaged=True, enable=False), 3.0, False),
    ]
    for adapted, max_leapfrog_steps, switches, expected, clipped in cases:
        consumed, flag = _apply_length_floor(
            adapted,
            lambda_max,
            max_leapfrog_steps=max_leapfrog_steps,
            step_size=0.1,
            **switches,
        )
        case = (adapted, max_leapfrog_steps, switches)
        np.testing.assert_allclose(consumed, expected, rtol=1e-6, err_msg=str(case))
        assert bool(flag) is clipped, case


def test_chees_length_floor_e2e_smoke_recovers_slow_direction():
    """E2E smoke (small, targeted, deterministic seed): a synthetic target
    with a genuine residual slow-correlation block (10 equicorrelated dims,
    rho=0.95, analytic top eigenvalue ~9.55) plus severe scale separation
    among the remaining dims (std spanning 1e-2..1e2) -- the scale
    separation is what makes mass_matrix_estimation="diagonal" collapse
    ChEES's own adapted trajectory length well below what the block needs
    (mirrors the mechanism found on radon/irt_2pl in the validation probe).
    metric+floor must (a) floor the adapted length at roughly the analytic
    (pi/2)*sqrt(top_eigenvalue) quarter-turn value and (b) show a much
    higher min-ESS than metric-without-floor at a matched, small sampling
    budget. Loose bands throughout -- no tight ESS thresholds."""
    dim, block_k, rho, scale_span = 100, 10, 0.95, 2.0
    num_chains, num_warmup, num_samples = 32, 250, 200
    scale_key, init_key, warmup_key, sample_key = jax.random.split(jax.random.key(4), 4)
    logdensity_fn, top_eigenvalue, stds = _equicorrelated_block_logdensity(
        dim, block_k, rho, scale_span, scale_key
    )
    # Initialize the scale-separated dims at their target scale (not unit
    # variance) -- otherwise the initial ensemble doesn't yet reflect the
    # severe scale separation the mechanism depends on, and the collapse
    # this test is designed to exercise doesn't happen (verified empirically:
    # omitting this scaling made the un-floored arm's adapted length land at
    # ~4.7, not the collapsed ~0.4-0.5 seen with it).
    positions = jax.random.normal(init_key, (num_chains, dim))
    positions = positions.at[:, block_k:].multiply(stds)

    def run(length_floor):
        warmup = blackjax.chees_adaptation(
            logdensity_fn,
            num_chains=num_chains,
            mass_matrix_estimation="diagonal",
            _length_floor=length_floor,
        )
        (last_states, parameters), _ = warmup.run(
            warmup_key,
            positions,
            step_size=0.1,
            optim=optax.adam(learning_rate=0.5, b1=0, b2=0.95),
            num_steps=num_warmup,
        )
        algorithm = blackjax.dhmc(logdensity_fn, **parameters)
        chain_keys = jax.random.split(sample_key, num_chains)
        _, (states, _) = jax.vmap(
            lambda key, state: run_inference_algorithm(
                rng_key=key,
                initial_state=state,
                inference_algorithm=algorithm,
                num_steps=num_samples,
            )
        )(chain_keys, last_states)
        trajectory_length = float(
            parameters["integration_steps_params"][0] * parameters["step_size"]
        )
        return trajectory_length, states

    length_with_floor, states_with_floor = run(True)
    length_without_floor, states_without_floor = run(False)

    assert jnp.all(jnp.isfinite(states_with_floor.position))
    assert jnp.all(jnp.isfinite(states_without_floor.position))

    # (a) the floored length must land close to the analytic quarter-turn
    # floor value, and well above the un-floored (collapsed) length.
    expected_floor = float(np.pi / 2 * np.sqrt(top_eigenvalue))
    assert length_with_floor >= 0.7 * expected_floor
    assert length_with_floor > length_without_floor

    # (b) min-ESS meaningfully higher with the floor -- loose band (>=3x),
    # the actual effect measured in exploration was 30-60x.
    ess_with_floor = effective_sample_size(
        states_with_floor.position, chain_axis=0, sample_axis=1
    )
    ess_without_floor = effective_sample_size(
        states_without_floor.position, chain_axis=0, sample_axis=1
    )
    min_ess_with_floor = float(jnp.min(ess_with_floor))
    min_ess_without_floor = float(jnp.min(ess_without_floor))
    assert min_ess_with_floor >= 3.0 * min_ess_without_floor


def test_halton_sequence_raise_value():
    """Test that halton sequence raises value error when max_bits is too large."""
    with pytest.raises(ValueError, match="max_bits"):
        halton_sequence(jnp.array([0], dtype=jnp.int32), max_bits=32)


def test_whitened_criterion_correctness():
    """TEST-W (kills M1+M5): For any diagonal Sigma, the whitened update on
    (props, inits, moms) must equal the trusted RAW update fed PRE-TRANSFORMED
    inputs:
        raw_update(Sigma^-1/2 . props, Sigma^-1/2 . inits, Sigma^+1/2 . moms, ones)
        == whitened_update(props, inits, moms, Sigma)
    Whitening is linear and commutes with centering, so the raw path on the
    pre-transformed inputs reproduces exactly norm_Sigma^-1(Dx) and the raw
    pairing <Dx, p>. A flipped whitening direction (M1) or a dropped velocity
    re-whitening (M5) breaks this by factors of Sigma (orders of magnitude at
    large spread).
    """
    num_chains, dim = 12, 4
    # Sigma with 4 orders of magnitude (whitening far from a no-op), but
    # gradient stays unclipped under SGD lr=1e-3.
    imm = jnp.array([1e-2, 1e-1, 1e1, 1e2])
    keys = jax.random.split(jax.random.key(0), 4)
    props = jax.random.normal(keys[0], (num_chains, dim))
    moms = jax.random.normal(keys[1], (num_chains, dim))
    inits = jax.random.normal(keys[2], (num_chains, dim))
    accept = jax.random.uniform(keys[3], (num_chains,))

    def run_update(whiten, props_in, moms_in, inits_in, imm_in):
        # SGD with small lr=1e-3 keeps log-trajectory-length update in LINEAR
        # (unclipped, non-sign-saturated) regime, so trajectory_length tracks
        # the trajectory_gradient VALUE -- adam's sign-only first step + the
        # ±0.35 clip otherwise mask gradient-magnitude changes.
        init, update = chees_base(
            jitter_generator=lambda i: 0.5,
            next_random_arg_fn=lambda i: i + 1,
            optim=optax.sgd(learning_rate=1e-3),
            target_acceptance_rate=0.651,
            decay_rate=0.5,
            max_leapfrog_steps=1000,
            _whiten_criterion=whiten,
        )
        state0 = init(0, 0.1)
        is_div = jnp.zeros((props_in.shape[0],), dtype=bool)
        return update(state0, props_in, moms_in, inits_in, accept, is_div, imm_in)

    # Whitened path on (props, inits, moms) with the real Sigma
    state_whitened = run_update(True, props, moms, inits, imm)

    # Trusted RAW path on PRE-TRANSFORMED inputs with Sigma=ones:
    #   raw_update(S^-1/2 props, S^+1/2 moms, S^-1/2 inits, ones)
    # reproduces exactly norm_{S^-1}(Dx) and the raw pairing <Dx, p>, so it
    # equals the CORRECT whitened update.
    inv_sqrt = 1.0 / jnp.sqrt(imm)
    sqrt = jnp.sqrt(imm)
    state_reference = run_update(
        False, props * inv_sqrt, moms * sqrt, inits * inv_sqrt, jnp.ones(dim)
    )

    # Observe the PRE-CLIP log-trajectory-length MA (the trajectory_length
    # field itself min-clips to step_size, masking the gradient). At step 1
    # this equals log(0.1) + clip(-lr*grad, ±0.35); with lr=1e-3 it is
    # unclipped and tracks the gradient linearly.
    tl_whitened = float(state_whitened.log_trajectory_length_moving_average)
    tl_reference = float(state_reference.log_trajectory_length_moving_average)

    # Both must be unclipped and close (rtol=1e-6 for kill margin 9-15%).
    np.testing.assert_allclose(tl_whitened, tl_reference, rtol=1e-6)


def test_window_adaptation_base_deprecated():
    """Verify that calling window_adaptation.base() emits a DeprecationWarning."""
    with pytest.warns(DeprecationWarning, match="window_adaptation.base.*deprecated"):
        window_adaptation.base(is_mass_matrix_diagonal=True)

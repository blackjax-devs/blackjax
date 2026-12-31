"""Test MCMC and variational inference diagnostics."""

import functools
import itertools

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from scipy.stats import genpareto, ks_2samp, kstwobign, norm, rankdata

import blackjax
import blackjax.diagnostics as diagnostics

test_cases = [
    {
        "chain_axis": 0,
        "sample_axis": 1,
    },
    {
        "chain_axis": 1,
        "sample_axis": 0,
    },
    {
        "chain_axis": 0,
        "sample_axis": -1,
    },
    {
        "chain_axis": -1,
        "sample_axis": 0,
    },
]


def _reference_stan_ess(x):
    """NumPy port of Stan's ESS estimator (as in ArviZ ``_ess``) for (nchains, nsamples)."""
    num_chains, num_samples = x.shape
    centered = x - x.mean(axis=1, keepdims=True)
    acov = np.stack(
        [
            np.array(
                [c[: num_samples - t] @ c[t:] / num_samples for t in range(num_samples)]
            )
            for c in centered
        ]
    )
    mean_var = acov[:, 0].mean() * num_samples / (num_samples - 1.0)
    var_plus = mean_var * (num_samples - 1.0) / num_samples
    if num_chains > 1:
        var_plus += x.mean(axis=1).var(ddof=1)
    rho = np.zeros(num_samples)
    rho_even, rho_odd = 1.0, 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[0], rho[1] = rho_even, rho_odd
    t = 1
    while t < num_samples - 3 and rho_even + rho_odd > 0.0:
        rho_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2.0
        t += 2
    tau = -1.0 + 2.0 * rho[: max_t + 1].sum() + rho[max_t + 1 : max_t + 2].sum()
    tau = max(tau, 1.0 / np.log10(num_chains * num_samples))
    return num_chains * num_samples / tau


def _reference_ess(x):
    """``_reference_stan_ess`` for each entry of the trailing dimensions."""
    return np.apply_along_axis(
        lambda flat: _reference_stan_ess(flat.reshape(x.shape[:2])),
        0,
        x.reshape(-1, *x.shape[2:]),
    )


@functools.cache
def _jitted(name, **kwargs):
    """The named diagnostic under jit, compiled once per shape for all the tests."""
    return jax.jit(functools.partial(getattr(diagnostics, name), **kwargs))


class DiagnosticsTest(chex.TestCase):
    """Tests for MCMC diagnostics."""

    def setUp(self):
        super().setUp()
        self.test_seed = 32

    @parameterized.parameters(*test_cases)
    def test_rhat_ess_on_every_axis_convention(self, chain_axis, sample_axis):
        """Both match the NumPy references, for each entry of the event shape."""
        rng = np.random.default_rng(0)
        draws = rng.normal(size=(4, 61, 2, 3)) + 0.2 * rng.normal(size=(4, 1, 2, 3))
        moved = np.moveaxis(draws, (0, 1), (chain_axis, sample_axis))
        axes = {"chain_axis": chain_axis, "sample_axis": sample_axis}

        rhat = _jitted("potential_scale_reduction", **axes)(moved)
        np.testing.assert_allclose(rhat, _reference_split_rhat(draws), rtol=1e-5)
        ess = _jitted("effective_sample_size", **axes)(moved)
        np.testing.assert_allclose(ess, _reference_ess(draws), rtol=1e-5)

    def test_rhat_requires_multiple_chains(self):
        with self.assertRaises(AssertionError):
            diagnostics.potential_scale_reduction(jnp.zeros((1, 61)))

    def test_chain_diagnostics_with_large_common_offsets(self):
        """Changing the location or scale of these draws preserves the diagnostics."""
        draws = np.array([[-1, 0] * 4, [1, 0] * 4], dtype=np.float64)
        # The draws remain distinct in float32, but their means round to a tie.
        shifted = (draws[..., None] + np.array([1e7, -1e7])).astype(np.float32)
        # Both endpoints fit in int8, but subtracting one from the other overflows.
        scaled = (draws[..., None] * np.array([127, -127])).astype(np.int8)

        @jax.jit
        def compute(x):
            return (
                diagnostics.potential_scale_reduction(x),
                diagnostics.nested_rhat(x[:, None, :]),
                diagnostics.effective_sample_size(x),
            )

        for samples in (shifted, scaled):
            rhat, nested, ess = compute(samples)
            np.testing.assert_allclose(rhat, _reference_split_rhat(draws), rtol=1e-5)
            # Between-chain variance is 1/2 and within-chain variance is 2/7.
            np.testing.assert_allclose(nested, np.sqrt(1 + 0.5 / (2 / 7)), rtol=1e-5)
            np.testing.assert_allclose(ess, _reference_stan_ess(draws), rtol=1e-5)

    @parameterized.parameters((5, 40), (5, 1), (1, 40))
    def test_nested_rhat_matches_definition(self, num_chains, num_samples):
        """Agrees with equations 6-8 written in NumPy, whatever the axis order."""
        rng = np.random.default_rng(0)
        draws = rng.normal(size=(6, num_chains, num_samples, 3))
        # Superchains that agree, differ a little, and are far apart.
        draws += np.array([0.0, 0.5, 5.0]) * rng.normal(size=(6, 1, 1, 3))

        between = draws.mean(axis=(1, 2)).var(axis=0, ddof=1)
        within = np.zeros((6, 3))
        if num_chains > 1:
            within += draws.mean(axis=2).var(axis=1, ddof=1)
        if num_samples > 1:
            within += draws.var(axis=2, ddof=1).mean(axis=1)
        expected = np.sqrt(1 + between / within.mean(axis=0))

        actual = _jitted("nested_rhat")(draws)
        np.testing.assert_allclose(actual, expected, rtol=1e-5)
        axes = {"superchain_axis": -3, "chain_axis": -2, "sample_axis": -1}
        actual = _jitted("nested_rhat", **axes)(np.moveaxis(draws, 3, 0))
        np.testing.assert_allclose(actual, expected, rtol=1e-5)
        scalar = jax.eval_shape(diagnostics.nested_rhat, draws[..., 0])
        self.assertEqual(scalar.shape, ())

    @parameterized.parameters(1, 3)
    def test_splitR_groups_consecutive_chains(self, dim):
        """splitR is the nested Rhat of the squared positions, one draw per chain."""
        rng = np.random.default_rng(0)
        draws = rng.normal(size=(6, 5, dim)) + rng.normal(size=(6, 1, dim))
        squared = draws**2
        between = squared.mean(axis=1).var(axis=0, ddof=1)
        within = squared.var(axis=1, ddof=1).mean(axis=0)

        actual = _jitted("splitR", num_chains=30, superchain_size=5)(
            draws.reshape(30, dim)
        )
        np.testing.assert_allclose(actual, np.sqrt(1 + between / within), rtol=1e-5)

    def test_nested_rhat_requires_multiple_superchains(self):
        """Nested Rhat should raise when K < 2."""
        with self.assertRaises(AssertionError):
            diagnostics.nested_rhat(jnp.zeros((1, 4, 100)))

    @parameterized.parameters(1, 2)
    def test_ess_returns_zero_for_numerically_degenerate_chains(self, num_chains):
        num_samples = 61
        samples_shape = (num_chains, num_samples)
        random_samples = jax.random.normal(
            jax.random.key(self.test_seed), shape=samples_shape
        )
        constant_samples = jnp.zeros(samples_shape)
        constant_with_different_chain_means = jnp.broadcast_to(
            jnp.arange(num_chains)[:, None], samples_shape
        )
        near_constant_samples = 1e-30 * random_samples
        samples = jnp.stack(
            [
                constant_samples,
                constant_with_different_chain_means,
                near_constant_samples,
                random_samples,
            ],
            axis=-1,
        )

        ess = _jitted("effective_sample_size")(samples)

        np.testing.assert_array_equal(ess[:3], jnp.zeros(3))
        assert ess[3] > 0

    def test_ess_can_exceed_draw_count_for_antithetic_chain(self):
        num_samples = 60
        samples = jnp.tile(jnp.array([-1.0, 1.0]), num_samples // 2)[None, :]

        ess = _jitted("effective_sample_size")(samples)

        assert ess > num_samples

    @parameterized.parameters(
        itertools.product([-0.5, 0.0, 0.5, 0.9, 0.99], [(1, 300), (4, 61), (2, 20)])
    )
    def test_ess_matches_stan_estimator(self, phi, shape):
        # AR(1) chains: the positive-sequence truncation, the monotone
        # sequence and the final improved term must follow Stan exactly.
        num_chains, num_samples = shape
        noise = np.asarray(
            jax.random.normal(
                jax.random.key(self.test_seed), (num_chains, num_samples)
            ),
            dtype=np.float64,
        )
        samples = np.zeros_like(noise)
        samples[:, 0] = noise[:, 0]
        for t in range(1, num_samples):
            samples[:, t] = phi * samples[:, t - 1] + noise[:, t]

        ess = _jitted("effective_sample_size")(samples)

        np.testing.assert_allclose(ess, _reference_stan_ess(samples), rtol=1e-5)


# ---------------------------------------------------------------------------
# Tests for the rank-normalized diagnostics (Vehtari et al. 2021)
# ---------------------------------------------------------------------------


def _pairwise_average_ranks(x):
    """1-indexed average ranks along axis 0, by direct pairwise counting.

    Uses ``rank(v) = (1 + #{x < v} + #{x <= v}) / 2`` — the definition of the
    mean of the ordinal ranks a tie group spans.  This shares no code path
    with the sort/cumulative-reduction implementation under test, so it is an
    independent oracle rather than a restatement of it.
    """
    a = np.asarray(x)
    flat = a.reshape(a.shape[0], -1)
    out = np.empty(flat.shape, dtype=np.float64)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        n_lt = (col[None, :] < col[:, None]).sum(axis=1)
        n_le = (col[None, :] <= col[:, None]).sum(axis=1)
        out[:, j] = (1.0 + n_lt + n_le) / 2.0
    return out.reshape(a.shape)


def _reference_rank_normalize(x):
    """Blom rank-normalization of ``(nchains, nsamples, ...)`` draws, in NumPy."""
    n = x.shape[0] * x.shape[1]
    flat = np.asarray(x).reshape(n, *x.shape[2:])
    ranks = _pairwise_average_ranks(flat)
    return norm.ppf((ranks - 3.0 / 8) / (n + 1.0 / 4)).reshape(x.shape)


def _reference_split(x):
    """Split each chain of a ``(nchains, nsamples, ...)`` array in half."""
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half :]], axis=0)


def _reference_split_rhat(x):
    """Plain split-R-hat on already-split, already-normalized draws."""
    num_samples = x.shape[1]
    between = num_samples * x.mean(axis=1).var(axis=0, ddof=1)
    within = x.var(axis=1, ddof=1).mean(axis=0)
    return np.sqrt((between / within + num_samples - 1) / num_samples)


def _reference_rhat(x):
    """Independent NumPy implementation of rank-normalized split-R-hat."""
    x_split = _reference_split(np.asarray(x))
    r_bulk = _reference_split_rhat(_reference_rank_normalize(x_split))
    pooled = x_split.reshape(x_split.shape[0] * x_split.shape[1], *x_split.shape[2:])
    folded = np.abs(x_split - np.median(pooled, axis=0))
    r_tail = _reference_split_rhat(_reference_rank_normalize(folded))
    return np.maximum(r_bulk, r_tail)


class RankNormalizedOracleTest(chex.TestCase):
    """rhat, ess_bulk and ess_tail against independent NumPy implementations.

    The number of draws is odd: the split then drops the middle draw, whereas the
    tail quantiles use every draw, as in ArviZ.
    """

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(1)
        draws = rng.normal(size=(4, 101, 3))
        draws[..., 1] = rng.standard_t(3, size=(4, 101))
        for t in range(1, 101):
            draws[:, t] += np.array([0.0, 0.5, 0.8]) * draws[:, t - 1]
        self.draws = draws

    def test_top_level_api(self):
        for name in ("rhat", "ess_bulk", "ess_tail", "nested_rhat", "pareto_khat"):
            self.assertIs(getattr(blackjax, name), getattr(diagnostics, name))

    def test_rhat(self):
        expected = _reference_rhat(self.draws)
        np.testing.assert_allclose(_jitted("rhat")(self.draws), expected, rtol=1e-5)

    def test_rhat_detects_different_scales(self):
        """The chains share their mean, so only the folded draws tell them apart."""
        draws = self.draws[..., 0] * np.array([0.1, 0.1, 10.0, 10.0])[:, None]
        bulk = _reference_split_rhat(_reference_rank_normalize(_reference_split(draws)))
        result = _jitted("rhat")(draws)
        assert result > 1.5 > 1.05 > bulk, f"rhat={result}, bulk term={bulk}"
        np.testing.assert_allclose(result, _reference_rhat(draws), rtol=1e-5)

    def test_ess_bulk(self):
        """Continuous draws, plus indicators, where most values are tied."""
        draws = np.concatenate([self.draws, self.draws[..., :1] < -1.3], axis=-1)
        expected = _reference_ess(_reference_rank_normalize(_reference_split(draws)))
        np.testing.assert_allclose(_jitted("ess_bulk")(draws), expected, rtol=1e-5)

    @parameterized.parameters(None, 0.8)
    def test_ess_tail(self, prob):
        """The default tails are the 5% and 95% quantiles."""
        half_tail = 0.05 if prob is None else (1 - prob) / 2
        expected = np.minimum(
            *(
                _reference_ess(
                    _reference_split(
                        self.draws <= np.quantile(self.draws, q, axis=(0, 1))
                    ).astype(float)
                )
                for q in (half_tail, 1 - half_tail)
            )
        )
        kwargs = {} if prob is None else {"prob": prob}
        actual = _jitted("ess_tail", **kwargs)(self.draws)
        np.testing.assert_allclose(actual, expected, rtol=1e-5)


class RankNormalizeTiesTest(chex.TestCase):
    """Tied draws must receive equal, permutation-invariant rank scores.

    Ordinal (double-``argsort``) ranking hands equal values different ranks
    according to where they sit in the pooled array, which manufactures
    chain/time structure out of ties and corrupts :func:`rhat` and
    :func:`ess_bulk` for repeated states, indicator observables and
    rejection-heavy chains.
    """

    def setUp(self):
        super().setUp()
        self.rng = jax.random.key(20260906)

    def _tied_draws(self, nchains=4, nsamples=64, num_levels=5, shape=()):
        """Draws from a small discrete grid, so most values are tied."""
        levels = jax.random.randint(
            self.rng, shape=(nchains, nsamples, *shape), minval=0, maxval=num_levels
        )
        return levels.astype(jnp.float32)

    # -- the ranking primitive ------------------------------------------

    def test_average_ranks_match_scipy_rankdata(self):
        pooled = np.asarray(self._tied_draws(num_levels=3)).reshape(-1)
        ranks = np.asarray(_jitted("_average_ranks")(jnp.asarray(pooled)))
        np.testing.assert_array_equal(ranks, rankdata(pooled, method="average"))

    def test_average_ranks_are_independent_per_event(self):
        # Trailing dimensions must be ranked independently of one another.
        draws = self._tied_draws(shape=(3,))
        pooled = np.asarray(draws).reshape(4 * 64, 3)
        ranks = np.asarray(_jitted("_average_ranks")(jnp.asarray(pooled)))
        np.testing.assert_array_equal(ranks, _pairwise_average_ranks(pooled))

    def test_distinct_values_keep_ordinal_ranks(self):
        # With no ties the average rank reduces to the ordinal rank, so the
        # pre-existing behaviour on continuous draws is untouched.
        # A shuffled arange, so the values are distinct by construction —
        # float32 normal draws do collide occasionally at this size.
        draws = jax.random.permutation(self.rng, jnp.arange(4 * 64)).astype(jnp.float32)
        ranks = np.asarray(_jitted("_average_ranks")(draws))
        ordinal = np.asarray(jnp.argsort(jnp.argsort(draws)) + 1, dtype=np.float64)
        np.testing.assert_array_equal(ranks, ordinal)

    # -- permutation symmetry -------------------------------------------

    def test_rank_normalize_is_permutation_invariant(self):
        draws = self._tied_draws()
        z = np.asarray(_jitted("_rank_normalize")(draws))

        rng = np.random.default_rng(0)
        pooled = np.asarray(draws).reshape(-1)
        permutation = rng.permutation(pooled.size)
        shuffled = pooled[permutation].reshape(draws.shape)
        z_shuffled = np.asarray(_jitted("_rank_normalize")(jnp.asarray(shuffled)))

        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(permutation.size)
        restored = z_shuffled.reshape(-1)[inverse].reshape(draws.shape)
        np.testing.assert_array_equal(
            z,
            restored,
            err_msg="rank normalization is not invariant to pooled permutation",
        )

    # -- degenerate inputs ----------------------------------------------

    def test_constant_event_is_degenerate(self):
        """A constant event must not acquire spread, nor affect a varying one."""
        varying = jax.random.normal(self.rng, shape=(4, 64))
        draws = jnp.stack([jnp.full((4, 64), 2.5), varying], axis=-1)
        z = _jitted("_rank_normalize")(draws)
        np.testing.assert_allclose(z[..., 0], np.zeros((4, 64)), atol=1e-6)
        # R-hat is 0/0 for a constant input: undefined, not a large number.
        rhat = _jitted("rhat")(draws)
        np.testing.assert_array_equal(np.isnan(rhat), [True, False])
        # BlackJAX flags zero-variance variables with ESS 0; rank normalization
        # must not turn the constant into a varying sequence first.  (This
        # deliberately differs from ArviZ, which reports N.)
        ess = _jitted("ess_bulk")(draws)
        assert ess[0] == 0.0, f"constant event must report ESS 0, got {ess[0]}"
        assert ess[1] > 0.0, f"varying event must report positive ESS, got {ess[1]}"

    # -- NaN is a missing observation, not an ordered tie ----------------

    def _contaminated(self):
        """Deterministic draws whose component 0 holds one NaN, 1 is clean."""
        base = np.arange(4 * 64, dtype=np.float64).reshape(4, 64) % 7
        dirty = base.copy()
        dirty[1, 5] = np.nan
        return jnp.asarray(np.stack([dirty, base], axis=-1))

    def test_nan_does_not_poison_a_finite_sibling_component(self):
        draws = self._contaminated()
        ranks = np.asarray(_jitted("_average_ranks")(draws.reshape(4 * 64, 2)))
        assert np.all(np.isnan(ranks[:, 0])), "contaminated component must be NaN"
        assert np.all(np.isfinite(ranks[:, 1])), "clean sibling must be untouched"
        # The clean sibling ranks exactly as it would on its own.
        alone = np.asarray(_jitted("_average_ranks")(draws[..., 1].reshape(4 * 64)))
        np.testing.assert_array_equal(ranks[:, 1], alone)

    # The four public entry points share one contaminated-two-component
    # fixture: raw ESS plus the three rank helpers, propagation and isolation
    # in one place rather than one test per helper per property.
    _ENTRY_POINTS = ("effective_sample_size", "rhat", "ess_bulk", "ess_tail")

    @parameterized.parameters(*_ENTRY_POINTS)
    def test_nan_propagates_without_poisoning_a_sibling(self, name):
        fn = _jitted(name)
        draws = self._contaminated()
        result = np.asarray(fn(draws))
        assert np.isnan(result[0]), (
            f"{name} reported {result[0]} for a NaN-contaminated component"
        )
        # The clean sibling must equal what it would give computed alone.
        alone = np.asarray(fn(draws[..., 1]))
        assert np.isfinite(result[1]), f"{name} poisoned a clean sibling"
        np.testing.assert_allclose(result[1], alone, rtol=1e-6)

    def test_nan_propagation_is_permutation_invariant(self):
        # Where the NaN sits in the pool must not matter.
        base = (np.arange(4 * 64, dtype=np.float64) % 7).reshape(4, 64)
        results = []
        for position in ((0, 0), (1, 5), (3, 63)):
            dirty = base.copy()
            dirty[position] = np.nan
            results.append(float(_jitted("ess_bulk")(dirty)))
        assert all(np.isnan(r) for r in results), (
            f"NaN handling depends on position in the pool: {results}"
        )

    def test_raw_ess_does_not_invent_a_sample_size_for_nan(self):
        # Geyer's truncation gates on partial sums being > 0; every such
        # comparison is False for NaN, so without a guard the truncation
        # collapses and tau_hat falls back to its 1/log10(MN) floor,
        # manufacturing a large finite ESS (measured: 616.51 for this input).
        all_nan = jnp.full((4, 64), jnp.nan)
        assert np.isnan(float(_jitted("effective_sample_size")(all_nan)))
        assert np.isnan(float(_jitted("ess_bulk")(all_nan)))

    # Axis conventions for a rank-3 (chain, sample, event) array, including
    # genuinely negative arguments — normalising them inside the test would
    # mean a negative-axis regression could never fail it.
    _AXES_3D = ((0, 1), (-2, -3), (-3, 1))

    @parameterized.parameters(*_AXES_3D)
    def test_raw_ess_propagates_nan_on_every_axis_convention(
        self, chain_axis, sample_axis
    ):
        draws = np.asarray(self._contaminated(), dtype=np.float64)  # (4, 64, 2)
        chain, sample = chain_axis % 3, sample_axis % 3
        event = ({0, 1, 2} - {chain, sample}).pop()
        perm = [0, 0, 0]
        perm[chain], perm[sample], perm[event] = 0, 1, 2
        moved = np.transpose(draws, perm)
        # Pass the raw, possibly negative, axis arguments through.
        result = _jitted(
            "effective_sample_size", chain_axis=chain_axis, sample_axis=sample_axis
        )(moved)
        assert np.isnan(result[0]), f"contaminated component reported {result[0]}"
        assert np.isfinite(result[1]), f"clean sibling poisoned: {result[1]}"

    # (4, 64, 1), (4, 64, 1, 2) and (4, 64, 3, 1) are the shapes that actually
    # regressed; (4, 64, 3, 1) is the one that distinguishes the broadcasting
    # bug, where ess_bulk came back as (3, 3) instead of (3,).  Do not swap it
    # for a scalar-only shape.
    @parameterized.parameters(
        ((4, 64), ()), ((4, 64, 1), ()), ((4, 64, 1, 2), (2,)), ((4, 64, 3, 1), (3,))
    )
    def test_nan_guards_preserve_output_shape(self, shape, expected):
        # The NaN guards must not change the shape contract.  A mask that
        # keeps size-1 event axes broadcasts against the estimators' squeezed
        # output: (4, 64, 3, 1) once produced ess_bulk of shape (3, 3).
        draws = jax.ShapeDtypeStruct(shape, jnp.float32)
        for name in self._ENTRY_POINTS:
            result = jax.eval_shape(getattr(diagnostics, name), draws)
            self.assertEqual(result.shape, expected, name)

    def test_infinities_are_ordered_and_still_ranked(self):
        # +/-inf are ordered values and keep their ranks in _average_ranks.
        pooled = jnp.array([-jnp.inf, 0.0, 0.0, jnp.inf, 1.0])
        ranks = np.asarray(_jitted("_average_ranks")(pooled))
        np.testing.assert_array_equal(ranks, np.array([1.0, 2.5, 2.5, 5.0, 4.0]))

    def test_sparse_infinities_do_not_break_the_diagnostics(self):
        # A handful of infinities leaves the pooled median finite, so the fold
        # is well defined and all three helpers return finite values.
        draws = np.asarray(
            jax.random.normal(self.rng, shape=(4, 64)), dtype=np.float32
        ).copy()
        draws.reshape(-1)[:8] = np.inf
        x = jnp.asarray(draws)
        assert np.isfinite(float(_jitted("rhat")(x)))
        assert np.isfinite(float(_jitted("ess_bulk")(x)))

    def test_majority_infinity_makes_rhat_nan_without_any_nan_input(self):
        # Pins a KNOWN limitation rather than a desired behaviour: rhat folds
        # about the pooled median, so when >= half of a component's pooled
        # draws are +inf the median is inf and the fold computes inf - inf.
        # rhat is then NaN for input containing no NaN at all, while ess_bulk
        # and ess_tail stay finite.  NaN from rhat therefore does not uniquely
        # mean "missing observation".  Infinity handling is an open question.
        #
        # NOTE: this test pins CURRENT behaviour, not a guarantee.  If the
        # inf-fold is ever fixed, this test must be updated or deleted rather
        # than treated as a regression — it is green by construction today.
        draws = np.asarray(
            jax.random.normal(self.rng, shape=(4, 64)), dtype=np.float32
        ).copy()
        draws[:, :40] = np.inf
        x = jnp.asarray(draws)
        assert not np.isnan(draws).any(), "fixture must contain no NaN"
        assert np.isnan(float(_jitted("rhat")(x)))
        assert np.isfinite(float(_jitted("ess_bulk")(x)))
        assert np.isfinite(float(_jitted("ess_tail")(x)))

    def test_nan_in_a_trimmed_odd_draw_is_not_seen(self):
        # Pins the exact scope of the NaN contract.  With an odd number of
        # draws _split_chains trims the middle one, so a NaN sitting only there
        # is never used and the diagnostics stay finite.  A NaN among the
        # draws actually used propagates as normal.
        base = np.asarray(
            jax.random.normal(self.rng, shape=(4, 65)), dtype=np.float64
        ).copy()
        trimmed = base.copy()
        trimmed[1, 32] = np.nan
        assert np.isfinite(float(_jitted("ess_bulk")(jnp.asarray(trimmed))))
        used = base.copy()
        used[1, 3] = np.nan
        assert np.isnan(float(_jitted("ess_bulk")(jnp.asarray(used))))

    # -- end-to-end diagnostics -----------------------------------------

    def test_binary_draws_match_independent_rhat(self):
        # Bernoulli(0.1) indicator draws: heavily tied, and the case where
        # ordinal ranking previously reported R-hat far above 1 for iid data.
        draws = (jax.random.uniform(self.rng, shape=(8, 96, 2)) < 0.1).astype(
            jnp.float32
        )
        result = np.asarray(_jitted("rhat")(draws))
        expected = _reference_rhat(np.asarray(draws, dtype=np.float64))
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def _rejection_trace(self, proposals, accepted):
        """Carry the last accepted proposal forward — a Metropolis-like trace."""
        draws = np.empty_like(proposals)
        draws[:, 0] = proposals[:, 0]
        for t in range(1, proposals.shape[1]):
            draws[:, t] = np.where(accepted[:, t], proposals[:, t], draws[:, t - 1])
        return draws

    def test_repeated_discrete_states_do_not_inflate_rhat(self):
        # An 80%-rejection trace over a 5-level proposal: the repeats form
        # large, scattered tie groups, which is where ordinal ranking does
        # real damage.  Measured at 9e128d206 vs the fix: R-hat 1.1404 ->
        # 1.0291 and bulk ESS 120.57 -> 237.55.
        rng = np.random.default_rng(20260906)
        accepted = rng.uniform(size=(4, 512)) < 0.2
        draws = self._rejection_trace(
            rng.integers(0, 5, size=(4, 512)).astype(float), accepted
        )
        assert (draws[:, 1:] == draws[:, :-1]).mean() > 0.5, "too few repeats"

        result = np.asarray(_jitted("rhat")(jnp.asarray(draws, dtype=jnp.float32)))
        expected = _reference_rhat(draws)
        np.testing.assert_allclose(result, expected, rtol=1e-4)

    def test_folded_tail_component_uses_average_ranks(self):
        # rhat folds about the median before rank-normalizing; the folded
        # draws of a symmetric tied grid are themselves heavily tied.
        draws = self._tied_draws(num_levels=4)
        result = np.asarray(_jitted("rhat")(draws))
        expected = _reference_rhat(np.asarray(draws, dtype=np.float64))
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_antithetic_binary_bulk_ess_may_exceed_draw_count(self):
        # No global ESS <= N cap: an antithetic sequence validly exceeds N.
        nsamples = 64
        draws = jnp.tile(
            jnp.tile(jnp.array([0.0, 1.0]), nsamples // 2)[None, :], (4, 1)
        )
        result = float(_jitted("ess_bulk")(draws))
        assert result > 4 * nsamples, (
            f"antithetic bulk ESS was capped: {result} <= {4 * nsamples}"
        )

    # -- axes, dtypes, transformations ----------------------------------

    @parameterized.parameters(*test_cases)
    def test_axis_invariance_with_ties(self, chain_axis, sample_axis):
        draws = self._tied_draws()
        moved = np.moveaxis(np.asarray(draws), (0, 1), (chain_axis, sample_axis))
        for name in ("rhat", "ess_bulk", "ess_tail"):
            fn = _jitted(name, chain_axis=chain_axis, sample_axis=sample_axis)
            np.testing.assert_allclose(
                fn(moved), _jitted(name)(draws), rtol=1e-6, err_msg=name
            )

    def test_dtype_is_preserved(self):
        # Rank normalization must not silently widen or narrow the draws.
        default_float = jnp.zeros(0).dtype
        draws = self._tied_draws().astype(default_float)
        for name in ("_rank_normalize", "ess_bulk", "rhat"):
            result = jax.eval_shape(getattr(diagnostics, name), draws)
            self.assertEqual(result.dtype, default_float, name)

    def test_integer_draws_are_accepted(self):
        # Discrete draws are exactly the tied case; they must rank without
        # first being cast to something lossy.
        integers = jax.random.randint(self.rng, (4, 64), minval=0, maxval=5)
        ranks = np.asarray(_jitted("_average_ranks")(integers.reshape(-1)))
        np.testing.assert_array_equal(
            ranks, rankdata(np.asarray(integers).reshape(-1), method="average")
        )

    def test_vmap_over_events(self):
        draws = self._tied_draws(shape=(3,))
        stacked = jnp.moveaxis(draws, -1, 0)
        mapped = jax.jit(jax.vmap(diagnostics.ess_bulk))(stacked)
        np.testing.assert_allclose(mapped, _jitted("ess_bulk")(draws), rtol=1e-6)


def _reference_gpdfit(x):
    """Shape and scale of a generalized Pareto distribution, in NumPy.

    This is the estimator of Zhang and Stephens (2009), in their notation, where the
    shape has the opposite sign. The last step is the prior of Vehtari et al. (2024),
    worth 10 observations of a shape of 0.5.
    """
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if x[-1] == 0:
        return 0.0, 0.0
    first_quartile = x[int(np.floor(n / 4 + 0.5)) - 1]
    if first_quartile == 0:  # our extension to ties at the threshold
        first_quartile = x[x > 0][0]
    m = 30 + int(np.floor(np.sqrt(n)))
    theta = np.array(
        [
            1 / x[-1] + (1 - np.sqrt(m / (j - 0.5))) / (3 * first_quartile)
            for j in range(1, m + 1)
        ]
    )
    shape = np.array([-np.log(1 - t * x).mean() for t in theta])
    loglikelihood = n * (np.log(theta / shape) + shape - 1)
    weights = [1 / np.exp(loglikelihood - value).sum() for value in loglikelihood]
    theta_hat = theta @ np.array(weights)
    shape_hat = -np.log(1 - theta_hat * x).mean()
    return (-n * shape_hat + 10 * 0.5) / (n + 10), shape_hat / theta_hat


def _reference_khat(x, tail_size):
    """Shape of the upper tail of ``x``, above the largest value outside of it."""
    x = np.sort(x)
    return _reference_gpdfit(x[-tail_size:] - x[-tail_size - 1])[0]


def _reference_psis(log_ratios, tail_size):
    """Algorithm 1 of Vehtari et al. (2017): log-weights and shape, in NumPy."""
    ratios = np.exp(log_ratios - log_ratios.max())
    order = np.argsort(ratios)
    threshold = ratios[order[-tail_size - 1]]
    k, sigma = _reference_gpdfit(ratios[order[-tail_size:]] - threshold)
    if k >= 1 / 3:
        quantiles = genpareto.ppf((np.arange(tail_size) + 0.5) / tail_size, k)
        ratios[order[-tail_size:]] = np.minimum(threshold + sigma * quantiles, 1.0)
    ratios[np.isneginf(log_ratios)] = 0.0
    return np.log(ratios / ratios.sum()), k


class ParetoFitOracleTest(chex.TestCase):
    """The Pareto fit and what uses it, against the NumPy references in float64."""

    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(3)

    @parameterized.parameters("light", "heavy", "bounded", "tied", "single", "zero")
    def test_gpdfit(self, name):
        exceedances = {
            "light": np.abs(self.rng.normal(size=94)),
            "heavy": self.rng.pareto(1.0, size=94),
            "bounded": self.rng.uniform(size=33),
            "tied": np.maximum(self.rng.normal(size=94), 0.0),
            "single": np.append(np.zeros(32), 2.0),
            "zero": np.zeros(33),
        }[name]
        with jax.enable_x64():
            actual = _jitted("_gpdfit")(np.sort(exceedances))
        expected = _reference_gpdfit(exceedances)
        np.testing.assert_allclose(actual, expected, rtol=1e-9)

    def test_gpinv(self):
        """The quantile function, including its limit at k = 0."""
        p = np.array([0.0, 0.01, 0.5, 0.99])
        for k in (-0.5, 0.0, 1e-9, 0.7):
            with jax.enable_x64():
                actual = _jitted("_gpinv")(p, k, 2.0)
            expected = genpareto.ppf(p, k, scale=2.0)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, err_msg=f"{k=}")

    @parameterized.parameters((None, 100), (0.05, 50), (0.001, 5))
    def test_pareto_khat(self, tail_frac, tail_size):
        """The upper tail is heavy, the lower one light; ``both`` is the maximum."""
        x = np.append(self.rng.normal(size=500), np.abs(self.rng.standard_cauchy(500)))
        k_upper, k_lower = (_reference_khat(y, tail_size) for y in (x, -x))
        self.assertNotAlmostEqual(k_upper, k_lower, places=1)
        kwargs = {} if tail_frac is None else {"tail_frac": tail_frac}
        for sign, tail, expected in (
            (1, "upper", k_upper),
            (1, "lower", k_lower),
            (1, "both", max(k_upper, k_lower)),
            (-1, "both", max(k_upper, k_lower)),
        ):
            with jax.enable_x64():
                actual = _jitted("pareto_khat", tail=tail, **kwargs)(sign * x)
            np.testing.assert_allclose(actual, expected, rtol=1e-9, err_msg=tail)

    @parameterized.product(
        scale=[0.1, 1.0, 4.0],
        # The tail holds 3 * sqrt(n / r_eff) ratios, at least 5, at most n / 5.
        r_eff_and_tail_size=[(None, 94), (0.25, 189), (0.1, 200), (1e3, 5)],
    )
    def test_psis_weights(self, scale, r_eff_and_tail_size):
        """Lognormal ratios, from nearly uniform to so heavy that they are smoothed."""
        r_eff, tail_size = r_eff_and_tail_size
        log_ratios = scale * self.rng.normal(size=1000)
        expected, expected_k = _reference_psis(log_ratios, tail_size)
        if tail_size > 5 and scale != 1.0:  # else k is close to 1/3
            self.assertEqual(expected_k >= 1 / 3, scale == 4.0)
        kwargs = {} if r_eff is None else {"r_eff": r_eff}
        with jax.enable_x64():
            log_weights, k = _jitted("psis_weights", **kwargs)(log_ratios)
        np.testing.assert_allclose(k, expected_k, rtol=1e-9)
        np.testing.assert_allclose(log_weights, expected, rtol=1e-9)

        # With 50 draws inside the support, the larger tails reach the other ones.
        log_ratios[50:] = -np.inf
        with np.errstate(over="ignore", divide="ignore"):
            expected, expected_k = _reference_psis(log_ratios, tail_size)
        with jax.enable_x64():
            log_weights, k = _jitted("psis_weights", **kwargs)(log_ratios)
        np.testing.assert_allclose(k, expected_k, rtol=1e-9)
        np.testing.assert_allclose(log_weights, expected, rtol=1e-9)


class ParetoKhatTest(chex.TestCase):
    """Tests for pareto_khat."""

    def setUp(self):
        super().setUp()
        self.rng = jax.random.key(55)

    def test_tail_index_orders_normal_and_cauchy(self):
        """Light tails give a small k, heavy tails a large one (k = 1 in theory)."""
        khat = _jitted("pareto_khat")
        # A matrix of draws is ravelled.
        x_normal = jax.random.normal(self.rng, shape=(20, 50))
        k_normal = khat(x_normal)
        self.assertEqual(k_normal.shape, ())
        np.testing.assert_allclose(k_normal, khat(x_normal.ravel()), rtol=1e-5)
        assert k_normal < 0.3, f"normal tails must be light, got k={k_normal}"
        k_cauchy = khat(jax.random.cauchy(self.rng, shape=(20, 50)))
        assert k_cauchy > 0.3, f"Cauchy tails must be heavy, got k={k_cauchy}"

    def test_tied_tail_values_do_not_return_nan(self):
        # When >= 25% of tail exceedances are zero (e.g. tied/clamped draws),
        # _gpdfit must not divide by zero and return NaN.
        x = jnp.array([0.0] * 85 + [1.0] * 9 + [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        k = float(_jitted("pareto_khat", tail="upper")(x))
        assert np.isfinite(k), f"expected finite k̂, got {k}"

    def test_psis_weights_tied_tail_does_not_return_nan(self):
        # Tied log-ratios at the tail threshold produce zero lower-quartile
        # exceedances; psis_weights must stay finite and properly normalized.
        lw = jnp.concatenate(
            [jnp.zeros(75), jnp.ones(15) * 1.0, jnp.linspace(1.1, 3.0, 10)]
        )
        log_w, k = _jitted("psis_weights")(lw)
        assert np.isfinite(float(k)), f"expected finite pareto_k, got {k}"
        assert bool(jnp.all(jnp.isfinite(log_w)))
        np.testing.assert_allclose(float(jnp.sum(jnp.exp(log_w))), 1.0, rtol=1e-5)

    def test_invalid_tail_raises_value_error(self):
        x = jax.random.normal(self.rng, shape=(100,))
        with pytest.raises(ValueError, match="tail"):
            diagnostics.pareto_khat(x, tail="top")

    def test_small_sample_returns_inf(self):
        # Fewer than 6 samples cannot form a 5-sample tail plus threshold.
        k = float(diagnostics.pareto_khat(jnp.arange(5.0)))
        assert np.isinf(k), f"expected inf for n=5, got {k}"


def _build_is_divergent(chain_specs, n_draws):
    """Build a ``(n_chains, n_draws)`` bool array from ``(total,
    first_quarter_count, last_quarter_count)`` triples, reproducing real
    validation-corpus per-chain and quarter counts without an external file.
    """
    quarter = n_draws // 4
    rows = []
    for total, first_q, last_q in chain_specs:
        mid = total - first_q - last_q
        row = np.zeros(n_draws, dtype=bool)
        row[:first_q] = True
        if last_q:
            row[n_draws - last_q :] = True
        row[quarter : quarter + mid] = True
        rows.append(row)
    return jnp.asarray(np.stack(rows))


class DivergenceConcentrationTest(chex.TestCase):
    """Tests for the sampling-phase divergence-concentration warning."""

    _N_DRAWS = 2000

    # Real validation-corpus counts: chain 6 dominant (18.75%, early-
    # concentrated then recovers), chain 3 marginal (2.2%) -- num_flagged=2
    # at the max(1, 8 // 4) minority-cap boundary.
    _STORM_SPECS = [
        (7, 0, 1),
        (6, 1, 2),
        (9, 2, 4),
        (44, 1, 0),
        (6, 3, 1),
        (9, 3, 4),
        (375, 361, 1),
        (15, 9, 1),
    ]

    # Every chain elevated (12.85%-26.70%): 8 of 8 flagged, over the
    # minority cap -- must NOT warn.
    _ENSEMBLE_COUNTS = [316, 261, 257, 534, 272, 384, 302, 271]

    _HEALTHY_COUNTS = [2, 6, 3, 4, 7, 3, 4, 7]
    _SINGLE_CHAIN_COUNTS = jnp.array([1, 1, 0, 3, 0, 4, 0, 58])

    def test_storm_minority_of_two(self):
        is_divergent = _build_is_divergent(self._STORM_SPECS, self._N_DRAWS)
        report = diagnostics.divergence_concentration(is_divergent)
        assert bool(report.warn) is True
        assert int(report.num_flagged) == 2
        np.testing.assert_array_equal(
            np.asarray(report.flagged),
            [False, False, False, True, False, False, True, False],
        )
        np.testing.assert_allclose(float(report.early_rate[6]), 361 / 500, rtol=1e-6)
        np.testing.assert_allclose(float(report.late_rate[6]), 1 / 500, rtol=1e-6)

        msg = diagnostics.format_divergence_warning(report)
        assert "chain 3:" in msg and "chain 6:" in msg, msg
        assert "first quarter" in msg and "median" in msg
        for banned in ("geometry", "post-warmup start", "reparameterization"):
            assert banned not in msg, msg

    def test_ensemble_wide_elevation_does_not_warn(self):
        report = diagnostics.divergence_concentration_from_counts(
            jnp.array(self._ENSEMBLE_COUNTS), self._N_DRAWS
        )
        assert bool(report.warn) is False
        assert int(report.num_flagged) == 8
        assert diagnostics.format_divergence_warning(report) == ""

    def test_healthy_scatter_no_warning(self):
        report = diagnostics.divergence_concentration_from_counts(
            jnp.array(self._HEALTHY_COUNTS), self._N_DRAWS
        )
        assert bool(report.warn) is False
        assert diagnostics.format_divergence_warning(report) == ""

    def test_zero_divergences_no_warning(self):
        report = diagnostics.divergence_concentration_from_counts(
            jnp.zeros(8, dtype=int), self._N_DRAWS
        )
        assert bool(report.warn) is False
        assert np.isnan(float(report.multinomial_p_value))

    def test_from_counts_quarters_are_nan_and_degrade_gracefully(self):
        report = diagnostics.divergence_concentration_from_counts(
            self._SINGLE_CHAIN_COUNTS, self._N_DRAWS
        )
        assert bool(report.warn) is True
        assert np.isnan(float(report.early_rate[7]))
        msg = diagnostics.format_divergence_warning(report)
        assert "nan" not in msg.lower() and "first quarter" not in msg, msg

    def test_nan_input_flags_loud_not_silent(self):
        # NaN must flag, not silently pass -- in both entry points.
        is_divergent = jnp.array([[0.0, 1.0, float("nan"), 0.0]] * 4)
        report = diagnostics.divergence_concentration(is_divergent)
        assert not np.any(np.isnan(np.asarray(report.rates)))
        assert bool(np.all(np.asarray(report.flagged)))

        counts_report = diagnostics.divergence_concentration_from_counts(
            jnp.array([1.0, 2.0, float("nan"), 0.0]), self._N_DRAWS
        )
        assert not np.isnan(float(counts_report.rates[2]))
        assert bool(counts_report.flagged[2])

    def test_jit_compilability(self):
        core = jax.jit(
            functools.partial(
                diagnostics.divergence_concentration_from_counts,
                n_draws=self._N_DRAWS,
            )
        )
        report = core(jnp.array([7, 6, 9, 44, 6, 9, 375, 15]))
        assert bool(report.warn) is True

    def test_rate_threshold_override(self):
        report_default = diagnostics.divergence_concentration_from_counts(
            self._SINGLE_CHAIN_COUNTS, self._N_DRAWS
        )
        report_high = diagnostics.divergence_concentration_from_counts(
            self._SINGLE_CHAIN_COUNTS, self._N_DRAWS, rate_threshold=0.05
        )
        assert bool(report_default.warn) is True
        assert bool(report_high.warn) is False

    def test_single_chain_input_is_handled_gracefully(self):
        # num_chains=1 has no "other" chains to compare against -- must
        # not crash, just report cleanly.
        report = diagnostics.divergence_concentration_from_counts(
            jnp.array([5]), self._N_DRAWS
        )
        assert bool(report.warn) is False


class VSBCTest(chex.TestCase):
    def test_gaussian_cdf_and_reflected_ks(self):

        def prior(key):
            return {"beta": jax.random.normal(key, (2,)), "log_scale": jnp.array(0.0)}

        def simulate(key, truth):
            return truth["beta"] + jax.random.normal(key, (2,))

        def fit(key, data):
            return {
                "beta": data
                + jnp.array([0.75, -0.75])
                + jax.random.normal(key, (32, 2)),
                "log_scale": jnp.array([-1.0, 0.0, 1.0]),
            }

        key = jax.random.key(42)
        run = jax.jit(lambda k: diagnostics.vsbc(k, prior, simulate, fit, 48))
        result = run(key)
        chex.assert_trees_all_equal(result, run(key))
        expected = []
        for subkey in jax.random.split(key, 48):
            a, b, c = jax.random.split(subkey, 3)
            truth = prior(a)
            draws = np.asarray(fit(c, simulate(b, truth))["beta"])
            expected.append(
                norm.cdf(truth["beta"], draws.mean(0), draws.std(0, ddof=1))
            )
        beta = result["beta"]
        np.testing.assert_allclose(beta.probabilities, expected, atol=3e-7)
        for i, u in enumerate(np.array(expected).T):
            ref = ks_2samp(u, 1 - u, method="exact")
            np.testing.assert_allclose(beta.statistic[i], ref.statistic, rtol=1e-6)
            np.testing.assert_allclose(beta.nominal_pvalue[i], ref.pvalue, rtol=1e-5)
        scale = result["log_scale"]
        np.testing.assert_array_equal(scale.probabilities, np.full(48, 0.5))
        assert scale.statistic == 0
        assert scale.nominal_pvalue == 1

    def test_exact_ks_with_ties(self):
        # Four tied values and their reflections. Only two of 70 labelings separate them.
        d, p = diagnostics._vsbc_ks(-jnp.ones(4))
        assert d == 1
        np.testing.assert_allclose(p, 2 / 70, rtol=1e-6)

    def test_asymptotic_ks(self):

        z = jnp.where(jnp.arange(1000) < 525, -1.0, 1.0)
        d, p = jax.jit(diagnostics._vsbc_ks)(z)
        np.testing.assert_allclose(d, 0.05, atol=1e-7)
        np.testing.assert_allclose(p, kstwobign.sf(np.sqrt(500) * 0.05), rtol=1e-5)

    def test_symmetric_but_too_narrow_fit_is_not_flagged(self):
        """Truths far in both tails are symmetric, although ndtr rounds to 1 on one side."""
        magnitude = jnp.linspace(6.0, 12.0, 100)
        draws = jnp.array([-1.0, 1.0]) / jnp.sqrt(2.0)  # mean 0, sd 1

        def prior(key):
            index = jax.random.randint(key, (), 0, 100)
            return magnitude[index] * jax.random.rademacher(key, (), jnp.float32)

        result = diagnostics.vsbc(
            jax.random.key(0), prior, lambda k, t: t, lambda k, y: draws, 400
        )
        keys = jax.random.split(jax.random.key(0), 400)
        z = np.asarray(jax.vmap(lambda k: prior(jax.random.split(k, 3)[0]))(keys))
        reference = ks_2samp(z, -z, method="asymp").statistic
        np.testing.assert_allclose(result.statistic, reference, atol=1e-6)

    def test_invalid_fits_are_not_silently_discarded(self):
        def run(n, draws):
            return diagnostics.vsbc(
                jax.random.key(0), lambda k: 0.0, lambda k, t: t, lambda k, y: draws, n
            )

        with pytest.raises(ValueError, match="replications"):
            run(1, jnp.ones(2))
        with pytest.raises(ValueError, match="draws"):
            run(2, jnp.ones(1))
        for draws in (jnp.ones(2), jnp.array([0.0, jnp.nan])):
            result = run(2, draws)
            assert jnp.isnan(result.statistic)
            assert jnp.isnan(result.nominal_pvalue)


if __name__ == "__main__":
    absltest.main()

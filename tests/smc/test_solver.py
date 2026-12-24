"""Test the solving functions"""

import itertools

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax.smc.solver as solver

solving_methods_to_test = [solver.dichotomy]


def positive_function(x):
    return jnp.square(x) + 0.5


def negative_function(x):
    return jnp.square(x) - 1.5


def increasing_function(x):
    return x - 0.5


def decreasing_function(x, y):
    return jnp.cos(x) - y


functions_to_test = [
    (positive_function, 1.0),
    (negative_function, np.nan),
    (increasing_function, 1.0),
    (lambda x: decreasing_function(x, 0.75), np.arccos(0.75)),  # in range
    (lambda x: decreasing_function(x, 0.5), 1.0),  # out of range
    (lambda x: -x, 0.0),  # exact root at min_delta
    (lambda x: 1.0 - x, 1.0),  # exact root at max_delta
    (lambda x: jnp.zeros_like(x), 1.0),  # identically zero
]


class SolverTest(chex.TestCase):
    @parameterized.parameters(
        itertools.product(functions_to_test, solving_methods_to_test)
    )
    def test_resampling_methods(self, fun_to_test_with_expected_res, solving_method):
        fun_to_test, expected_res = fun_to_test_with_expected_res
        res = jax.jit(solving_method, static_argnums=0)(fun_to_test, 0.0, 1.0)
        np.testing.assert_allclose(res, expected_res, atol=1e-3, equal_nan=True)

    def test_integer_bounds(self):
        res = jax.jit(solver.dichotomy, static_argnums=0)(lambda x: 0.5 - x, 0, 1)
        np.testing.assert_allclose(res, 0.5, atol=1e-3)

    def test_float32_bounds_under_x64(self):
        with jax.enable_x64():
            res = jax.jit(solver.dichotomy, static_argnums=0)(
                lambda x: 0.5 - x, jnp.float32(0.0), jnp.float32(1.0)
            )
            assert res.dtype == jnp.float32
            np.testing.assert_allclose(res, 0.5, atol=1e-3)

            res_nan = jax.jit(solver.dichotomy, static_argnums=0)(
                negative_function, jnp.float32(0.0), jnp.float32(1.0)
            )
            assert res_nan.dtype == jnp.float32
            assert jnp.isnan(res_nan)


if __name__ == "__main__":
    absltest.main()

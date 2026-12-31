# Contributing to BlackJAX

Thank you for your interest! We welcome bug fixes, documentation, new building blocks
(metrics, integrators, ...) and sampling algorithms of any family.

For a new algorithm, please open an issue first, then follow the
[algorithm guide](https://blackjax-devs.github.io/blackjax/developer/new_algorithm_guide.html).
Coding agents start from [AGENTS.md](AGENTS.md).

## Set up

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Run `uv sync --group dev --extra progress`. It creates `.venv/` with everything you need;
   run commands with `uv run`.

This installs JAX for the CPU. For a GPU, run `uv pip install "jax[cuda12]"` afterwards.

## Make a change

1. Branch from `main`.
2. For a bug, first write a test that fails because of it.
3. While you work, run the tests of the modules you change:
   `JAX_PLATFORM_NAME=cpu uv run pytest tests/mcmc/test_mala.py -q`
4. Before you push, run `uv run pre-commit run --all-files`, and `make test` once. They run
   the same checks as CI.
5. Open a pull request. Say in it if results change for a fixed seed, or if calls that
   worked before no longer do.

## Tests

CI runs over a thousand tests, and most of that time is spent compiling, not sampling. Each
new closure, array shape or parametrized case compiles again. So please:

- **Reuse a run that exists.** Often the best test for a fix is one more assertion in a test
  that already runs the code, or a different input to it. Shared helpers and targets are in
  `tests/fixtures.py`.
- **Prefer an exact check.** One call on a tiny input, compared with a value worked out by
  hand or with NumPy, is faster than a long chain and catches more.
- **Compile once.** Put one `jax.jit` around the whole check. `jax.eval_shape` checks shapes
  and dtypes without compiling. Use `chex.variants` only if the code really differs with and
  without `jit`.
- **See it fail.** Revert your fix, or break your new code, and check that the test fails for
  the right reason. A test for "finite" or "the right shape" does not check the values.
- **Keep it strict.** Do not loosen a tolerance or search for a seed that passes. A test of
  random draws should pass for a hundred different keys.

A bug fix rarely needs more than two seconds of tests. If yours does, tell us why: we are
happy to help find a cheaper place for it.

## Documentation

Examples are [MyST Markdown](https://myst-nb.readthedocs.io) files in `docs/examples/`. They
run when the documentation is built, so keep them quick.

- Work in a notebook if you like, and convert with [Jupytext](https://jupytext.readthedocs.io):
  `jupytext my_example.md --to notebook` and `jupytext my_example.ipynb --to myst`.
- Commit only the `.md` file, and list a new example in `docs/index.md`.
- Check the result with `make build-docs`, which writes to `docs/_build/html`.

Longer tutorials belong in the
[Sampling Book](https://github.com/blackjax-devs/sampling-book).

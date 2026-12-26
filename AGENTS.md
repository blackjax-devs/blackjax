# AGENTS.md

BlackJAX is a library of samplers in pure JAX. This file holds what the code does not tell
you. [CONTRIBUTING.md](CONTRIBUTING.md) is the guide for people.

## Commands

```bash
uv sync --group dev --extra progress                                    # setup
JAX_PLATFORM_NAME=cpu uv run pytest tests/mcmc/test_mala.py -q          # one file
uv run pre-commit run --files <changed files>                           # ruff, mypy
make test                                                               # everything, as in CI
```

- While you work, run only the test files of the modules you changed. Run `make test` once,
  before you open the pull request.
- Never use `pytest -n auto`: each worker compiles its own JAX programs and memory runs out.
- These commands do not replace the rules of your machine or user: wrap them in the memory
  or worker limits that you were given, and use your review and test-cost tools as usual.

## Changes

- Branch from `main` and open a pull request. Nobody pushes to `main`.
- Bug fix: write a test that fails first, fix the cause, then look for the same mistake in
  the sibling samplers.
- Commit title: at most 120 characters, starts with a capital. Body lines: at most 72. Say
  what was wrong, why, and what changed.
- Tell the reviewer if results change for a fixed seed, or if existing calls break.
- If a new version of a dependency breaks something, fix our code. Do not pin the version.

## Code

- Before you change or add an API, read
  [design_principles.md](docs/developer/design_principles.md). For a new algorithm, follow
  [new_algorithm_guide.md](docs/developer/new_algorithm_guide.md) and its skeletons.
- A position is any pytree of any float dtype. Draw noise in the dtype of the position:
  JAX's default is float64 under x64 and breaks float32 chains.
- `State` holds only what the next step needs. Tuning belongs in `blackjax/adaptation/`.

## Tests

Compiling, not sampling, takes most of the CI time, and every new closure, shape or
parametrized case compiles again. Budget for a whole bug fix: 2 seconds and 100 compiles. If
you need more, say why in the pull request.

- **Reuse a run.** Add an assertion to a test that already runs this code, or change its
  input so that it covers the new case. Helpers and targets are in `tests/fixtures.py`; add
  shared ones there and nowhere else.
- **Prefer exact checks**: one call on a tiny input, compared with a value worked out by
  hand or with NumPy. Use a long chain only if nothing shorter shows the bug.
- Put one `jax.jit` around the whole check. Use `jax.eval_shape` for shapes and dtypes. Use
  `chex.variants` only if the code really differs with and without `jit`.
- **Prove it**: revert the fix, or break the new code, and see the test fail for the right
  reason. "Finite" or "right shape" proves nothing about values.
- Never loosen a tolerance or search for a seed to make a test pass. A fixed seed is today's
  date, `YYYYMMDD`. A statistical test must pass for 100 different keys.

## Documentation

Examples in `docs/examples/` are MyST Markdown and run when the docs are built
(`make build-docs`). Commit the `.md`, never the `.ipynb`.

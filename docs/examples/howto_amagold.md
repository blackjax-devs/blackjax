---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Sample a posterior with AMAGOLD

AMAGOLD {cite:p}`zhang2020amagold` uses minibatches to propose a trajectory
and the full dataset to accept or reject it. Here we use a small dataset so
we can check the samples against an analytic posterior.

Suppose the unknown mean $\theta$ has a standard normal prior. Each
observation is independent given $\theta$, with distribution
$\mathcal{N}(\theta, 1)$. For the four observations below, the posterior
has mean $4/5$ and variance $1/5$.

```{code-cell} ipython3
import jax
import jax.numpy as jnp

import blackjax

data = jnp.array([-0.5, 0.5, 1.5, 2.5])


def logprior(theta):
    return -0.5 * theta**2


def loglikelihood(theta, observation):
    return -0.5 * (observation - theta) ** 2


def logdensity(theta):
    return logprior(theta) + loglikelihood(theta, data).sum()
```

Draw a fresh minibatch with replacement at every integration step.
The gradient estimator scales the likelihood contribution to the size of
the dataset and adds the prior gradient once.

```{code-cell} ipython3
def draw_batch(key):
    return jax.random.choice(key, data, shape=(2,), replace=True)


sampler = blackjax.amagold(
    logdensity,
    blackjax.sgmcmc.grad_estimator(logprior, loglikelihood, data.size),
    draw_batch,
    step_size=0.18,
    num_integration_steps=4,
    friction=0.45,
)
```

Initialization caches the full log density. Each call to `step` uses four
minibatch gradients and evaluates the full log density once at the proposed
endpoint. Keep the returned position even when the proposal is rejected.

```{code-cell} ipython3
def transition(state, key):
    state, info = sampler.step(key, state)
    return state, (state.position, info.is_accepted)


keys = jax.random.split(jax.random.key(836), 9000)
initial = sampler.init(jnp.array(0.0))
_, (positions, accepted) = jax.lax.scan(transition, initial, keys)
samples = positions[1000:]
print("Posterior mean", samples.mean(), "expected", 4 / 5)
print("Posterior variance", samples.var(), "expected", 1 / 5)
print("Fraction accepted", accepted[1000:].mean())
```

Increasing `num_integration_steps` spreads each full-data evaluation over
more minibatches. Longer trajectories can also lower the acceptance rate.
Compare effective sample sizes per second when tuning on larger datasets.

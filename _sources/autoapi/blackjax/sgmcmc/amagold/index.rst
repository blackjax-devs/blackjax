blackjax.sgmcmc.amagold
=======================

.. py:module:: blackjax.sgmcmc.amagold

.. autoapi-nested-parse::

   Amortized Metropolis adjustment for stochastic gradient MCMC.



Classes
-------

.. autoapisummary::

   blackjax.sgmcmc.amagold.AMAGOLDState
   blackjax.sgmcmc.amagold.AMAGOLDInfo


Functions
---------

.. autoapisummary::

   blackjax.sgmcmc.amagold.init
   blackjax.sgmcmc.amagold.build_kernel
   blackjax.sgmcmc.amagold.as_top_level_api


Module Contents
---------------

.. py:class:: AMAGOLDState



   State at a Metropolis correction boundary.

   position
       Current sample.
   logdensity
       Full-data log density at the current position.
   momentum
       Persistent momentum, or None when refreshed at every transition.


   .. py:attribute:: position
      :type:  blackjax.types.ArrayLikeTree


   .. py:attribute:: logdensity
      :type:  blackjax.types.Array


   .. py:attribute:: momentum
      :type:  blackjax.types.ArrayTree | None


.. py:class:: AMAGOLDInfo



   Diagnostics for a whole trajectory.

   acceptance_rate
       Probability of accepting the trajectory.
   is_accepted
       Whether the trajectory was accepted.


   .. py:attribute:: acceptance_rate
      :type:  blackjax.types.Array


   .. py:attribute:: is_accepted
      :type:  blackjax.types.Array


.. py:function:: init(position: blackjax.types.ArrayLikeTree, logdensity_fn: collections.abc.Callable, *, rng_key: blackjax.types.PRNGKey | None = None, resample_momentum: bool = True, momentum_variance: float = 1.0) -> AMAGOLDState

   Cache the full log density and optionally draw persistent momentum.

   Pass an independent initialization key when resample_momentum is False.


.. py:function:: build_kernel() -> collections.abc.Callable

   Build a transition with one full log-density evaluation per trajectory.

   The number of integration steps must be static under JIT. The state
   determines whether to persist or resample momentum.


.. py:function:: as_top_level_api(logdensity_fn: collections.abc.Callable, grad_estimator: collections.abc.Callable, minibatch_fn: collections.abc.Callable, step_size: float, num_integration_steps: int = 10, friction: float = 0.1, momentum_variance: float = 1.0, resample_momentum: bool = True) -> blackjax.base.SamplingAlgorithm

   Sample with AMAGOLD, Algorithm 2 of :cite:p:`zhang2020amagold`.

   Each step proposes a trajectory using stochastic gradients and applies
   one Metropolis correction. Only the corrected state is a chain sample.
   Start at a finite log density. Proposed nonfinite log densities are
   rejected. For traced parameters, callers must ensure the bounds below.

   :param logdensity_fn: Deterministic full-data log density, including the prior.
   :param grad_estimator: Function of (position, minibatch) estimating the gradient of the
                          full log density, e.g. from ``blackjax.sgmcmc.grad_estimator``.
   :param minibatch_fn: JAX-compatible function of a PRNG key drawing an independent
                        minibatch of fixed shape at each integration step. Its distribution
                        must be independent of position and the other draws.
   :param step_size: Positive integration step size.
   :param num_integration_steps: Number of stochastic gradient evaluations per correction.
   :param friction: Nonnegative friction coefficient (beta in the paper).
   :param momentum_variance: Positive scalar variance of each momentum component.
   :param resample_momentum: Draw new momentum at every transition. If False, supply an
                             initialization key to ``sampler.init(position, rng_key)`` and use
                             positive friction to inject noise along the trajectory.

   :rtype: A sampling algorithm with a ``step(rng_key, state)`` transition.



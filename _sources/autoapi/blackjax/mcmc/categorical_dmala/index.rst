blackjax.mcmc.categorical_dmala
===============================

.. py:module:: blackjax.mcmc.categorical_dmala

.. autoapi-nested-parse::

   Metropolis-adjusted discrete Langevin sampling on categorical PyTrees.

   The proposal follows equations (2) and (3) of :cite:t:`zhang2022langevin` for variables
   that are represented by one-hot vectors. :mod:`blackjax.mcmc.dmala` is the version for
   binary variables.



Functions
---------

.. autoapisummary::

   blackjax.mcmc.categorical_dmala.init
   blackjax.mcmc.categorical_dmala.build_kernel
   blackjax.mcmc.categorical_dmala.as_top_level_api


Module Contents
---------------

.. py:function:: init(position: blackjax.types.ArrayLikeTree, logdensity_fn: collections.abc.Callable[[blackjax.types.ArrayTree], blackjax.types.Numeric]) -> blackjax.mcmc.dmala.DMALAState

   Initialise a categorical chain, converting positions to floating-point arrays.

   :param position: PyTree of one-hot arrays. The last axis of each leaf runs over the categories,
                    the other axes over the variables, so leaves may differ in their number of
                    categories. Behaviour is undefined for vectors that are not one-hot.
   :param logdensity_fn: Scalar differentiable extension of the target log probability to real inputs.
                         Its values on one-hot positions define the target distribution.

   :returns: Position, log density and gradient cached for the first transition.
   :rtype: state


.. py:function:: build_kernel() -> collections.abc.Callable

   Build a Metropolis-adjusted categorical Langevin transition.

   :returns: Callable taking a random key, state, log-density extension and positive finite
             scalar step size, and returning a state and ``DMALAInfo``.
   :rtype: kernel


.. py:function:: as_top_level_api(logdensity_fn: collections.abc.Callable[[blackjax.types.ArrayTree], blackjax.types.Numeric], step_size: blackjax.types.Numeric) -> blackjax.base.SamplingAlgorithm

   Construct the categorical discrete Metropolis-adjusted Langevin algorithm.

   Positions are PyTrees of one-hot arrays whose last axis runs over the categories.
   Every variable can change its category in a single transition. The gradient of the
   log-density extension guides the proposal; the Metropolis correction uses its values
   on one-hot positions. The extension need not be normalised.

   .. rubric:: Examples

   .. code::

       sampler = blackjax.categorical_dmala(logdensity_fn, step_size=1.0)
       state = sampler.init(jax.nn.one_hot(categories, num_categories))
       new_state, info = sampler.step(rng_key, state)
       new_categories = new_state.position.argmax(axis=-1)

   :param logdensity_fn: Differentiable scalar extension of the target log probability.
   :param step_size: Positive finite scalar alpha in the paper's proposal: for a variable at category
                     j, category k has logit ``gradient[k] / 2 - (k != j) / alpha``.

   :returns: ``SamplingAlgorithm`` with ``init`` and ``step`` functions. These are compatible
             with ``jax.jit`` and ``jax.vmap``.
   :rtype: algorithm



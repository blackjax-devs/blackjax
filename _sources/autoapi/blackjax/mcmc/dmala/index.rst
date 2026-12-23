blackjax.mcmc.dmala
===================

.. py:module:: blackjax.mcmc.dmala

.. autoapi-nested-parse::

   Metropolis-adjusted discrete Langevin sampling on binary PyTrees.

   The proposal follows equations (2) and (3) of :cite:t:`zhang2022langevin`. Only the binary domain is
   implemented; categorical, unadjusted and preconditioned variants are not.



Classes
-------

.. autoapisummary::

   blackjax.mcmc.dmala.DMALAState
   blackjax.mcmc.dmala.DMALAInfo


Functions
---------

.. autoapisummary::

   blackjax.mcmc.dmala.init
   blackjax.mcmc.dmala.build_kernel
   blackjax.mcmc.dmala.as_top_level_api


Module Contents
---------------

.. py:class:: DMALAState



   Binary position and cached log density and gradient of its extension.


   .. py:attribute:: position
      :type:  blackjax.types.ArrayTree


   .. py:attribute:: logdensity
      :type:  blackjax.types.Array


   .. py:attribute:: logdensity_grad
      :type:  blackjax.types.ArrayTree


.. py:class:: DMALAInfo



   Acceptance probability, acceptance decision and proposed chain state.


   .. py:attribute:: acceptance_rate
      :type:  blackjax.types.Array


   .. py:attribute:: is_accepted
      :type:  blackjax.types.Array


   .. py:attribute:: proposal
      :type:  DMALAState


.. py:function:: init(position: blackjax.types.ArrayLikeTree, logdensity_fn: collections.abc.Callable[[blackjax.types.ArrayTree], blackjax.types.Numeric]) -> DMALAState

   Initialise a binary chain, converting positions to floating-point arrays.

   :param position: PyTree with entries equal to zero or one. Floating-point representation
                    enables differentiation of the log-density extension. Behaviour is
                    undefined for entries outside {0, 1}.
   :param logdensity_fn: Scalar differentiable extension of the target log probability to real
                         inputs. Its values on the binary domain define the target distribution.

   :returns: Position, log density and gradient cached for the first transition.
   :rtype: state


.. py:function:: build_kernel() -> collections.abc.Callable

   Build a Metropolis-adjusted binary Langevin transition.

   :returns: Callable taking a random key, state, log-density extension and positive
             finite scalar step size, and returning a state and ``DMALAInfo``.
   :rtype: kernel


.. py:function:: as_top_level_api(logdensity_fn: collections.abc.Callable[[blackjax.types.ArrayTree], blackjax.types.Numeric], step_size: blackjax.types.Numeric) -> blackjax.base.SamplingAlgorithm

   Construct the binary discrete Metropolis-adjusted Langevin algorithm.

   Behaviour is undefined for positions with entries outside {0, 1}. The log-density
   function must have a scalar differentiable extension to real inputs;
   gradients of this extension guide the proposal. Metropolis correction
   uses its values on binary positions. The extension need not be normalised.

   :param logdensity_fn: Differentiable scalar extension of the target log probability.
   :param step_size: Positive finite scalar alpha in the paper's proposal: a bit at x flips
                     with log odds ``gradient * (1 - 2*x) / 2 - 1 / (2*alpha)``.

   :returns: ``SamplingAlgorithm`` with ``init`` and ``step`` functions. These are
             compatible with ``jax.jit`` and ``jax.vmap``.
   :rtype: algorithm



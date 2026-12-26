blackjax.mcmc.elliptical_slice
==============================

.. py:module:: blackjax.mcmc.elliptical_slice

.. autoapi-nested-parse::

   Public API for the Elliptical Slice sampling Kernel



Classes
-------

.. autoapisummary::

   blackjax.mcmc.elliptical_slice.EllipSliceState
   blackjax.mcmc.elliptical_slice.EllipSliceInfo


Functions
---------

.. autoapisummary::

   blackjax.mcmc.elliptical_slice.init
   blackjax.mcmc.elliptical_slice.build_kernel
   blackjax.mcmc.elliptical_slice.as_top_level_api


Module Contents
---------------

.. py:class:: EllipSliceState



   State of the Elliptical Slice sampling algorithm.

   position
       Current position of the chain.
   logdensity
       Current value of the logdensity (evaluated at current position).



   .. py:attribute:: position
      :type:  blackjax.types.ArrayLikeTree


   .. py:attribute:: logdensity
      :type:  blackjax.types.Array


.. py:class:: EllipSliceInfo



   Additional information on the Elliptical Slice sampling chain.

   This additional information can be used for debugging or computing
   diagnostics.

   momentum
       The latent momentum variable returned at the end of the transition.
   theta
       A value between [-2\pi, 2\pi] identifying points in the ellipsis drawn
       from the positon and mommentum variables. This value indicates the theta
       value of the accepted proposal.
   subiter
       Number of sub iterations needed to accept a proposal. The more subiterations
       needed the less efficient the algorithm will be, and the more dependent the
       new value is likely to be to the previous value.



   .. py:attribute:: momentum
      :type:  blackjax.types.ArrayTree


   .. py:attribute:: theta
      :type:  blackjax.types.Numeric


   .. py:attribute:: subiter
      :type:  int


.. py:function:: init(position: blackjax.types.ArrayLikeTree, logdensity_fn: collections.abc.Callable)

.. py:function:: build_kernel(cov_matrix: blackjax.types.Array, mean: blackjax.types.Array)

   Build an Elliptical Slice sampling kernel :cite:p:`murray2010elliptical`.

   :param cov_matrix: The value of the covariance matrix of the gaussian prior distribution from
                      the posterior we wish to sample.

   :returns: * *A kernel that takes a rng_key and a Pytree that contains the current state*
             * *of the chain and that returns a new state of the chain along with*
             * *information about the transition.*


.. py:function:: as_top_level_api(loglikelihood_fn: collections.abc.Callable, *, mean: blackjax.types.Array, cov: blackjax.types.Array) -> blackjax.base.SamplingAlgorithm

   Implements the (basic) user interface for the Elliptical Slice sampling kernel.

   .. rubric:: Examples

   A new Elliptical Slice sampling kernel can be initialized and used with the following code:

   .. code::

       ellip_slice = blackjax.elliptical_slice(loglikelihood_fn, mean=mean, cov=cov)
       state = ellip_slice.init(position)
       new_state, info = ellip_slice.step(rng_key, state)

   We can JIT-compile the step function for better performance

   .. code::

       step = jax.jit(ellip_slice.step)
       new_state, info = step(rng_key, state)

   :param loglikelihood_fn: Only the log likelihood function from the posterior distributon we wish to sample.
   :param mean: The mean of the gaussian prior distribution from the posterior we wish to sample.
   :param cov: The covariance matrix of that prior distribution, or its diagonal.

   :rtype: A ``SamplingAlgorithm``.



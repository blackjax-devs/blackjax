blackjax.mcmc.mclmc
===================

.. py:module:: blackjax.mcmc.mclmc

.. autoapi-nested-parse::

   Public API for the MCLMC Kernel



Classes
-------

.. autoapisummary::

   blackjax.mcmc.mclmc.MCLMCInfo


Functions
---------

.. autoapisummary::

   blackjax.mcmc.mclmc.init
   blackjax.mcmc.mclmc.build_kernel
   blackjax.mcmc.mclmc.as_top_level_api


Module Contents
---------------

.. py:class:: MCLMCInfo



   Additional information on the MCLMC transition.

   logdensity
       The log-density of the distribution at the current step of the MCLMC chain.
   kinetic_change
       The difference in kinetic energy between the current and previous step.
   energy_change
       The difference in energy between the current and previous step.
   nonans
       False if the step diverged, i.e. gave a value that is not finite. The chain
       then stays where it was, with a new momentum.


   .. py:attribute:: logdensity
      :type:  float


   .. py:attribute:: kinetic_change
      :type:  float


   .. py:attribute:: energy_change
      :type:  float


   .. py:attribute:: nonans
      :type:  bool


.. py:function:: init(position: blackjax.types.ArrayLike, logdensity_fn, rng_key)

.. py:function:: build_kernel(integrator: collections.abc.Callable = isokinetic_mclachlan, desired_energy_var_max_ratio: float = jnp.inf, desired_energy_var: float = 0.0005)

   Build an MCLMC kernel.

   The returned kernel accepts ``inverse_mass_matrix`` as either a scalar / 1-D
   array (diagonal preconditioning) **or** a
   :class:`~blackjax.mcmc.metrics.LowRankInverseMassMatrix` NamedTuple
   (Low-Rank + Diagonal preconditioning, O(dk) per step).

   :param integrator: The isokinetic integrator to use.  The default
                      :func:`~blackjax.mcmc.integrators.isokinetic_mclachlan` automatically
                      dispatches to the O(dk) LRD path when ``inverse_mass_matrix`` is a
                      :class:`~blackjax.mcmc.metrics.LowRankInverseMassMatrix`.
   :param desired_energy_var_max_ratio: Maximum ratio of energy variance to desired energy variance before
                                        rejecting a transition.
   :param desired_energy_var: The target energy variance per dimension.

   :returns: * *A kernel that takes a rng_key and a Pytree that contains the current state*
             * *of the chain and that returns a new state of the chain along with*
             * *information about the transition.*


.. py:function:: as_top_level_api(logdensity_fn: collections.abc.Callable, L, step_size, integrator=isokinetic_mclachlan, inverse_mass_matrix: blackjax.types.ArrayLike | blackjax.mcmc.metrics.LowRankInverseMassMatrix = 1.0, desired_energy_var_max_ratio=jnp.inf) -> blackjax.base.SamplingAlgorithm

   The general mclmc kernel builder (:meth:`blackjax.mcmc.mclmc.build_kernel`, alias `blackjax.mclmc.build_kernel`) can be
   cumbersome to manipulate. Since most users only need to specify the kernel
   parameters at initialization time, we provide a helper function that
   specializes the general kernel.

   We also add the general kernel and state generator as an attribute to this class so
   users only need to pass `blackjax.mclmc` to SMC, adaptation, etc. algorithms.

   .. rubric:: Examples

   A new mclmc kernel can be initialized and used with the following code:

   .. code::

       mclmc = blackjax.mclmc(
           logdensity_fn=logdensity_fn,
           L=L,
           step_size=step_size
       )
       state = mclmc.init(position, rng_key)
       new_state, info = mclmc.step(rng_key, state)

   Kernels are not jit-compiled by default so you will need to do it manually:

   .. code::

       step = jax.jit(mclmc.step)
       new_state, info = step(rng_key, state)

   :param logdensity_fn: The log-density function we wish to draw samples from.
   :param L: the momentum decoherence rate
   :param step_size: step size of the integrator
   :param integrator: an integrator. We recommend using the default here.

   :rtype: A ``SamplingAlgorithm``.



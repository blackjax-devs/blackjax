blackjax.smc.waste_free
=======================

.. py:module:: blackjax.smc.waste_free


Functions
---------

.. autoapisummary::

   blackjax.smc.waste_free.update_waste_free
   blackjax.smc.waste_free.waste_free_smc


Module Contents
---------------

.. py:function:: update_waste_free(mcmc_init_fn, logposterior_fn, mcmc_step_fn, n_particles: int, p: int, num_resampled, num_mcmc_steps=None, batch_size: int = 0)

   Given M particles, mutates them using P-1 steps. Returns M*P particles,
   consisting of the initial ones plus all the intermediate steps, thus implementing a
   waste-free update function
   See Algorithm 2: https://arxiv.org/abs/2011.02328


.. py:function:: waste_free_smc(n_particles, p)


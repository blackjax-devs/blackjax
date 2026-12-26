blackjax.mcmc.random_walk
=========================

.. py:module:: blackjax.mcmc.random_walk

.. autoapi-nested-parse::

   Implements the (basic) user interfaces for Random Walk Rosenbluth-Metropolis-Hastings kernels.
   Some interfaces are exposed here for convenience and for entry level users, who might be familiar
   with simpler versions of the algorithms, but in all cases they are particular instantiations
   of the Random Walk Rosenbluth-Metropolis-Hastings.

   Let's note $x_{t-1}$ to the previous position and $x_t$ to the newly sampled one.

   The variants offered are:

   1. Proposal distribution as addition of random noice from previous position. This means
      $x_t = x_{t-1} + step$.

       Function: `additive_step`

   2. Independent proposal distribution: $P(x_t)$ doesn't depend on $x_{t_1}$.

       Function: `irmh`

   3. Proposal distribution using a symmetric function. That means $P(x_t|x_{t-1}) = P(x_{t-1}|x_t)$.
      See 'Metropolis Algorithm' in [1].

       Function: `rmh` without proposal_logdensity_fn.

   4. Asymmetric proposal distribution. See 'Metropolis-Hastings' Algorithm in [1].

       Function: `rmh` with proposal_logdensity_fn.

   Reference: :cite:p:`gelman2014bayesian` Section 11.2

   .. rubric:: Examples

   The simplest case is:

   .. code::

       random_walk = blackjax.additive_step_random_walk(logdensity_fn, blackjax.mcmc.random_walk.normal(sigma))
       state = random_walk.init(position)
       new_state, info = random_walk.step(rng_key, state)

   In all cases we can JIT-compile the step function for better performance

   .. code::

       step = jax.jit(random_walk.step)
       new_state, info = step(rng_key, state)



Classes
-------

.. autoapisummary::

   blackjax.mcmc.random_walk.RWState
   blackjax.mcmc.random_walk.RWInfo


Functions
---------

.. autoapisummary::

   blackjax.mcmc.random_walk.normal
   blackjax.mcmc.random_walk.build_additive_step
   blackjax.mcmc.random_walk.normal_random_walk
   blackjax.mcmc.random_walk.additive_step_random_walk
   blackjax.mcmc.random_walk.build_irmh
   blackjax.mcmc.random_walk.irmh_as_top_level_api
   blackjax.mcmc.random_walk.build_rmh
   blackjax.mcmc.random_walk.rmh_as_top_level_api
   blackjax.mcmc.random_walk.build_rmh_transition_energy
   blackjax.mcmc.random_walk.rmh_proposal


Module Contents
---------------

.. py:function:: normal(sigma: blackjax.types.Array) -> collections.abc.Callable

   Normal Random Walk proposal.

   Propose a normally distributed move, to be added to the current position.
   Suitable for continuous variables.

   The move is what ``additive_step_random_walk`` expects. ``rmh`` expects a
   proposed position instead, i.e. ``lambda key, x: x + normal(sigma)(key, x)``
   for an array ``x``.

   :param sigma: Scale of the centered normal distribution from which we draw the move
                 proposals: a vector of standard deviations, or a matrix ``A``, such as a
                 Cholesky factor, for the covariance ``A @ A.T``.

   :rtype: A callable that takes a PRNGKey and a position and returns a proposed move.


.. py:class:: RWState



   State of the RW chain.

   position
       Current position of the chain.
   logdensity
       Current value of the log-density



   .. py:attribute:: position
      :type:  blackjax.types.ArrayLikeTree


   .. py:attribute:: logdensity
      :type:  float


.. py:class:: RWInfo



   Additional information on the RW chain.

   This additional information can be used for debugging or computing
   diagnostics.

   acceptance_rate
       The acceptance probability of the transition, linked to the energy
       difference between the original and the proposed states.
   is_accepted
       Whether the proposed position was accepted or the original position
       was returned.
   proposal
       The state proposed by the proposal.



   .. py:attribute:: acceptance_rate
      :type:  float


   .. py:attribute:: is_accepted
      :type:  bool


   .. py:attribute:: proposal
      :type:  RWState


.. py:function:: build_additive_step()

   Build a Random Walk Rosenbluth-Metropolis-Hastings kernel

   :returns: * *A kernel that takes a rng_key and a Pytree that contains the current state*
             * *of the chain and that returns a new state of the chain along with*
             * *information about the transition.*


.. py:function:: normal_random_walk(logdensity_fn: collections.abc.Callable, sigma)

   :param logdensity_fn: The log density probability density function from which we wish to sample.
   :param sigma: The scale of the gaussian proposal distribution, see :func:`normal`: a vector
                 of standard deviations, or a matrix ``A`` for the covariance ``A @ A.T``.

   :rtype: A ``SamplingAlgorithm``.


.. py:function:: additive_step_random_walk(logdensity_fn: collections.abc.Callable, random_step: collections.abc.Callable) -> blackjax.base.SamplingAlgorithm

   Implements the user interface for the Additive Step RMH

   .. rubric:: Examples

   A new kernel can be initialized and used with the following code:

   .. code::

       rw = blackjax.additive_step_random_walk(logdensity_fn, random_step)
       state = rw.init(position)
       new_state, info = rw.step(rng_key, state)

   The specific case of a Gaussian `random_step` is already implemented, either with independent components
   when `sigma` is a one dimensional array of standard deviations, or with dependent components if it is a two
   dimensional array, a square root of the covariance matrix such as its Cholesky factor:

   .. code::

       rw_gaussian = blackjax.additive_step_random_walk.normal_random_walk(logdensity_fn, sigma)
       state = rw_gaussian.init(position)
       new_state, info = rw_gaussian.step(rng_key, state)

   :param logdensity_fn: The log density probability density function from which we wish to sample.
   :param random_step: A Callable that takes a random number generator and the current state and produces a step,
                       which will be added to the current position to obtain a new position. Must be symmetric
                       to maintain detailed balance. This means that P(step|position) = P(-step | position+step)

   :rtype: A ``SamplingAlgorithm``.


.. py:function:: build_irmh() -> collections.abc.Callable

   Build an Independent Random Walk Rosenbluth-Metropolis-Hastings kernel. This implies
   that the proposal distribution does not depend on the particle being mutated :cite:p:`wang2022exact`.

   :returns: * *A kernel that takes a rng_key and a Pytree that contains the current state*
             * *of the chain and that returns a new state of the chain along with*
             * *information about the transition.*


.. py:function:: irmh_as_top_level_api(logdensity_fn: collections.abc.Callable, proposal_distribution: collections.abc.Callable, proposal_logdensity_fn: collections.abc.Callable) -> blackjax.base.SamplingAlgorithm

   Implements the (basic) user interface for the independent RMH.

   .. rubric:: Examples

   A new kernel can be initialized and used with the following code:

   .. code::

       def proposal_distribution(rng_key):
           return 2.0 * jax.random.normal(rng_key, (dim,))

       def proposal_logdensity_fn(from_state, to_state):
           return jax.scipy.stats.norm.logpdf(to_state.position, scale=2.0).sum()

       rmh = blackjax.irmh(logdensity_fn, proposal_distribution, proposal_logdensity_fn)
       state = rmh.init(position)
       new_state, info = rmh.step(rng_key, state)

   We can JIT-compile the step function for better performance

   .. code::

       step = jax.jit(rmh.step)
       new_state, info = step(rng_key, state)

   :param logdensity_fn: The log density probability density function from which we wish to sample.
   :param proposal_distribution: A Callable that takes a random number generator and produces a new proposal. The
                                 proposal is independent of the sampler's current state.
   :param proposal_logdensity_fn: Log-density of the proposal distribution, called as
                                  ``proposal_logdensity_fn(from_state, to_state)`` with two ``RWState``.
                                  As the proposal is independent of the current state, it is the log-density
                                  of ``proposal_distribution`` at ``to_state.position``. This argument is
                                  required.

   :rtype: A ``SamplingAlgorithm``.


.. py:function:: build_rmh()

   Build a Rosenbluth-Metropolis-Hastings kernel.

   :returns: * *A kernel that takes a rng_key and a Pytree that contains the current state*
             * *of the chain and that returns a new state of the chain along with*
             * *information about the transition.*


.. py:function:: rmh_as_top_level_api(logdensity_fn: collections.abc.Callable, proposal_generator: collections.abc.Callable[[blackjax.types.PRNGKey, blackjax.types.ArrayLikeTree], blackjax.types.ArrayTree], proposal_logdensity_fn: collections.abc.Callable[[RWState, RWState], blackjax.types.Numeric] | None = None) -> blackjax.base.SamplingAlgorithm

   Implements the user interface for the RMH.

   .. rubric:: Examples

   A new kernel can be initialized and used with the following code:

   .. code::

       rmh = blackjax.rmh(logdensity_fn, proposal_generator)
       state = rmh.init(position)
       new_state, info = rmh.step(rng_key, state)

   We can JIT-compile the step function for better performance

   .. code::

       step = jax.jit(rmh.step)
       new_state, info = step(rng_key, state)

   :param logdensity_fn: The log density probability density function from which we wish to sample.
   :param proposal_generator: A Callable that takes a random number generator and the current state and produces a new proposal.
   :param proposal_logdensity_fn: The logdensity function associated to the proposal_generator, called as
                                  ``proposal_logdensity_fn(from_state, to_state)`` with two ``RWState``: the log-density of proposing
                                  ``to_state.position`` from ``from_state.position``. If the generator is non-symmetric,
                                  P(x_t|x_t-1) is not equal to P(x_t-1|x_t), then this parameter must be not None in order to apply
                                  the Metropolis-Hastings correction for detailed balance.

   :rtype: A ``SamplingAlgorithm``.


.. py:function:: build_rmh_transition_energy(proposal_logdensity_fn: collections.abc.Callable | None) -> collections.abc.Callable

   Build the transition energy function for the Random Walk Metropolis-Hastings kernel.

   For a symmetric proposal (``proposal_logdensity_fn is None``) the transition
   energy reduces to ``-logdensity(new_state)``.  For an asymmetric proposal
   it includes the log-density ratio of the proposal distribution, giving
   ``-logdensity(new_state) - log q(new_state -> prev_state)``.

   :param proposal_logdensity_fn: Log-density of the proposal distribution evaluated at ``(from_state,
                                  to_state)``, or ``None`` for a symmetric proposal.

   :rtype: A callable ``(prev_state, new_state) -> transition_energy``.


.. py:function:: rmh_proposal(logdensity_fn: collections.abc.Callable, transition_distribution: collections.abc.Callable, compute_acceptance_ratio: collections.abc.Callable, sample_proposal: collections.abc.Callable = proposal.static_binomial_sampling) -> collections.abc.Callable

   Build a Random Walk Metropolis-Hastings proposal generator.

   Draws a new position from ``transition_distribution``, evaluates the
   log-density, computes the acceptance ratio, and accepts or rejects
   via ``sample_proposal``.

   :param logdensity_fn: Log-density of the target distribution.
   :param transition_distribution: Callable ``(rng_key, position) -> new_position``.
   :param compute_acceptance_ratio: Callable ``(prev_state, proposed_state) -> log_acceptance_ratio``.
   :param sample_proposal: Accept/reject sampler; defaults to static binomial sampling.

   :rtype: A callable ``(rng_key, state) -> (new_state, do_accept, p_accept)``.



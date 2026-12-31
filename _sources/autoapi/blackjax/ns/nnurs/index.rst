blackjax.ns.nnurs
=================

.. py:module:: blackjax.ns.nnurs

.. autoapi-nested-parse::

   Nested No-Underrun Sampling, nested sampling with NURS as the inner kernel.

   The counterpart of :mod:`blackjax.ns.nss` for :mod:`blackjax.mcmc.nurs`: every
   replacement particle takes the same number of likelihood evaluations, so the particles
   that are replaced together never wait for one another.



Functions
---------

.. autoapisummary::

   blackjax.ns.nnurs.build_kernel
   blackjax.ns.nnurs.as_top_level_api


Module Contents
---------------

.. py:function:: build_kernel(init_state_fn: collections.abc.Callable, num_inner_steps: int, num_delete: int = 1, max_doublings: int = 3, threshold: float = 0.001, selection: str = 'metropolized', vectorize_doublings: bool = True, jitter: float = 0.5, proposal: collections.abc.Callable = covariance_proposal, inner_kernel_params: collections.abc.Callable | None = None, update_strategy: collections.abc.Callable = update_with_mcmc_take_last) -> collections.abc.Callable

   Build the Nested No-Underrun Sampling (``nnurs``) kernel.

   Composes :func:`blackjax.mcmc.nurs.build_kernel` with
   :func:`~blackjax.ns.nss.slice_constrained_step` and
   :func:`~blackjax.ns.from_mcmc.build_kernel`. By default, each replacement
   step takes a hit-and-run NURS move in the live-point covariance metric
   (:func:`~blackjax.ns.nss.covariance_proposal`, matching Bou-Rabee et al. 2025).

   :param init_state_fn: Builds a particle state from a position and birth log-likelihood.
   :param num_inner_steps: Number of NURS steps per replacement particle. Use at least
                           ``max(5, 2 * dim)``, as for :mod:`blackjax.ns.nss`, and check that the
                           evidence is stable when you double it. A step can stay put, so with few
                           steps some replacements are exact copies of another live particle.
   :param num_delete: Number of particles deleted and replaced per step (default ``1``).
   :param max_doublings: Maximum NURS orbit doublings per step (default ``3``, up to 8 points).
   :param threshold: Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
   :param selection: NURS orbit selection rule: ``"metropolized"`` (default) or
                     ``"categorical"``.
   :param vectorize_doublings: If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
                               points in a single ``jax.vmap`` wave per step.
   :param jitter: Relative spread of the NURS lattice spacing, in ``[0, 1)`` (default
                  ``0.5``).
   :param proposal: Proposal factory ``(init_state_fn, loglikelihood_0, **params) ->
                    proposal_generator`` (:func:`~blackjax.ns.nss.covariance_proposal` by default), where
                    ``params`` is the output of ``inner_kernel_params``.
   :param inner_kernel_params: Live-particle parameter callback ``(rng_key, state, info, params) ->
                               params``. When ``None``, uses :func:`~blackjax.ns.nss.live_covariance_factor` with the
                               default proposal and :func:`~blackjax.ns.nss.live_covariance` otherwise.
   :param update_strategy: Inner-kernel factory
                           (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).

   :rtype: A kernel ``kernel(rng_key, state)`` that returns ``(new_state, info)``.


.. py:function:: as_top_level_api(logprior_fn: collections.abc.Callable, loglikelihood_fn: collections.abc.Callable, num_inner_steps: int, num_delete: int = 1, max_doublings: int = 3, threshold: float = 0.001, selection: str = 'metropolized', vectorize_doublings: bool = True, jitter: float = 0.5, proposal: collections.abc.Callable = covariance_proposal, inner_kernel_params: collections.abc.Callable | None = None, update_strategy: collections.abc.Callable = update_with_mcmc_take_last) -> blackjax.base.SamplingAlgorithm

   Creates a Nested No-Underrun Sampling (``nnurs``) algorithm, ``blackjax.nnurs``.

   Nested Sampling with a vectorized hit-and-run No-Underrun Sampler
   (Bou-Rabee et al. 2025) inner kernel in the live-point covariance metric
   with online lattice-spacing adaptation.

   :param logprior_fn: Log-prior of a single particle.
   :param loglikelihood_fn: Log-likelihood of a single particle.
   :param num_inner_steps: Number of NURS steps per replacement particle. Use at least
                           ``max(5, 2 * dim)``, as for :mod:`blackjax.ns.nss`, and check that the
                           evidence is stable when you double it. A step can stay put, so with few
                           steps some replacements are exact copies of another live particle.
   :param num_delete: Number of particles deleted and replaced per step (default ``1``).
   :param max_doublings: Maximum NURS orbit doublings per step (default ``3``).
   :param threshold: Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
   :param selection: NURS orbit selection rule: ``"metropolized"`` (default) or
                     ``"categorical"``.
   :param vectorize_doublings: If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
                               points in a single ``jax.vmap`` wave per step.
   :param jitter: Relative spread of the NURS lattice spacing, in ``[0, 1)`` (default
                  ``0.5``).
   :param proposal: Proposal factory (:func:`~blackjax.ns.nss.covariance_proposal` by default).
   :param inner_kernel_params: Live-particle parameter callback. When ``None``, uses
                               ``adaptive_covariance_factor(statistic="is_accepted", target=0.6,
                               initial_scale=1.0)`` with the default proposal, which tunes the lattice
                               spacing to a 0.6 move rate (near optimal for ``max_doublings=3`` on
                               ellipsoidal contours), and :func:`~blackjax.ns.nss.live_covariance` otherwise. Pass
                               :func:`~blackjax.ns.nss.live_covariance_factor` for a fixed spacing.
   :param update_strategy: Inner-kernel factory
                           (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).

   :returns: * A ``SamplingAlgorithm`` whose ``step(rng_key, state)`` returns
             * ``(new_state, info)``.

   .. rubric:: Notes

   The live particles in the run state (``state.particles``) are **not** posterior
   samples: they are the current likelihood shell and at termination collapse to
   the highest-likelihood mode. For correctly-weighted posterior draws, pass the
   dead points through :func:`~blackjax.ns.utils.finalise` and resample with
   :func:`~blackjax.ns.utils.sample`.

   Because the adapted spacing ``scale`` is folded into :func:`~blackjax.ns.nss.covariance_proposal`,
   ``info.update_info.step_size`` records the jitter factor in ``[1 - jitter,
   1 + jitter]`` while the adapted scale is stored in
   ``state.inner_kernel_params["scale"]``.



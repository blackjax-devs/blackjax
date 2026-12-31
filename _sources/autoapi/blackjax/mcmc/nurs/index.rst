blackjax.mcmc.nurs
==================

.. py:module:: blackjax.mcmc.nurs

.. autoapi-nested-parse::

   Public API for the No-Underrun Sampler (NURS).

   NURS :cite:p:`bourabee2025no` is a gradient-free, locally adaptive hit-and-run
   sampler. It builds a lattice orbit along a random line, by repeated doubling, until
   the endpoints carry negligible mass relative to the orbit, and then draws the next
   state from the orbit. All points of the lattice can be evaluated in one batch, while a
   slice sampler has to wait for the longest of its parallel searches.

   The line comes from the proposal generators of :mod:`blackjax.mcmc.slice`.



Classes
-------

.. autoapisummary::

   blackjax.mcmc.nurs.NURSInfo


Functions
---------

.. autoapisummary::

   blackjax.mcmc.nurs.build_kernel
   blackjax.mcmc.nurs.as_top_level_api


Module Contents
---------------

.. py:class:: NURSInfo



   Additional information on a No-Underrun Sampler (NURS) transition.

   is_accepted
       Whether the chain moved to a distinct point in the orbit
       (``O \ {theta_0}``).
   num_doublings
       Number of doubling rounds evaluated before stopping or reaching
       ``max_doublings``.
   orbit_size
       Final accepted orbit size (a power of two in
       ``[1, 2 ** max_doublings]``).
   step_size
       Realized jittered lattice spacing ``h`` used for this transition.



   .. py:attribute:: is_accepted
      :type:  blackjax.types.Array


   .. py:attribute:: num_doublings
      :type:  blackjax.types.Array


   .. py:attribute:: orbit_size
      :type:  blackjax.types.Array


   .. py:attribute:: step_size
      :type:  blackjax.types.Array


.. py:function:: build_kernel(max_doublings: int = 3, threshold: float = 0.001, selection: str = 'metropolized', vectorize_doublings: bool = True, jitter: float = 0.5) -> collections.abc.Callable

   Build a No-Underrun Sampler (NURS) kernel driven by a proposal generator.

   NURS (Bou-Rabee et al. 2025) is a gradient-free hit-and-run sampler that
   reuses the exact ``proposal_generator(rng_key, position, logdensity_fn) ->
   slice_fn(t) -> (state, is_valid)`` contract of
   :func:`blackjax.mcmc.slice.build_kernel`. At each step it jitters the lattice
   spacing ``h ~ Uniform(1 - jitter, 1 + jitter) * step_size``, expands a
   symmetric dyadic lattice orbit along ``slice_fn`` until the No-Underrun
   condition holds or ``max_doublings`` is reached, and draws the next state
   from the orbit.

   This departs from Algorithm 2 of Bou-Rabee et al. (2025) in three ways, all
   of which keep the kernel reversible:

   - The lattice spacing is jittered instead of shifting the start point with a
     Metropolis step.
   - The default selection is Metropolized on ``O \ {theta_0}`` (Liu 1996),
     which leaves the current point more often than the paper's categorical
     selection.
   - An orbit stops when the *sum* of its two endpoint densities is at most
     ``threshold`` times the sum over the orbit. Equation (3) of the paper
     compares their maximum with ``threshold * h`` times that sum, so its
     thresholds do not carry over. Orbits without any mass never stop.

   :param max_doublings: Maximum number of doubling rounds (orbit size at most
                         ``2 ** max_doublings``, default ``3``).
   :param threshold: Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
                     Set to ``0.0`` to disable early stopping.
   :param selection: Orbit selection rule: ``"metropolized"`` (default, Metropolized
                     sampling on ``O \ {theta_0}``) or ``"categorical"`` (categorical
                     sampling on ``O``).
   :param vectorize_doublings: If ``True`` (default), precompute all ``2 ** max_doublings - 1``
                               lattice offsets from the direction flips and evaluate them in a single
                               ``jax.vmap`` wave (matching :func:`doubling` and faster under batched /
                               GPU workloads). If ``False``, evaluate each doubling round lazily under
                               ``jax.lax.cond`` so early stopping avoids further target evaluations.
   :param jitter: Relative spread of the lattice spacing, in ``[0, 1)`` (default
                  ``0.5``). ``0`` fixes the spacing, which makes the chain reducible when
                  directions take finitely many values (e.g. one-dimensional targets).

   :returns: * A kernel ``(rng_key, state, logdensity_fn, proposal_generator,
             * step_size=1.0) -> (new_state, NURSInfo)``.


.. py:function:: as_top_level_api(logdensity_fn: collections.abc.Callable, *, step_size: float = 1.0, proposal_generator: collections.abc.Callable = direction_proposal(), max_doublings: int = 3, threshold: float = 0.001, selection: str = 'metropolized', vectorize_doublings: bool = True, jitter: float = 0.5) -> blackjax.base.SamplingAlgorithm

   No-Underrun Sampler (NURS), ``blackjax.nurs``.

   A gradient-free, locally adaptive hit-and-run MCMC kernel (Bou-Rabee et al.
   2025). Each step draws a line via ``proposal_generator`` (default
   :func:`direction_proposal`, isotropic unit directions), builds a symmetric
   dyadic lattice orbit with jittered spacing ``h ~ Uniform(1 - jitter, 1 +
   jitter) * step_size``, and selects the next state from the orbit. See
   :func:`build_kernel` for how this differs from the paper's Algorithm 2.

   .. rubric:: Examples

   .. code::

       sampler = blackjax.nurs(logdensity_fn, step_size=1.0)
       state = sampler.init(position)
       new_state, info = sampler.step(rng_key, state)

   :param logdensity_fn: Log-density of the distribution to sample from.
   :param step_size: Base lattice spacing ``h`` along the proposed direction (default
                     ``1.0``).
   :param proposal_generator: Proposal generator ``(rng_key, position, logdensity_fn) -> slice_fn``,
                              where ``slice_fn(t) -> (state, is_valid)``. Defaults to
                              ``direction_proposal()``.
   :param max_doublings: Maximum number of orbit doublings (default ``3``, up to 8 lattice
                         points).
   :param threshold: Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
   :param selection: ``"metropolized"`` (default) or ``"categorical"``.
   :param vectorize_doublings: If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
                               points in a single ``jax.vmap`` wave; if ``False``, stop lazily per
                               doubling round.
   :param jitter: Relative spread of the lattice spacing, in ``[0, 1)`` (default
                  ``0.5``).

   :rtype: A ``SamplingAlgorithm``.



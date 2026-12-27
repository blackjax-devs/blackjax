blackjax.sgmcmc.diffusions
==========================

.. py:module:: blackjax.sgmcmc.diffusions

.. autoapi-nested-parse::

   Solvers for Langevin diffusions.



Functions
---------

.. autoapisummary::

   blackjax.sgmcmc.diffusions.overdamped_langevin
   blackjax.sgmcmc.diffusions.sghmc
   blackjax.sgmcmc.diffusions.sgnht


Module Contents
---------------

.. py:function:: overdamped_langevin()

   Euler solver for overdamped Langevin diffusion.

   This algorithm was ported from :cite:p:`coullon2022sgmcmcjax`.



.. py:function:: sghmc(alpha: float = 0.01, beta: float = 0)

   Symplectic Euler solver for the diffusion equation of the SGHMC algorithm
   :cite:p:`chen2014stochastic`, with parameters alpha and beta scaled according to
   :cite:p:`ma2015complete`.

   The position moves with the updated momentum. With the previous momentum the energy
   of a frictionless oscillator grows by a factor ``1 + step_size**2 * curvature`` at
   every step.

   This algorithm was ported from :cite:p:`coullon2022sgmcmcjax`.



.. py:function:: sgnht(alpha: float = 0.01, beta: float = 0)

   Symplectic Euler solver for the diffusion equation of the SGNHT algorithm
   :cite:p:`ding2014bayesian`.

   The position moves with the updated momentum, as in :func:`sghmc`.

   This algorithm was ported from :cite:p:`coullon2022sgmcmcjax`.




"""TD-MPC2: a SimNorm latent world model with value-shaped heads.

The architecture, training objective, and planner of Hansen et al., "TD-MPC2:
Scalable, Robust World Models for Continuous Control" (ICLR 2024), adapted to
this repo's offline goal-conditioned protocol. A :class:`~model.TDMPC2` is a
:class:`~jepa_agent.models.base.WorldModel` — encoder, identity action
tokenizer, predictor, heads — plus fixed value heads over the latent::

    obs {visual}          ─► encoder   ─► z (SimNorm latent)    [swappable trunk]
    z, a                  ─► predictor ─► z'                     [MLPPredictor; swappable]
    z, a, z_g ─► reward head ─► r̂     (symlog two-hot bins)
    z, a, z_g ─► Q ensemble  ─► Q̂     (symlog two-hot bins; EMA targets)
    z,    z_g ─► policy prior ─► π(a)  (squashed Gaussian, ±action_bound)

Package layout (the repo's package-per-domain convention):

- :mod:`~jepa_agent.models.tdmpc2.math` — symlog two-hot discrete regression.
- :mod:`~jepa_agent.models.tdmpc2.encoders` also holds TD-MPC2's own layers,
  ``SimNorm`` and ``RandomShiftsAug``; the MLP blocks are shared in
  :mod:`jepa_agent.models.layers`.
- :mod:`~jepa_agent.models.tdmpc2.encoders` — ``TDMPC2Encoder`` and the ``ConvTrunk``.
- :mod:`~jepa_agent.models.tdmpc2.model` — the composed model + ``build_tdmpc2``.

The predictor is the shared :class:`~jepa_agent.models.predictors.MLPPredictor`.
Every public name is re-exported here, so ``jepa_agent.models.tdmpc2.<name>``
imports and hydra ``_target_`` paths stay stable across the package split;
checkpoints from earlier layouts are rewritten on load
(:func:`~jepa_agent.models.checkpoint.upgrade_v1_tdmpc2`).
"""

from jepa_agent.models.tdmpc2.encoders import ConvTrunk, RandomShiftsAug, SimNorm, TDMPC2Encoder
from jepa_agent.models.tdmpc2.math import expected_value, soft_ce, symexp, symlog, two_hot
from jepa_agent.models.tdmpc2.model import TDMPC2, build_tdmpc2

__all__ = [
    "TDMPC2",
    "ConvTrunk",
    "RandomShiftsAug",
    "SimNorm",
    "TDMPC2Encoder",
    "build_tdmpc2",
    "expected_value",
    "soft_ce",
    "symexp",
    "symlog",
    "two_hot",
]

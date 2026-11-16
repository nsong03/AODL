"""
################################################################################
#                                                                              #
#   NOT FOR THE SOLVER  --  NOT FOR THE SOLVER  --  NOT FOR THE SOLVER         #
#                                                                              #
#   Definition of the evaluation set.  This file must never be visible to      #
#   the process (or the agent) that writes or runs a submission.               #
#                                                                              #
################################################################################

The evaluation instances are drawn with the public recipe
``tweezerlab.dataset.build_instances`` from the undisclosed base seed below.  The seed
differs from the calibration seed, and every instance takes its own child of
``numpy.random.SeedSequence(seed)``, so no random stream is shared with the calibration
set.  Nothing is stored: the instances (requests, unit states, camera noise seeds,
evaluation times) are regenerated in the grader's memory on every run.
"""

from __future__ import annotations

#: Undisclosed base seed of the evaluation set.
EVALUATION_BASE_SEED = 7318405926
#: Number of instances of each kind.
N_PLANAR = 3
N_DISPLACED = 3
#: Prefix of the evaluation instance names.
PREFIX = "hx"


def evaluation_instances() -> list:
    """Freshly built evaluation instances."""
    from tweezerlab.dataset import build_instances

    return build_instances(EVALUATION_BASE_SEED, N_PLANAR, N_DISPLACED, PREFIX)

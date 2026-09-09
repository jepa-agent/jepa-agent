"""Pinned identity and science constants for DM Control reacher/hard."""

import numpy as np

ENV_NAME = "dmc_reacher_hard"
DOMAIN = "reacher"
TASK = "hard"
STATE_DIM = 4
ACTION_DIM = 2
JOINT_SUCCESS_DIST = 0.2
FINGERTIP_SUCCESS_DIST = 0.05
LINK_LENGTHS = np.array([0.12, 0.12], dtype=np.float64)

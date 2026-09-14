"""rsl_rl training configurations for the rope task: PPO and FlashSAC.

Kept as plain dicts because that is what rsl_rl's runners take, and kept in one
file so the two algorithms are read side by side — the point of having both is
comparing them, and a difference hidden in a config is a difference in the
result that nobody attributes correctly.

Values are rsl_rl's own defaults except where the rope task forces a choice;
those are commented. Nothing here is tuned — a baseline's first duty is to be
reproducible, not flattering.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# The rope task is fully observed for this baseline: the policy already reads the
# privileged rope state, so there is no extra information to give the critic.
OBS_GROUPS = {"actor": ["policy"], "critic": ["policy"]}


def ppo_cfg(
    num_steps_per_env: int = 20,
    hidden_dims: tuple[int, ...] = (256, 256),
    save_interval: int = 50,
) -> dict[str, Any]:
    """On-policy PPO.

    ``num_steps_per_env`` defaults to the task horizon so each iteration is a
    whole batch of episodes, which keeps the advantage estimate free of
    mid-episode truncation.
    """
    return {
        "num_steps_per_env": num_steps_per_env,
        "save_interval": save_interval,
        "obs_groups": OBS_GROUPS,
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 3.0e-4,
            "gamma": 0.99,
            "lam": 0.95,
            "clip_param": 0.2,
            "entropy_coef": 0.0,
            "value_loss_coef": 1.0,
            "max_grad_norm": 1.0,
            "desired_kl": 0.01,
            "schedule": "adaptive",
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": list(hidden_dims),
            "distribution_cfg": {"class_name": "GaussianDistribution"},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": list(hidden_dims)},
    }


def flashsac_cfg(
    num_steps_per_env: int = 20,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    save_interval: int = 50,
    updates_per_step: float = 1.0,
    replay_capacity: int = 500_000,
    sample_batch_size: int = 1024,
) -> dict[str, Any]:
    """Off-policy FlashSAC (leggedrobotics/rsl_rl PR #227).

    Distributional critic, so ``min_v``/``max_v`` have to bracket the achievable
    return. The rope reward is potential-based in rope-lengths plus a one-off
    success bonus, so a 20-push episode returns roughly ``[-2, +2]``; the +/-5
    bracket leaves room without wasting bins.
    """
    num_bins, min_v, max_v = 51, -5.0, 5.0
    return {
        "num_steps_per_env": num_steps_per_env,
        "updates_per_step": updates_per_step,
        "save_interval": save_interval,
        "obs_groups": OBS_GROUPS,
        "multi_gpu": None,
        "torch_compile_mode": None,
        "algorithm": {
            "class_name": "FlashSAC",
            "gamma": 0.99,
            "n_step": 3,
            "learning_rate_init": 3e-4,
            "learning_rate_peak": 3e-4,
            "learning_rate_end": 1.5e-4,
            "learning_rate_warmup_steps": 0,
            "learning_rate_decay_steps": 1000,
            "critic_target_update_tau": 0.1,
            "num_bins": num_bins,
            "min_v": min_v,
            "max_v": max_v,
            "temp_initial_value": 0.01,
            "temp_target_sigma": 0.15,
            "temp_target_entropy": None,
            "actor_update_period": 2,
            "actor_bc_alpha": 0.0,
            "actor_noise_zeta_mu": 2.0,
            "actor_noise_zeta_max": 16,
            "normalize_reward": True,
            "normalized_g_max": 5.0,
            "use_amp": False,
        },
        "actor": {
            "class_name": "FlashSACActorModel",
            "num_blocks": num_blocks,
            "hidden_dim": hidden_dim,
            "obs_normalization": False,
        },
        "critic": {
            "class_name": "FlashSACCriticModel",
            "num_blocks": num_blocks,
            "hidden_dim": hidden_dim,
            "num_bins": num_bins,
            "min_v": min_v,
            "max_v": max_v,
            "num_qs": 2,
            "obs_normalization": False,
        },
        # Off-policy replay. `min_length` gates the first gradient step, so it
        # has to exceed one iteration's collection (num_steps_per_env x
        # num_envs) or the first update samples a nearly empty buffer.
        "replay": {
            "capacity": replay_capacity,
            "min_length": 4 * sample_batch_size,
            "sample_batch_size": sample_batch_size,
        },
    }


ALGORITHMS: dict[str, Callable[..., dict[str, Any]]] = {
    "ppo": ppo_cfg,
    "flashsac": flashsac_cfg,
}
"""Name -> config factory. ``train.py --algo`` indexes this."""

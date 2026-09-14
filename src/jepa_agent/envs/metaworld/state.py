"""Meta-World MT50 task object: state layout, success criterion, and state I/O.

Meta-World's 50 v3 tasks share ONE observation layout (a 39-dim vector with the
end-effector at ``obs[0:3]``, the first object at ``obs[4:7]``, and the task goal at
``obs[36:39]``), so a single :class:`MetaworldTask` parametrized by ``task_name`` covers
all of them — no per-task subclasses. It carries the four task operations the
:class:`~jepa_agent.envs.core.AgentEnv` wrapper composes: ``eval`` (success + metrics,
pure numpy), ``build_state``/``restore`` (touch the MuJoCo sim), and ``goal_from_init``
(a success state). :data:`TASKS` maps each registry name to an instance.

State vector (chosen so ``eval`` is pure-numpy and sim-free, independent of a task's
per-task ``qpos``/``qvel`` widths)::

    [ mw_obs (39) | native_success (1) | qpos (nq) | qvel (nv) ]

The eval-relevant head (obs + success flag) is at fixed positions; the trailing
``qpos``/``qvel`` are read back by ``restore`` (their widths come from the live sim, so
they are never needed sim-free). ``mw_obs`` carries the task goal (``obs[36:39]``), which
``restore`` rewrites onto ``_target_pos`` (``set_env_state`` restores only qpos/qvel).

Success (a science constant, see ``docs/envs/metaworld.md``). Meta-World's per-task
criterion is ``<object-to-target distance> <= threshold``; the thresholds transcribed in
:data:`SUCCESS_THRESH` (from ``metaworld/envs/sawyer_*_v3.py``) let ``eval`` recompute
success as ``||obs[4:7] - obs[36:39]|| <= threshold``, pure numpy. A handful of tasks use
a bespoke criterion not reducible to that object-to-goal distance (angular error, a
1-D projection, a composite flag); those are omitted from the table and ``eval`` falls
back to the native ``info["success"]`` flag carried in the state — exact, still sim-free.
"""

from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult

# -- state layout (fixed head; qpos/qvel widths are per-task, read via the sim) --------
OBS_DIM = 39
SUCCESS_IDX = OBS_DIM  # native success flag sits right after the obs block
STATE_HEAD = OBS_DIM + 1  # qpos begins here
HAND = slice(0, 3)  # end-effector xyz
OBJ = slice(4, 7)  # first object xyz (Meta-World's uniform obs layout)
GOAL = slice(36, 39)  # task goal / _target_pos

# -- transcribed per-task success thresholds (object-to-goal distance <= X) ------------
# Harvested from metaworld/envs/sawyer_*_v3.py ``"success": float(<dist> <= X)``. Tasks
# whose native success is NOT a plain object-to-goal distance (assembly, basketball,
# box-close, dial-turn, disassemble, door-open, drawer-close, hammer, handle-press[-side],
# handle-pull, lever-pull, push, stick-pull/push, window-open/close) are intentionally
# absent: ``eval`` uses the carried native flag for them. A wrong/missing key here is safe
# — it degrades to the exact native flag, never to a wrong verdict.
SUCCESS_THRESH: dict[str, float] = {
    "bin-picking-v3": 0.05,
    "button-press-topdown-v3": 0.024,
    "button-press-topdown-wall-v3": 0.024,
    "button-press-v3": 0.02,
    "button-press-wall-v3": 0.03,
    "coffee-button-v3": 0.02,
    "coffee-pull-v3": 0.07,
    "coffee-push-v3": 0.07,
    "door-close-v3": 0.08,
    "door-lock-v3": 0.02,
    "door-unlock-v3": 0.02,
    "drawer-open-v3": 0.03,
    "faucet-close-v3": 0.07,
    "faucet-open-v3": 0.07,
    "hand-insert-v3": 0.05,
    "handle-pull-side-v3": 0.08,
    "peg-insert-side-v3": 0.02,
    "peg-unplug-side-v3": 0.07,
    "pick-out-of-hole-v3": 0.07,
    "pick-place-v3": 0.07,
    "pick-place-wall-v3": 0.07,
    "plate-slide-back-side-v3": 0.07,
    "plate-slide-back-v3": 0.07,
    "plate-slide-side-v3": 0.07,
    "plate-slide-v3": 0.07,
    "push-back-v3": 0.07,
    "push-wall-v3": 0.07,
    "reach-v3": 0.05,
    "reach-wall-v3": 0.05,
    "shelf-place-v3": 0.07,
    "soccer-v3": 0.07,
    "sweep-into-v3": 0.05,
    "sweep-v3": 0.05,
}

# All 50 v3 tasks (metaworld.env_dict ALL_V3_ENVIRONMENTS keys).
MT50_TASKS: tuple[str, ...] = (
    "assembly-v3",
    "basketball-v3",
    "bin-picking-v3",
    "box-close-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "coffee-push-v3",
    "dial-turn-v3",
    "disassemble-v3",
    "door-close-v3",
    "door-lock-v3",
    "door-open-v3",
    "door-unlock-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-close-v3",
    "faucet-open-v3",
    "hammer-v3",
    "hand-insert-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "handle-pull-side-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "pick-out-of-hole-v3",
    "pick-place-v3",
    "pick-place-wall-v3",
    "plate-slide-back-side-v3",
    "plate-slide-back-v3",
    "plate-slide-side-v3",
    "plate-slide-v3",
    "push-back-v3",
    "push-v3",
    "push-wall-v3",
    "reach-v3",
    "reach-wall-v3",
    "shelf-place-v3",
    "soccer-v3",
    "stick-pull-v3",
    "stick-push-v3",
    "sweep-into-v3",
    "sweep-v3",
    "window-close-v3",
    "window-open-v3",
)


def slug(task_name: str) -> str:
    """Registry name for a task: ``drawer-open-v3`` -> ``metaworld_drawer_open``."""
    return "metaworld_" + task_name.removesuffix("-v3").replace("-", "_")


class MetaworldTask:
    """One Meta-World MT50 task: success criterion + state I/O over the uniform obs.

    ``eval``/``goal_from_init`` are pure numpy (run in dataloader workers, no sim);
    ``build_state``/``restore`` touch the MuJoCo sim passed in as ``base``.
    """

    def __init__(self, task_name: str) -> None:
        if task_name not in MT50_TASKS:
            raise ValueError(f"Unknown Meta-World task '{task_name}'. Known: {MT50_TASKS}")
        self.task_name = task_name
        #: transcribed object-to-goal threshold, or ``None`` -> use the native flag.
        self.success_thresh: float | None = SUCCESS_THRESH.get(task_name)

    # -- success (pure numpy, sim-free) ------------------------------------------------

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Judge ``cur_state`` against ``goal_state`` (both full state vectors)."""
        cur = np.asarray(cur_state, dtype=np.float64)
        goal = np.asarray(goal_state, dtype=np.float64)
        obj_to_goal = float(np.linalg.norm(cur[OBJ] - cur[GOAL]))
        if self.success_thresh is not None:
            success = obj_to_goal <= self.success_thresh
        else:  # bespoke criterion: read Meta-World's own carried success flag
            success = bool(cur[SUCCESS_IDX] > 0.5)
        state_dist = float(np.linalg.norm(cur[:OBS_DIM] - goal[:OBS_DIM]))
        return EvalResult(
            success=success, metrics={"obj_to_goal": obj_to_goal, "state_dist": state_dist}
        )

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """A success state derived from ``init_state``: the object placed at the task
        goal, the native success flag set, velocities zeroed. Consistent only in the
        obs-head blocks ``eval`` reads (qpos is left as the init's)."""
        goal = np.asarray(init_state, dtype=np.float64).copy()
        goal[OBJ] = goal[GOAL]  # object at its target
        goal[SUCCESS_IDX] = 1.0  # native-flag tasks: mark success
        goal[STATE_HEAD:] = 0.0  # zero qpos/qvel tail is wrong for qpos, but only the
        # obs head is read by eval; restore of a synthetic goal is not used at plan time.
        return goal

    # -- state I/O (touch the sim; ``base`` is the Meta-World Sawyer env) ---------------

    def build_state(self, base: Any, mw_obs: np.ndarray, success: float) -> np.ndarray:
        """Assemble the state vector from the live sim: obs | success | qpos | qvel."""
        d = base.unwrapped.data
        return np.concatenate(
            [
                np.asarray(mw_obs, dtype=np.float64).ravel(),
                np.asarray([success], dtype=np.float64),
                np.asarray(d.qpos, dtype=np.float64).ravel(),
                np.asarray(d.qvel, dtype=np.float64).ravel(),
            ]
        )

    def restore(self, base: Any, state: np.ndarray) -> None:
        """Write a state vector back: qpos/qvel via ``set_env_state``, then rewrite the
        task goal (``_target_pos``) from the carried obs goal slice (``set_env_state``
        restores only qpos/qvel, so the goal would otherwise keep this reset's draw)."""
        state = np.asarray(state, dtype=np.float64)
        m = base.unwrapped.model
        nq, nv = int(m.nq), int(m.nv)
        qpos = state[STATE_HEAD : STATE_HEAD + nq]
        qvel = state[STATE_HEAD + nq : STATE_HEAD + nq + nv]
        base.unwrapped.set_env_state((np.asarray(qpos), np.asarray(qvel)))
        base.unwrapped._target_pos = np.asarray(state[GOAL], dtype=np.float64)


#: registry name -> task instance, for all 50 MT50 tasks.
TASKS: dict[str, MetaworldTask] = {slug(t): MetaworldTask(t) for t in MT50_TASKS}

"""Meta-World MT50 task object: state layout, success criterion, and state I/O.

Meta-World's 50 v3 tasks share ONE observation layout (a 39-dim vector with the
end-effector at ``obs[0:3]``, the first object at ``obs[4:7]``, and the task goal at
``obs[36:39]``), so a single :class:`MetaworldTask` parametrized by ``task_name`` covers
all of them — no per-task subclasses. It carries the four task operations the
:class:`~jepa_agent.envs.core.AgentEnv` wrapper composes: ``eval`` (success + metrics,
pure numpy), ``build_state``/``restore`` (touch the MuJoCo sim), and ``goal_from_init``
(a success state). :data:`TASKS` maps each registry name to an instance.

State vector — chosen so ``eval`` is pure-numpy and sim-free, and so ``restore``
reproduces the *recorded* scene exactly (not merely the arm/object pose)::

    [ mw_obs (39) | native_success (1) | mocap_pos (3) | qpos (nq) | qvel (nv) | rand_vec (nr) ]

Why each block:

* ``mw_obs`` — the 39-dim observation, including the task goal (``obs[36:39]``). ``eval``
  reads this head and nothing else, so success/metrics run in dataloader workers with no
  simulator.
* ``native_success`` — Meta-World's own per-task ``info["success"]`` flag (0/1). ``eval``'s
  verdict *is* this flag for all 50 tasks (see below).
* ``mocap_pos`` — ``data.mocap_pos`` for the ``mocap`` body: the arm's weld target. Actions
  are increments to it, so without restoring it the first action after a restore yanks the
  arm back toward ``hand_init_pos``.
* ``qpos``/``qvel`` — the recorded pose, restored via ``set_env_state`` (which touches only
  qpos/qvel). Widths come from the live sim, so they are never needed sim-free.
* ``rand_vec`` — the task-variation's frozen randomization vector. Each of MT1's 50
  variations positions the *scene bodies* (drawer base, coffee machine, ...) and the goal
  in ``reset_model`` from this vector; ``set_env_state`` does not touch them. Carrying it
  lets ``restore`` re-run the task's own ``reset_model`` for the exact recorded variation.

Success (a science constant, see ``docs/envs/metaworld.md``): the verdict is Meta-World's
own ``info["success"]``, carried in the state and read back by ``eval`` as
``cur[SUCCESS_IDX] > 0.5`` — exact for all 50 tasks and sim-free. (An earlier version
transcribed per-task object-to-goal distance thresholds; that mis-measured ~15 tasks that
judge the hand, a single axis, a weighted distance, or an offset object, so the transcribed
table was dropped in favor of the native flag, which every task computes itself.) The flag
is written by the collector from the live ``info`` at each step, and recomputed by the
wrapper via ``evaluate_state`` after a restore; because the verdict is the task's own,
``dset_final`` (goal = a demo's final, successful frame) and ``random_state`` are the valid
plan-time goal sources.
"""

from typing import Any

import numpy as np

from jepa_agent.envs.core import EvalResult

# -- state layout (fixed head; qpos/qvel/rand_vec widths are per-task, read via the sim) --
OBS_DIM = 39
SUCCESS_IDX = OBS_DIM  # native success flag sits right after the obs block
MOCAP = slice(OBS_DIM + 1, OBS_DIM + 4)  # data.mocap_pos (arm weld target), xyz
STATE_HEAD = OBS_DIM + 4  # qpos begins here (after obs | success | mocap)
HAND = slice(0, 3)  # end-effector xyz
OBJ = slice(4, 7)  # first object xyz (Meta-World's uniform obs layout)
GOAL = slice(36, 39)  # task goal / _target_pos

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


def _mocap_id(unwrapped: Any) -> int:
    """Index of the ``mocap`` body in ``data.mocap_pos`` (Sawyer has exactly one)."""
    return int(unwrapped.model.body_mocapid[unwrapped.data.body("mocap").id])


class MetaworldTask:
    """One Meta-World MT50 task: success criterion + state I/O over the uniform obs.

    ``eval``/``goal_from_init`` are pure numpy (run in dataloader workers, no sim);
    ``build_state``/``restore``/``native_success`` touch the MuJoCo sim passed in as
    ``base`` (the Meta-World Sawyer env).
    """

    def __init__(self, task_name: str) -> None:
        if task_name not in MT50_TASKS:
            raise ValueError(f"Unknown Meta-World task '{task_name}'. Known: {MT50_TASKS}")
        self.task_name = task_name

    # -- success (pure numpy, sim-free) ------------------------------------------------

    def eval(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Judge ``cur_state`` against ``goal_state``. The verdict is Meta-World's own
        native ``info["success"]`` flag, carried in ``cur_state`` (exact for all 50 tasks);
        ``obj_to_goal``/``state_dist`` are reported as diagnostics only, not the verdict."""
        cur = np.asarray(cur_state, dtype=np.float64)
        goal = np.asarray(goal_state, dtype=np.float64)
        success = bool(cur[SUCCESS_IDX] > 0.5)
        obj_to_goal = float(np.linalg.norm(cur[OBJ] - cur[GOAL]))
        state_dist = float(np.linalg.norm(cur[:OBS_DIM] - goal[:OBS_DIM]))
        return EvalResult(
            success=success, metrics={"obj_to_goal": obj_to_goal, "state_dist": state_dist}
        )

    def goal_from_init(self, init_state: np.ndarray) -> np.ndarray:
        """Not defined for Meta-World (goals come from dataset segments, ``task_source=dset``
        / ``dset_final``). A synthesized goal would place the object at the target only in the
        obs *head*, while ``qpos`` still holds its start pose — so restoring that state to
        render the goal image shows the object where it started, not at the goal (per-task
        ``qpos`` surgery would be needed to fix it). Like the OGBench cube, raise instead."""
        raise NotImplementedError(
            "Meta-World goals come from dataset segments (task_source=dset / dset_final); "
            "deriving a random goal from a single init state is not defined (qpos would keep "
            "the object's start pose, so the rendered goal image would be wrong)."
        )

    # -- state I/O (touch the sim; ``base`` is the Meta-World Sawyer env) ---------------

    def native_success(self, base: Any, mw_obs: np.ndarray) -> float:
        """Meta-World's own ``info["success"]`` for the live sim state (action-independent:
        success is a function of positions, so a zero action reproduces the step's flag)."""
        u = base.unwrapped
        zero = np.zeros(int(u.action_space.shape[0]), dtype=np.float32)
        _, info = u.evaluate_state(np.asarray(mw_obs, dtype=np.float64), zero)
        return float(info.get("success", 0.0))

    def build_state(self, base: Any, mw_obs: np.ndarray, success: float) -> np.ndarray:
        """Assemble the state vector from the live sim:
        obs | success | mocap_pos | qpos | qvel | rand_vec."""
        u = base.unwrapped
        d = u.data
        rand_vec = np.asarray(u._last_rand_vec, dtype=np.float64).ravel()
        return np.concatenate(
            [
                np.asarray(mw_obs, dtype=np.float64).ravel(),
                np.asarray([success], dtype=np.float64),
                np.asarray(d.mocap_pos[_mocap_id(u)], dtype=np.float64).ravel(),
                np.asarray(d.qpos, dtype=np.float64).ravel(),
                np.asarray(d.qvel, dtype=np.float64).ravel(),
                rand_vec,
            ]
        )

    def restore(self, base: Any, state: np.ndarray) -> None:
        """Reproduce the recorded *scene*, not just the arm/object pose. Re-run the task's
        own ``reset_model`` for the recorded variation (positions scene bodies + the goal),
        then restore the pose, the arm's mocap target, and the goal site.

        1. inject the recorded ``rand_vec`` and freeze it, then ``reset()`` — the per-task
           ``reset_model`` places the scene bodies and ``_target_pos`` from that vector;
        2. ``set_env_state((qpos, qvel))`` — the recorded arm + object pose;
        3. restore ``data.mocap_pos`` — else the first action increments from ``hand_init_pos``
           and yanks the arm home;
        4. rewrite ``_target_pos`` + the ``goal`` site from the recorded goal, then
           ``mj_forward`` so the observation and the rendered goal marker are consistent.
        """
        import mujoco

        state = np.asarray(state, dtype=np.float64)
        u = base.unwrapped
        m, d = u.model, u.data
        nq, nv = int(m.nq), int(m.nv)
        mocap = state[MOCAP]
        qpos = state[STATE_HEAD : STATE_HEAD + nq]
        qvel = state[STATE_HEAD + nq : STATE_HEAD + nq + nv]
        rand_vec = state[STATE_HEAD + nq + nv :]

        # 1. recorded task variation -> scene bodies + _target_pos via the task's reset_model
        u._freeze_rand_vec = True
        u._last_rand_vec = np.asarray(rand_vec, dtype=np.float64)
        u.reset()
        # 2. recorded arm + object pose (set_state forwards kinematics)
        u.set_env_state((np.asarray(qpos), np.asarray(qvel)))
        # 3. recorded arm weld target (actions are increments to data.mocap_pos)
        mid = _mocap_id(u)
        d.mocap_pos[mid] = np.asarray(mocap, dtype=np.float64)
        d.mocap_quat[mid] = np.array([1.0, 0.0, 1.0, 0.0])
        # 4. recorded goal, then re-place the visible goal site LAST — exactly as step() does
        #    (``do_simulation`` then ``_set_pos_site``). mj_forward recomputes site xpos from
        #    the kinematics, so the override must come *after* the forward or it is clobbered.
        u._target_pos = np.asarray(state[GOAL], dtype=np.float64)
        mujoco.mj_forward(m, d)
        for name, pos in u._target_site_config:
            d.site(name).xpos = np.asarray(pos, dtype=np.float64)[:3]


#: registry name -> task instance, for all 50 MT50 tasks.
TASKS: dict[str, MetaworldTask] = {slug(t): MetaworldTask(t) for t in MT50_TASKS}

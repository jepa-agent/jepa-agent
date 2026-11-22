"""Goal-blind egocentric PointMaze floors on a planning run's tasks and budget.

Run with --run PLAN_DIRECTORY --output floors.json. Uses task_spec.npz by
default; --regenerate selects recorded validation poses with the planner's RNG.
Only regeneration from .pth data needs torch; execution never creates a renderer.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from jepa_agent.envs.pointmaze.driving import DrivingDiagnostics, ReflexDrive
from jepa_agent.planning.pointmaze_sampling import recorded_pairs


def load_tasks(path, env_name):
    """Read only privileged poses and JSON metadata from TaskSpec.save's format."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["env_name"] != env_name:
            raise ValueError("task spec belongs to a different environment")
        starts, goals = data["state_0"], data["state_g"]
    validate_tasks(starts, goals, meta["params"])
    return starts, goals, meta


def validate_tasks(starts, goals, params):
    if (
        starts.ndim != 2
        or starts.shape[1] != 7
        or not len(starts)
        or goals.shape != starts.shape
        or not np.isfinite([starts, goals]).all()
    ):
        raise ValueError("expected nonempty finite (tasks, 7) start and goal poses")
    # PointMazeAgentEnv.reset accepts no per-episode kwargs.
    if len(params) != len(starts) or any(params):
        raise ValueError("PointMaze tasks require one empty params mapping per task")


def regenerate_tasks(states, lengths, cfg):
    pairs = recorded_pairs(
        states,
        lengths,
        goal_H=cfg["goal_H"],
        frameskip=cfg["frameskip"],
        min_goal_distance=cfg.get("min_goal_distance", 0.0),
        n_evals=cfg["n_evals"],
        rng=random.Random(cfg["seed"]),
    )
    steps = cfg["goal_H"] // cfg["frameskip"]
    starts = np.stack([states[e, s] for e, s in pairs])
    goals = np.stack([states[e, s + steps] for e, s in pairs])
    meta = dict(env_name=cfg["env"]["name"], goal_H=cfg["goal_H"], params=[{} for _ in pairs])
    validate_tasks(starts, goals, meta["params"])
    return starts, goals, meta


def step_budget(cfg, goal_H):
    frameskip = cfg["frameskip"]
    horizon = cfg.get("planner", {}).get("horizon_env_steps") or goal_H
    taken = cfg["agent"].get("n_taken_env_steps")
    taken = horizon if taken is None else taken
    if (
        frameskip < 1
        or horizon < 1
        or taken < 1
        or cfg["max_replans"] < 1
        or horizon % frameskip
        or taken % frameskip
    ):
        raise ValueError("positive horizons and taken steps must be divisible by frameskip")
    return int(cfg["max_replans"] * taken)


def trajectory_metrics(states, goal, contacts, radius):
    """States include reset (step 0); contacts describe post-action env steps."""
    states, goal, contacts = map(np.asarray, (states, goal, contacts))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    if len(states) != len(contacts) + 1 or not len(contacts):
        raise ValueError("need reset plus one state per executed step")
    distances = np.linalg.norm(states[:, :2] - goal[:2], axis=1)
    success = distances < radius
    strict = distances < 0.5
    angle = np.abs((states[:, 4] - goal[4] + np.pi) % (2 * np.pi) - np.pi)
    pose = success & (angle <= np.pi / 6)
    return dict(
        anytime_success=bool(success.any()),
        anytime_strict_0_5_success=bool(strict.any()),
        final_success=bool(success[-1]),
        anytime_pose_success_30deg=bool(pose.any()),
        final_pose_success_30deg=bool(pose[-1]),
        first_success_step=int(np.flatnonzero(success)[0]) if success.any() else None,
        path_length=float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
        wall_contact_share=float(contacts.mean()),
    )


def rollout(env, start, *, policy, policy_seed, env_seed, budget):
    """The policy and simulator receive no evaluation goal; always exhaust budget."""
    if policy not in ("reflex", "random"):
        raise ValueError(f"unknown policy {policy}")
    rng = np.random.RandomState(policy_seed)
    reflex = ReflexDrive(rng) if policy == "reflex" else None
    env.seed(env_seed)
    env.set_init_state(start)
    _, initial = env.reset()
    states = [np.asarray(initial).copy()]
    actions = []
    diagnostics = DrivingDiagnostics()
    for _ in range(budget):
        action = reflex.action(env) if reflex else rng.uniform(env.action_low, env.action_high)
        if np.any(action < env.action_low) or np.any(action > env.action_high):
            raise ValueError("baseline emitted an out-of-bounds action")
        _, _, _, info = env.step(action)
        states.append(np.asarray(info["state"]).copy())
        actions.append(action)
        diagnostics.record(env, action)
    contacts = (np.asarray(diagnostics.clearances) <= 0.02) | diagnostics.contacts
    return np.asarray(states), np.asarray(actions), contacts


def means(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def evaluate(env, starts, goals, cfg, goal_H, policy_seeds, include_rows=False, rollout_dir=None):
    budget = step_budget(cfg, goal_H)
    results = {}
    for policy in ("reflex", "random"):
        all_rows, per_seed = [], []
        for seed in policy_seeds:
            seed_rows = []
            for task, (start, goal) in enumerate(zip(starts, goals, strict=True)):
                states, actions, contacts = rollout(
                    env,
                    start,
                    policy=policy,
                    policy_seed=seed,
                    env_seed=cfg["seed"] * task + 1,
                    budget=budget,
                )
                row = trajectory_metrics(states, goal, contacts, env.success_radius)
                seed_rows.append(row)
                all_rows.append(dict(task=task, policy_seed=seed, **row))
                if rollout_dir is not None:
                    rollout_dir.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        rollout_dir / f"{policy}_seed{seed}_task{task}.npz",
                        states=states[None],
                        exec_actions=actions[None],
                    )
            per_seed.append(dict(policy_seed=seed, **means(seed_rows)))
        metric_rows = [
            {k: v for k, v in row.items() if k not in ("task", "policy_seed")} for row in all_rows
        ]
        results[policy] = dict(
            n_tasks=len(starts),
            n_episodes=len(all_rows),
            means=means(metric_rows),
            per_seed=per_seed,
        )
        if include_rows:
            results[policy]["tasks"] = all_rows
    return results


def build_env(cfg, manifest=None):
    # Reuse the planner constructor, bypass only its rendering reset/step wrapper.
    from jepa_agent.envs.pointmaze.manifest import CONTRACT_KEYS, validate_environment
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    if cfg["env"]["name"] != "point_maze":
        raise ValueError("baselines require env.name=point_maze")
    kwargs = dict(cfg["env"].get("kwargs", {}))
    if manifest is not None:
        for key in (*CONTRACT_KEYS, "maze"):
            if key not in ("action_low", "action_high", "dynamics_version"):
                kwargs.setdefault(key, manifest[key])
        if cfg["frameskip"] != manifest["frameskip"]:
            raise ValueError("planning frameskip disagrees with manifest")
    env = PointMazeAgentEnv(**kwargs).env
    try:
        if env.view != "egocentric" or env.action_mode != "unicycle":
            raise ValueError("reflex baseline requires egocentric unicycle dynamics")
        if manifest is not None:
            validate_environment(manifest, env)
    except Exception:
        env.close()
        raise
    return env


def main(argv=None):
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Planning run directory")
    parser.add_argument("--config", type=Path, help="Resolved planning YAML; overrides run config")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--task-spec", type=Path)
    sources.add_argument("--regenerate", action="store_true")
    parser.add_argument("--manifest", type=Path, help="Matching collection's manifest.json")
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-task", action="store_true")
    parser.add_argument(
        "--rollout-dir", type=Path, help="Optional NPZs for render_pointmaze_rollout.py"
    )
    args = parser.parse_args(argv)
    config_path = args.config or args.run / "resolved_config.yaml"
    if not config_path.exists() and args.config is None:
        config_path = args.run / ".hydra/config.yaml"
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(cfg, dict):
        raise ValueError("expected a resolved planning config mapping")
    if len(set(args.policy_seeds)) != len(args.policy_seeds):
        parser.error("policy seeds must be distinct")
    if any(seed < 0 or seed >= 2**32 for seed in args.policy_seeds):
        parser.error("policy seeds must be in [0, 2**32)")
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    if args.regenerate:
        import torch

        from jepa_agent.envs.pointmaze.manifest import read_manifest
        from jepa_agent.hub import resolve_data_path

        if cfg.get("task_source") != "pointmaze_recorded":
            raise ValueError("regeneration requires task_source=pointmaze_recorded")
        dataset = cfg["dataset"]
        root = resolve_data_path(dataset["valid_data_path"])
        if root.resolve() == resolve_data_path(dataset["data_path"]).resolve():
            raise ValueError("validation collection must be independent of training")
        manifest = read_manifest(root)
        states = (
            torch.load(root / "states.pth", map_location="cpu", weights_only=True).float().numpy()
        )
        lengths = torch.load(
            root / "seq_lengths.pth", map_location="cpu", weights_only=True
        ).numpy()
        n = dataset.get("n_rollout") or len(states)
        starts, goals, meta = regenerate_tasks(states[:n], lengths[:n], cfg)
        source = dict(kind="recorded", valid_data=str(root))
    else:
        path = args.task_spec or args.run / "task_spec.npz"
        starts, goals, meta = load_tasks(path, cfg["env"]["name"])
        source = dict(kind="file", path=str(path))
    env = build_env(cfg, manifest)
    try:
        report = dict(
            schema_version=1,
            task_source=source,
            task_seed=cfg["seed"],
            goal_H=meta["goal_H"],
            frameskip=cfg["frameskip"],
            budget_env_steps=step_budget(cfg, meta["goal_H"]),
            success_radius=env.success_radius,
            policy_seeds=args.policy_seeds,
            physics_steps_per_env_step=env.frame_skip,
            physics_timestep=env.model.opt.timestep,
            env_config=cfg["env"],
            manifest=manifest,
            results=evaluate(
                env,
                starts,
                goals,
                cfg,
                meta["goal_H"],
                args.policy_seeds,
                args.per_task,
                args.rollout_dir,
            ),
        )
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Pytest-free, process-isolated driver for the Meta-World acceptance checks (PR #18).

Mirrors tests/envs/test_metaworld.py but (a) needs only numpy/torch/metaworld (the
container venv has no pytest) and (b) runs each check in its OWN spawned subprocess, so a
fresh EGL/MuJoCo context is created each time — running many renderers in one process
segfaults MuJoCo's EGL backend. A child segfault is caught (nonzero exitcode) and reported
per task instead of killing the whole run.

  python accept_mw_standalone.py            # drawer replay + all-50 verdict==native
  TASKS=drawer-open-v3,reach-v3 python ...  # subset for the verdict check
"""

import multiprocessing as mp
import os
import sys
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


# -- workers (each runs in a fresh spawned process) ------------------------------------


def _replay_worker(q) -> None:
    import numpy as np
    import torch

    from jepa_agent.data.envs.metaworld_collect import collect
    from jepa_agent.envs.metaworld import state as mw
    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv

    task = "drawer-open-v3"
    with tempfile.TemporaryDirectory() as d:
        collect(task, d, n_episodes=1, image_size=84, max_steps=60, seed=0)
        states = torch.load(f"{d}/states.pth").numpy()[0]
        actions = torch.load(f"{d}/actions.pth").numpy()[0]
        seqlen = int(torch.load(f"{d}/seq_lengths.pth")[0])
        rec = torch.load(f"{d}/obses/episode_000.pth").numpy()
    env = MetaworldAgentEnv(task=mw.slug(task), image_size=84, max_episode_steps=200)
    try:
        _, s0 = env.reset(seed=0, state=states[0])
        d0 = float(np.abs(s0[: mw.OBS_DIM] - states[0, : mw.OBS_DIM]).max())
        obses, sts = env.step(actions[: seqlen - 1])
        dstate = float(np.abs(sts[:, : mw.OBS_DIM] - states[1:seqlen, : mw.OBS_DIM]).max())
        vis = obses["visual"].astype(np.int32)
        pix = float(np.abs(vis - rec[1:seqlen].astype(np.int32)).mean())
    finally:
        env.close()
    ok = d0 < 5e-3 and dstate < 2e-2 and pix < 2.0
    q.put(("replay", ok, f"max|Δobs0|={d0:.4g} replay max|Δobs|={dstate:.4g} mean|Δpix|={pix:.4g}"))


def _verdict_worker(task, q) -> None:
    import numpy as np
    from metaworld.policies import ENV_POLICY_MAP

    from jepa_agent.envs.metaworld import state as mw
    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv

    if task not in ENV_POLICY_MAP:
        q.put((task, None, "no oracle"))
        return
    env = MetaworldAgentEnv(task=mw.slug(task), image_size=84, max_episode_steps=200)
    try:
        sim = env.env
        sim.set_task(env._tasks[0])
        sim.reset()
        mwt = env._task
        policy = ENV_POLICY_MAP[task]()
        mw_obs = env._mw_obs()
        last = mwt.build_state(sim, mw_obs, mwt.native_success(sim, mw_obs))
        for _ in range(40):
            a = np.clip(np.asarray(policy.get_action(mw_obs), dtype=np.float32), -1, 1)
            out = sim.step(a)
            mw_obs = np.asarray(out[0], dtype=np.float64)
            info = out[4] if len(out) == 5 else out[3]
            st = mwt.build_state(sim, mw_obs, mwt.native_success(sim, mw_obs))
            if mwt.eval(st, st).success != bool(info["success"]):
                q.put((task, False, "live verdict != info['success']"))
                return
            last = st
            if info["success"]:
                break
        _, restored = env.reset(seed=0, state=last)
        if mwt.eval(restored, restored).success != bool(last[mw.SUCCESS_IDX] > 0.5):
            q.put((task, False, "verdict changed after restore"))
            return
        q.put((task, True, f"final_success={bool(last[mw.SUCCESS_IDX] > 0.5)}"))
    finally:
        env.close()


# -- driver ---------------------------------------------------------------------------


def run_isolated(target, *args):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=target, args=(*args, q))
    p.start()
    p.join()
    if p.exitcode != 0:
        return (args[0] if args else "check", False, f"CRASH exitcode={p.exitcode}")
    return q.get()


def main() -> int:
    from jepa_agent.envs.metaworld import state as mw

    tasks_env = os.environ.get("TASKS")
    tasks = tasks_env.split(",") if tasks_env else list(mw.MT50_TASKS)

    print("===== replay-tracks (drawer-open) =====", flush=True)
    _, ok, msg = run_isolated(_replay_worker)
    print(f"[replay] {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
    failures = [] if ok else ["replay"]

    print(f"===== verdict==native over {len(tasks)} tasks =====", flush=True)
    n_ok = n_skip = 0
    for task in tasks:
        _, res, msg = run_isolated(_verdict_worker, task)
        if res is None:
            n_skip += 1
            tag = "SKIP"
        elif res:
            n_ok += 1
            tag = "OK"
        else:
            failures.append(task)
            tag = "FAIL"
        print(f"[verdict] {task}: {tag}  {msg}", flush=True)

    print(f"\n[summary] replay={'PASS' if ok else 'FAIL'}  "
          f"verdict OK={n_ok} SKIP={n_skip} FAIL={len(failures) - (0 if ok else 1)}")
    if failures:
        print(f"[summary] FAILURES: {failures}")
        return 1
    print("==> ALL ACCEPTANCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

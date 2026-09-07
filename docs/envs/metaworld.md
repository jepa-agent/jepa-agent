# Meta-World (MT50)

The 50 Meta-World v3 manipulation tasks (a Sawyer arm on `mujoco>=3.2`), one
task per env instance selected by `task_name`
(`jepa_agent.envs.metaworld.MetaworldAgentEnv`). Built on Gymnasium Meta-World's
`MT1(task_name)`; the scripted oracle for demo collection is
`metaworld.policies.ENV_POLICY_MAP[task_name]`. Rendering uses the native
`mujoco.Renderer` (`update_scene(camera=...)`), which also gives multi-camera
and depth for collection; the default camera is `corner`.

| | |
|---|---|
| registry name | `metaworld` (task chosen by `kwargs.task_name`, e.g. `drawer-open-v3`) |
| state | `concat(mw_obs[39], qpos, qvel, [success])` (raw; dim varies per task). The 39-dim MW obs carries the task goal at `obs[-3:]`; the trailing scalar is Meta-World's native per-step `success` flag. |
| action | 4-D end-effector delta + gripper, in [−1, 1] |
| observation | `visual` uint8 HWC (`render_size`, default 224; needs a GL backend — `MUJOCO_GL=egl` on GPU, `osmesa` headless), `proprio` = hand xyz + gripper (`proprio_mode=hand4`) or the full MW obs (`full39`) |
| shift axes | none yet (`SUPPORTED_SHIFT_AXES = frozenset()`); visual corruption still applies via the boundary `CorruptionWrapper` |
| per-sample `update_env` | none (no-op) |
| dataset | `jepa_agent.data.envs.metaworld` — variable-length tensor episodes (states/actions/proprios/obses), padding-aware stats |
| collection | `scripts/collect_metaworld.py` — scripted-expert demos (optional multi-camera / depth / action-noise / `full39` proprio / train-test split) |
| vectorization | no gymnasium surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

## Success criterion

```
success  iff  cur_state[-1] > 0.5      # Meta-World's own per-task info["success"]
```

- Success is **Meta-World's native, per-task criterion** — an environment-space test
  (e.g. drawer-open is `‖handle − target‖ ≤ 0.03`, button-press `≤ 0.02`, pick-place
  `≤ 0.07`, reach `‖tcp − target‖ ≤ 0.05`), computed by the sim each step and carried as
  the last state dim. This is authoritative and exact for **all 50 tasks** (including
  reach/contact tasks that aren't a simple object-to-goal distance). It is **not** a
  raw-state L2 match against the goal (that would reward reproducing the demo's joint
  angles, not actually completing the task).
- `eval_state` also reports a continuous **`obj_to_goal`** metric = `‖obs[4:7] − obs[36:39]‖`
  (object-1 position → task goal). This is a "how far from the goal" diagnostic: it equals
  the true criterion for single-object manipulation tasks (drawer, pick-place, push, …),
  and is only approximate or not meaningful for reach (no object; uses the tcp) and the few
  two-object / single-axis tasks. **`success` is the authoritative signal; `obj_to_goal` is
  a diagnostic.**
- Making success a pure function of state requires the goal in the state (it's in
  `obs[36:39]`, present because MT1 is fully observable) and a restore that rewrites the
  goal: `set_env_state((qpos, qvel))` alone drops `_target_pos`, so `_prepare` writes it
  back from `obs[36:39]` — otherwise `sample_random_init_goal_states` + `prepare` would land
  on a different (re-randomized) goal.

The criterion is a science constant — planning success rates are only comparable across
runs if it never drifts. Pinned by `tests/envs/test_metaworld.py::TestSuccessCriterion`;
change it only with a CHANGELOG entry.

## Collecting demos

The scripted expert (`metaworld.policies.ENV_POLICY_MAP[task_name]`) writes a dataset the loader reads:

```bash
python scripts/collect_metaworld.py --task drawer-open-v3 --n_episodes 2 --viz
```

Writes `$DATASET_DIR/metaworld_<slug>/` (slug = task with `-v3` stripped, `-`→`_`): `states.pth`,
`actions.pth`, `proprios.pth`, `seq_lengths.pth`, `obses/episode_XXX.pth` (seq_len,H,W,C uint8), and —
with `--viz` — one `viz_<slug>_<cam>.gif` per view. Options: `--cameras corner,topview,gripperPOV`
(multi-view; extra views → `obses_<cam>/`, one gif each), `--depth` (per-camera depth → `depths_<cam>/`),
`--action_noise <σ>` (Gaussian on the oracle action → noisy/sub-optimal demos), `--proprio_mode
{hand4,full39}` (hand xyz+gripper vs the full MW obs), `--task_split {train,test}`, `--render_size`.
Needs a GL backend (`MUJOCO_GL=egl` on GPU, `osmesa` headless).

`--task_split` selects the pool of goal variations. `MT1` provides 50 train goals and no native
test split, so `test` draws a disjoint held-out set from a second `MT1` on a separate seed stream —
both splits keep `MT1`'s fully-observable semantics (we do not use `ML1`, which would flip
`partially_observable` and change the observation).

## Training & planning

Point `configs/dataset/metaworld.yaml`'s `data_path` at a collected task dir (default
`metaworld_drawer_open`), then use the standard entry points:

```bash
# world model
python projects/adajepa/train.py env=metaworld dataset=metaworld
# planning eval (frozen checkpoint)
python projects/adajepa/plan.py env=metaworld dataset=metaworld ckpt_path=<run>/checkpoints/model_final.pt \
    goal_source=random_state goal_H=5 n_evals=3
```

`goal_source=dset` reaches a demo's final state; `random_state` binds a random init/goal pair via
`sample_random_init_goal_states` + `prepare`. Planning output (metrics `logs.json`, per-iter logs, and —
with `decode_for_viz=true n_plot_samples>0` — sim-vs-decoder rollout videos) lands under the entry
point's hydra run dir (`outputs/plan/...`).

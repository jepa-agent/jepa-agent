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
| state | `concat(qpos, qvel)` (raw; dim varies per task — drawer 20, reach 31, …) |
| action | 4-D end-effector delta + gripper, in [−1, 1] |
| observation | `visual` uint8 HWC (`render_size`, default 224; needs a GL backend — `MUJOCO_GL=egl` on GPU, `osmesa` headless), `proprio` = hand xyz + gripper (`proprio_mode=hand4`) or the full MW obs (`full39`) |
| shift axes | none yet (`SUPPORTED_SHIFT_AXES = frozenset()`); visual corruption still applies via the boundary `CorruptionWrapper` |
| per-sample `update_env` | none (no-op) |
| dataset | `jepa_agent.data.envs.metaworld` — variable-length tensor episodes (states/actions/proprios/obses), padding-aware stats |
| collection | `scripts/collect_metaworld.py` — scripted-expert demos (optional multi-camera / depth / action-noise / `full39` proprio / train-test split) |
| vectorization | no gymnasium surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

## Success criterion

```
success  iff  ‖goal_state − cur_state‖ < success_eps   (default 0.03, raw full state)
```

- Goal-reaching in raw state space (the same convention as point_maze, but on
  the full `qpos‖qvel` rather than position only). `success_eps` is a wrapper
  kwarg; the default 0.03 is the science constant.
- Meta-World also emits its own per-step task `success` in the sim step info
  (the env's internal goal), but that is not a pure function of
  `(goal_state, cur_state)`, so it is not the `eval_state` criterion; it is
  used by the collector's `stop_on_success`.

This threshold is a science constant — planning success rates are only
comparable across runs if it never drifts. Pinned by
`tests/envs/test_metaworld.py::TestSuccessCriterion`; change either only
together, with a CHANGELOG entry.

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

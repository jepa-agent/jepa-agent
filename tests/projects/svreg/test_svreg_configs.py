"""The SVReg project configs compose on top of the packaged tree, and the paper
configs carry the settings selected for the paper's Table 1."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "svreg" / "configs"
TASKS = {"pusht": "pusht", "umaze": "point_maze", "medium": "point_maze_medium"}

# (task, method): (floor weight, encoder lr, slow weight, covariance weight)
PAPER = {
    ("umaze", "svreg"): (100.0, 1e-4, None, None),
    ("umaze", "slow_svreg"): (100.0, 1e-4, 0.01, None),
    ("umaze", "vicreg"): (1.0, 1e-3, None, 0.04),
    ("medium", "svreg"): (30.0, 1e-4, None, None),
    ("medium", "slow_svreg"): (10.0, 1e-3, 0.1, None),
    ("medium", "vicreg"): (0.1, 1e-4, None, 0.004),
    ("pusht", "svreg"): (100.0, 1e-4, None, None),
    ("pusht", "slow_svreg"): (100.0, 1e-4, 0.01, None),
    ("pusht", "vicreg"): (1.0, 1e-5, None, 0.04),
    # easy goals, where Table 1 selected a different setting
    ("umaze", "svreg_easy"): (10.0, 5e-4, None, None),
    ("medium", "svreg_easy"): (100.0, 1e-4, None, None),
    ("medium", "slow_svreg_easy"): (10.0, 1e-5, 0.1, None),
}
# the paper's top-down collections on the Hub (training data and planning tasks)
MAZE_DATA = {
    "umaze": "hf://jepa-agent/point_maze_umaze_paper5k@0cd03cef8392c09344b862541e2fdd88d7400e35",
    "medium": "hf://jepa-agent/point_maze_medium_paper20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d",
}
SHARED_ARMS = ["sigreg", "vicreg", "svreg", "slow_svreg", "slow_svreg_id"]
# first-person mazes: (maze, goals): (encoder lr, steps, goal steps, min goal distance)
EGO = {
    ("umaze", "easy"): (1e-4, 10000, 25, 0.0),
    ("umaze", "hard"): (5e-4, 10000, 50, 4.0),
    ("medium", "easy"): (1e-4, 20000, 25, 0.0),
    ("medium", "hard"): (5e-4, 20000, 50, 6.0),
}


def make_cfg(name):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name)


def check_task(cfg, task):
    assert cfg.env.name == TASKS[task]
    assert cfg.model.encoder.dim == 128
    assert cfg.training.mixed_precision == "no"
    assert cfg.training.batch_size == 32
    assert cfg.training.max_steps == {"pusht": 50000, "umaze": 10000, "medium": 20000}[task]
    assert cfg.dataset.normalize_action is (task == "pusht")
    gem = cfg.model.encoder._target_.endswith("SmallResNetGeM")
    assert gem is (task == "pusht")
    if gem:
        assert cfg.model.encoder.gem_p == 1.0


@pytest.mark.parametrize(("task", "method"), sorted(PAPER))
def test_paper_config_carries_selected_setting(task, method):
    cfg = make_cfg(f"paper/{task}/{method}")
    check_task(cfg, task)
    if task in MAZE_DATA:
        # one preskipped trajectory: each stored action packs five raw ones
        assert cfg.dataset.data_path == MAZE_DATA[task]
        assert cfg.frameskip == 1
        assert cfg.training.validate_every_x_epoch == 0
    weight, lr, slow, covar = PAPER[(task, method)]
    floor = cfg.model.objective.losses.variance_floor
    assert floor.weight == weight
    assert floor.form == ("per-dim" if method == "vicreg" else "sliced")
    assert (floor.num_slices, floor.std, floor.epsilon) == (128, "torch-std", 0.0)
    # the paper's sampler: a fresh window order each epoch from seed + 9999
    assert cfg.training.reshuffle_each_epoch is True
    assert cfg.training.reshuffle_seed_offset == 9999
    assert floor.slice_seed == 20260915
    assert float(cfg.training.encoder_lr) == lr
    if slow is not None:
        assert floor.slow_weight == pytest.approx(1 / weight) == slow
        assert (floor.slow_groups, floor.slow_blocks) == (8, 1)
        predictor = cfg.model.predictor
        assert (predictor.skip, predictor.skip_fixed, predictor.skip_gate_init) == (
            "identity",
            True,
            0.1,
        )
    else:
        assert floor.slow_groups == 0 and cfg.model.predictor.get("skip") is None
    if covar is not None:
        assert cfg.model.objective.losses.covar.weight == pytest.approx(0.04 * weight) == covar
    assert cfg.model.objective.losses.pred_mse.target == "online"


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize("arm", SHARED_ARMS)
def test_shared_recipe_uses_one_setting_per_task(task, arm):
    cfg = make_cfg(f"shared_recipe/{task}/{arm}")
    check_task(cfg, task)
    if task in MAZE_DATA:  # main's collections, at model frameskip 5
        assert cfg.dataset.data_path.endswith(f"/{TASKS[task]}") and cfg.frameskip == 5
    assert float(cfg.training.encoder_lr) == (5e-4 if task == "medium" else 1e-4)
    losses = cfg.model.objective.losses
    if arm == "sigreg":
        assert "sigreg" in losses and "variance_floor" not in losses
    else:
        assert losses.variance_floor.weight == 10.0
    assert ("inverse_dynamics" in losses) is (arm == "slow_svreg_id")
    assert cfg.training.reshuffle_each_epoch is False  # measured with main's default order


def plan_protocol(cfg):
    p = cfg.planner
    return (
        p.num_samples,
        p.topk,
        p.opt_steps,
        p.horizon_env_steps,
        cfg.goal_H,
        cfg.max_replans,
        cfg.agent.n_taken_env_steps,
        cfg.n_evals,
        cfg.task_source,
        cfg.success_check,
        cfg.objective.mode,
    )


def test_pusht_planning_protocol_and_bounds():
    pytest.importorskip("torch")  # the action-space and PushT imports need torch
    from jepa_agent.agents.action_space import ActionSpaceSpec
    from jepa_agent.data.envs.pusht import ACTION_MEAN, ACTION_STD

    paper = make_cfg("paper/plan_pusht")
    shared = make_cfg("shared_recipe/plan_pusht")
    assert plan_protocol(paper) == (
        200,
        30,
        30,
        25,
        25,
        20,
        5,
        50,
        "dset",
        "block_end",
        "staged",
    )
    assert paper.objective.alpha == 1
    spec = ActionSpaceSpec(
        env_action_dim=2,
        frameskip=5,
        action_mean=ACTION_MEAN.numpy(),
        action_std=ACTION_STD.numpy(),
    )
    low, high = spec.model_bounds(list(paper.raw_action_low), list(paper.raw_action_high))
    assert low.tolist() == pytest.approx([-4.0] * 10, abs=1e-3)
    assert high.tolist() == pytest.approx([4.0] * 10, abs=1e-3)
    assert shared.raw_action_low is None and shared.raw_action_high is None
    assert plan_protocol(shared) == plan_protocol(paper)


@pytest.mark.parametrize("goals", ["hard", "easy"])
@pytest.mark.parametrize("task", ["umaze", "medium"])
def test_maze_planning_matches_raw_action_training(monkeypatch, task, goals):
    monkeypatch.setenv("DATASET_DIR", "/data")
    cfg = make_cfg(f"paper/plan_{task}" + ("_easy" if goals == "easy" else ""))
    assert cfg.env.name == TASKS[task]
    # tasks come from main's raw-step collection (2-D actions), not the preskipped paper data
    assert cfg.dataset.data_path == f"/data/{TASKS[task]}"
    assert cfg.dataset.normalize_action is False
    assert cfg.frameskip == 5  # the env runs raw 2-D actions; five make one 10-D model action
    assert list(cfg.raw_action_low) == [-1.0, -1.0] and list(cfg.raw_action_high) == [1.0, 1.0]
    steps = 50 if goals == "hard" else 25
    if goals == "hard":
        assert cfg.min_start_measures.goal_distance == 3.0
    else:
        assert not cfg.min_start_measures
    assert plan_protocol(cfg) == (200, 30, 30, steps, steps, 20, 5, 50, "file", "block_end", "all")
    # the paper's tasks, in the same repo and revision as the training data
    assert cfg.task_spec_path == f"{MAZE_DATA[task]}/tasks/{goals}_seed{cfg.seed}.npz"


@pytest.mark.parametrize("method", ["svreg", "slow_svreg"])
@pytest.mark.parametrize(("maze", "goals"), sorted(EGO))
def test_first_person_paper_configs(monkeypatch, maze, goals, method):
    monkeypatch.setenv("DATASET_DIR", "/data")
    lr, steps, goal_h, min_distance = EGO[(maze, goals)]
    cfg = make_cfg(f"paper/ego_{maze}/{method}_{goals}")
    assert cfg.env.kwargs.view == "egocentric" and cfg.env.kwargs.wall_style == "unique"
    assert cfg.dataset._target_.endswith("load_point_maze_ego_train_val")
    assert cfg.dataset.data_path == f"/data/point_maze_ego_{maze}_unique"
    assert cfg.dataset.normalize_action is False
    assert cfg.frameskip == 1
    assert cfg.model.proprio_encoder is None
    assert cfg.model.encoder._target_.endswith("SmallResNet") and cfg.model.encoder.dim == 128
    assert (cfg.training.batch_size, cfg.training.mixed_precision) == (32, "no")
    assert cfg.training.max_steps == steps
    assert cfg.training.validate_every_x_epoch == 0
    assert (cfg.training.reshuffle_each_epoch, cfg.training.reshuffle_seed_offset) == (True, 9999)
    assert float(cfg.training.optimizers.encoder.lr) == lr
    floor = cfg.model.objective.losses.variance_floor
    assert (floor.weight, floor.form, floor.num_slices, floor.slice_seed) == (
        10.0,
        "sliced",
        128,
        20260915,
    )
    assert cfg.model.objective.losses.pred_mse.target == "online"
    if method == "slow_svreg":
        assert (floor.slow_groups, floor.slow_blocks, floor.slow_weight) == (8, 1, 0.1)
        predictor = cfg.model.predictor
        assert (predictor.skip, predictor.skip_fixed, predictor.skip_gate_init) == (
            "identity",
            True,
            0.1,
        )
    else:
        assert floor.slow_groups == 0 and cfg.model.predictor.get("skip") is None

    plan = make_cfg(f"paper/plan_ego_{maze}_{goals}")
    assert plan.env.kwargs == cfg.env.kwargs
    assert (cfg.env.kwargs.maze_scale, cfg.env.kwargs.success_radius) == (2.0, 1.0)
    assert plan.dataset.data_path == cfg.dataset.data_path
    assert plan.dataset._target_.endswith("load_point_maze_ego_planning")
    assert plan.frameskip == 5
    assert plan.min_goal_distance == min_distance
    assert list(plan.raw_action_low) == [-1.0, -1.0] and list(plan.raw_action_high) == [1.0, 1.0]
    assert plan_protocol(plan) == (
        200,
        30,
        30,
        goal_h,
        goal_h,
        20,
        5,
        50,
        "pointmaze_recorded",
        "block_end",
        "all",
    )
    assert (plan.objective.alpha, plan.objective.base) == (0, 2)
    assert cfg.env.name == plan.env.name == TASKS[maze]


@pytest.mark.parametrize("maze", ["umaze", "medium"])
def test_first_person_cosine_configs(monkeypatch, maze):
    goals = "hard"
    monkeypatch.setenv("DATASET_DIR", "/data")
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        paper = compose(
            config_name=f"paper/ego_{maze}/slow_svreg_{goals}",
            return_hydra_config=True,
        )
        cosine = compose(
            config_name=f"cosine/ego_{maze}/slow_svreg_{goals}",
            return_hydra_config=True,
        )
    # run dir keeps the common pattern and resolves to a separate folder per config name
    pattern = "outputs/svreg/${hydra:job.config_name}/seed${training.seed}"
    paper_run = OmegaConf.to_container(paper.hydra.run, resolve=False)
    cosine_run = OmegaConf.to_container(cosine.hydra.run, resolve=False)
    assert isinstance(paper_run, dict) and isinstance(cosine_run, dict)
    assert paper_run["dir"] == cosine_run["dir"] == pattern
    assert cosine.hydra.job.config_name == f"cosine/ego_{maze}/slow_svreg_{goals}"
    assert cosine.hydra.job.config_name != paper.hydra.job.config_name

    with open_dict(paper):
        del paper.hydra
    with open_dict(cosine):
        del cosine.hydra
    paper_dict = OmegaConf.to_container(paper, resolve=True)
    cosine_dict = OmegaConf.to_container(cosine, resolve=True)
    assert isinstance(paper_dict, dict) and isinstance(cosine_dict, dict)

    assert cosine_dict["training"]["max_steps"] == 40000
    assert cosine_dict["training"]["lr_schedule"] == {
        "type": "warmup_cosine",
        "warmup_fraction": 0.05,
        "final_fraction": 0.1,
    }
    assert paper_dict["training"]["lr_schedule"] is None

    for key in ("max_steps", "lr_schedule"):
        paper_dict["training"].pop(key)
        cosine_dict["training"].pop(key)
    assert cosine_dict == paper_dict


def test_reacher_paper_configs():
    cfg = make_cfg("paper/reacher/svreg")
    assert cfg.env.name == "dmc_reacher_hard"
    assert cfg.dataset.data_path.startswith("hf://jepa-agent/dmc_reacher_hard_paper5k@")
    assert (cfg.dataset.normalize_action, cfg.dataset.window_stride, cfg.frameskip) == (False, 5, 5)
    assert cfg.dataset.action_repeat == cfg.env.kwargs.action_repeat == 1
    assert cfg.env.kwargs.floor_texture_anchor == "corner"
    assert cfg.model.encoder._target_.endswith("SmallResNet")
    assert (cfg.model.encoder.dim, cfg.model.encoder.pool, cfg.model.image_size) == (
        128,
        "avg",
        128,
    )
    assert cfg.dataset.transform.img_size == 128
    assert cfg.model.proprio_encoder is None
    assert (cfg.training.batch_size, cfg.training.mixed_precision) == (32, "bf16")
    assert cfg.training.max_steps == 50000
    assert (cfg.training.reshuffle_each_epoch, cfg.training.validate_every_x_epoch) == (True, 0)
    assert cfg.training.val_batches_per_log == 0
    assert float(cfg.training.optimizers.encoder.lr) == 1e-4
    floor = cfg.model.objective.losses.variance_floor
    assert (floor.weight, floor.form, floor.num_slices) == (100.0, "sliced", 128)
    assert (floor.std, floor.epsilon, floor.slice_seed) == ("sqrt-var", 1e-4, 20260908)
    assert cfg.model.objective.losses.pred_mse.target == "online"

    plan = make_cfg("paper/plan_reacher")
    assert plan.env.kwargs == cfg.env.kwargs
    assert plan.dataset.data_path == cfg.dataset.data_path
    assert plan.dataset.transform.img_size == cfg.model.image_size
    assert plan.dataset.normalize_action is False
    assert list(plan.raw_action_low) == [-1.0, -1.0] and list(plan.raw_action_high) == [1.0, 1.0]
    assert plan_protocol(plan) == (200, 30, 30, 50, 50, 20, 5, 100, "dset", "every_env_step", "all")


PAPER_TRAIN_CONFIGS = sorted(
    str(p.relative_to(CONFIG_DIR).with_suffix(""))
    for p in (CONFIG_DIR / "paper").glob("*/*.yaml")
    if p.stem != "common"
)


@pytest.mark.parametrize("name", PAPER_TRAIN_CONFIGS)
def test_reshuffled_paper_configs_drop_the_last_batch(monkeypatch, name):
    # the trainer refuses reshuffle_each_epoch without drop_last at start-up,
    # after composition, so check every paper training config here
    monkeypatch.setenv("DATASET_DIR", "/data")
    cfg = make_cfg(name)
    if cfg.training.get("reshuffle_each_epoch", False):
        assert cfg.training.get("drop_last", False) is True

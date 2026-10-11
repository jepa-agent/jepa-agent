"""The temporal-straightening paper configs compose on top of the packaged tree
via hydra.searchpath. Composition needs no torch; the one test that builds a
planner from a composed node skips when torch is absent."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).parents[3] / "projects" / "temporal-straightening" / "configs"

GD_PLANNER_YAML = """\
_target_: jepa_agent.planning.planners.gd.GDPlanner
name: gd
horizon_env_steps: 25
action_noise: 0
sample_type: zero
lr: 0.1
opt_steps: 100
precision: fp32
compile: false
"""

CEM_PLANNER_YAML = """\
_target_: jepa_agent.planning.planners.cem.CEMPlanner
name: cem
horizon_env_steps: 25
topk: 30
num_samples: 200
var_scale: 1
opt_steps: 10
precision: fp32
compile: false
"""


def make_cfg(name, overrides=()):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


def test_baseline_train_composes_without_regularizers():
    cfg = make_cfg("train")
    assert cfg.env.name == "point_maze"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"
    assert cfg.wandb.project == "temporal-straightening"
    # baseline arm: stop-grad only
    assert cfg.model.objective.losses.pred_mse.target == "stop-grad"
    assert "curv" not in cfg.model.objective.losses


def test_straighten_arm_composes_curvature():
    cfg = make_cfg("straighten")
    curv = cfg.model.objective.losses.curv
    assert curv._target_ == "jepa_agent.models.objectives.Curv"
    assert curv.head is None  # per-token curvature (legacy mode=cos)
    assert curv.weight == 0.1
    # the pooled variant (legacy aggcos): one recipe registers the head and names it
    # in the term, so the two cannot drift apart; in_dim follows the encoder width
    cfg = make_cfg("straighten", ["model/encoder=resnet_spatial", "+model/loss=curv_pooled"])
    curv = cfg.model.objective.losses.curv
    assert curv.head in cfg.model.heads
    assert cfg.model.heads[curv.head]._target_.endswith("MLPPoolHead")
    assert cfg.model.heads.agg.in_dim == 8 and cfg.model.heads.agg.out_dim == 128
    assert curv.weight == 0.1  # the recipe never touches the parent's weight
    cfg = make_cfg("straighten", ["model/encoder=dino_channel", "+model/loss=curv_pooled"])
    assert cfg.model.heads.agg.in_dim == 8
    cfg = make_cfg("straighten", ["+model/loss=curv_pooled"])
    assert cfg.model.heads.agg.in_dim == 384


def test_plan_gd_is_single_replan_open_loop():
    cfg = make_cfg("plan_gd", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 1
    assert cfg.agent.n_taken_env_steps == 25
    assert cfg.planner._target_.endswith("GDPlanner")
    assert cfg.planner.horizon_env_steps == 25
    assert cfg.planner.sample_type == "zero" and cfg.planner.lr == 0.1
    assert cfg.env.sync_only is True  # point maze vectorizes in-process


def test_plan_cem_swaps_planner():
    cfg = make_cfg("plan_cem", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 1
    assert cfg.planner._target_.endswith("CEMPlanner")
    assert cfg.planner.num_samples == 200 and cfg.planner.opt_steps == 10


def test_plan_mpc_is_closed_loop():
    cfg = make_cfg("plan_mpc", ["ckpt_path=/tmp/x.pt"])
    assert cfg.max_replans == 20
    assert cfg.agent.n_taken_env_steps == 5
    assert cfg.planner._target_.endswith("GDPlanner")
    assert cfg.planner.horizon_env_steps == 25


@pytest.mark.parametrize(
    ("name", "planner_yaml"),
    [
        ("plan_mpc", GD_PLANNER_YAML),
        ("plan_gd", GD_PLANNER_YAML),
        ("plan_cem", CEM_PLANNER_YAML),
    ],
)
def test_plan_planner_node_is_exactly_the_group(name, planner_yaml):
    """Each plan config's default planner node is byte-identical to its planner
    group's own node: no sub-planner settings re-pinned in ``_self_`` (issue
    #78 — re-pinned GD keys survived a ``planner=cem`` swap and reached
    ``CEMPlanner.__init__``, which rejects them)."""
    cfg = make_cfg(name, ["ckpt_path=/tmp/x.pt"])
    assert OmegaConf.to_yaml(cfg.planner) == planner_yaml


@pytest.mark.parametrize(
    ("name", "planner", "planner_yaml"),
    [
        ("plan_mpc", "cem", CEM_PLANNER_YAML),
        ("plan_gd", "cem", CEM_PLANNER_YAML),
        ("plan_cem", "gd", GD_PLANNER_YAML),
    ],
)
def test_planner_swap_takes_the_groups_own_settings(name, planner, planner_yaml):
    """A planner swap leaves exactly the swapped-in group's keys and values:
    GD's ``action_noise``/``sample_type``/``lr`` used to survive ``planner=cem``,
    and GD's ``opt_steps: 100`` silently replaced CEM's 10 (issue #78)."""
    cfg = make_cfg(name, ["ckpt_path=/tmp/x.pt", f"planner={planner}"])
    assert OmegaConf.to_yaml(cfg.planner) == planner_yaml


def test_plan_mpc_planner_cem_builds_a_cem_planner():
    """The cem arm must construct: ``CEMPlanner.__init__`` rejects GD-only
    keys, so this fails on the pre-fix ``plan_mpc`` (issue #78). Building a
    planner imports torch; the test skips when it is absent."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    pytest.importorskip("tqdm")
    import hydra

    from jepa_agent.agents.action_space import ActionSpaceSpec
    from jepa_agent.planning.planners.cem import CEMPlanner

    cfg = make_cfg("plan_mpc", ["ckpt_path=/tmp/x.pt", "planner=cem"])
    # the session's planner wiring: drop the group label, env steps -> fs
    # actions (frameskip 1 here)
    planner_cfg = dict(OmegaConf.to_container(cfg.planner, resolve=True))  # type: ignore[arg-type]
    planner_cfg.pop("name")
    planner_cfg["horizon_fs_actions"] = planner_cfg.pop("horizon_env_steps")
    planner = hydra.utils.instantiate(
        planner_cfg,
        wm=torch.nn.Linear(1, 1),  # BasePlanner freezes it and reads .device
        objective_fn=None,
        preprocessor=None,
        _partial_=True,
    )(
        action_spec=ActionSpaceSpec(
            frameskip=1,
            env_action_dim=2,
            action_mean=np.zeros(2, dtype=np.float32),
            action_std=np.ones(2, dtype=np.float32),
        )
    )
    assert isinstance(planner, CEMPlanner)
    assert planner.opt_steps == 10  # CEM's own, not the GD arm's 100
    assert not hasattr(planner, "sample_type")  # no GD-only key survived


@pytest.mark.parametrize(
    ("env", "dataset_target"),
    [
        ("point_maze_medium", "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"),
        ("tworoom", "jepa_agent.data.envs.tworoom.load_tworoom_slice_train_val"),
        ("pusht", "jepa_agent.data.envs.pusht.load_pusht_slice_train_val"),
    ],
)
def test_task_suite_swaps(env, dataset_target):
    cfg = make_cfg("plan_gd", [f"env={env}", f"dataset={env}", "ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == env
    assert cfg.dataset._target_ == dataset_target


@pytest.mark.parametrize(
    "name", ["train", "straighten", "train_decoder", "plan_gd", "plan_cem", "plan_mpc"]
)
def test_project_configs_declare_searchpath(name):
    text = (CONFIG_DIR / f"{name}.yaml").read_text()
    assert "pkg://jepa_agent.configs" in text
    assert "chdir: true" in text


def test_train_decoder_composes():
    """The decoder probe over a trained arm: the VQ-VAE head on the token grid."""
    cfg = make_cfg("train_decoder", ["ckpt_path=/tmp/x.pt"])
    assert cfg.env.name == "point_maze"
    assert cfg.decoder._target_.endswith("VQVAEDecoder")
    assert cfg.objective.losses.pred_recon_mse.weight == 0.0
    assert cfg.wandb.project == "temporal-straightening"


def test_maniskill_arms_compose():
    cfg = make_cfg("maniskill")
    assert cfg.env.name == "maniskill_pickcube"
    assert cfg.dataset._target_ == ("jepa_agent.data.envs.maniskill.load_maniskill_slice_train_val")
    assert cfg.frameskip == 1
    assert cfg.training.epochs == 60 and cfg.training.batch_size == 8
    # TS ManiSkill spec: dino_channel encoder, no decoder, no proprio
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert not cfg.model.heads.decoder and cfg.model.proprio_encoder is None
    assert list(cfg.model.objective.losses) == ["pred_mse"]

    cfg = make_cfg(
        "maniskill_straighten",
        [
            "env=maniskill_pokecube",
            "dataset=maniskill_pokecube",
            "+model/loss=curv_pooled",
            "model.objective.losses.curv.weight=1e-3",
        ],
    )
    assert cfg.env.name == "maniskill_pokecube"
    assert cfg.dataset.env_name == "maniskill_pokecube"
    # the pooled head trains in its own group at the encoder rate, as the paper code did
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 1e-3
    assert cfg.model.heads.agg.in_dim == 8 and not cfg.model.heads.decoder


def test_dmc_reacher_arms_compose():
    cfg = make_cfg("dmc_reacher")
    assert cfg.env.name == "dmc_reacher_hard"
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.frameskip == 5
    assert cfg.training.epochs == 20 and cfg.training.batch_size == 32
    assert cfg.training.encoder_lr == 1e-6
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert cfg.model.proprio_encoder is not None
    assert "curv" not in cfg.model.objective.losses

    cfg = make_cfg("dmc_reacher_straighten")
    assert cfg.training.encoder_lr == 1e-5
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 0.1
    assert cfg.model.heads.agg.in_dim == 8


@pytest.mark.parametrize(
    ("baseline", "straightened", "env_name"),
    [
        ("dmc_cartpole", "dmc_cartpole_straighten", "dmc_cartpole_swingup"),
        ("dmc_ball_in_cup", "dmc_ball_in_cup_straighten", "dmc_ball_in_cup_catch"),
    ],
)
def test_new_dmc_arms_compose(baseline, straightened, env_name):
    cfg = make_cfg(baseline)
    assert cfg.env.name == cfg.dataset.env_name == env_name
    assert cfg.dataset._target_ == "jepa_agent.data.envs.dmc.load_dmc_slice_train_val"
    assert cfg.frameskip == 5
    assert cfg.training.epochs == 20 and cfg.training.batch_size == 32
    assert cfg.training.encoder_lr == 1e-6
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert cfg.model.encoder.projector._target_.endswith("ChannelProjector")
    assert cfg.model.proprio_encoder is not None
    assert "curv" not in cfg.model.objective.losses

    cfg = make_cfg(straightened)
    assert cfg.env.name == cfg.dataset.env_name == env_name
    assert cfg.training.encoder_lr == 1e-5
    assert list(cfg.training.optimizers.agg.modules) == ["heads.agg"]
    assert cfg.training.optimizers.agg.lr == cfg.training.encoder_lr
    curv = cfg.model.objective.losses.curv
    assert curv.head == "agg" and curv.weight == 0.1
    assert cfg.model.heads.agg.in_dim == 8


def test_ogbench_arms_compose():
    cfg = make_cfg("ogbench")
    assert cfg.env.name == "ogbench_point_maze"
    assert cfg.frameskip == 1
    # same spec as the ManiSkill arms: dino_channel encoder, no decoder, no proprio
    assert cfg.model.encoder._target_.endswith("ProjectedDinoV2Encoder")
    assert not cfg.model.heads.decoder and cfg.model.proprio_encoder is None
    assert list(cfg.model.objective.losses) == ["pred_mse"]

    cfg = make_cfg(
        "ogbench_straighten", ["env=ogbench_point_bottleneck", "dataset=ogbench_point_bottleneck"]
    )
    assert cfg.env.name == "ogbench_point_bottleneck"
    curv = cfg.model.objective.losses.curv
    assert curv.head is None and curv.weight == 0.01

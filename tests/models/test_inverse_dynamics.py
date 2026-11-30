"""Inverse-dynamics loss, head and integration with the model lifecycle."""

import json
from collections import Counter

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from training_helpers import SmokeEncoder, smoke_train_cfg  # noqa: E402

from jepa_agent.models import (  # noqa: E402
    ConcatEncoder,
    InverseDynamicsHead,
    JEPAWorldModel,
    Modality,
    build_jepa_wm,
)
from jepa_agent.models.checkpoint import load_model, save_checkpoint  # noqa: E402
from jepa_agent.models.export import export_weights  # noqa: E402
from jepa_agent.models.objectives import InverseDynamicsMSE, LossContext  # noqa: E402
from jepa_agent.training.train_jepa_wm import build_optimizers  # noqa: E402

ID = "+model/loss=inverse_dynamics"


def context(z, act, head):
    return LossContext(
        obs={},
        act=act,
        z=z,
        z_pred=z[:, :-1],
        z_tgt=z[:, 1:],
        heads={"inverse_dynamics": head},
        split=lambda x: {Modality.VISUAL: x},
    )


@pytest.mark.parametrize("objective", ["jepa", "lewm"])
@pytest.mark.parametrize("fusion", ["broadcast", "token"])
def test_config_creates_head_and_id_alone_trains_visual_encoder(objective, fusion):
    cfg = smoke_train_cfg(
        ID,
        f"model/objective={objective}",
        "model.heads.inverse_dynamics.hidden_dim=17",
        "model.objective.losses.inverse_dynamics.head=action_probe",
        f"model.fusion={fusion}",
        "model.proprio_emb_dim=8" if fusion == "token" else "model.proprio_emb_dim=3",
        "model.action_emb_dim=8" if fusion == "token" else "model.action_emb_dim=4",
        "model/head@model.heads.decoder=none"
        if objective == "lewm"
        else "model.predictor.dropout=0",
    )
    with open_dict(cfg.model.heads):
        cfg.model.heads.action_probe = cfg.model.heads.pop("inverse_dynamics")
    # action_dim is the slicer's processed width, including frameskip blocks.
    torch.manual_seed(3)
    wm = build_jepa_wm(cfg.model, action_dim=6, proprio_dim=2)
    head = wm.heads["action_probe"]
    assert isinstance(head, InverseDynamicsHead)
    assert isinstance(wm.encoder, ConcatEncoder)
    assert isinstance(wm.encoder.visual, SmokeEncoder)
    assert head.mlp[0].in_features == 2 * wm.encoder.visual.emb_dim
    assert head.mlp[0].out_features == 17
    assert head.mlp[-1].out_features == 6
    opts = build_optimizers(wm, cfg.training)
    assert {id(p) for g in opts["head_inverse_dynamics"].param_groups for p in g["params"]} == {
        id(p) for p in head.parameters()
    }
    obs = {"visual": torch.randn(2, 3, 3, 32, 32), "proprio": torch.randn(2, 3, 2)}
    out = wm(obs, torch.randn(2, 3, 6))
    out.z.retain_grad()
    out.logs["inverse_dynamics"].backward()
    grad = wm.encoder.visual.conv.weight.grad
    assert grad is not None and grad.abs().sum() > 0
    assert all(p.grad is not None for p in head.parameters())
    assert all(p.grad is None for p in wm.predictor.parameters())
    # Both the first and final frames participate, even with stop-grad PredMSE.
    assert out.z.grad[:, 0].abs().sum() > 0
    assert out.z.grad[:, -1].abs().sum() > 0


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("weight_decay", [None, 0.02])
def test_optimizer_claims_head_exactly_once_and_honors_settings(explicit, weight_decay):
    cfg = smoke_train_cfg(
        ID,
        "training.optimizers.predictor.optimizer=SGD",
        "training.optimizers.predictor.lr=0.003",
        *(
            []
            if weight_decay is None
            else [f"+training.optimizers.predictor.weight_decay={weight_decay}"]
        ),
    )
    if explicit:
        with open_dict(cfg.training.optimizers):
            del cfg.training.optimizers.head_inverse_dynamics
            cfg.training.optimizers["id"] = {
                "modules": ["heads.inverse_dynamics"],
                "optimizer": "Adam",
                "lr": 0.007,
            }
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    opts = build_optimizers(wm, cfg.training)
    counts = Counter(id(p) for opt in opts.values() for g in opt.param_groups for p in g["params"])
    assert counts == Counter(id(p) for p in wm.parameters() if p.requires_grad)
    opt = opts["id" if explicit else "head_inverse_dynamics"]
    assert isinstance(opt, torch.optim.Adam if explicit else torch.optim.SGD)
    assert opt.param_groups[0]["lr"] == (0.007 if explicit else 0.003)
    if not explicit:
        assert opt.param_groups[0]["weight_decay"] == (weight_decay or 0.0)
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {
        id(p) for p in wm.heads["inverse_dynamics"].parameters()
    }


@pytest.mark.parametrize("with_id", [False, True])
def test_checkpoint_resume_and_planning_load(tmp_path, with_id):
    cfg = smoke_train_cfg(*([ID] if with_id else []), "model.predictor.dropout=0")
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    opts = build_optimizers(wm, cfg.training)
    obs = {"visual": torch.randn(2, 3, 3, 32, 32), "proprio": torch.randn(2, 3, 2)}
    act = torch.randn(2, 3, 2)

    def step(model, optimizers):
        for opt in optimizers.values():
            opt.zero_grad()
        out = model(obs, act)
        out.loss.backward()
        for opt in optimizers.values():
            opt.step()
        return out

    step(wm, opts)
    path = tmp_path / "model.pt"
    save_checkpoint(path, wm, config=cfg.model, action_dim=2, proprio_dim=2, optimizers=opts)
    restored, ckpt = load_model(path)  # the same loader used by planning.runner
    assert isinstance(restored, JEPAWorldModel)
    assert set(restored.heads) == set(wm.heads)
    assert ckpt.optim_state_dicts is not None
    assert ("head_inverse_dynamics" in ckpt.optim_state_dicts) == with_id
    restored_opts = build_optimizers(restored, cfg.training)
    for name, opt in restored_opts.items():
        opt.load_state_dict(ckpt.optim_state_dicts[name])
    # Equal next updates check head weights and nonempty optimizer moments.
    before, after = step(wm, opts), step(restored, restored_opts)
    assert torch.equal(before.loss, after.loss)
    assert before.logs.keys() == after.logs.keys()
    for key, value in wm.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key
    wm.eval()
    restored.eval()
    assert torch.equal(wm.rollout(obs, act), restored.rollout(obs, act))


def test_export_load_with_package_components(tmp_path):
    cfg = smoke_train_cfg(ID, "model/objective=latent", "model/head@model.heads.decoder=none")
    # Export configs require package targets; use a small real encoder offline.
    cfg.model.encoder = {
        "_target_": "jepa_agent.models.encoders.ViTEncoder",
        "image_size": 32,
        "patch_size": 16,
        "width": 8,
        "depth": 1,
        "heads": 2,
        "proj_hidden_dim": 16,
        "emb_dim": 8,
    }
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    path = tmp_path / "model.pt"
    save_checkpoint(path, wm, config=cfg.model, action_dim=2, proprio_dim=2)
    exported = export_weights(path, tmp_path / "export")
    from_export, _ = load_model(exported)
    for key, value in wm.state_dict().items():
        assert torch.equal(value, from_export.state_dict()[key]), key


def test_unsupported_settings_fail_clearly():
    cfg = smoke_train_cfg(ID, "model.predictor.num_pred=2")
    with pytest.raises(ValueError, match=r"requires predictor.num_pred=1"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    head = InverseDynamicsHead(3, 2, 5)
    z = torch.randn(2, 4, 2, 3)
    ctx = context(z, torch.randn(2, 4, 3), head)
    with pytest.raises(ValueError, match="match the predictor action block"):
        InverseDynamicsMSE()(ctx)
    ctx.z_pred = z[:, :-2]
    with pytest.raises(ValueError, match=r"requires predictor.num_pred=1"):
        InverseDynamicsMSE()(ctx)
    with pytest.raises(ValueError, match="dimensions must be positive"):
        InverseDynamicsHead(0, 2)
    with pytest.raises(ValueError, match="frames >= 2"):
        head({Modality.VISUAL: z[:, :1]})
    cfg = smoke_train_cfg(ID)
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    del cfg.training.optimizers.head_inverse_dynamics
    with pytest.raises(ValueError, match="trainable parameters in no optimizer group"):
        build_optimizers(wm, cfg.training)


@pytest.mark.parametrize("recipe", ["default", "lewm"])
def test_training_recipe_builds_id_optimizer(recipe):
    if recipe == "lewm":
        with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
            cfg = compose(
                config_name="train",
                overrides=[
                    "model=lewm",
                    "training=lewm",
                    ID,
                    "model.action_emb_dim=8",
                    "model.predictor.depth=1",
                    "model.predictor.heads=2",
                    "model.predictor.mlp_dim=16",
                ],
            )
        cfg.model.encoder = {
            "_target_": "jepa_agent.models.encoders.ViTEncoder",
            "image_size": 32,
            "patch_size": 16,
            "width": 8,
            "depth": 1,
            "heads": 2,
            "proj_hidden_dim": 16,
            "emb_dim": 8,
        }
    else:
        cfg = smoke_train_cfg(ID, "training=default")
    wm = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    opts = build_optimizers(wm, cfg.training)
    counts = Counter(id(p) for opt in opts.values() for g in opt.param_groups for p in g["params"])
    assert counts == Counter(id(p) for p in wm.parameters() if p.requires_grad)
    opt = opts["head_inverse_dynamics"]
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == (5e-5 if recipe == "lewm" else 5e-4)
    assert opt.param_groups[0]["weight_decay"] == (1e-3 if recipe == "lewm" else 0.01)


def test_loss_reads_online_latents():
    head = InverseDynamicsHead(3, 2, 5)
    z = torch.randn(2, 4, 2, 3)
    act = torch.randn(2, 4, 2)
    ctx = context(z, act, head)
    expected = torch.nn.functional.mse_loss(head({Modality.VISUAL: z}), act[:, :-1])
    # Poison predicted and target latents while retaining the one-step shapes.
    ctx.z_pred = torch.full_like(ctx.z_pred, float("nan"))
    ctx.z_tgt = torch.full_like(ctx.z_tgt, float("nan"))
    torch.testing.assert_close(InverseDynamicsMSE()(ctx), expected)


@pytest.mark.parametrize(
    ("head", "error"), [("missing", "is missing"), ("decoder", "must be an InverseDynamicsHead")]
)
def test_build_rejects_missing_or_wrong_type_id_head(head, error):
    cfg = smoke_train_cfg(ID)
    cfg.model.objective.losses.inverse_dynamics.head = head
    del cfg.model.heads.inverse_dynamics
    assert (head in cfg.model.heads) is (head == "decoder")
    with pytest.raises(ValueError, match=rf"head '{head}' {error}.*model.heads.{head}"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_loss_width_config_directs_user_to_head():
    cfg = smoke_train_cfg(ID)
    with open_dict(cfg.model.objective.losses.inverse_dynamics):
        cfg.model.objective.losses.inverse_dynamics.hidden_dim = 17
    with pytest.raises(ValueError, match=r"move hidden_dim to model.heads.inverse_dynamics"):
        build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)


def test_recipe_declares_head_and_preserves_default_architecture(tmp_path):
    cfg = smoke_train_cfg(ID)
    resolved = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(resolved, dict)
    assert resolved["heads"]["inverse_dynamics"] == {
        "_target_": "jepa_agent.models.heads.InverseDynamicsHead",
        "hidden_dim": 512,
        "trainable": True,
    }
    assert "hidden_dim" not in resolved["objective"]["losses"]["inverse_dynamics"]
    wm = build_jepa_wm(cfg.model, action_dim=6, proprio_dim=2)
    assert isinstance(wm.encoder, ConcatEncoder)
    emb_dim = wm.encoder.part_encoder("visual").emb_dim
    expected = InverseDynamicsHead(emb_dim, 6, hidden_dim=512)
    actual = wm.heads["inverse_dynamics"]
    assert {k: v.shape for k, v in actual.state_dict().items()} == {
        k: v.shape for k, v in expected.state_dict().items()
    }
    assert sum(p.numel() for p in actual.parameters()) == ((2 * emb_dim + 1) * 512 + (512 + 1) * 6)
    assert {k for k in wm.state_dict() if k.startswith("heads.inverse_dynamics.")} == {
        f"heads.inverse_dynamics.{k}" for k in expected.state_dict()
    }
    path = tmp_path / "model.pt"
    save_checkpoint(path, wm, config=cfg.model, action_dim=6, proprio_dim=2)
    _, ckpt = load_model(path)
    assert OmegaConf.to_container(ckpt.config, resolve=True) == resolved


@pytest.mark.parametrize("declared", [False, True])
def test_legacy_checkpoint_and_export_preserve_id_weights(tmp_path, declared):
    cfg = smoke_train_cfg(
        ID,
        "model.heads.inverse_dynamics.hidden_dim=17",
        "model/objective=latent",
        "model/head@model.heads.decoder=none",
    )
    cfg.model.encoder = {
        "_target_": "jepa_agent.models.encoders.ViTEncoder",
        "image_size": 32,
        "patch_size": 16,
        "width": 8,
        "depth": 1,
        "heads": 2,
        "proj_hidden_dim": 16,
        "emb_dim": 8,
    }
    wm = build_jepa_wm(cfg.model, action_dim=6, proprio_dim=2)
    with open_dict(cfg.model):
        # Previously a declared head's width took precedence over the loss's width.
        cfg.model.objective.losses.inverse_dynamics.hidden_dim = 99 if declared else 17
        if not declared:
            del cfg.model.heads.inverse_dynamics
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, wm, config=cfg.model, action_dim=6, proprio_dim=2)
    restored, ckpt = load_model(path)
    assert ckpt.config.heads.inverse_dynamics.hidden_dim == 17
    assert "hidden_dim" not in ckpt.config.objective.losses.inverse_dynamics
    exported = export_weights(path, tmp_path / "export")
    from_export, _ = load_model(exported)
    # Also exercise an export made before the head declaration was introduced.
    config_path = exported / "config.json"
    legacy_export = json.loads(config_path.read_text())
    legacy_export["model"] = OmegaConf.to_container(cfg.model, resolve=True)
    config_path.write_text(json.dumps(legacy_export))
    from_legacy_export, _ = load_model(exported)
    for key, value in wm.state_dict().items():
        assert torch.equal(value, from_legacy_export.state_dict()[key]), key
        assert torch.equal(value, restored.state_dict()[key]), key
        assert torch.equal(value, from_export.state_dict()[key]), key


def test_checkpoint_without_id_loss_keeps_its_config(tmp_path):
    # The legacy-head upgrade touches only configs with an ID loss.
    cfg = smoke_train_cfg("model/objective=latent", "model/head@model.heads.decoder=none")
    wm = build_jepa_wm(cfg.model, action_dim=6, proprio_dim=2)
    path = tmp_path / "plain.pt"
    save_checkpoint(path, wm, config=cfg.model, action_dim=6, proprio_dim=2)
    _, ckpt = load_model(path)
    assert OmegaConf.to_container(ckpt.config) == OmegaConf.to_container(cfg.model, resolve=True)


@pytest.mark.parametrize("trainable", [False, True])
def test_inverse_dynamics_head_trainable_flag(trainable):
    cfg = smoke_train_cfg(ID)
    cfg.model.heads.inverse_dynamics.trainable = trainable  # the recipe declares the key
    if not trainable:
        with open_dict(cfg):
            del cfg.model.objective.losses.inverse_dynamics
    wm = build_jepa_wm(cfg.model, action_dim=6, proprio_dim=2)
    head = wm.heads["inverse_dynamics"]
    assert head.trainable is trainable
    assert all(p.requires_grad is trainable for p in head.parameters())
    assert head({Modality.VISUAL: torch.randn(2, 3, 2, 8)}).shape == (2, 2, 6)
    assert ("head_inverse_dynamics" in build_optimizers(wm, cfg.training)) is trainable

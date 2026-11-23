"""AdaJEPATrainer: the weight-update mechanics of test-time adaptation —
parameter-subset selection, snapshot/restore, segment merging, and scoring.
The protocol layer around it (buffer, cadence, episode scope) is covered in
test_adaptation.py."""

from typing import cast

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.adajepa import AdaJEPATrainer  # noqa: E402
from jepa_agent.models import ConcatEncoder  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402

T = 3  # actions per segment


def make_segment(seed=0, t=T, batch=1):
    g = torch.Generator().manual_seed(seed)
    obs = {
        "visual": torch.rand(batch, t + 1, 3, ph.RENDER, ph.RENDER, generator=g),
        "proprio": torch.rand(batch, t + 1, 2, generator=g),
    }
    act = torch.rand(batch, t, 2, generator=g)
    return obs, act


def adapted_params(trainer):
    return list(trainer._ada_predictor_params) + list(trainer._ada_encoder_params)


def test_finetune_changes_then_reset_restores_bitwise():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=2)
    obs, act = make_segment()

    before = [p.detach().clone() for p in adapted_params(trainer)]
    losses = trainer.finetune([obs], [act])
    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)
    assert any(not torch.equal(p, b) for p, b in zip(adapted_params(trainer), before, strict=True))

    trainer.reset()
    assert all(torch.equal(p, b) for p, b in zip(adapted_params(trainer), before, strict=True))


def test_finetune_touches_only_selected_params():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    predictor = cast(ViTPredictor, wm.predictor)
    assert isinstance(wm.encoder, ConcatEncoder) and wm.encoder.part_names == ("visual", "proprio")
    proprio_encoder, action_encoder = wm.encoder.part_encoder("proprio"), wm.action_encoder
    assert proprio_encoder is not None
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1)
    pos_before = predictor.pos_embedding.detach().clone()
    proprio_before = [p.detach().clone() for p in proprio_encoder.parameters()]
    action_before = [p.detach().clone() for p in action_encoder.parameters()]

    obs, act = make_segment()
    trainer.finetune([obs], [act])

    assert torch.equal(predictor.pos_embedding, pos_before)
    assert all(
        torch.equal(p, b) for p, b in zip(proprio_encoder.parameters(), proprio_before, strict=True)
    )
    assert all(
        torch.equal(p, b) for p, b in zip(action_encoder.parameters(), action_before, strict=True)
    )
    # everything re-frozen after adaptation
    assert all(not p.requires_grad for p in predictor.parameters())
    assert all(not p.requires_grad for p in wm.encoder.parameters())


def test_frozen_encoder_stays_frozen():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1, finetune_encoder=False)
    enc_before = [p.detach().clone() for p in wm.encoder.parameters()]
    obs, act = make_segment()
    trainer.finetune([obs], [act])
    assert all(torch.equal(p, b) for p, b in zip(wm.encoder.parameters(), enc_before, strict=True))


def test_merge_segments_drops_duplicate_boundary_frame():
    obs1, act1 = make_segment(seed=0, t=2)
    obs2, act2 = make_segment(seed=1, t=2)
    # make segment 2 start where segment 1 ends (contiguous)
    for k in obs2:
        obs2[k][:, 0] = obs1[k][:, -1]

    merged_obs, merged_act = AdaJEPATrainer._merge_segments([obs1, obs2], [act1, act2])
    assert len(merged_obs) == 1 and len(merged_act) == 1
    obs, act = merged_obs[0], merged_act[0]
    assert obs["visual"].shape[1] == 5  # 3 + 3 - 1 duplicate
    assert act.shape[1] == 4
    assert torch.equal(obs["visual"][:, :3], obs1["visual"])
    assert torch.equal(obs["visual"][:, 3:], obs2["visual"][:, 1:])
    assert torch.equal(act, torch.cat([act1, act2], dim=1))


def test_score_segments():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1)
    obs1, act1 = make_segment(seed=0)
    obs2, act2 = make_segment(seed=1)
    scores = trainer.score_segments([obs1, obs2], [act1, act2])
    assert len(scores) == 2
    assert all(isinstance(s, float) and np.isfinite(s) for s in scores)

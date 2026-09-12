"""AdaJEPAAdaptation: the strategy behind the agent's ``adapt`` verb — segment
extraction from env feedback, replay-buffer trimming, finetune cadence, and
episode-boundary weight restoration. Equivalence with the legacy planning-loop
flow is asserted against a bare AdaJEPATrainer driven the way the legacy
``AdaJEPAMPCPlanner._post_env_feedback`` drove it."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.adajepa import (  # noqa: E402
    AdaJEPAAdaptation,
    AdaJEPATrainer,
    _parse_replay_buffer,
)
from jepa_agent.agents.adaptation import Adaptation  # noqa: E402
from jepa_agent.envs.core import Feedback  # noqa: E402
from jepa_agent.modalities import Modality  # noqa: E402

T_FS = 2  # executed fs actions per replan
FRAMESKIP = 2


def make_feedback(seed=0, t_fs=T_FS, frameskip=FRAMESKIP, batch=1):
    """One replan's feedback: t_fs * frameskip + 1 env-stride frames."""
    rng = np.random.RandomState(seed)
    t_env = t_fs * frameskip
    obs = {
        Modality.VISUAL: rng.randint(
            0, 255, (batch, t_env + 1, ph.RENDER, ph.RENDER, 3), dtype=np.uint8
        ),
        Modality.PROPRIO: rng.rand(batch, t_env + 1, 2).astype(np.float32),
    }
    # action dim matches the tiny world model's action encoder (2), not
    # env_dim * frameskip — the strategy never inspects the action dim
    executed = torch.rand(batch, t_fs, 2, generator=torch.Generator().manual_seed(seed))
    return Feedback(
        obs=obs,
        success=np.zeros((batch, t_env), dtype=bool),
        executed=executed,
        episode_idx=np.arange(batch),
    )


def make_adaptation(wm=None, **kwargs):
    wm = wm if wm is not None else ph.make_tiny_world_model()
    kwargs.setdefault("lr", 1e-2)
    kwargs.setdefault("steps", 1)
    return AdaJEPAAdaptation(
        wm=wm, preprocessor=ph.make_preprocessor(), frameskip=FRAMESKIP, **kwargs
    )


def adapted_params(adaptation):
    trainer = adaptation.trainer
    return list(trainer._ada_predictor_params) + list(trainer._ada_encoder_params)


def test_satisfies_the_adaptation_protocol():
    torch.manual_seed(0)
    assert isinstance(make_adaptation(), Adaptation)


def test_select_params_modes_and_errors():
    """Parameter selection is adaptation-side config, not a component method:
    modes resolve structurally, unsupported structures fail loudly."""
    from jepa_agent.agents.adajepa import select_params

    torch.manual_seed(0)
    encoder = ph.TinyEncoder()
    assert {id(p) for p in select_params(encoder, "last_child")} == {
        id(p) for p in encoder.conv.parameters()
    }
    assert len(select_params(encoder, "all")) == len(list(encoder.parameters()))
    # no frozen .base_model on the tiny encoder -> everything is non-backbone
    assert len(select_params(encoder, "non_backbone")) == len(list(encoder.parameters()))
    with pytest.raises(ValueError, match="projector"):
        select_params(encoder, "projector")
    with pytest.raises(ValueError, match="last_block"):
        select_params(encoder, "last_block")
    with pytest.raises(ValueError, match="Unknown parameter-selection"):
        select_params(encoder, "head")


def test_selection_modes_pass_through_the_strategy():
    torch.manual_seed(0)
    adaptation = make_adaptation(predictor_params="all", encoder_params="all")
    trainer = adaptation.trainer
    assert len(trainer._ada_predictor_params) == len(list(trainer.wm.predictor.parameters()))
    # "all" for the encoder means the visual backbone, the paper's adapted module
    assert len(trainer._ada_encoder_params) == len(list(trainer.wm.encoder.visual.parameters()))


def test_extract_segment_subsamples_to_fs_stride():
    torch.manual_seed(0)
    adaptation = make_adaptation()
    feedback = make_feedback()

    obs_seq, act_seq = adaptation._extract_segment(feedback)
    # T_FS + 1 frames at the fs stride, aligned with the T_FS executed actions
    assert obs_seq[Modality.VISUAL].shape[:2] == (1, T_FS + 1)
    assert torch.equal(act_seq, feedback.executed)
    # frames are the legacy slice [start : start + T*fs + 1 : fs] of the block
    expected = adaptation.preprocessor.transform_obs(
        {k: np.asarray(v)[:, 0 : T_FS * FRAMESKIP + 1 : FRAMESKIP] for k, v in feedback.obs.items()}
    )
    assert torch.equal(obs_seq[Modality.VISUAL], expected[Modality.VISUAL])
    assert torch.equal(obs_seq[Modality.PROPRIO], expected[Modality.PROPRIO])


def test_extract_segment_rejects_misaligned_feedback():
    torch.manual_seed(0)
    adaptation = make_adaptation()
    feedback = make_feedback()
    truncated = Feedback(
        obs={k: v[:, :-1] for k, v in feedback.obs.items()},
        success=feedback.success,
        executed=feedback.executed,
        episode_idx=feedback.episode_idx,
    )
    with pytest.raises(ValueError, match="env-stride frames"):
        adaptation.on_feedback(truncated)


def test_finetune_cadence_counts_replans():
    torch.manual_seed(0)
    adaptation = make_adaptation(finetune_every=2)

    logs = [adaptation.on_feedback(make_feedback(seed)) for seed in range(4)]
    assert logs[0] is None and logs[2] is None  # off-cadence replans only buffer
    assert logs[1] is not None and logs[3] is not None
    assert "adajepa/pred_loss" in logs[1] and "t_adajepa_s" in logs[1]
    assert logs[1]["adajepa/step_losses"] and np.isfinite(logs[1]["adajepa/pred_loss"])


def test_model_handed_back_frozen_and_in_eval_mode():
    """Adaptation flips the adapted components to train mode internally but
    must hand back a frozen eval-mode model before the next replan."""
    torch.manual_seed(0)
    adaptation = make_adaptation()
    wm = adaptation.trainer.wm
    adaptation.on_feedback(make_feedback(0))
    assert not wm.predictor.training and not wm.encoder.training
    assert all(not p.requires_grad for p in wm.predictor.parameters())
    assert all(not p.requires_grad for p in wm.encoder.parameters())


def test_begin_episode_restores_weights_and_clears_state():
    torch.manual_seed(0)
    adaptation = make_adaptation()
    snapshot = [p.detach().clone() for p in adapted_params(adaptation)]

    adaptation.on_feedback(make_feedback(0))
    adaptation.on_feedback(make_feedback(1))
    assert adaptation._obs_buffer and adaptation._num_replans == 2
    assert any(
        not torch.equal(p, s) for p, s in zip(adapted_params(adaptation), snapshot, strict=True)
    )

    adaptation.begin_episode()
    assert all(torch.equal(p, s) for p, s in zip(adapted_params(adaptation), snapshot, strict=True))
    assert not adaptation._obs_buffer and not adaptation._act_buffer
    assert adaptation._num_replans == 0

    adaptation.on_feedback(make_feedback(0))
    adaptation.restore()  # restore() resets weights but keeps protocol state
    assert all(torch.equal(p, s) for p, s in zip(adapted_params(adaptation), snapshot, strict=True))
    assert adaptation._num_replans == 1


def test_recent_buffer_trims_to_last_n():
    torch.manual_seed(0)
    adaptation = make_adaptation(replay_buffer="recent2")
    segments = [make_feedback(seed) for seed in range(3)]
    for feedback in segments:
        adaptation.on_feedback(feedback)

    assert len(adaptation._obs_buffer) == 2
    kept = [adaptation._extract_segment(f)[1] for f in segments[-2:]]
    assert all(torch.equal(a, b) for a, b in zip(adaptation._act_buffer, kept, strict=True))


def test_hard_buffer_keeps_top_scores_and_unscored():
    torch.manual_seed(0)
    adaptation = make_adaptation(replay_buffer="hard2")
    adaptation._obs_buffer = list("abc")
    adaptation._act_buffer = list("ABC")
    adaptation._episode_idx_buffer = [np.array([0])] * 3  # kept in step with the other buffers
    adaptation._segment_scores = [5.0, 1.0]  # 'c' unscored -> inf, always kept
    adaptation._trim_buffer()
    assert adaptation._obs_buffer == ["a", "c"]
    assert adaptation._act_buffer == ["A", "C"]
    assert len(adaptation._episode_idx_buffer) == 2
    assert adaptation._segment_scores == [5.0, float("inf")]


def test_hard_mode_rescores_after_finetune():
    torch.manual_seed(0)
    adaptation = make_adaptation(replay_buffer="hard3")
    adaptation.on_feedback(make_feedback(0))
    adaptation.on_feedback(make_feedback(1))
    assert len(adaptation._segment_scores) == 2
    assert all(np.isfinite(s) for s in adaptation._segment_scores)


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [(False, (None, 0)), (None, (None, 0)), ("recent3", ("recent", 3)), ("hard10", ("hard", 10))],
)
def test_parse_replay_buffer(cfg, expected):
    assert _parse_replay_buffer(cfg) == expected


def test_parse_replay_buffer_invalid():
    with pytest.raises(ValueError, match="replay_buffer"):
        _parse_replay_buffer("newest5")


def test_merge_aligns_segments_to_the_live_rows():
    """Under active-set planning a later segment covers fewer rows; merged
    (contiguous) finetuning must cut earlier segments down to the shared rows
    instead of failing to concatenate along time."""
    torch.manual_seed(0)
    adaptation = make_adaptation(replay_buffer="recent3")
    first = make_feedback(0, batch=3)
    first = Feedback(
        obs=first.obs,
        success=first.success,
        executed=first.executed,
        episode_idx=np.array([0, 1, 2]),
    )
    second = make_feedback(1, batch=2)
    second = Feedback(
        obs=second.obs,
        success=second.success,
        executed=second.executed,
        episode_idx=np.array([0, 2]),
    )
    adaptation.on_feedback(first)
    logs = adaptation.on_feedback(second)  # would raise from torch.cat without alignment
    assert logs is not None and len(logs["adajepa/step_losses"]) > 0
    obs_seqs, act_seqs = adaptation._align_episodes(
        adaptation._obs_buffer, adaptation._act_buffer, adaptation._episode_idx_buffer
    )
    assert [a.shape[0] for a in act_seqs] == [2, 2]
    # the first segment kept exactly episodes 0 and 2
    assert torch.equal(act_seqs[0], adaptation._act_buffer[0][torch.tensor([0, 2])])
    assert torch.equal(
        obs_seqs[0][Modality.PROPRIO],
        adaptation._obs_buffer[0][Modality.PROPRIO][torch.tensor([0, 2])],
    )


def test_matches_legacy_trainer_flow_bitwise():
    """The strategy's weight trajectory is identical to driving AdaJEPATrainer
    the way the legacy planning loop did: extract segment, trim to recent N,
    finetune with merge=True every replan."""
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    adaptation = make_adaptation(wm=wm, replay_buffer="recent2")
    segments = [make_feedback(seed) for seed in range(3)]

    losses_new = [adaptation.on_feedback(f)["adajepa/step_losses"] for f in segments]
    after_new = [p.detach().clone() for p in adapted_params(adaptation)]

    adaptation.restore()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1)
    obs_buffer, act_buffer = [], []
    losses_legacy = []
    for feedback in segments:
        obs_seq, act_seq = adaptation._extract_segment(feedback)
        obs_buffer.append(obs_seq)
        act_buffer.append(act_seq)
        obs_buffer, act_buffer = obs_buffer[-2:], act_buffer[-2:]
        losses_legacy.append(trainer.finetune(obs_buffer, act_buffer, merge=True))

    assert losses_new == losses_legacy
    assert all(
        torch.equal(p, a) for p, a in zip(adapted_params(adaptation), after_new, strict=True)
    )

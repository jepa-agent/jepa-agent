"""Numerical parity of the TD-MPC2 port against nicklashansen/tdmpc2 @ e9f5932.

Opt-in: collected only with ``TDMPC2_REF`` set (see ``conftest.py``), and run from
an interpreter with the reference's pinned versions (projects/tdmpc2/README.md,
"Reference parity")::

    TDMPC2_REF=<clone>/tdmpc2 <refenv>/bin/python -m pytest tests/parity -q -p no:cacheprovider

Method: reference weights are copied into the port (first-layer columns permuted
where the port concatenates ``[z, a, z_g]`` and the reference ``[z, z_g, a]``),
and torch's samplers (``randn_like``, ``randn``, ``randperm``, ``randint``) are
replaced by deterministic stand-ins, so both sides see identical noise
regardless of tensor layout or device. The reference latent is ``[z, z_g]``
(width 2L) so its goal-free heads line up with the port's goal-conditioned
ones; its dynamics is routed through the port's predictor on the ``z`` half.
"""

import os
import pathlib

import numpy as np
import pytest
import torch

# reference (nicklashansen/tdmpc2)
from common import init as rinit
from common import layers as rl
from common import math as rm
from common.scale import RunningScale as RefRunningScale
from common.world_model import WorldModel as RefWorldModel
from omegaconf import OmegaConf
from tdmpc2 import TDMPC2 as RefTDMPC2
from torch import nn

# port (PR #33)
from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.agents.base import Context, ObsGoal
from jepa_agent.models.layers import NormedLinear, mlp, weight_init
from jepa_agent.models.predictors import MLPPredictor
from jepa_agent.models.tdmpc2 import (
    TDMPC2,
    Conv512Trunk,
    ConvTrunk,
    RandomShiftsAug,
    SimNorm,
    TDMPC2Encoder,
    expected_value,
    soft_ce,
    symexp,
    symlog,
    two_hot,
)
from jepa_agent.planning.planners.mppi import MPPIPlanner
from jepa_agent.training.train_tdmpc2 import (
    RunningScale,
    TDMPC2Trainer,
    discount_heuristic,
    resolve_discount,
)

REF = pathlib.Path(os.environ["TDMPC2_REF"])  # the conftest gates collection on it
WT = pathlib.Path(__file__).resolve().parents[2]  # this checkout

L, M, A, NB, NQ, B, H = 16, 24, 3, 11, 3, 6, 3  # latent, mlp, action, bins, Qs, batch, horizon
VMIN, VMAX = -5.0, 5.0
S, E, P = 32, 8, 6  # MPPI samples, elites, policy-prior trajectories
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="the reference agent hardcodes cuda:0")
_REAL_RANDN = torch.randn  # the stand-ins below draw from this even while torch.randn is patched


# -- helpers -------------------------------------------------------------------------


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def ref_cfg(**over):
    """The reference config.yaml with the derived/`???` fields a single-task run gets
    from parse_cfg, sized for the tests. The reference latent is 2L: ``[z, z_g]``."""
    cfg = OmegaConf.load(REF / "config.yaml")
    OmegaConf.set_struct(cfg, False)
    cfg.merge_with(
        OmegaConf.create(
            dict(
                task="parity",
                obs="state",
                multitask=False,
                task_dim=0,
                tasks=["parity"],
                obs_shape={"state": [4]},
                action_dim=A,
                episode_length=100,
                compile=False,
                episodic=False,
                latent_dim=2 * L,
                mlp_dim=M,
                enc_dim=24,
                num_enc_layers=2,
                num_bins=NB,
                vmin=VMIN,
                vmax=VMAX,
                num_q=NQ,
                dropout=0.0,
                simnorm_dim=8,
                batch_size=B,
                horizon=H,
                num_channels=8,
                work_dir="/tmp",
                task_title="parity",
                model_size=1,
                seed_steps=0,
                obs_shapes={},
                action_dims=[],
                episode_lengths=[],
            )
        )
    )
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    for key, value in over.items():
        cfg[key] = value
    return cfg


def make_port(device, q_dropout=0.0, action_bound=1.0):
    encoder = TDMPC2Encoder(
        latent_dim=L, trunk=ConvTrunk(image_size=64, num_channels=8), enc_dim=24
    )
    predictor = MLPPredictor(num_tokens=1, dim=L, action_emb_dim=A, mlp_dim=M, out_act=SimNorm(8))
    return TDMPC2(
        encoder,
        predictor,
        action_dim=A,
        latent_dim=L,
        mlp_dim=M,
        num_bins=NB,
        vmin=VMIN,
        vmax=VMAX,
        num_q=NQ,
        q_dropout=q_dropout,
        action_bound=action_bound,
    ).to(device)


def permute_head_input(weight):
    """Reference head input ``[z(L), z_g(L), a(A)]`` -> port ``[z(L), a(A), z_g(L)]``."""
    return torch.cat([weight[:, :L], weight[:, 2 * L : 2 * L + A], weight[:, L : 2 * L]], dim=1)


def member_state_dict(td):
    """One ensemble member's TensorDict of params -> a plain ``load_state_dict`` dict."""
    out = {}
    for key, value in td.items(include_nested=True, leaves_only=True):
        name = ".".join(key) if isinstance(key, tuple) else key
        out[name] = value.detach().clone()
    return out


def randomize_output_layers(ref):
    """Both implementations zero-initialize the reward and Q output layers, which makes
    every head output identically zero at init and any comparison vacuous. Give the
    reference random output layers and re-clone its target/detached Q views."""
    ref._reward[-1].weight.data.normal_(0, 0.1)
    ref._Qs.params["2", "weight"].data.normal_(0, 0.1)
    ref.init()


def align_port_to_ref(port, ref):
    """Copy the reference policy / reward / Q weights into the port."""
    randomize_output_layers(ref)
    port.policy.load_state_dict(ref._pi.state_dict())
    reward = {k: v.detach().clone() for k, v in ref._reward.state_dict().items()}
    reward["0.weight"] = permute_head_input(reward["0.weight"])
    port.reward_head.load_state_dict(reward)
    for i in range(NQ):
        member = member_state_dict(ref._Qs.params[i])
        member["0.weight"] = permute_head_input(member["0.weight"])
        port.qs[i].load_state_dict(member)
        port.target_qs[i].load_state_dict(member)


def route_ref_dynamics_through_port(ref, port):
    """The reference latent is ``[z, z_g]``: step ``z`` with the port's predictor, carry ``z_g``."""

    def next_(z2, a, task=None):
        return torch.cat([port.next(z2[:, :L], a), z2[:, L:]], dim=-1)

    ref.next = next_


class FakeRandnLike:
    """Deterministic ``torch.randn_like``: the n-th request of a given shape always
    returns the same tensor, so two call sequences with equal shapes get equal noise."""

    def __init__(self, seed=0):
        self.gen = gen(seed)
        self.bank: dict = {}
        self.calls: dict = {}

    def __call__(self, x, **kw):
        key = tuple(x.shape)
        n = self.calls.get(key, 0)
        self.calls[key] = n + 1
        if (key, n) not in self.bank:
            self.bank[(key, n)] = _REAL_RANDN(x.shape, generator=self.gen)
        return self.bank[(key, n)].to(device=x.device, dtype=x.dtype).clone()

    def reset(self):
        self.calls = {}

    def rows_rolled(self, first_dim, shift):
        """A copy whose banked tensors with leading size ``first_dim`` are rolled by
        ``shift`` rows: the reference orders policy-prior trajectories first among
        the MPPI candidates and the port last, so per-row noise must follow."""
        other = FakeRandnLike()
        other.gen = self.gen
        other.bank = {
            key: (torch.cat([v[shift:], v[:shift]]) if key[0][0] == first_dim else v)
            for key, v in self.bank.items()
        }
        return other


class TDFakeRandnLike:
    """Noise for the training-step parity. The reference draws one ``(H, B, A)`` eps
    for the TD target and one ``(H+1, B, A)`` for the policy update; the port draws
    ``(B, A)`` per step in the same order. Both read one bank ``E`` of ``(H+1, B, A)``."""

    def __init__(self, bank, horizon):
        self.bank, self.h, self.c = bank, horizon, 0

    def __call__(self, x, **kw):
        if x.ndim == 3:
            out = self.bank[: x.shape[0]]
        else:
            out = self.bank[self.c if self.c < self.h else self.c - self.h]
            self.c += 1
        return out.to(device=x.device, dtype=x.dtype).clone()

    def reset(self):
        self.c = 0


def fake_randperm(n, **kw):
    """Both sides pick 'two random heads' with this: the last two, deterministically."""
    perm = torch.tensor([n - 1 - i for i in range(n)])
    return perm.to(device=kw.get("device", perm.device))


def make_fake_randn(noise_hsa):
    """MPPI noise: the reference asks for ``(H, S-P, A)``, the port for ``(1, S-P, H, A)``."""
    h, s, a = noise_hsa.shape

    def fake(*size, **kw):
        shape = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size)
        if shape == (h, s, a):
            out = noise_hsa
        elif shape == (1, s, h, a):
            out = noise_hsa.permute(1, 0, 2).unsqueeze(0)
        else:
            raise AssertionError(f"unexpected randn shape {shape}")
        return out.to(device=kw.get("device", out.device), dtype=kw.get("dtype", out.dtype)).clone()

    return fake


class StubPreprocessor:
    def transform_obs(self, obs):
        return obs


def make_action_spec():
    return ActionSpaceSpec(
        frameskip=1, env_action_dim=A, action_mean=np.zeros(A), action_std=np.ones(A)
    )


def make_planner(port, iterations=1):
    return MPPIPlanner(
        horizon_fs_actions=H,
        wm=port,
        objective_fn=None,
        preprocessor=StubPreprocessor(),
        action_spec=make_action_spec(),
        num_samples=S,
        num_elites=E,
        num_pi_trajs=P,
        iterations=iterations,
        temperature=0.5,
        min_std=0.05,
        max_std=2.0,
        discount=0.99,
    )


def make_trainer(port, device):
    """A TDMPC2Trainer with the reference hyperparameters, without datasets or hydra."""
    trainer = TDMPC2Trainer.__new__(TDMPC2Trainer)
    trainer.model = port
    trainer.device = device
    trainer.horizon = H
    trainer.rho, trainer.discount = 0.5, 0.99
    trainer.consistency_coef, trainer.reward_coef = 20.0, 0.1
    trainer.value_coef, trainer.entropy_coef = 0.1, 1e-4
    trainer.grad_clip = 1e9
    lr = 3e-4
    trainer.optimizers = {
        "model": torch.optim.Adam(
            [
                {"params": port.encoder.parameters(), "lr": lr * 0.3},
                {"params": port.predictor.parameters()},
                {"params": port.reward_head.parameters()},
                {"params": port.qs.parameters()},
            ],
            lr=lr,
        ),
        "policy": torch.optim.Adam(port.policy.parameters(), lr=lr, eps=1e-5),
    }
    trainer.q_scale = RunningScale()
    return trainer


# -- discrete-regression math --------------------------------------------------------------


def test_math_two_hot_soft_ce_and_inverse_match():
    cfg = ref_cfg()
    edge_hi, edge_lo = symexp(torch.tensor(VMAX)).item(), symexp(torch.tensor(VMIN)).item()
    raw = torch.tensor(
        [0.0, 1.0, -3.0, 40.0, -40.0, 1e4, -1e4, 1e6, -1e6, 0.5, edge_hi, edge_lo, 0.37, -2.2]
    )
    assert torch.allclose(symlog(raw), rm.symlog(raw), atol=1e-6)
    assert torch.allclose(symexp(symlog(raw)), rm.symexp(rm.symlog(raw)), rtol=1e-5, atol=1e-4)
    assert torch.allclose(two_hot(raw, NB, VMIN, VMAX), rm.two_hot(raw[:, None], cfg), atol=1e-6)
    logits = torch.randn(len(raw), NB, generator=gen(1))
    assert torch.allclose(
        expected_value(logits, NB, VMIN, VMAX), rm.two_hot_inv(logits, cfg)[:, 0], atol=1e-5
    )
    assert torch.allclose(
        soft_ce(logits, raw, NB, VMIN, VMAX), rm.soft_ce(logits, raw[:, None], cfg)[:, 0], atol=1e-5
    )


def test_simnorm_matches():
    x = torch.randn(5, 4, 2 * L, generator=gen(2))
    assert torch.allclose(SimNorm(8)(x), rl.SimNorm(ref_cfg())(x), atol=1e-7)


# -- layers ------------------------------------------------------------------------------------


def test_weight_init_matches():
    ref_lin, port_lin = nn.Linear(7, 5), nn.Linear(7, 5)
    torch.manual_seed(3)
    rinit.weight_init(ref_lin)
    torch.manual_seed(3)
    weight_init(port_lin)
    assert torch.equal(ref_lin.weight, port_lin.weight) and torch.equal(ref_lin.bias, port_lin.bias)


@pytest.mark.parametrize("with_out_act", [False, True])
def test_mlp_blocks_match(with_out_act):
    cfg = ref_cfg()
    ref_net = rl.mlp(20, [M, M], 16, act=rl.SimNorm(cfg) if with_out_act else None, dropout=0.1)
    port_net = mlp(20, M, 16, out_act=SimNorm(8) if with_out_act else None, dropout=0.1)
    assert port_net.state_dict().keys() == ref_net.state_dict().keys()
    port_net.load_state_dict(ref_net.state_dict())
    ref_net.eval(), port_net.eval()
    x = torch.randn(5, 20, generator=gen(4))
    assert torch.allclose(port_net(x), ref_net(x), atol=1e-6)
    # dropout on the first layer only, and Linear -> dropout -> LayerNorm -> act in both
    assert port_net[0].dropout is not None and port_net[1].dropout is None
    assert ref_net[0].dropout is not None and ref_net[1].dropout is None
    assert isinstance(port_net[0], NormedLinear)
    last = port_net[-1].act if with_out_act else port_net[-1]
    assert isinstance(last, (SimNorm, nn.Linear))


def test_mlp_predictor_matches_reference_dynamics():
    cfg = ref_cfg()
    ref_dyn = rl.mlp(L + A, [M, M], L, act=rl.SimNorm(cfg))
    port_pred = MLPPredictor(num_tokens=1, dim=L, action_emb_dim=A, mlp_dim=M, out_act=SimNorm(8))
    port_pred.net.load_state_dict(ref_dyn.state_dict())
    z, a = torch.randn(B, L, generator=gen(5)), torch.randn(B, A, generator=gen(6))
    out = port_pred(z[:, None, None], a[:, None])[:, 0, 0]
    assert torch.allclose(out, ref_dyn(torch.cat([z, a], dim=-1)), atol=1e-6)


# -- pixel encoder -------------------------------------------------------------------------


def test_shift_aug_and_conv_stack_match_at_64px(monkeypatch):
    ref_conv = rl.conv([3, 64, 64], 8, act=None)  # ShiftAug, PixelPreprocess, 4 convs, Flatten
    port = ConvTrunk(image_size=64, num_channels=8, shift_pad=3)
    for ref_idx, port_idx in zip((2, 4, 6, 8), (0, 2, 4, 6), strict=True):
        port.conv[port_idx].load_state_dict(ref_conv[ref_idx].state_dict())
    n = 4
    x255 = torch.randint(0, 256, (n, 3, 64, 64), generator=gen(7)).float()
    shift = torch.randint(0, 7, (n, 1, 1, 2), generator=gen(8)).float()
    # a fresh copy per call: both implementations scale the drawn shift in place
    monkeypatch.setattr(
        torch,
        "randint",
        lambda *a, **k: shift.clone().to(
            dtype=k.get("dtype", torch.float32), device=k.get("device", "cpu")
        ),
    )
    # augmentation alone
    assert torch.allclose(RandomShiftsAug(3)(x255), rl.ShiftAug(3)(x255), atol=1e-4)
    # whole trunk: the reference sees uint8-range pixels, the port the shared [-1, 1] frames
    ref_out = ref_conv(x255)
    port_out = port((x255 / 127.5 - 1.0).unsqueeze(1))[:, 0, 0]
    assert port.emb_dim == ref_out.shape[-1]
    assert torch.allclose(port_out, ref_out, atol=1e-4)


def test_pixel_encoder_tails_against_the_reference():
    """The reference rgb encoder is conv -> flatten -> SimNorm (no Linear layers, 64 px
    asserted). The default ``conv512`` recipe keeps that shape at 224 px: five stride-2
    convs to 512 features and SimNorm directly, no Linear or LayerNorm. The ``conv``
    recipe instead projects the four-conv trunk through the two NormedLinear layers the
    reference uses only for *state* inputs."""
    cfg = ref_cfg()
    ref_rgb = rl.conv([3, 64, 64], 32, act=rl.SimNorm(cfg))
    assert not any(isinstance(m, nn.Linear) for m in ref_rgb.modules())
    direct = TDMPC2Encoder(latent_dim=512, trunk=Conv512Trunk(image_size=224), direct=True)
    assert not any(isinstance(m, (nn.Linear, nn.LayerNorm)) for m in direct.modules())
    assert [type(m) for m in direct.project] == [SimNorm]
    assert [type(m) for m in ref_rgb if isinstance(m, (nn.Conv2d, nn.ReLU))] == [
        type(m) for m in direct.trunk.conv if isinstance(m, (nn.Conv2d, nn.ReLU))
    ][:7]  # the same Conv2d / ReLU alternation, one stride-2 conv longer
    ref_state = rl.enc(ref_cfg(obs_shape={"state": [10]}, enc_dim=256, latent_dim=512))["state"]
    port_enc = TDMPC2Encoder(latent_dim=512, trunk=ConvTrunk(image_size=64), enc_dim=256)
    assert [type(m) for m in port_enc.project] == [NormedLinear, NormedLinear]
    assert [m.out_features for m in port_enc.project] == [m.out_features for m in ref_state]
    with pytest.raises(AssertionError):
        rl.conv([3, 224, 224], 32)


# -- policy prior --------------------------------------------------------------------------


def test_policy_prior_matches_reference(monkeypatch):
    ref = RefWorldModel(ref_cfg()).eval()
    port = make_port("cpu", action_bound=1.0).eval()
    align_port_to_ref(port, ref)
    fake = FakeRandnLike()
    monkeypatch.setattr(torch, "randn_like", fake)
    z, zg = torch.randn(B, L, generator=gen(9)), torch.randn(B, L, generator=gen(10))
    a_ref, info_ref = ref.pi(torch.cat([z, zg], dim=-1), None)
    fake.reset()
    a_port, info_port = port.pi(z, zg)
    assert torch.allclose(a_port, a_ref, atol=1e-6)
    assert torch.allclose(info_port["mean"], info_ref["mean"], atol=1e-6)
    assert torch.allclose(-info_port["log_prob"], info_ref["entropy"][:, 0], atol=1e-5)
    assert torch.allclose(info_port["scaled_entropy"], info_ref["scaled_entropy"][:, 0], atol=1e-4)


# -- value heads, return estimate, MPPI ---------------------------------------------------------


@needs_cuda
def test_value_heads_and_return_estimate_match(monkeypatch):
    cfg = ref_cfg(num_samples=S, num_elites=E, num_pi_trajs=P, iterations=1)
    agent = RefTDMPC2(cfg)
    agent.discount = 0.99
    ref = agent.model
    port = make_port("cuda", action_bound=1.0)
    align_port_to_ref(port, ref)
    route_ref_dynamics_through_port(ref, port)
    planner = make_planner(port)  # puts the port in eval mode and freezes it
    ref.eval()
    monkeypatch.setattr(torch, "randperm", fake_randperm)
    fake = FakeRandnLike()
    monkeypatch.setattr(torch, "randn_like", fake)

    z = torch.rand(S, L, generator=gen(14)).cuda()
    zg = torch.rand(S, L, generator=gen(15)).cuda()
    a = torch.randn(S, A, generator=gen(16)).clamp(-1, 1).cuda()
    z2 = torch.cat([z, zg], dim=-1)
    assert torch.allclose(
        port.reward_value(z, a, zg), rm.two_hot_inv(ref.reward(z2, a, None), cfg)[:, 0], atol=1e-5
    )
    assert torch.allclose(port.q_logits(z, a, zg), ref.Q(z2, a, None, return_type="all"), atol=1e-5)
    for reduce, return_type in (("min", "min"), ("mean", "avg")):
        assert torch.allclose(
            port.q_value(z, a, zg, reduce=reduce),
            ref.Q(z2, a, None, return_type=return_type)[:, 0],
            atol=1e-5,
        )
    actions = torch.randn(S, H, A, generator=gen(17)).clamp(-1, 1).cuda()
    v_ref = agent._estimate_value(z2, actions.permute(1, 0, 2).contiguous(), None)[:, 0]
    fake.reset()
    v_port = planner._estimate_value(z, actions, zg)
    assert torch.allclose(v_port, v_ref, rtol=1e-4, atol=1e-4)


class SeqEncode:
    """Stand-in encoder returning pre-set latents in call order (obs_0, then goal)."""

    def __init__(self, latents):
        self.latents = list(latents)

    def __call__(self, obs):
        return self.latents.pop(0)[:, None, None]


@needs_cuda
@pytest.mark.parametrize("iterations", [1, 3])
def test_mppi_fitted_mean_matches_reference_planner(monkeypatch, iterations):
    cfg = ref_cfg(num_samples=S, num_elites=E, num_pi_trajs=P, iterations=iterations)
    agent = RefTDMPC2(cfg)
    agent.discount = 0.99
    ref = agent.model
    port = make_port("cuda", action_bound=1.0)
    align_port_to_ref(port, ref)
    route_ref_dynamics_through_port(ref, port)
    planner = make_planner(port, iterations=iterations)
    ref.eval()

    z0 = torch.rand(1, L, generator=gen(18)).cuda()
    zg = torch.rand(1, L, generator=gen(19)).cuda()
    noise = torch.randn(H, S - P, A, generator=gen(20)).cuda()
    monkeypatch.setattr(torch, "randn", make_fake_randn(noise))
    monkeypatch.setattr(torch, "randperm", fake_randperm)
    fake = FakeRandnLike()
    monkeypatch.setattr(torch, "randn_like", fake)

    z2 = torch.cat([z0, zg], dim=-1)
    ref.encode = lambda obs, task=None: z2
    agent._plan(torch.zeros(1, 4, device="cuda"), t0=True, eval_mode=True, task=None)
    mean_ref = agent._prev_mean.clone()  # the fitted mean of the final iteration

    # candidate rows: reference = [pi trajectories, gaussian], port = [gaussian, pi trajectories]
    monkeypatch.setattr(torch, "randn_like", fake.rows_rolled(S, P))
    port.encode = SeqEncode([z0, zg])
    frame = {"visual": torch.zeros(1, 1, 3, 8, 8, device="cuda")}
    actions, _ = planner.plan(
        Context(obs=frame, actions=torch.zeros(1, 0, A, device="cuda")), ObsGoal(frame)
    )
    assert actions.shape == (1, H, A)
    assert torch.allclose(actions[0], mean_ref, rtol=1e-4, atol=1e-4)


# -- running scale -----------------------------------------------------------------------


@needs_cuda
def test_running_scale_matches():
    ref, port = RefRunningScale(ref_cfg(tau=0.01)), RunningScale(tau=0.01)
    g = gen(21)
    for scale in (30.0, 0.1, 5.0, 100.0, 0.01):
        q = torch.randn(64, 1, generator=g) * scale + 5  # (B, 1) like the reference's qs[0]
        ref.update(q.cuda())
        port.update(q)
        assert abs(ref.value.item() - port.value) < 1e-4


# -- one training step -------------------------------------------------------------------


@needs_cuda
def test_training_step_matches_reference_update(monkeypatch):
    cfg = ref_cfg(grad_clip_norm=1e9)
    agent = RefTDMPC2(cfg)
    agent.discount = 0.99
    ref = agent.model
    port = make_port("cuda", q_dropout=0.0, action_bound=1.0)
    align_port_to_ref(port, ref)
    route_ref_dynamics_through_port(ref, port)
    bank = torch.randn(H + 1, B, A, generator=gen(22)).cuda()
    fake = TDFakeRandnLike(bank, H)
    monkeypatch.setattr(torch, "randn_like", fake)
    monkeypatch.setattr(torch, "randperm", fake_randperm)

    z_seq = torch.rand(B, H + 1, L, generator=gen(23)).cuda()
    zg = torch.rand(B, L, generator=gen(24)).cuda()
    act = torch.randn(B, H, A, generator=gen(25)).clamp(-1, 1).cuda()
    reward = torch.rand(B, H, generator=gen(26)).cuda()

    # reference: identity encoder over time-major [z, z_g] latents
    ref.encode = lambda obs, task=None: obs
    obs_ref = torch.cat([z_seq, zg[:, None].expand(-1, H + 1, -1)], dim=-1)
    info = agent._update(
        obs_ref.permute(1, 0, 2).contiguous(),
        act.permute(1, 0, 2).contiguous(),
        reward.permute(1, 0)[..., None].contiguous(),
        torch.zeros(H, B, 1, device="cuda"),
    )

    # port: identity encoder over batch-major one-token latents
    fake.reset()
    port.encode = lambda obs: obs["z"]
    trainer = make_trainer(port, "cuda")
    port.train()
    logs = trainer.update(({"z": z_seq[:, :, None]}, act, {"z": zg[:, None, None]}, reward))

    pairs = {
        "reward_loss": (logs["reward_loss"], info["reward_loss"].item()),
        "value_loss": (logs["value_loss"], info["value_loss"].item()),
        # the reference MSE averages over 2L latent units, half of which (z_g) carry no error
        "consistency_loss (x2 ref)": (
            logs["consistency_loss"],
            2 * info["consistency_loss"].item(),
        ),
        "pi_loss": (logs["pi_loss"], info["pi_loss"].item()),
        "q_scale": (trainer.q_scale.value, info["pi_scale"].item()),
    }
    report = "\n".join(f"{k}: port={a:.6g} ref={b:.6g}" for k, (a, b) in pairs.items())
    print(report)
    bad = {k: v for k, v in pairs.items() if abs(v[0] - v[1]) > 1e-4 + 1e-3 * abs(v[1])}
    assert not bad, report


# -- the target ensemble stays in eval mode ---------------------------------------------------


def test_reference_target_qs_are_deterministic_in_train_mode():
    ref = RefWorldModel(ref_cfg(dropout=0.5))
    randomize_output_layers(ref)
    ref.train()
    z2, a = torch.randn(B, 2 * L, generator=gen(27)), torch.randn(B, A, generator=gen(28))
    first = ref.Q(z2, a, None, return_type="all", target=True)
    second = ref.Q(z2, a, None, return_type="all", target=True)
    assert torch.equal(first, second)


def test_port_target_qs_are_deterministic_in_train_mode():
    port = make_port("cpu", q_dropout=0.5)
    assert not port.target_qs.training  # from construction, as the reference's init()
    for q in port.target_qs:
        nn.init.normal_(q[-1].weight, 0, 0.1)
    port.train()
    z, zg, a = (torch.randn(B, L, generator=gen(i)) for i in (29, 30, 31))
    a = a[:, :A]
    first = port.q_logits(z, a, zg, target=True)
    second = port.q_logits(z, a, zg, target=True)
    assert torch.equal(first, second)


# -- hyperparameter audit ------------------------------------------------------------------------


def test_hyperparameter_audit_against_reference_defaults(capsys):
    ref = OmegaConf.load(REF / "config.yaml")
    base = OmegaConf.load(WT / "src/jepa_agent/configs/base/train_tdmpc2.yaml")
    conv = OmegaConf.load(WT / "src/jepa_agent/configs/tdmpc2/encoder/conv.yaml")
    conv512 = OmegaConf.load(WT / "src/jepa_agent/configs/tdmpc2/encoder/conv512.yaml")
    mppi = OmegaConf.load(WT / "src/jepa_agent/configs/planner/mppi.yaml")
    shared = {
        "model.latent_dim": (base.model.latent_dim, "latent_dim"),
        "model.simnorm_dim": (base.model.simnorm_dim, "simnorm_dim"),
        "model.mlp_dim": (base.model.mlp_dim, "mlp_dim"),
        "model.num_bins": (base.model.num_bins, "num_bins"),
        "model.vmin": (base.model.vmin, "vmin"),
        "model.vmax": (base.model.vmax, "vmax"),
        "model.num_q": (base.model.num_q, "num_q"),
        "model.q_dropout": (base.model.q_dropout, "dropout"),
        "model.log_std_min": (base.model.log_std_min, "log_std_min"),
        "model.log_std_max": (base.model.log_std_max, "log_std_max"),
        "model.tau": (base.model.tau, "tau"),
        "encoder(conv).enc_dim": (conv.enc_dim, "enc_dim"),
        "encoder.trunk.num_channels": (conv512.trunk.num_channels, "num_channels"),
        "training.batch_size": (base.training.batch_size, "batch_size"),
        "training.horizon": (base.training.horizon, "horizon"),
        "training.lr": (base.training.lr, "lr"),
        "training.enc_lr_scale": (base.training.enc_lr_scale, "enc_lr_scale"),
        "training.rho": (base.training.rho, "rho"),
        "training.consistency_coef": (base.training.consistency_coef, "consistency_coef"),
        "training.reward_coef": (base.training.reward_coef, "reward_coef"),
        "training.value_coef": (base.training.value_coef, "value_coef"),
        "training.entropy_coef": (base.training.entropy_coef, "entropy_coef"),
        "training.grad_clip": (base.training.grad_clip, "grad_clip_norm"),
        "planner.num_samples": (mppi.num_samples, "num_samples"),
        "planner.num_elites": (mppi.num_elites, "num_elites"),
        "planner.num_pi_trajs": (mppi.num_pi_trajs, "num_pi_trajs"),
        "planner.iterations": (mppi.iterations, "iterations"),
        "planner.temperature": (mppi.temperature, "temperature"),
        "planner.min_std": (mppi.min_std, "min_std"),
        "planner.max_std": (mppi.max_std, "max_std"),
    }
    mismatches = []
    lines = ["| port key | port | reference key | reference |", "|---|---|---|---|"]
    for name, (value, ref_key) in shared.items():
        ref_value = ref[ref_key]
        lines.append(f"| `{name}` | {value} | `{ref_key}` | {ref_value} |")
        if float(value) != float(ref_value):
            mismatches.append((name, value, ref_key, ref_value))
    # the reference's episode-length heuristic (tdmpc2.py:_get_discount), with its
    # config values; the port's `training.discount: auto` applies it to
    # episode_env_steps / frameskip decisions
    denom, lo, hi = ref.discount_denom, ref.discount_min, ref.discount_max
    discount_for = lambda n: min(max((n / denom - 1) / (n / denom), lo), hi)
    for n in (20, 100, 250, 500, 100_000):
        assert abs(discount_heuristic(n) - discount_for(n)) < 1e-12
    decisions = base.training.episode_env_steps // base.frameskip
    auto = resolve_discount(base.training.discount, base.training.episode_env_steps, base.frameskip)
    assert auto == discount_for(decisions)
    lines += [
        "",
        f"port-only: action_bound={base.model.action_bound}, "
        f"action_scale={base.model.action_scale}, image_size={base.model.image_size}, "
        f"discount={base.training.discount} -> {auto:.3f} ({decisions} decisions), "
        f"horizon_env_steps={mppi.horizon_env_steps}",
        f"reference discount heuristic: 20 decisions -> {discount_for(20):.3f}, 100 -> "
        f"{discount_for(100):.3f}, 500 -> {discount_for(500):.3f}",
    ]
    print("\n".join(lines))
    assert not mismatches, mismatches

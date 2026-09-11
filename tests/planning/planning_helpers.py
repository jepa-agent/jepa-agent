"""Shared dummies for planning tests: a 2-D point env whose state moves by the
action, a linear world model with matching dynamics, and a scripted sub-planner
that heads straight for the goal."""

import numpy as np
import torch
from torch import nn

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.core import AgentEnv, EvalResult, stack_obs_dicts
from jepa_agent.models import FeatureConcat, JEPAWorldModel
from jepa_agent.models.predictors.vit import ViTPredictor
from jepa_agent.planning.planners.base import BasePlanner
from jepa_agent.training.losses import StopGradTarget

RENDER = 32
STATE_DIM = 2
SUCCESS_DIST = 0.5


def make_preprocessor(action_dim: int = 2) -> Preprocessor:
    """Identity normalization + identity visual transform."""
    return Preprocessor(
        action_mean=torch.zeros(action_dim),
        action_std=torch.ones(action_dim),
        state_mean=torch.zeros(STATE_DIM),
        state_std=torch.ones(STATE_DIM),
        proprio_mean=torch.zeros(STATE_DIM),
        proprio_std=torch.ones(STATE_DIM),
        transform=lambda x: x,
    )


class DummyAgentEnv(AgentEnv):
    """Point mass on the plane: state == proprio == position, moved by the action."""

    def __init__(self):
        self._pos = np.zeros(STATE_DIM)
        self._goal = None
        self.reset_params: list[dict] = []  # records the params of every reset

    def _obs(self):
        visual = np.zeros((RENDER, RENDER, 3), dtype=np.uint8)
        pixel = np.clip(self._pos * 10 + 128, 0, 255).astype(np.uint8)
        visual[0, 0, :STATE_DIM] = pixel
        return {"visual": visual, "proprio": self._pos.astype(np.float32)}

    def sample_random_start_state(self, seed):
        return np.random.RandomState(seed).uniform(-1, 1, STATE_DIM)

    def sample_random_goal_state(self, seed, start_state):
        rng = np.random.RandomState(seed)
        rng.uniform(-1, 1, STATE_DIM)  # the start's draw
        return rng.uniform(-1, 1, STATE_DIM)

    def bind_goal(self, goal_state):
        self._goal = np.asarray(goal_state, dtype=np.float64)

    def reset(self, seed, state, **params):
        self.reset_params.append(dict(params))
        self._pos = np.asarray(state, dtype=np.float64).copy()
        return self._obs(), self._pos.copy()

    def step(self, actions):
        obses, states = [], []
        for action in np.asarray(actions):
            self._pos = self._pos + action
            obses.append(self._obs())
            states.append(self._pos.copy())
        return stack_obs_dicts(obses), np.stack(states)

    def evaluate(self, state):
        if self._goal is None:
            raise RuntimeError("DummyAgentEnv: bind_goal() before evaluate()")
        dist = float(np.linalg.norm(self._goal - np.asarray(state)))
        return EvalResult(success=dist < SUCCESS_DIST, metrics={"state_dist": dist})


class LinearWorldModel(nn.Module):
    """Perfect latent model of :class:`DummyAgentEnv`: proprio latents integrate
    the actions; visual latents are constant zeros (no gradient signal)."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.decoder = None
        self.num_hist = 1

    def encode_obs(self, obs):
        visual = obs["visual"]
        b, t = visual.shape[:2]
        return {
            "visual": torch.zeros(b, t, 1, STATE_DIM, device=visual.device),
            "proprio": obs["proprio"],
        }

    def rollout(self, obs_0, act):
        p0 = obs_0["proprio"][:, -1]  # (b, 2)
        steps = torch.cumsum(act, dim=1)
        traj = torch.cat([p0.unsqueeze(1), p0.unsqueeze(1) + steps], dim=1)  # (b, T+1, 2)
        b, num_frames = traj.shape[:2]
        z_obses = {
            "visual": torch.zeros(b, num_frames, 1, STATE_DIM, device=traj.device),
            "proprio": traj,
        }
        return z_obses, traj


class TinyEncoder(nn.Module):
    """Conv encoder producing a 2x2 patch grid over RENDER-sized frames."""

    EMB = 8

    def __init__(self):
        super().__init__()
        self.emb_dim = self.EMB
        self.latent_ndim = 2
        self.patch_size: int | None = None
        self.conv = nn.Conv2d(3, self.EMB, kernel_size=RENDER // 2, stride=RENDER // 2)

    def forward(self, x):
        out = self.conv(x)  # (b, EMB, 2, 2)
        return out.flatten(2).transpose(1, 2)  # (b, 4, EMB)


class TinyTokenizer(nn.Module):
    def __init__(self, in_chans, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim
        self.linear = nn.Linear(in_chans, emb_dim)

    def forward(self, x):
        return self.linear(x)


def make_tiny_world_model(num_hist: int = 2, num_pred: int = 1) -> JEPAWorldModel:
    """A real (tiny) JEPAWorldModel over DummyAgentEnv observations, for TTA tests."""
    conditioner = FeatureConcat(proprio_emb_dim=3, action_emb_dim=2)
    predictor = ViTPredictor(
        num_patches=conditioner.num_tokens(4),
        num_frames=num_hist,
        dim=conditioner.predictor_dim(TinyEncoder.EMB),
        depth=1,
        heads=2,
        mlp_dim=16,
        dim_head=4,
    )
    return JEPAWorldModel(
        image_size=RENDER,
        num_hist=num_hist,
        num_pred=num_pred,
        encoder=TinyEncoder(),
        proprio_encoder=TinyTokenizer(STATE_DIM, 3),
        action_encoder=TinyTokenizer(2, 2),
        predictor=predictor,
        decoder=None,
        conditioner=conditioner,
        target=StopGradTarget(),
    )


def make_spec(frameskip: int = 1) -> ActionSpaceSpec:
    """Identity-normalization spec over the dummy env's 2-D actions."""
    return ActionSpaceSpec(
        frameskip=frameskip,
        env_action_dim=STATE_DIM,
        action_mean=np.zeros(STATE_DIM, dtype=np.float32),
        action_std=np.ones(STATE_DIM, dtype=np.float32),
    )


class ScriptedSubPlanner(BasePlanner):
    """PlannerLike scripted planner: moves straight at the goal, at most
    ``max_step`` per axis, all in the first action of the horizon. Records
    every call for warm-start assertions."""

    def __init__(
        self,
        horizon_fs_actions,
        max_step=10.0,
        push_when_done=False,
        wm=None,
        objective_fn=None,
        preprocessor=None,
        spec=None,
        wandb_run=None,
    ):
        super().__init__(
            wm if wm is not None else LinearWorldModel(),
            objective_fn,
            preprocessor if preprocessor is not None else make_preprocessor(),
            spec if spec is not None else make_spec(),
            wandb_run,
        )
        self.horizon_fs_actions = horizon_fs_actions
        self.max_step = max_step
        # When already at the goal, push anyway — planned actions for successful
        # samples must be neutralized by the driver's done mask, never by this planner.
        self.push_when_done = push_when_done
        self.calls: list[dict] = []

    def plan(self, context, goal, warm_start=None, step=None):
        self._begin_plan(step)
        obs_0 = self._context_obs(context)
        obs_g = self._goal_obs(goal)
        self.calls.append(
            {
                "warm_start": None if warm_start is None else warm_start.clone(),
                "step": step,
            }
        )
        cur = torch.as_tensor(np.asarray(obs_0["proprio"]), dtype=torch.float32)[:, -1]
        goal_p = torch.as_tensor(np.asarray(obs_g["proprio"]), dtype=torch.float32)[:, -1]
        delta = goal_p - cur
        first = torch.clamp(delta, -self.max_step, self.max_step)
        if self.push_when_done:
            done = delta.abs().sum(dim=-1, keepdim=True) < 1e-6
            first = torch.where(done, torch.full_like(first, self.max_step), first)
        acts = torch.zeros(cur.shape[0], self.horizon_fs_actions, first.shape[-1])
        acts[:, 0, :] = first
        return acts, np.full(cur.shape[0], np.inf)


class DummyDset:
    """Trajectory dataset matching the goals-module contract:
    dset[i] -> (obs, act, state, params) with normalized torch actions,
    plus get_seq_length (used for the cheap length check)."""

    def get_seq_length(self, idx):
        return self[idx][0]["visual"].shape[0]

    def __init__(self, n_traj=4, traj_len=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.action_dim = STATE_DIM
        self.action_mean = torch.zeros(STATE_DIM)
        self.action_std = torch.ones(STATE_DIM)
        self.state_mean = torch.zeros(STATE_DIM)
        self.state_std = torch.ones(STATE_DIM)
        self.proprio_mean = torch.zeros(STATE_DIM)
        self.proprio_std = torch.ones(STATE_DIM)
        self.transform = lambda x: x
        self._trajs = []
        for i in range(n_traj):
            actions = torch.rand(traj_len - 1, STATE_DIM, generator=g) * 0.4 - 0.2
            init = torch.rand(STATE_DIM, generator=g)
            states = torch.cat([init.unsqueeze(0), init + torch.cumsum(actions, dim=0)])
            # pad the action sequence to traj_len like real trajectory datasets
            actions = torch.cat([actions, torch.zeros(1, STATE_DIM)])
            obs = {
                "visual": torch.zeros(traj_len, 3, RENDER, RENDER),
                "proprio": states.clone(),
            }
            self._trajs.append((obs, actions, states, {"shape": f"shape_{i}"}))

    def __len__(self):
        return len(self._trajs)

    def __getitem__(self, idx):
        return self._trajs[idx]

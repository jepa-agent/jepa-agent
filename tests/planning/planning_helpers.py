"""Shared dummies for planning tests: a 2-D point env whose state moves by the
action, a linear world model with matching dynamics, and a scripted sub-planner
that heads straight for the goal."""

import numpy as np
import torch
from torch import nn

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.traj_dataset import TrajDataset
from jepa_agent.envs.core import AgentEnv, EvalResult, stack_obs_dicts
from jepa_agent.models import (
    ConcatEncoder,
    Encoder,
    JEPAWorldModel,
    Modality,
    ProprioceptiveEmbedding,
    WorldModel,
)
from jepa_agent.models.objectives import Objective, PredMSE
from jepa_agent.models.predictors.vit import ViTPredictor
from jepa_agent.planning.planners.base import BasePlanner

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
        self.reset_params: list[dict] = []  # records the params of every reset
        self.sampler_knobs: list[dict] = []  # records the knobs every sampler call received

    def _obs(self):
        visual = np.zeros((RENDER, RENDER, 3), dtype=np.uint8)
        pixel = np.clip(self._pos * 10 + 128, 0, 255).astype(np.uint8)
        visual[0, 0, :STATE_DIM] = pixel
        return {"visual": visual, "proprio": self._pos.astype(np.float32)}

    def sample_random_start_state(self, seed, **knobs):
        self.sampler_knobs.append(dict(knobs))
        return np.random.RandomState(seed).uniform(-1, 1, STATE_DIM)

    def sample_random_goal_state(self, seed, start_state, **knobs):
        self.sampler_knobs.append(dict(knobs))
        rng = np.random.RandomState(seed)
        rng.uniform(-1, 1, STATE_DIM)  # the start's draw
        return rng.uniform(-1, 1, STATE_DIM)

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

    def evaluate(self, state, task):
        if task is None:
            raise TypeError("DummyAgentEnv.evaluate() judges a goal state; got None")
        dist = float(np.linalg.norm(np.asarray(task, dtype=np.float64) - np.asarray(state)))
        return EvalResult(success=dist < SUCCESS_DIST, metrics={"state_dist": dist})

    def measure(self, state, task):
        """``goal_distance``: the straight-line distance ``evaluate`` thresholds."""
        goal = np.asarray(task, dtype=np.float64)
        distance = np.linalg.norm(np.asarray(state, dtype=np.float64) - goal, axis=-1)
        return {"goal_distance": distance}


class _LinearEncoder(Encoder):
    """The linear model's encoder: proprio is the latent, visual is zeros."""

    emb_dim = STATE_DIM
    num_tokens = 1
    modalities: tuple[Modality, ...] = (Modality.VISUAL, Modality.PROPRIO)

    def forward(self, obs):
        return obs["proprio"].unsqueeze(2)  # (b, t, 1, STATE_DIM)

    def split(self, z):
        return {Modality.VISUAL: torch.zeros_like(z), Modality.PROPRIO: z}


class LinearWorldModel(WorldModel):
    """Perfect latent model of :class:`DummyAgentEnv`: proprio latents integrate
    the actions; visual latents are constant zeros (no gradient signal)."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.encoder = _LinearEncoder()
        self.heads = nn.ModuleDict()
        self.seen_predictor: object = "never rolled out"
        self.num_hist = 1
        self.num_pred = 1

    def encode(self, obs):
        return obs["proprio"].unsqueeze(2)  # (b, t, 1, STATE_DIM)

    def rollout(self, obs_0, act, predictor=None):
        return self.rollout_from_z(self.encode(obs_0), act, predictor=predictor)

    def rollout_from_z(self, z, act, predictor=None):
        # predictor is accepted and recorded, not used: this stand-in has no
        # predictor module, but planners pass their own so that a compiled one
        # never has to be assigned onto a shared world model.
        self.seen_predictor = predictor
        # Split the same way the real world model does, so this stand-in
        # exercises the interface the planners actually call.
        p0 = z[:, -1, 0]  # (b, 2)
        steps = torch.cumsum(act, dim=1)
        traj = torch.cat([p0.unsqueeze(1), p0.unsqueeze(1) + steps], dim=1)  # (b, T+1, 2)
        return traj.unsqueeze(2)


class TinyEncoder(Encoder):
    """Conv encoder producing a 2x2 patch grid over RENDER-sized frames."""

    EMB = 8

    def __init__(self):
        super().__init__()
        self.emb_dim = self.EMB
        self.num_tokens = 4
        self.conv = nn.Conv2d(3, self.EMB, kernel_size=RENDER // 2, stride=RENDER // 2)

    def forward(self, x):
        b, t = x.shape[:2]
        out = self.conv(x.flatten(0, 1))  # (b*t, EMB, 2, 2)
        return out.flatten(2).transpose(1, 2).unflatten(0, (b, t))  # (b, t, 4, EMB)


def make_tiny_world_model(num_hist: int = 2, num_pred: int = 1) -> JEPAWorldModel:
    """A real (tiny) JEPAWorldModel over DummyAgentEnv observations, for TTA tests."""
    encoder = ConcatEncoder(
        {
            "visual": TinyEncoder(),
            "proprio": ProprioceptiveEmbedding(
                in_chans=STATE_DIM, emb_dim=3, modality=Modality.PROPRIO
            ),
        },
        fusion="broadcast",
    )
    action_encoder = ProprioceptiveEmbedding(in_chans=2, emb_dim=2, modality=Modality.ACTION)
    predictor = ViTPredictor(
        num_hist=num_hist,
        num_pred=num_pred,
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=action_encoder.emb_dim,
        depth=1,
        heads=2,
        mlp_dim=16,
        dim_head=4,
    )
    return JEPAWorldModel(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        objective=Objective(losses={"pred_mse": PredMSE(target="stop-grad")}),
    )


def make_action_spec(frameskip: int = 1) -> ActionSpaceSpec:
    """Identity-normalization spec over the dummy env's 2-D actions."""
    return ActionSpaceSpec(
        frameskip=frameskip,
        env_action_dim=STATE_DIM,
        action_mean=np.zeros(STATE_DIM, dtype=np.float32),
        action_std=np.ones(STATE_DIM, dtype=np.float32),
    )


class ScriptedSubPlanner(BasePlanner):
    """Scripted BasePlanner: moves straight at the goal, at most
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
        action_spec=None,
        wandb_run=None,
    ):
        super().__init__(
            wm if wm is not None else LinearWorldModel(),
            objective_fn,
            preprocessor if preprocessor is not None else make_preprocessor(),
            action_spec if action_spec is not None else make_action_spec(),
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


class DummyDset(TrajDataset):
    """Trajectory dataset for the task sources: dset[i] -> (obs, act, state,
    params) with normalized torch actions, plus get_seq_length (used for the
    cheap length check)."""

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
            # params in a loader's own currency: a string knob and, like the
            # two-room loader's wall/door, a 0-d torch tensor
            params = {"shape": f"shape_{i}", "wall_location": torch.tensor(30 + i)}
            self._trajs.append((obs, actions, states, params))

    def __len__(self):
        return len(self._trajs)

    def __getitem__(self, idx):
        return self._trajs[idx]

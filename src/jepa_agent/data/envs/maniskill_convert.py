"""Convert raw mmbench2 ManiSkill collections into the layout ``ManiSkillDataset`` reads.

Raw layout, one directory per collection regime::

    <raw_root>/<regime>/<task>.pt        TensorDict [N]: obs (N, 128), action (N, 16),
                                         reward (N,), terminated (N,), episode (N,)
    <raw_root>/<regime>/<task>-<i>.png   224-px-tall strips of consecutive frames, i = 0, 1, ...

Row ``t`` of an episode is frame ``t``; ``action[t]`` / ``reward[t]`` belong to the
transition *into* frame ``t`` (NaN at ``t = 0``). A held-out tree with the same
regimes may sit under a second root (``--val_root``); its regimes are appended as
``val-<regime>`` splits so a single collection carries train and validation
episodes with the manifest telling them apart.

Output (one collection per task, the temporal-straightening layout)::

    states.pth        (E, T, 128) float32, zero-padded past the task's real width
    actions.pth       (E, T, 16)  float32, OUTGOING: action[t] leaves frame t; the
                                  last real step is zero (no NaN survives)
    rewards.pth       (E, T)      float32, incoming, reward[0] = 0
    proprio.pth       (E, T, 1)   float32 zeros (mmbench2 has no proprioception)
    seq_lengths.pth   (E,)        int64
    obses/episode_XXX.pth  (T_e, 224, 224, 3) uint8, trimmed to the real length
    manifest.json     conventions + episode_index_map (inclusive global ranges)

The task's real action/state widths come from :data:`jepa_agent.envs.maniskill.state.TASKS`
— the same table the env and the loader use — and the loader's scripted-split
padding check runs before anything is written, so a misdeclared width fails here
rather than being baked into a manifest.

Usage (``tensordict`` is needed to unpickle the raw files: ``uv sync --extra data-mmbench2``)::

    python -m jepa_agent.data.envs.maniskill_convert --raw_root <dir> --task ms-pick-cube \\
        --regimes expert holdout mixed-a mixed-b zeros --val_root <dir>/val \\
        --out <collections_root>/ms-pick-cube-1k
"""

import argparse
import json
import logging
import shutil
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from jepa_agent.data.envs.maniskill import _SCRIPTED_SPLITS, _check_scripted_padding
from jepa_agent.envs.maniskill.state import TASKS, ManiSkillTask

log = logging.getLogger(__name__)

IMAGE_SIZE = 224
RAW_KEYS = ("obs", "action", "reward", "episode")


def env_name_for(task: str) -> str:
    """``ms-pull-cube-tool`` -> ``maniskill_pullcubetool`` (the registry name)."""
    if not task.startswith("ms-"):
        raise ValueError(f"mmbench2 ManiSkill tasks start with 'ms-', got {task!r}")
    return "maniskill_" + task[len("ms-") :].replace("-", "")


def _load_raw(regime_dir: Path, task: str) -> dict[str, torch.Tensor]:
    path = regime_dir / f"{task}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = torch.load(path, weights_only=False, map_location="cpu")  # TensorDict or dict
    missing = [k for k in RAW_KEYS if k not in raw]
    if missing:
        raise KeyError(f"{path}: missing {missing}; has {sorted(raw.keys())}")
    return {k: torch.as_tensor(raw[k]).clone() for k in RAW_KEYS}


def read_strips(regime_dir: Path, task: str, expected_frames: int) -> torch.Tensor:
    """Decode ``<task>-<i>.png`` strips into ``(N, H, H, 3)`` uint8, in strip order."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # a 200-episode strip is ~200M pixels
    tiles = []
    i = 0
    while (path := regime_dir / f"{task}-{i}.png").exists():
        arr = np.asarray(Image.open(path).convert("RGB"))
        h, w, _ = arr.shape
        if w % h:
            raise ValueError(f"{path}: width {w} is not a multiple of height {h}")
        tiles.append(arr.reshape(h, w // h, h, 3).transpose(1, 0, 2, 3))
        i += 1
    if not tiles:
        raise FileNotFoundError(f"no {task}-<i>.png strips in {regime_dir}")
    frames = np.ascontiguousarray(np.concatenate(tiles))
    if len(frames) != expected_frames:
        raise ValueError(
            f"{regime_dir}/{task}: {len(frames)} strip frames but {expected_frames} rows"
        )
    if frames.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"{regime_dir}/{task}: frames are {frames.shape[1:]}, expected 224x224x3")
    return torch.from_numpy(frames)


def episode_lengths(episode: torch.Tensor) -> torch.Tensor:
    """Row counts per episode; rows must be grouped and ordered by episode."""
    diffs = torch.diff(episode)
    if len(episode) and not bool(((diffs == 0) | (diffs == 1)).all()):
        raise ValueError("episode column is not contiguous/ordered")
    _, counts = torch.unique_consecutive(episode, return_counts=True)
    return counts.to(torch.int64)


def to_outgoing(action_in: torch.Tensor) -> torch.Tensor:
    """Incoming (NaN at t=0) -> outgoing (last real step zero), per episode."""
    if not bool(torch.isnan(action_in[0]).all()):
        raise ValueError("expected the NaN dummy action at t=0 of every episode")
    if bool(torch.isnan(action_in[1:]).any()):
        raise ValueError("NaN action inside an episode")
    out = torch.zeros_like(action_in)
    out[:-1] = action_in[1:]
    return out


class _Collection:
    """Accumulates episodes across regimes; writes the layout in one pass at the end."""

    def __init__(self, spec: ManiSkillTask, env_name: str, out: Path) -> None:
        self.spec, self.env_name, self.out = spec, env_name, out
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.index_map: list[dict] = []
        self.sources: list[dict] = []

    def _check_widths(self, split: str, raw: Mapping[str, torch.Tensor]) -> None:
        """Fail before any frame is written when the declared widths disagree with the data."""
        spec = self.spec
        live_state = int((raw["obs"].abs().amax(dim=0) > 0).nonzero().max().item()) + 1
        if live_state > spec.state_dim:
            raise ValueError(
                f"{self.env_name}/{split}: state columns live up to {live_state} but the "
                f"layout is {spec.state_dim} wide"
            )
        if split.removeprefix("val-") in _SCRIPTED_SPLITS:
            tail = torch.nan_to_num(raw["action"][:, spec.action_dim :])
            live = (tail.abs().amax(dim=0) > 1e-8).nonzero().flatten()
            if live.numel():
                dims = (live + spec.action_dim).tolist()
                raise ValueError(
                    f"{self.env_name}: the {split!r} split drives action dims {dims} beyond "
                    f"the declared width {spec.action_dim}; the real action dim is at least "
                    f"{dims[-1] + 1}."
                )

    def add_regime(self, split: str, regime_dir: Path, task: str) -> None:
        raw = _load_raw(regime_dir, task)
        self._check_widths(split, raw)
        frames = read_strips(regime_dir, task, expected_frames=len(raw["episode"]))
        lengths = episode_lengths(raw["episode"])
        first = len(self.states)
        (self.out / "obses").mkdir(parents=True, exist_ok=True)
        start = 0
        for n in lengths.tolist():
            sl = slice(start, start + n)
            self.states.append(raw["obs"][sl].float())
            self.actions.append(to_outgoing(raw["action"][sl].float()))
            self.rewards.append(torch.nan_to_num(raw["reward"][sl].float()))
            # Frames go to disk now (a task's 1100 episodes would be ~4 GB in memory).
            # clone(), not contiguous(): a dim-0 slice is already contiguous, and
            # torch.save of a view serializes the WHOLE regime's storage per episode.
            idx = len(self.states) - 1
            torch.save(frames[sl].clone(), self.out / "obses" / f"episode_{idx:03d}.pth")
            start += n
        last = len(self.states) - 1
        self.index_map.append(
            {"split": split, "n_episodes": len(lengths), "global_range": [first, last]}
        )
        self.sources.append(
            {"split": split, "path": str(regime_dir / f"{task}.pt"), "n_rows": len(raw["episode"])}
        )
        log.info(
            "%s/%s: %d episodes (T=%s)", split, task, len(lengths), sorted(set(lengths.tolist()))
        )

    def _pad(self, seqs: Sequence[torch.Tensor], t_max: int) -> torch.Tensor:
        out = torch.zeros((len(seqs), t_max, *seqs[0].shape[1:]), dtype=seqs[0].dtype)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = s
        return out

    def manifest(self, task: str, actions: torch.Tensor, states: torch.Tensor) -> dict:
        return {
            "schema_version": 2,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "task": self.out.name,
            "source_task": task,
            "env_name": self.env_name,
            "conventions": {
                "action": "outgoing",
                "action_boundary": "zero",
                "action_dims_on_disk": int(actions.shape[-1]),
                "action_dims_real": self.spec.action_dim,
                "state_dims_on_disk": int(states.shape[-1]),
                "state_dims_real": self.spec.state_dim,
                "reward": "incoming",
                "image": {"layout": "THWC", "size": IMAGE_SIZE, "dtype": "uint8"},
                "episode_shape": "padded+seq_lengths",
            },
            "episode_index_map": self.index_map,
            "sources": self.sources,
        }

    def validate(self, actions: torch.Tensor, states: torch.Tensor, manifest: Mapping) -> None:
        spec = self.spec
        live_state = int((states.abs().amax(dim=(0, 1)) > 0).nonzero().max().item()) + 1
        if live_state > spec.state_dim:
            raise ValueError(
                f"{self.env_name}: state columns live up to {live_state} but the layout is "
                f"{spec.state_dim} wide"
            )
        _check_scripted_padding(dict(manifest), actions, spec.action_dim, self.env_name)
        if bool(torch.isnan(actions).any()) or bool(torch.isnan(states).any()):
            raise ValueError("NaN survived conversion")

    def write(self, task: str) -> dict:
        lengths = torch.tensor([len(s) for s in self.states], dtype=torch.int64)
        t_max = int(lengths.max())
        states = self._pad(self.states, t_max)
        actions = self._pad(self.actions, t_max)
        rewards = self._pad(self.rewards, t_max)
        manifest = self.manifest(task, actions, states)
        self.validate(actions, states, manifest)
        torch.save(states, self.out / "states.pth")
        torch.save(actions, self.out / "actions.pth")
        torch.save(rewards, self.out / "rewards.pth")
        torch.save(torch.zeros(len(lengths), t_max, 1), self.out / "proprio.pth")
        torch.save(lengths, self.out / "seq_lengths.pth")
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        log.info("wrote %d episodes (T_max=%d) to %s", len(lengths), t_max, self.out)
        return manifest


def convert(
    raw_root: Path,
    task: str,
    regimes: Sequence[str],
    out: Path,
    val_root: Path | None = None,
    overwrite: bool = False,
) -> dict:
    env_name = env_name_for(task)
    if env_name not in TASKS:
        raise KeyError(f"{task} -> {env_name} is not a registered ManiSkill task: {sorted(TASKS)}")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty (pass --overwrite)")
        shutil.rmtree(out)
    coll = _Collection(TASKS[env_name], env_name, out)
    for regime in regimes:
        coll.add_regime(regime, raw_root / regime, task)
    if val_root is not None:
        for regime in regimes:
            coll.add_regime(f"val-{regime}", val_root / regime, task)
    return coll.write(task)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw_root", type=Path, required=True, help="directory holding the regime dirs")
    p.add_argument("--task", required=True, help="mmbench2 task name, e.g. ms-pick-cube")
    p.add_argument(
        "--regimes",
        nargs="+",
        default=["expert", "holdout", "mixed-a", "mixed-b", "zeros"],
        help="regime dirs to concatenate, in this order (it fixes the episode numbering)",
    )
    p.add_argument(
        "--val_root",
        type=Path,
        default=None,
        help="second root with the same regimes, appended as val-<regime> splits",
    )
    p.add_argument("--out", type=Path, required=True, help="collection directory to write")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    convert(args.raw_root, args.task, args.regimes, args.out, args.val_root, args.overwrite)


if __name__ == "__main__":
    main()

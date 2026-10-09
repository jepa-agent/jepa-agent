"""Independent train/validation collections and planning views of egocentric data."""

import torch

from jepa_agent.data.envs.point_maze import PointMazeDataset
from jepa_agent.data.traj_dataset import TrajSlicerDataset


class PointMazeEgoDataset(PointMazeDataset):
    """Use main's tensor reader with memory-mapped episode frames."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._episode_cache: dict[int, torch.Tensor] = {}

    def _load_episode_visual_tensor(self, idx):
        if idx not in self._episode_cache:
            self._episode_cache[idx] = torch.load(
                self.data_path / "obses" / f"episode_{idx:03d}.pth",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        return self._episode_cache[idx]


def load_point_maze_ego_train_val(
    *,
    transform=None,
    data_path,
    valid_data_path,
    n_rollout=None,
    normalize_action=False,
    split_ratio=0.9,
    num_hist=0,
    num_pred=0,
    frameskip=1,
    use_preprocessed=False,
    use_frame_files=False,
):
    """Load independent collections with raw packed actions (no episode split).

    ``split_ratio`` is accepted for compatibility with main's dataset config;
    all selected episodes in each directory belong to that directory's split.
    """
    from jepa_agent.hub import resolve_data_path

    if normalize_action:
        raise ValueError("egocentric datasets require raw actions (normalize_action=false)")
    if frameskip <= 0:
        raise ValueError("frameskip must be positive")
    if not valid_data_path:
        raise ValueError("provide an independent valid_data_path")
    paths = [resolve_data_path(path).resolve() for path in (data_path, valid_data_path)]
    if paths[0] == paths[1]:
        raise ValueError("training and validation collections must be independent")
    datasets = {
        split: PointMazeEgoDataset(
            data_path=str(path),
            transform=transform,
            n_rollout=n_rollout,
            normalize_action=False,
            use_preprocessed=use_preprocessed,
            use_frame_files=use_frame_files,
        )
        for split, path in zip(("train", "valid"), paths, strict=True)
    }
    for dataset in datasets.values():
        if dataset.state_dim != 7 or dataset.action_dim % 2:
            raise ValueError("expected packed 2-D actions and seven-column egocentric states")
    if datasets["train"].action_dim != datasets["valid"].action_dim:
        raise ValueError("training and validation action widths must match")
    return (
        {
            key: TrajSlicerDataset(dataset, num_hist + num_pred, frameskip)
            for key, dataset in datasets.items()
        },
        datasets,
    )


def load_point_maze_ego_planning(*, frameskip=5, normalize_action=False, **kwargs):
    """Keep recorded states/actions at stored cadence; expose raw action statistics.

    ``pointmaze_recorded`` consumes the packed actions directly. The planner's
    ActionSpaceSpec needs the *raw* 2-D width and packs it frameskip times.
    """
    if frameskip <= 0:
        raise ValueError("frameskip must be positive")
    if normalize_action:
        raise ValueError("egocentric planning requires raw actions (normalize_action=false)")
    if not kwargs.get("valid_data_path"):
        raise ValueError("provide an independent valid_data_path for egocentric planning")
    slices, datasets = load_point_maze_ego_train_val(frameskip=1, normalize_action=False, **kwargs)
    for dataset in datasets.values():
        if dataset.action_dim != 2 * frameskip or dataset.state_dim != 7:
            raise ValueError("expected packed 2-D actions and seven-column egocentric states")
        dataset.stored_frameskip = frameskip
        dataset.action_dim = 2
        dataset.action_mean = torch.zeros(2)
        dataset.action_std = torch.ones(2)
    return slices, datasets

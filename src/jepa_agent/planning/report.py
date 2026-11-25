"""Summaries and artifacts from a finished episode.

Everything here reads the :class:`~jepa_agent.agents.episode.BatchEpisode`
ledger; nothing re-executes the env, so every number describes the trajectory
that produced the success flags. :func:`summarize` needs no model; the artifact
writers decode or encode with the world model.

Visual corruption is NOT applied here: it is a sensor property, installed at
the env boundary by ``make_env`` (see :mod:`jepa_agent.envs.corruption`), so
every frame in the ledger is already corrupted consistently.
"""

import logging
from typing import Any

import imageio
import numpy as np
import torch
from einops import rearrange
from torchvision.utils import make_grid

from jepa_agent.agents.episode import BatchEpisode
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.core import ObsDict
from jepa_agent.helpers import move_to_device
from jepa_agent.models.base import Modality
from jepa_agent.models.heads.views import tile_views

log = logging.getLogger(__name__)


def summarize(episode: BatchEpisode) -> dict[str, float]:
    """``success_rate`` (the episode's sticky verdicts under its
    ``success_check``), ``success_rate_any_env_step`` (a success verdict at any
    executed env step, whatever the protocol counts) and ``mean_<metric>`` for
    every metric the env's ``evaluate`` reports, read at the end of each row's
    reach block (the legacy ``action_len`` attribution, comparable across
    protocols) or, for rows that never reached, at their last executed env
    step. PointMaze position/pose/heading diagnostics instead use the final
    executed state and additionally report medians."""
    logs = {
        "success_rate": float(np.mean(episode.done)),
        "success_rate_any_env_step": float(np.mean(episode.success_any_env_step)),
    }
    last = episode.num_env_steps
    if last == 0:
        return logs
    # fs actions until the end of the reach block -> its last env step (1-based); inf if never
    block_end = episode.fs_actions_to_success * episode.action_spec.frameskip
    at = np.where(np.isfinite(block_end), block_end, last).astype(int) - 1
    rows = np.arange(episode.batch_size)
    final_metrics = {
        "heading_error",
        "position_success",
        "strict_position_success",
        "pose_success_30deg",
    }
    for key, buf in episode.metrics.items():
        if key in final_metrics:
            values = buf[rows, last - 1]
            logs[f"mean_{key}"] = float(np.mean(values))
            logs[f"median_{key}"] = float(np.median(values))
        else:
            logs[f"mean_{key}"] = float(np.mean(buf[rows, at]))
    log.info("Success rate: %s", logs["success_rate"])
    return logs


def save_episodes(episodes: list[BatchEpisode], filename: str = "episodes.npz") -> None:
    """Write what every evaluated episode executed and how it was judged, one
    row per task in ``task_spec.npz`` order (a batched run is one episode of
    many rows, a per-sample run many episodes of one row).

    With the task spec's start states this is enough to replay a run in the
    simulator without planning again. Arrays, ``N`` rows each:

    - ``actions`` ``(N, T_fs, action_dim)``: executed frameskip actions in
      model units; ``exec_actions`` ``(N, T_fs * frameskip, env_action_dim)``:
      the same in raw env units. Both are NaN past ``num_fs_actions``.
    - ``num_fs_actions`` ``(N,)``: frameskip actions the row's episode
      executed. In a batched run every row has the same count, and a row that
      finished earlier holds the env no-op from then on.
    - ``success``, ``env_steps_to_success``, ``fs_actions_to_success``: the
      verdicts under ``success_check`` (``inf`` = never reached).
    - ``success_any_env_step``, ``env_steps_to_success_any_env_step``: a
      success verdict at any executed env step, whatever ``success_check`` is.
    - ``frameskip`` and ``success_check``, scalars.
    """
    spec = episodes[0].action_spec
    num_fs = max(episode.budget_fs_actions for episode in episodes)
    rows = sum(episode.batch_size for episode in episodes)
    actions = np.full((rows, num_fs, spec.action_dim), np.nan, dtype=np.float32)
    exec_actions = np.full(
        (rows, num_fs * spec.frameskip, spec.env_action_dim), np.nan, dtype=np.float32
    )
    num_fs_actions = np.zeros(rows, dtype=np.int64)
    row = 0
    for episode in episodes:
        executed = episode.executed.detach().cpu()
        stop = row + episode.batch_size
        actions[row:stop, : executed.shape[1]] = executed.numpy()
        exec_actions[row:stop, : executed.shape[1] * spec.frameskip] = spec.to_env(executed)
        num_fs_actions[row:stop] = executed.shape[1]
        row = stop

    def rows_of(name: str) -> np.ndarray:
        return np.concatenate([getattr(episode, name) for episode in episodes])

    np.savez_compressed(
        filename,
        actions=actions,
        exec_actions=exec_actions,
        num_fs_actions=num_fs_actions,
        success=rows_of("done"),
        env_steps_to_success=rows_of("env_steps_to_success"),
        fs_actions_to_success=rows_of("fs_actions_to_success"),
        success_any_env_step=rows_of("success_any_env_step"),
        env_steps_to_success_any_env_step=rows_of("env_steps_to_success_any_env_step"),
        frameskip=np.int64(spec.frameskip),
        success_check=np.str_(episodes[0].success_check),
    )


def _imagine(
    episode: BatchEpisode, wm: Any, preprocessor: Preprocessor, device: torch.device
) -> torch.Tensor:
    """The world model's imagined latents ``(B, T_fs + 1, p, d)`` for the executed
    actions, from obs_0."""
    obs_0 = {key: val[:, :1] for key, val in episode.obs.items()}
    trans = move_to_device(preprocessor.transform_obs(obs_0), device)
    with torch.no_grad():
        return wm.rollout(obs_0=trans, act=episode.executed.to(device))


def _encode_visual(wm: Any, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """The visual stream of the encoder's latent for ``obs``."""
    return wm.encoder.split(wm.encode(obs))[Modality.VISUAL]


def save_latents(
    episode: BatchEpisode,
    obs_g: ObsDict,
    wm: Any,
    preprocessor: Preprocessor,
    *,
    filename: str,
    n_plot_samples: int,
) -> None:
    """Write ``<filename>_latents.npz`` for the first ``n_plot_samples`` rows.

    ``e_z``: the encoder applied to every simulator frame of the episode
    (n, T_env + 1, p, d); ``i_z``: the model's imagined latents at the frameskip
    stride (n, T_fs + 1, p, d); ``goal_z``: the encoded goal frame (n, 1, p, d);
    plus the normalized model actions, the executed env actions, the success
    verdicts and the env step of first reach (inf = never). Stored as float16 —
    DINO-token latents run to ~75k floats per frame. Needs the env-stride
    frames (``keep_env_stride_frames``).
    """
    n = min(n_plot_samples, episode.batch_size)
    if n <= 0:
        return
    device = next(wm.parameters()).device
    frames = episode.env_frames
    with torch.no_grad():
        i_z = wm.encoder.split(_imagine(episode, wm, preprocessor, device))[Modality.VISUAL]
        e_z = torch.cat(
            [
                _encode_visual(
                    wm,
                    move_to_device(
                        preprocessor.transform_obs({k: v[i : i + 1] for k, v in frames.items()}),
                        device,
                    ),
                ).cpu()
                for i in range(n)  # one row at a time: T_env + 1 frames each
            ]
        )
        goal_z = _encode_visual(
            wm,
            move_to_device(
                preprocessor.transform_obs({k: v[:n] for k, v in obs_g.items()}), device
            ),
        ).cpu()
    executed = episode.executed[:n].detach().cpu()
    np.savez_compressed(
        f"{filename}_latents.npz",
        e_z=e_z.to(torch.float16).numpy(),
        i_z=i_z[:n].detach().cpu().to(torch.float16).numpy(),
        goal_z=goal_z.to(torch.float16).numpy(),
        actions=executed.numpy(),
        exec_actions=np.asarray(episode.action_spec.to_env(executed)),
        successes=episode.done[:n],
        env_steps_to_success=np.asarray(episode.env_steps_to_success, dtype=np.float64)[:n],
        frameskip=np.int64(episode.action_spec.frameskip),
    )


def save_video(
    episode: BatchEpisode,
    obs_g: ObsDict,
    wm: Any,
    preprocessor: Preprocessor,
    *,
    filename: str,
    n_plot_samples: int,
    tag_color: tuple[int, int, int] = (0, 0, 0),
    decode: bool = True,
) -> None:
    """Simulator frames beside the decoder's view of the imagined rollout,
    stopping at each row's reach frame: one ``<filename>_<i>_<success|failure>.mp4``
    per plotted row and one ``<filename>.png`` grid. Needs a decoder and the
    env-stride frames (``keep_env_stride_frames``); a no-op without a decoder.
    """
    n = min(n_plot_samples, episode.batch_size)
    if n <= 0 or not decode or "decoder" not in getattr(wm, "heads", {}):
        return
    device = next(wm.parameters()).device
    frameskip = episode.action_spec.frameskip
    with torch.no_grad():
        i_visuals = wm.decode(_imagine(episode, wm, preprocessor, device))[
            :n
        ]  # (n, T_fs+1, views * 3, H, W)
    # stop at the reach frame; rows that never reached run to the episode's end
    reach = episode.env_steps_to_success[:n]
    stop_env = np.where(np.isfinite(reach), reach, episode.num_env_steps)
    # decoder frames exist at the fs stride: stop at the frame containing the reach
    i_visuals = _mask_after(i_visuals, np.ceil(stop_env / frameskip) + 1)
    e_visuals = preprocessor.transform_obs_visual(episode.env_frames["visual"][:n])
    e_visuals = _mask_after(e_visuals, stop_env + 1)
    goal_visual = preprocessor.transform_obs_visual(obs_g["visual"][:n])
    _plot_rollout_compare(
        e_visuals, i_visuals, goal_visual, episode.done[:n], frameskip, filename, tag_color
    )


def _mask_after(data: torch.Tensor, length: np.ndarray) -> torch.Tensor:
    """Zero out every frame from index ``length[i]`` on, per row."""
    result = data.clone()
    for i in range(data.shape[0]):
        result[i, int(length[i]) :] = 0
    return result


def _plot_rollout_compare(
    e_visuals: torch.Tensor,
    i_visuals: torch.Tensor,
    goal_visual: torch.Tensor,
    successes: np.ndarray,
    frameskip: int,
    filename: str,
    tag_color: tuple[int, int, int],
) -> None:
    """e_visuals: (n, T_env + 1, c, h, w) simulator frames; i_visuals: (n, T_fs + 1, c, h, w)
    decoder frames, repeated ``frameskip`` times to the env stride; goal_visual: (n, 1, c, h, w).
    Several camera views on the channel axis sit side by side."""
    e_visuals, i_visuals, goal_visual = (tile_views(v) for v in (e_visuals, i_visuals, goal_visual))
    i_visuals = i_visuals.unsqueeze(2)
    i_visuals = torch.cat([i_visuals] * frameskip, dim=2)  # pad to the env stride
    i_visuals = rearrange(i_visuals, "b t n c h w -> b (t n) c h w")
    i_visuals = i_visuals[:, : i_visuals.shape[1] - (frameskip - 1)]

    h, w = e_visuals.shape[-2], e_visuals.shape[-1]

    for idx in range(e_visuals.shape[0]):
        success_tag = "success" if successes[idx] else "failure"
        frames = []
        for i in range(e_visuals.shape[1]):
            e_obs = torch.cat([e_visuals[idx, i].cpu(), goal_visual[idx, 0]], dim=2)
            i_obs = torch.cat([i_visuals[idx, i].cpu(), goal_visual[idx, 0]], dim=2)
            frame = torch.cat([e_obs, i_obs], dim=1)
            frames.append(rearrange(frame, "c h w -> h w c").detach().cpu().numpy())
        video_writer = imageio.get_writer(f"{filename}_{idx}_{success_tag}.mp4", fps=12)
        tags = [("Simulator", 0, 0), ("Decoder", 0, h), ("Goal", w, 0), ("Goal", w, h)]
        for frame_np in frames:
            frame_np = frame_np * 2 - 1 if frame_np.min() >= 0 else frame_np
            frame_np = (((np.clip(frame_np, -1, 1) + 1) / 2) * 255).astype(np.uint8)
            video_writer.append_data(_draw_tags(frame_np, tags, h, tag_color))
        video_writer.close()

    # the grid shows the fs stride only
    e_visuals = e_visuals[:, ::frameskip]
    i_visuals = i_visuals[:, ::frameskip]
    n_columns = e_visuals.shape[1]
    assert i_visuals.shape[1] == n_columns, (
        f"Rollout lengths do not match, {e_visuals.shape[1]} and {i_visuals.shape[1]}"
    )
    e_visuals = torch.cat([e_visuals.cpu(), goal_visual], dim=1)  # add a goal column
    i_visuals = torch.cat([i_visuals.cpu(), goal_visual], dim=1)
    rollout = torch.cat([e_visuals.cpu(), i_visuals.cpu()], dim=1)
    n_columns += 1

    imgs_for_plotting = rearrange(rollout, "b h c w1 w2 -> (b h) c w1 w2")
    imgs_for_plotting = (
        imgs_for_plotting * 2 - 1 if imgs_for_plotting.min() >= 0 else imgs_for_plotting
    )
    pad = 2  # make_grid default padding
    grid = make_grid(imgs_for_plotting, nrow=n_columns, normalize=True, value_range=(-1, 1))
    grid = grid.mul(255).clamp(0, 255).byte().permute(1, 2, 0).numpy()

    def cell(row: int, col: int) -> tuple[int, int]:  # top-left pixel of a grid cell
        return pad + col * (w + pad), pad + row * (h + pad)

    tags = []
    for s in range(rollout.shape[0]):  # each sample: env row, then decoder row
        tags.append(("Simulator", *cell(2 * s, 0)))
        tags.append(("Decoder", *cell(2 * s + 1, 0)))
        tags.append(("Goal", *cell(2 * s, n_columns - 1)))
        tags.append(("Goal", *cell(2 * s + 1, n_columns - 1)))
    imageio.imwrite(f"{filename}.png", _draw_tags(grid, tags, h, tag_color))


def _draw_tags(
    img: np.ndarray, tags: list[tuple[str, int, int]], frame_h: int, color: tuple[int, int, int]
) -> np.ndarray:
    """Badge-style tags (colored box, white bold text) on a uint8 HWC image.
    tags: list of (text, x, y)."""
    from PIL import Image, ImageDraw, ImageFont

    size = max(13, frame_h // 13)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    try:
        from matplotlib import font_manager

        font = ImageFont.truetype(
            font_manager.findfont(font_manager.FontProperties(weight="bold")), size
        )
    except Exception:
        font = ImageFont.load_default()
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    pad = max(3, size // 5)
    for text, x, y in tags:
        bb = draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        box = [x + 4, y + 4, x + 4 + tw + 2 * pad, y + 4 + th + 2 * pad]
        draw.rectangle(box, fill=tuple(color))
        draw.text((x + 4 + pad, y + 4 + pad - bb[1]), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)

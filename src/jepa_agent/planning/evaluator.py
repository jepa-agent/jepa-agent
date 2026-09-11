"""Evaluates planned actions: rolls them out in the world model and the real
env side by side, computes success metrics, and renders comparison plots/videos.

Visual corruption is NOT applied here: it is a sensor property, installed at the
env boundary by ``make_env`` (see :mod:`jepa_agent.envs.corruption`), so every
observation this evaluator sees is already corrupted consistently.
"""

import logging
from typing import Any

import imageio
import numpy as np
import torch
from einops import rearrange
from torchvision.utils import make_grid

from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.trajdict import move_to_device
from jepa_agent.envs.vector import VectorAgentEnv

log = logging.getLogger(__name__)


class PlanEvaluator:
    """Evaluator for planning."""

    def __init__(
        self,
        obs_0: dict[str, np.ndarray],
        obs_g: dict[str, np.ndarray],
        state_0: np.ndarray,
        state_g: np.ndarray,
        env: VectorAgentEnv,
        wm: Any,  # structurally a JEPAWorldModel; dummies allowed in tests
        frameskip: int,
        seed: list[int],
        preprocessor: Preprocessor,
        n_plot_samples: int,
        decode_for_viz: bool = True,
        save_latents: bool = True,
    ) -> None:
        self.obs_0 = obs_0
        self.obs_g = obs_g
        self.state_0 = state_0
        self.state_g = state_g
        self.env = env
        self.wm = wm
        self.frameskip = frameskip
        self.seed = seed
        self.preprocessor = preprocessor
        self.n_plot_samples = n_plot_samples
        self.decode_for_viz = bool(decode_for_viz)
        self.save_latents = bool(save_latents)
        self.device = next(wm.parameters()).device

        self.plot_full = False  # plot all frames or frames after frameskip
        self.viz_tag_color = (0, 0, 0)  # badge color; the session sets this per planner arm

    def assign_init_cond(self, obs_0, state_0):
        self.obs_0 = obs_0
        self.state_0 = state_0

    def assign_goal_cond(self, obs_g, state_g):
        self.obs_g = obs_g
        self.state_g = state_g

    def get_init_cond(self):
        return self.obs_0, self.state_0

    def _get_trajdict_last(self, dct, length):
        new_dct = {}
        for key, value in dct.items():
            new_dct[key] = self._get_traj_last(value, length) if value is not None else None
        return new_dct

    def _get_traj_last(self, traj_data, length):
        last_index = np.where(length == np.inf, -1, length - 1)
        last_index = last_index.astype(int)
        if isinstance(traj_data, torch.Tensor):
            traj_data = traj_data[np.arange(traj_data.shape[0]), last_index].unsqueeze(1)
        else:
            traj_data = np.expand_dims(traj_data[np.arange(traj_data.shape[0]), last_index], axis=1)
        return traj_data

    def _mask_traj(self, data, length):
        """Zero out everything after specified indices for each trajectory in the tensor."""
        result = data.clone()  # Clone to preserve the original tensor
        for i in range(data.shape[0]):
            if length[i] != np.inf:
                result[i, int(length[i]) :] = 0
        return result

    def eval_actions(
        self,
        actions,
        action_len=None,
        filename="output",
        save_video=False,
        successes=None,
        env_steps_to_success=None,
    ):
        """
        actions: detached torch tensors on the model device.
        successes: episode-level success verdicts to report instead of
            re-scoring the final state — the agent loop detects success at
            every env step (sticky), and re-scoring only the frame at
            ``action_len`` would contradict it on reach-then-leave episodes.
            None -> score the final state against the goal (open-loop replay
            semantics).
        env_steps_to_success: (B,) exact first-reach env steps; videos and
            plots stop at the reached frame instead of the block end.
            None -> stop at ``action_len`` blocks.
        Returns:
            metrics, and feedback from env
        """
        n_evals = actions.shape[0]
        if action_len is None:
            action_len = np.full(n_evals, np.inf)
        video_len_env_steps = np.asarray(action_len) * self.frameskip
        if env_steps_to_success is not None:
            video_len_env_steps = np.where(
                np.isfinite(env_steps_to_success), env_steps_to_success, video_len_env_steps
            )
        # rollout in wm
        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(self.obs_0), self.device)
        with torch.no_grad():
            i_z_obses, _ = self.wm.rollout(
                obs_0=trans_obs_0,
                act=actions,
            )
        i_final_z_obs = self._get_trajdict_last(i_z_obses, action_len + 1)

        # rollout in env
        exec_actions = rearrange(actions.cpu(), "b t (f d) -> b (t f) d", f=self.frameskip)
        exec_actions = self.preprocessor.denormalize_actions(exec_actions).numpy()
        obs_0, state_0 = self.env.reset(self.seed, self.state_0)
        obses, states = self.env.step(exec_actions)
        e_obses = {
            key: np.concatenate([obs_0[key][:, None], val], axis=1) for key, val in obses.items()
        }
        e_states = np.concatenate([state_0[:, None], states], axis=1)
        e_visuals = e_obses["visual"]
        e_final_obs = self._get_trajdict_last(e_obses, action_len * self.frameskip + 1)
        e_final_state = self._get_traj_last(e_states, action_len * self.frameskip + 1)[
            :, 0
        ]  # reduce dim back

        # compute eval metrics
        logs, successes = self._compute_rollout_metrics(
            e_state=e_final_state,
            e_obs=e_final_obs,
            i_z_obs=i_final_z_obs,
            successes=successes,
        )

        if save_video and self.save_latents:
            # the latent trajectories behind the plots, for offline analysis (PCA etc.).
            # Re-encodes the executed rollout, so disable with save_latents=false when
            # eval throughput matters more than the latent dump.
            self._save_latents(
                filename, i_z_obses, e_obses, actions, exec_actions, successes, video_len_env_steps
            )

        # plot trajs, stopping at the reached frame
        if self.decode_for_viz and self.wm.decoder is not None:
            with torch.no_grad():
                i_visuals = self.wm.decode_obs(i_z_obses)[0]["visual"]
            # decoder frames exist at the fs stride: stop at the frame containing the reach
            i_len = np.where(
                np.isfinite(video_len_env_steps),
                np.ceil(video_len_env_steps / self.frameskip),
                np.inf,
            )
            i_visuals = self._mask_traj(i_visuals, i_len + 1)
            e_visuals_t = self.preprocessor.transform_obs_visual(e_visuals)
            e_visuals_t = self._mask_traj(e_visuals_t, video_len_env_steps + 1)
            self._plot_rollout_compare(
                e_visuals=e_visuals_t,
                i_visuals=i_visuals,
                successes=successes,
                save_video=save_video,
                filename=filename,
            )

        return logs, successes, e_obses, e_states

    def _save_latents(
        self, filename, i_z_obses, e_obses, actions, exec_actions, successes, video_len_env_steps
    ):
        """Write ``<filename>_latents.npz`` for the first ``n_plot_samples`` evals.

        ``e_z``: the encoder applied to every simulator frame of the executed
        rollout (n, T_env + 1, p, d); ``i_z``: the model's imagined latents at the
        frameskip stride (n, T_wm, p, d); ``goal_z``: the encoded goal frame
        (n, 1, p, d); plus the normalized WM actions, the executed env actions,
        the success verdicts and the env step of first reach (inf = never). Stored
        as float16 — DINO-token latents run to ~75k floats per frame.
        """
        n = min(self.n_plot_samples, len(successes))
        if n <= 0:
            return
        with torch.no_grad():
            e_z = torch.cat(
                [
                    self.wm.encode_obs(
                        move_to_device(
                            self.preprocessor.transform_obs(
                                {k: v[i : i + 1] for k, v in e_obses.items()}
                            ),
                            self.device,
                        )
                    )["visual"].cpu()
                    for i in range(n)  # one sample at a time: T_env+1 frames each
                ]
            )
            goal_z = self.wm.encode_obs(
                move_to_device(
                    self.preprocessor.transform_obs({k: v[:n] for k, v in self.obs_g.items()}),
                    self.device,
                )
            )["visual"].cpu()
        np.savez_compressed(
            f"{filename}_latents.npz",
            e_z=e_z.to(torch.float16).numpy(),
            i_z=i_z_obses["visual"][:n].detach().cpu().to(torch.float16).numpy(),
            goal_z=goal_z.to(torch.float16).numpy(),
            actions=actions[:n].detach().cpu().numpy(),
            exec_actions=np.asarray(exec_actions)[:n],
            successes=np.asarray(successes)[:n],
            env_steps_to_success=np.asarray(video_len_env_steps, dtype=np.float64)[:n],
            frameskip=np.int64(self.frameskip),
        )

    def _compute_rollout_metrics(self, e_state, e_obs, i_z_obs, successes=None):
        """
        Returns:
            logs, successes
        """
        self.env.bind_goal(self.state_g)
        eval_results = dict(self.env.evaluate(e_state))
        if successes is None:
            successes = eval_results["success"]
        else:
            successes = np.asarray(successes)
            eval_results["success"] = successes

        logs = {
            "success_rate" if key == "success" else f"mean_{key}": (
                np.mean(value.astype(float)) if key == "success" else np.mean(value)
            )
            for key, value in eval_results.items()
        }

        log.info("Success rate: %s", logs["success_rate"])
        log.info("%s", eval_results)

        # axis=1 is the singleton frame axis, so despite the name these are
        # elementwise |diff| means, not per-sample L2 — kept byte-identical to the
        # reference evaluator for old-vs-new comparability (docs/tbd.md #3).
        # Success metrics come from env.evaluate.
        visual_dists = np.linalg.norm(e_obs["visual"] - self.obs_g["visual"], axis=1)
        mean_visual_dist = np.mean(visual_dists)
        proprio_dists = np.linalg.norm(e_obs["proprio"] - self.obs_g["proprio"], axis=1)
        mean_proprio_dist = np.mean(proprio_dists)

        e_obs = move_to_device(self.preprocessor.transform_obs(e_obs), self.device)
        with torch.no_grad():
            e_z_obs = self.wm.encode_obs(e_obs)
        div_visual_emb = torch.norm(e_z_obs["visual"] - i_z_obs["visual"]).item()
        if e_z_obs["proprio"] is not None and i_z_obs["proprio"] is not None:
            div_proprio_emb = torch.norm(e_z_obs["proprio"] - i_z_obs["proprio"]).item()
        else:
            div_proprio_emb = 0.0

        logs.update(
            {
                "mean_visual_dist": mean_visual_dist,
                "mean_proprio_dist": mean_proprio_dist,
                "mean_div_visual_emb": div_visual_emb,
                "mean_div_proprio_emb": div_proprio_emb,
            }
        )

        return logs, successes

    def _plot_rollout_compare(self, e_visuals, i_visuals, successes, save_video=False, filename=""):
        """
        i_visuals may have less frames than e_visuals due to frameskip, so pad accordingly
        e_visuals: (b, t, h, w, c)
        i_visuals: (b, t, h, w, c)
        goal: (b, h, w, c)
        """
        e_visuals = e_visuals[: self.n_plot_samples]
        i_visuals = i_visuals[: self.n_plot_samples]
        goal_visual = self.preprocessor.transform_obs_visual(
            self.obs_g["visual"][: self.n_plot_samples]
        )

        i_visuals = i_visuals.unsqueeze(2)
        i_visuals = torch.cat(
            [i_visuals] + [i_visuals] * (self.frameskip - 1),
            dim=2,
        )  # pad i_visuals (due to frameskip)
        i_visuals = rearrange(i_visuals, "b t n c h w -> b (t n) c h w")
        i_visuals = i_visuals[:, : i_visuals.shape[1] - (self.frameskip - 1)]

        h, w = e_visuals.shape[-2], e_visuals.shape[-1]

        if save_video:
            for idx in range(e_visuals.shape[0]):
                success_tag = "success" if successes[idx] else "failure"
                frames = []
                for i in range(e_visuals.shape[1]):
                    e_obs = torch.cat([e_visuals[idx, i].cpu(), goal_visual[idx, 0]], dim=2)
                    i_obs = torch.cat([i_visuals[idx, i].cpu(), goal_visual[idx, 0]], dim=2)
                    frame = torch.cat([e_obs, i_obs], dim=1)
                    frames.append(rearrange(frame, "c h w -> h w c").detach().cpu().numpy())
                video_writer = imageio.get_writer(f"{filename}_{idx}_{success_tag}.mp4", fps=12)
                tags = [
                    ("Simulator", 0, 0),
                    ("Decoder", 0, h),
                    ("Goal", w, 0),
                    ("Goal", w, h),
                ]
                for frame_np in frames:
                    frame_np = frame_np * 2 - 1 if frame_np.min() >= 0 else frame_np
                    frame_np = (((np.clip(frame_np, -1, 1) + 1) / 2) * 255).astype(np.uint8)
                    video_writer.append_data(self._draw_tags(frame_np, tags, h))
                video_writer.close()

        # pad i_visuals or subsample e_visuals
        if not self.plot_full:
            e_visuals = e_visuals[:, :: self.frameskip]
            i_visuals = i_visuals[:, :: self.frameskip]

        n_columns = e_visuals.shape[1]
        assert i_visuals.shape[1] == n_columns, (
            f"Rollout lengths do not match, {e_visuals.shape[1]} and {i_visuals.shape[1]}"
        )

        # add a goal column
        e_visuals = torch.cat([e_visuals.cpu(), goal_visual], dim=1)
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

        def cell(row, col):  # top-left pixel of a grid cell
            return pad + col * (w + pad), pad + row * (h + pad)

        tags = []
        for s in range(rollout.shape[0]):  # each sample: env row, then decoder row
            tags.append(("Simulator", *cell(2 * s, 0)))
            tags.append(("Decoder", *cell(2 * s + 1, 0)))
            tags.append(("Goal", *cell(2 * s, n_columns - 1)))
            tags.append(("Goal", *cell(2 * s + 1, n_columns - 1)))
        imageio.imwrite(f"{filename}.png", self._draw_tags(grid, tags, h))

    def _draw_tags(self, img, tags, frame_h):
        """Badge-style tags (colored box, white bold text) on a uint8 HWC image.
        tags: list of (text, x, y); box color = self.viz_tag_color."""
        from PIL import Image, ImageDraw, ImageFont

        color = tuple(self.viz_tag_color)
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
            draw.rectangle([x + 4, y + 4, x + 4 + tw + 2 * pad, y + 4 + th + 2 * pad], fill=color)
            draw.text((x + 4 + pad, y + 4 + pad - bb[1]), text, fill=(255, 255, 255), font=font)
        return np.asarray(pil)

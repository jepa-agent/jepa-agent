"""Collection-only reflex driving and raw-step diagnostics."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ReflexConfig:
    rays: int = 9
    ray_range: float = 4.0
    hold_min: int = 10
    hold_max: int = 30
    stop_margin: float = 0.4
    stop_speed: float = 0.26
    thrust_mean: float = 0.6
    thrust_ar: float = 0.90
    turn_ar: float = 0.85
    thrust_noise: float = 0.08
    turn_noise: float = 0.15
    innovation_df: float = 3.0
    burst_probability: float = 0.01  # ~5% occupancy for 3..8-step bursts
    burst_min: int = 3
    burst_max: int = 8
    stop_probability: float = 0.005
    turn_probability: float = 0.005
    stationary_speed: float = 0.1
    pause_min: int = 3
    pause_max: int = 8
    steering_steps: float = 4.0
    junction_fraction: float = 0.8
    sharp_turn: float = 0.4
    turn_thrust: float = 0.2
    open_clearance: float = 1.0
    side_margin: float = 0.6
    side_gain: float = 1.0
    refine_window: float = 0.5

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"reflex {name} must be nonnegative and finite")
        for name in (
            "thrust_ar",
            "turn_ar",
            "burst_probability",
            "stop_probability",
            "turn_probability",
            "thrust_mean",
            "turn_thrust",
            "junction_fraction",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"reflex {name} must be in [0, 1]")
        if self.stop_probability + self.turn_probability > 1:
            raise ValueError("reflex stop and turn probabilities must sum to at most one")
        for low, high in (
            (self.hold_min, self.hold_max),
            (self.burst_min, self.burst_max),
            (self.pause_min, self.pause_max),
        ):
            if not isinstance(low, int) or not isinstance(high, int) or not 1 <= low <= high:
                raise ValueError("reflex durations must be ordered positive integers")
        if not isinstance(self.rays, int) or self.rays < 3 or self.rays % 2 != 1:
            raise ValueError("reflex ray count must be odd and at least three")
        if min(self.ray_range, self.innovation_df, self.steering_steps, self.stop_margin) <= 0:
            raise ValueError("reflex range, df, steering_steps and stop_margin must be positive")

    def manifest(self):
        return {**asdict(self), "ray_angles_degrees": np.linspace(-90, 90, self.rays).tolist()}


def reflect(value, low, high):
    width = high - low
    phase = (value - low) % (2 * width)
    return low + np.where(phase <= width, phase, 2 * width - phase)


@dataclass(frozen=True)
class DriveConfig:
    forward_only: bool = False
    reversal_rate: float = 0.01
    thrust_mean: float = 0.6
    thrust_ar: float = 0.95
    thrust_noise: float = 0.12
    turn_ar: float = 0.85 ** (1 / 5)
    turn_noise: float = 0.0876
    innovation_df: float = 2.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"drive {name} must be nonnegative and finite")
        for name in ("thrust_mean", "thrust_ar", "turn_ar"):
            if getattr(self, name) > 1:
                raise ValueError(f"drive {name} must be in [0, 1]")
        if not isinstance(self.forward_only, bool) or self.reversal_rate > 0.25:
            raise ValueError("drive forward_only must be boolean and reversal_rate <= 0.25")
        if self.innovation_df <= 0:
            raise ValueError("drive innovation_df must be positive")

    def manifest(self):
        return {
            **asdict(self),
            "initial_action": [self.thrust_mean, 0.0],
            "action_low": [0.0 if self.forward_only else -1.0, -1.0],
            "action_high": [1.0, 1.0],
            "bounds_method": "reflection",
            "cadence": "every raw env.step",
            "state_independent": True,
        }


class Drive:
    """Reflected action AR(1), with a forward-biased direction process and no scene access."""

    def __init__(self, rng, config=None):
        self.rng = rng
        self.config = config or DriveConfig()
        self.previous = np.array([self.config.thrust_mean, 0.0])
        self.direction = 1

    def action(self, env=None):
        c = self.config
        if not c.forward_only and self.rng.uniform() < c.reversal_rate * (
            1 if self.direction == 1 else 4
        ):
            self.direction *= -1
        mean = np.array([self.direction * c.thrust_mean, 0.0])
        self.previous = reflect(
            mean
            + np.array([c.thrust_ar, c.turn_ar]) * (self.previous - mean)
            + np.array([c.thrust_noise / np.sqrt(3), c.turn_noise])
            * self.rng.standard_t(c.innovation_df, 2),
            np.array([0.0 if c.forward_only else -1.0, -1.0]),
            np.ones(2),
        )
        return self.previous.copy()


class ReflexDrive:
    """Call immediately before each raw step; never pass policy state to models."""

    def __init__(self, rng, config=None):
        self.rng = rng
        self.config = config or ReflexConfig()
        self.noise = np.zeros(2)
        self.hold = self.burst = self.pause = 0
        self.target = 0.0
        self.escape = 0.0
        self.burst_action = np.zeros(2)
        self.pause_turn = 0.0

    def action(self, env):
        c, rng = self.config, self.rng
        rays = env.geometry.rays(env.data.qpos, env.heading, c.rays, c.ray_range)
        speed = np.linalg.norm(env.data.qvel)
        self.noise = np.array([c.thrust_ar, c.turn_ar]) * self.noise + np.array(
            [c.thrust_noise, c.turn_noise]
        ) * rng.standard_t(c.innovation_df, 2)
        if self.burst == 0 and rng.uniform() < c.burst_probability:
            self.burst = rng.randint(c.burst_min, c.burst_max + 1)
            self.burst_action = rng.uniform([0, -1], [1, 1])
        if self.burst:
            self.burst -= 1
            return self.burst_action.copy()
        if self.pause == 0:
            draw = rng.uniform()
            if draw < c.stop_probability + c.turn_probability:
                self.pause = rng.randint(c.pause_min, c.pause_max + 1)
                self.pause_turn = 0.0 if draw < c.stop_probability else rng.choice([-1, 1])
        if self.pause:
            self.pause -= 1
            if self.pause_turn and speed > c.stationary_speed:
                return np.zeros(2)
            return np.array([0.0, self.pause_turn])
        forward = rays[c.rays // 2]
        stopping = c.stop_margin + c.stop_speed * speed
        # Latch the turn direction until the centre ray clears the opening
        # threshold. A stalled frontal stop must not alternate argmax sides.
        if (
            rays.max() < c.open_clearance
            or (speed < c.stationary_speed and forward < c.stop_margin)
            or self.escape
        ):
            if not self.escape:
                self.escape = -1.0 if np.argmax(rays) < c.rays // 2 else 1.0
            if forward < c.open_clearance:
                return np.array([0.0, self.escape])
            self.escape = 0.0
            # Commit to the opening, discarding the obstructed pre-escape target.
            self.target, self.hold = env.heading, c.hold_min
            return np.array([c.thrust_mean, 0.0])
        angles = np.linspace(-np.pi / 2, np.pi / 2, c.rays)
        open_ids = np.flatnonzero(rays >= max(c.open_clearance, c.junction_fraction * rays.max()))
        if self.hold <= 0 and len(open_ids):
            chosen = int(rng.choice(open_ids))
            self.target = env.heading + angles[chosen]
            self.hold = rng.randint(c.hold_min, c.hold_max + 1)
        self.hold -= 1
        # Follow the corridor: re-aim at the most open ray near the current target.
        rel = (self.target - env.heading + np.pi) % (2 * np.pi) - np.pi
        near = np.flatnonzero(np.abs(angles - rel) <= c.refine_window)
        if len(near):
            # Equal-clearance rays retain the nearest target, rather than
            # drifting to the leftmost ray on every step in open space.
            best = near[rays[near] == rays[near].max()]
            chosen = best[np.argmin(np.abs(angles[best] - rel))]
            self.target = env.heading + angles[chosen]
        delta = (self.target - env.heading + np.pi) % (2 * np.pi) - np.pi
        turn = np.clip(delta / max(c.steering_steps * env.max_turn, 1e-12), -1, 1)
        # Keep off side walls: steer away from the closer side when it is near.
        left, right = rays[angles > 0.3].min(), rays[angles < -0.3].min()
        side = min(left, right)
        if side < c.side_margin:
            push = c.side_gain * (c.side_margin - side) / c.side_margin
            turn = np.clip(turn + (push if right < left else -push), -1, 1)
        action = reflect(
            np.array([c.thrust_mean, turn]) + self.noise, np.array([0, -1]), np.ones(2)
        )
        # Avoidance is applied after noise, except during deliberate bursts.
        if abs(delta) > c.sharp_turn:
            action[0] = min(action[0], c.turn_thrust)
        if forward < stopping:
            action[0] = min(action[0], c.turn_thrust * forward / stopping)
            action[1] = np.sign(angles[int(np.argmax(rays))]) or rng.choice([-1, 1])
        return action


@dataclass(frozen=True)
class MixtureConfig:
    drive_share: float = 0.5
    segment_min: int = 50
    segment_max: int = 200

    def __post_init__(self):
        if not 0 <= self.drive_share <= 1:
            raise ValueError("drive_share must be in [0, 1]")
        if not all(isinstance(x, int) for x in (self.segment_min, self.segment_max)) or not (
            1 <= self.segment_min <= self.segment_max
        ):
            raise ValueError("segment lengths must be ordered positive integers")

    def manifest(self):
        return asdict(self)


class Mixture:
    """Uniform-duration segments, with independently weighted sampler selection."""

    def __init__(self, rng, config=None, drive_config=None, reflex_config=None):
        self.rng = rng
        self.config = config or MixtureConfig()
        self.policies: dict[str, Drive | ReflexDrive] = {
            "drive": Drive(np.random.RandomState(rng.randint(2**31)), drive_config),
            "reflex_drive": ReflexDrive(np.random.RandomState(rng.randint(2**31)), reflex_config),
        }
        self.remaining = 0
        self.label = "drive"
        self.segment_id = -1

    def action(self, env):
        if self.remaining == 0:
            c = self.config
            self.label = "drive" if self.rng.uniform() < c.drive_share else "reflex_drive"
            self.remaining = self.rng.randint(c.segment_min, c.segment_max + 1)
            self.segment_id += 1
        self.remaining -= 1
        return self.policies[self.label].action(env)


class Escape:
    """Post-sampler recovery; clearance releases it even while stationary.

    After a cap, reset the stall counter so the sampler gets ten steps before
    another attempt. Speed never releases an active recovery.
    """

    def __init__(self, rng, forward_only=False, open_clearance=1.0):
        if not np.isfinite(open_clearance) or open_clearance <= 0:
            raise ValueError("open_clearance must be positive and finite")
        self.rng, self.forward_only = rng, forward_only
        self.open_clearance = open_clearance
        self.stalled = self.age = self.back_steps = 0
        self.active = False
        self.started = False
        self.turn = 0.0
        self.steps_active = self.cap_exits = self.clearance_exits = 0

    def action(self, env, action):
        if not self.started:
            self.started = True
            return action
        if self.active:
            forward = env.geometry.rays(env.data.qpos, env.heading)[4]
            cleared = forward > self.open_clearance and (
                self.forward_only or self.age >= self.back_steps
            )
            if cleared or self.age >= 40:
                self.clearance_exits += int(cleared)
                self.cap_exits += int(not cleared)
                self.active = False
                self.stalled = 0
                return action
        else:
            self.stalled = self.stalled + 1 if np.linalg.norm(env.data.qvel) < 0.1 else 0
            if self.stalled < 10:
                return action
            self.active, self.age = True, 0
            self.back_steps = self.rng.randint(5, 11)
            self.turn = float(self.rng.choice([-1, 1]))
        thrust = -0.5 if not self.forward_only and self.age < self.back_steps else 0.0
        self.age += 1
        self.steps_active += 1
        return np.array([thrust, self.turn])

    def manifest(self):
        return dict(
            stall_steps=10,
            speed_threshold=0.1,
            reverse_thrust=-0.5,
            reverse_steps=[5, 10],
            cap_steps=40,
            open_clearance=self.open_clearance,
            forward_only=self.forward_only,
            steps_active=self.steps_active,
            cap_exits=self.cap_exits,
            clearance_exits=self.clearance_exits,
        )


class DrivingDiagnostics:
    def __init__(self):
        self.states, self.actions, self.clearances, self.contacts = [], [], [], []
        self.labels, self.segment_ids = [], []

    def record(self, env, action, sampler="unknown", segment_id=None):
        self.labels.append(sampler)
        self.segment_ids.append(segment_id)
        self.states.append(np.r_[env.data.qpos.copy(), env.data.qvel.copy(), env.heading])
        self.actions.append(np.asarray(action).copy())
        self.clearances.append(env.geometry.clearance(env.data.qpos))
        particle = env.model.geom("particle_geom").id
        walls = {env.model.geom(f"wall_{w}_{h}").id for w, h in np.argwhere(env.maze_arr == 10)}
        self.contacts.append(
            any(
                (contact.geom1 == particle and contact.geom2 in walls)
                or (contact.geom2 == particle and contact.geom1 in walls)
                for contact in env.data.contact[: env.data.ncon]
            )
        )

    def summary(self, env, block_size=5):
        state, actions = np.asarray(self.states), np.asarray(self.actions)
        speed = np.linalg.norm(state[:, 2:4], axis=1)
        edges = np.diff(np.r_[False, speed < 0.1, False].astype(int))
        stretches = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        angle = np.abs(
            (np.arctan2(state[:, 3], state[:, 2]) - state[:, 4] + np.pi) % (2 * np.pi) - np.pi
        )
        open_space = (speed > 0.5) & (np.asarray(self.clearances) > 0.25)
        cells = np.floor(state[:, :2] / env.maze_scale + 0.2 + 0.5).astype(int)
        counts = np.array([np.sum(np.all(cells == cell, axis=1)) for cell in env.geometry.cells])
        p = counts[counts > 0] / max(counts.sum(), 1)
        hist = np.histogram2d(
            actions[:, 0],
            actions[:, 1],
            bins=5,
            range=list(zip(env.action_low, env.action_high, strict=True)),
        )[0]
        margins = [
            np.histogram(actions[:, i], bins=10, range=(env.action_low[i], env.action_high[i]))[
                0
            ].tolist()
            for i in range(2)
        ]
        blocks = actions[: len(actions) // block_size * block_size].reshape(-1, block_size, 2)
        ranges = np.ptp(blocks, axis=1)
        return dict(
            action_deciles=np.quantile(actions, np.linspace(0, 1, 11), axis=0).T.tolist(),
            within_block_range={
                "block_size": block_size,
                "complete_blocks": len(blocks),
                "mean": ranges.mean(axis=0).tolist() if len(blocks) else None,
                "p50_p95_max": np.quantile(ranges, [0.5, 0.95, 1], axis=0).T.tolist()
                if len(blocks)
                else None,
            },
            raw_steps=len(state),
            sampler_shares={
                label: self.labels.count(label) / len(state) for label in sorted(set(self.labels))
            },
            segment_lengths=np.diff(
                np.r_[
                    0,
                    np.flatnonzero(
                        np.asarray(self.segment_ids[1:]) != np.asarray(self.segment_ids[:-1])
                    )
                    + 1,
                    len(state),
                ]
            ).tolist(),
            segment_labels=[
                self.labels[i]
                for i in [
                    0,
                    *[
                        j
                        for j in range(1, len(state))
                        if self.segment_ids[j] != self.segment_ids[j - 1]
                    ],
                ]
            ],
            low_speed_share=float(np.mean(speed < 0.1)),
            stall_share=float(stretches[stretches >= 20].sum() / len(state)),
            longest_stall_steps=int(max(stretches, default=0)),
            wall_contact_share=float(
                np.mean((np.asarray(self.clearances) <= 0.02) | np.asarray(self.contacts))
            ),
            surface_contact_share=float(np.mean(np.asarray(self.clearances) <= 0.02)),
            solver_contact_share=float(np.mean(self.contacts)),
            open_space_count=int(open_space.sum()),
            velocity_heading_degrees=(
                dict(
                    zip(
                        ["median", "p95"],
                        np.rad2deg(np.quantile(angle[open_space], [0.5, 0.95])).tolist(),
                        strict=True,
                    )
                )
                if open_space.any()
                else None
            ),
            reverse_share=float(np.mean(angle[speed >= 0.1] > np.pi / 2))
            if np.any(speed >= 0.1)
            else None,
            cell_coverage=float(np.mean(counts > 0)),
            cell_counts=counts.tolist(),
            occupancy_entropy=float(-np.sum(p * np.log(p)) / np.log(max(len(counts), 2))),
            speed_quantiles=dict(
                zip(
                    ["p0", "p50", "p95", "p99", "p100"],
                    np.quantile(speed, [0, 0.5, 0.95, 0.99, 1]).tolist(),
                    strict=True,
                )
            ),
            action_bound_violations=int(
                np.sum(np.any((actions < env.action_low) | (actions > env.action_high), axis=1))
            ),
            action_marginal_histograms=margins,
            action_marginal_coverage=[float(np.mean(np.asarray(h) > 0)) for h in margins],
            action_joint_histogram=hist.tolist(),
            action_joint_coverage=float(np.mean(hist > 0)),
        )

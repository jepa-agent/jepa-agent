# Two-room dot environment, adapted from PLDM via DINO-WM (MIT).
"""Two rooms separated by a vertical wall with a door; a Gaussian dot agent
moves by continuous 2-D displacement actions and is blocked by walls.

The rendering (Gaussian dot, wall/border masks, red-tinted RGB conversion) and
the wall-collision geometry intentionally match the environment the lab's
``wall_single`` dataset was collected in — do not "clean up" the constants or
the noise handling in the intersection code.
"""

import math
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TwoRoomConfig:
    """Runtime knobs of the two-room world (defaults = the dataset's settings)."""

    img_size: int = 65
    dot_std: float = 1.7
    border_wall_loc: int = 5  # border wall located this many pixels from the edge
    wall_width: int = 6
    door_space: int = 4  # half-height of the door opening
    wall_padding: int = 20  # sampled wall x stays this far from the borders
    door_padding: int = 10  # sampled door y stays this far from the borders
    fix_wall: bool = True
    fix_wall_location: int | None = 32
    fix_door_location: int | None = 30
    exclude_wall_train: str = ""  # "a-b" ranges; see generate_wall_layouts
    exclude_door_train: str = ""
    only_wall_val: str = ""
    only_door_val: str = ""
    train: bool = True


def _extract_min_max(code: str) -> list[int]:
    vals = [int(x) for x in code.split("-") if x]
    if len(vals) == 2:
        min_val, max_val = vals[0], vals[1]
    elif len(vals) == 1:
        min_val, max_val = vals[0], vals[0]
    else:
        return []
    return list(range(min_val, max_val + 1))


def generate_wall_layouts(config: TwoRoomConfig) -> tuple[dict, dict | None]:
    """Enumerate possible (wall, door) layouts for train and validation."""
    img_size = config.img_size
    wall_padding = config.wall_padding
    door_padding = config.door_padding

    exclude_wall_train = _extract_min_max(config.exclude_wall_train)
    exclude_door_train = _extract_min_max(config.exclude_door_train)
    only_wall_val = _extract_min_max(config.only_wall_val)
    only_door_val = _extract_min_max(config.only_door_val)

    arrays = [exclude_wall_train, exclude_door_train, only_wall_val, only_door_val]
    assert all(len(arr) == 0 for arr in arrays) or all(len(arr) > 0 for arr in arrays), (
        "exclude/only layout ranges must all be empty or all be non-empty"
    )

    if config.fix_wall:
        layouts = {
            f"v_wall{config.fix_wall_location}_door{config.fix_door_location}": {
                "type": "v",
                "wall_pos": config.fix_wall_location,
                "door_pos": config.fix_door_location,
            }
        }
        return layouts, None

    wall_x_values = list(range(wall_padding, img_size - wall_padding))
    door_y_values = list(range(door_padding, img_size - door_padding))

    layouts = {}
    other_layouts = {}
    for wall_pos in wall_x_values:
        for door_pos in door_y_values:
            code = f"wall{wall_pos}_door{door_pos}"
            to_exclude_for_train = wall_pos in exclude_wall_train and door_pos in exclude_door_train
            to_include_for_val = wall_pos in only_wall_val and door_pos in only_door_val

            if not to_exclude_for_train:
                layouts[f"v_{code}"] = {"type": "v", "wall_pos": wall_pos, "door_pos": door_pos}
                layouts[f"h_{code}"] = {"type": "h", "wall_pos": wall_pos, "door_pos": door_pos}
            if to_include_for_val:
                other_layouts[f"v_{code}"] = {
                    "type": "v",
                    "wall_pos": wall_pos,
                    "door_pos": door_pos,
                }
                other_layouts[f"h_{code}"] = {
                    "type": "h",
                    "wall_pos": wall_pos,
                    "door_pos": door_pos,
                }

    if not config.train and exclude_wall_train:
        return other_layouts, None
    return layouts, None


def check_vertical_wall_intersect(pos1, pos2, wall_x, hole_y, door_space):
    check_intersection = (torch.sign(pos1[0] - wall_x) * torch.sign(pos2[0] - wall_x)) <= 0.1
    if check_intersection:
        d = pos2 - pos1
        # a and b are the line parameters fit to the last step
        a = d[1] / d[0]
        b = pos1[1] - a * pos1[0]
        # y is the intersection point of the wall plane
        y = a * wall_x + b
        # If the intersection point is in the hole, we are good;
        # otherwise, we need to move the point back
        if hole_y is None or y < hole_y - door_space or y > hole_y + door_space:
            return torch.tensor([wall_x, y]).to(pos1.device)  # we intersect
        return None  # we are in the hole and we overlap
    return None


def check_horizontal_wall_intersect(pos1, pos2, wall_y, hole_x, door_space):
    check_intersection = (torch.sign(pos1[1] - wall_y) * torch.sign(pos2[1] - wall_y)) <= 0.1
    if check_intersection:
        d = pos2 - pos1
        a = d[1] / d[0]
        b = pos1[1] - a * pos1[0]
        x = (wall_y - b) / a
        if hole_x is None or x < hole_x - door_space or x > hole_x + door_space:
            return torch.tensor([x, wall_y]).to(pos1.device)  # we intersect
        return None  # we are in the hole and we overlap
    return None


def check_wall_intersect(
    pos1,
    pos2,
    wall_x,
    hole_y,
    wall_width,
    door_space,
    border_wall_loc,
    img_size,
):
    """Clip a pos1 -> pos2 transition against the middle wall, door lips, and
    borders. Returns (intersect, intersect_with_pushback) or (None, None)."""
    # first, we check to see if the point bumps into the middle wall's width
    left_wall_corner = wall_x - wall_width // 2
    right_wall_corner = wall_x + wall_width // 2
    door_bot, door_top = hole_y - door_space, hole_y + door_space

    # check if it's moving upwards and crosses the door top horizontal line
    if pos2[1] - pos1[1] > 0 and pos2[1] > door_top and pos1[1] < door_top:
        intersect = check_horizontal_wall_intersect(pos1, pos2, door_top, None, door_space)
        if (
            intersect is not None
            and left_wall_corner <= intersect[0]
            and intersect[0] <= right_wall_corner
        ):
            # push back downward and return early
            noise = torch.ones(2, device=pos1.device) * 0.5
            noise[1] = noise[1].abs() * -1
            return intersect, intersect + noise

    # check if it's moving downwards and crosses the door bottom horizontal line
    if pos2[1] - pos1[1] < 0 and pos2[1] < door_bot and pos1[1] > door_bot:
        intersect = check_horizontal_wall_intersect(pos1, pos2, door_bot, None, door_space)
        if (
            intersect is not None
            and left_wall_corner <= intersect[0]
            and intersect[0] <= right_wall_corner
        ):
            # push back upward and return early
            noise = torch.ones(2, device=pos1.device) * 0.5
            noise[1] = noise[1].abs()
            return intersect, intersect + noise

    # next, we check to see if point bumps into border and wall proper
    left_wall, left_hole = border_wall_loc - 1, None
    right_wall, right_hole = img_size - border_wall_loc, None
    if wall_x > pos1[0]:
        right_wall, right_hole = wall_x - wall_width // 2, hole_y
    else:
        left_wall, left_hole = wall_x + wall_width // 2, hole_y

    top_wall, top_hole = border_wall_loc - 1, None
    bot_wall, bot_hole = img_size - border_wall_loc, None

    vertical_intersect = check_vertical_wall_intersect(pos1, pos2, left_wall, left_hole, door_space)
    if vertical_intersect is None:
        vertical_intersect = check_vertical_wall_intersect(
            pos1, pos2, right_wall, right_hole, door_space
        )

    horizontal_intersect = check_horizontal_wall_intersect(
        pos1, pos2, top_wall, top_hole, door_space
    )
    if horizontal_intersect is None:
        horizontal_intersect = check_horizontal_wall_intersect(
            pos1, pos2, bot_wall, bot_hole, door_space
        )

    if vertical_intersect is not None:
        sign = torch.sign(pos1[0] - vertical_intersect[0])
        vertical_noise = torch.ones(2, device=pos1.device) * 0.5
        vertical_noise[0] = vertical_noise[0].abs() * sign

    if horizontal_intersect is not None:
        sign = torch.sign(pos1[1] - horizontal_intersect[1])
        horizontal_noise = torch.ones(2, device=pos1.device) * 0.5
        horizontal_noise[1] = horizontal_noise[1].abs() * sign

    if vertical_intersect is not None and horizontal_intersect is not None:
        # return the intersection that happens first
        if torch.norm(pos1 - vertical_intersect) < torch.norm(pos1 - horizontal_intersect):
            intersect, noise = vertical_intersect, vertical_noise
        else:
            intersect, noise = horizontal_intersect, horizontal_noise
    elif vertical_intersect is not None:
        intersect, noise = vertical_intersect, vertical_noise
    elif horizontal_intersect is not None:
        intersect, noise = horizontal_intersect, horizontal_noise
    else:
        return None, None

    intersect_w_noise = intersect + noise
    # we make sure after adding noise, we don't cross another wall
    intersect_w_noise[0] = torch.clamp(intersect_w_noise[0], min=left_wall, max=right_wall)
    intersect_w_noise[1] = torch.clamp(intersect_w_noise[1], min=top_wall, max=bot_wall)

    if intersect_w_noise[0] <= left_wall:
        intersect_w_noise[0] = left_wall + 0.3
    if intersect_w_noise[0] >= right_wall:
        intersect_w_noise[0] = right_wall - 0.3
    if intersect_w_noise[1] <= top_wall:
        intersect_w_noise[1] = top_wall + 0.3
    if intersect_w_noise[1] >= bot_wall:
        intersect_w_noise[1] = bot_wall - 0.3

    return intersect, intersect_w_noise


class DotWallEnv:
    """The raw two-room simulator (torch internals); wrap with
    :class:`~jepa_agent.envs.tworoom.wrapper.TwoRoomAgentEnv` for the
    numpy-boundary :class:`AgentEnv` surface."""

    def __init__(self, config: TwoRoomConfig | None = None, device: str = "cpu") -> None:
        self.config = config or TwoRoomConfig()
        self.img_size = self.config.img_size
        self.device = device
        self.dot_std = self.config.dot_std
        self.padding = self.dot_std * 2
        self.border_padding = self.config.border_wall_loc - 1 + self.padding
        self.layouts, _ = generate_wall_layouts(self.config)
        self.wall_x, self.hole_y = self._generate_wall()
        self.reset_to_state: torch.Tensor | None = None

    @property
    def left_wall_x(self) -> torch.Tensor:
        return self.wall_x - self.config.wall_width // 2

    @property
    def right_wall_x(self) -> torch.Tensor:
        return self.wall_x + self.config.wall_width // 2

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def set_init_state(self, init_state) -> None:
        self.reset_to_state = torch.as_tensor(np.asarray(init_state), dtype=torch.float32)

    def set_layout(self, wall_location: int, door_location: int) -> None:
        """Move the wall/door (test-time layout change)."""
        self.config.fix_wall = True
        self.config.fix_wall_location = int(wall_location)
        self.config.fix_door_location = int(door_location)
        self.layouts, _ = generate_wall_layouts(self.config)
        self.wall_x, self.hole_y = self._generate_wall()

    def reset(self, location=None):
        if location is None:
            location = self.reset_to_state  # may be None -> random state

        self.wall_img = self._render_walls(self.wall_x, self.hole_y)
        if location is None:
            dot_position, _goal = self.generate_random_state()
            self.dot_position = torch.tensor(dot_position).to(self.device)
        else:
            location = location.squeeze() if len(location.shape) == 2 else location
            self.dot_position = location.to(self.device)
        self.dot_img = self._render_dot(self.dot_position)
        state = self.dot_position
        visual = self.channels_to_img(self.wall_img, self.dot_img)
        observation = {"visual": visual.float(), "proprio": state.float()}
        return observation, state

    def step(self, action: torch.Tensor):
        self.dot_position = self._calculate_next_position(action)
        self.dot_img = self._render_dot(self.dot_position)
        visual = self.channels_to_img(self.wall_img, self.dot_img)
        observation = {"visual": visual.float(), "proprio": self.dot_position.float()}
        info = {"state": self.dot_position, "pos_agent": self.dot_position}
        return observation, 0, False, info

    def _calculate_next_position(self, action: torch.Tensor) -> torch.Tensor:
        next_dot_position = (self.dot_position + action * 2).squeeze()
        _intersect, intersect_w_noise = check_wall_intersect(
            self.dot_position,
            next_dot_position,
            self.wall_x,
            self.hole_y,
            wall_width=self.config.wall_width,
            door_space=self.config.door_space,
            border_wall_loc=self.config.border_wall_loc,
            img_size=self.config.img_size,
        )
        if _intersect is not None:
            next_dot_position = intersect_w_noise
        return next_dot_position

    def _generate_wall(self) -> tuple[torch.Tensor, torch.Tensor]:
        layout_codes = list(self.layouts.keys())
        weights = [1] * len(layout_codes)
        code = random.choices(layout_codes, weights=weights, k=1)[0]
        wall_loc = torch.tensor(self.layouts[code]["wall_pos"], device=self.device)
        door_loc = torch.tensor(self.layouts[code]["door_pos"], device=self.device)
        return wall_loc, door_loc

    def generate_random_state(
        self, seed: int | None = None, wall_location: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample (start, goal) positions on opposite sides of the wall: the
        current one, or ``wall_location`` without moving it."""
        seed = random.randint(0, 2**32 - 1) if seed is None else seed
        rs = np.random.RandomState(seed)
        wall_x = int(self.wall_x.item()) if wall_location is None else int(wall_location)
        start_min_x = self.border_padding
        start_max_x = wall_x - self.config.wall_width // 2 - self.padding
        target_min_x = wall_x + self.config.wall_width // 2 + self.padding
        target_max_x = self.img_size - 1 - self.border_padding
        min_y, max_y = self.border_padding, self.img_size - 1 - self.border_padding
        start_x = rs.uniform(low=start_min_x, high=start_max_x)
        target_x = rs.uniform(low=target_min_x, high=target_max_x)
        start_y = rs.uniform(low=min_y, high=max_y)
        target_y = rs.uniform(low=min_y, high=max_y)

        if rs.uniform(low=0, high=1) < 0.5:  # inverse travel direction 50% of time
            start_x, target_x = target_x, start_x
        return np.array([start_x, start_y]), np.array([target_x, target_y])

    def channels_to_img(self, wall_img: torch.Tensor, dot_img: torch.Tensor) -> torch.Tensor:
        """Wall/dot masks -> RGB uint8: black walls, red-tinted dot on white."""
        h, w = wall_img.shape
        rgb_image = torch.ones((3, h, w), dtype=torch.uint8).to(self.device) * 255

        wall_mask = wall_img == 1
        rgb_image[:, wall_mask] = (
            torch.tensor([0, 0, 0], dtype=torch.uint8).to(self.device).unsqueeze(1)
        )

        no_wall_mask = wall_img == 0
        red_intensity = (dot_img * 255).to(torch.uint8)
        rgb_image[1, no_wall_mask] = 255 - red_intensity[no_wall_mask]
        rgb_image[2, no_wall_mask] = 255 - red_intensity[no_wall_mask]
        return rgb_image

    def _render_walls(self, wall_loc: torch.Tensor, hole_loc: torch.Tensor) -> torch.Tensor:
        x = torch.arange(0, self.img_size, device=self.device)
        y = torch.arange(0, self.img_size, device=self.device)
        grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")

        half_width = self.config.wall_width // 2
        wall_mask = (grid_x >= (wall_loc - half_width)) & (grid_x <= (wall_loc + half_width))
        door_mask = (hole_loc - self.config.door_space <= grid_y) & (
            grid_y <= hole_loc + self.config.door_space
        )
        res = (wall_mask & ~door_mask).float()

        border_wall_loc = self.config.border_wall_loc
        res[:, border_wall_loc - 1] = 1
        res[:, -border_wall_loc] = 1
        res[border_wall_loc - 1, :] = 1
        res[-border_wall_loc, :] = 1
        return res

    def _render_dot(self, location: torch.Tensor) -> torch.Tensor:
        x = torch.linspace(0, self.img_size - 1, steps=self.img_size, device=self.device)
        y = torch.linspace(0, self.img_size - 1, steps=self.img_size, device=self.device)
        xx, yy = torch.meshgrid(x, y, indexing="xy")
        c = torch.stack([xx, yy], dim=-1)
        img = torch.exp(-(c - location).norm(dim=-1).pow(2) / (2 * self.dot_std * self.dot_std)) / (
            2 * math.pi * self.dot_std * self.dot_std
        )
        return img / img.max()

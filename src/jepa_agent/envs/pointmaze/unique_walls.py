"""Deterministic, visual-only wall faces. No simulator or rollout RNG dependencies."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from jepa_agent.envs.pointmaze.geometry import cell_center

# Rectangles in face-local (horizontal, vertical) coordinates, both in [0, 1].
# Every pattern uses its second colour, avoiding visually duplicate unused triples.
PATTERNS = (
    ((0.0, 1.0, 0.40, 0.60),),
    ((0.20, 0.35, 0.0, 1.0), (0.65, 0.80, 0.0, 1.0)),
    ((0.0, 0.5, 0.0, 0.5), (0.5, 1.0, 0.5, 1.0)),
    ((0.0, 1.0, 0.15, 0.25), (0.0, 1.0, 0.45, 0.55), (0.0, 1.0, 0.75, 0.85)),
)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """sRGB -> linear RGB -> OKLab (D65), without optional colour libraries."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = (
        linear
        @ np.array(
            [
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ]
        ).T
    )
    return (
        np.cbrt(lms)
        @ np.array(
            [
                [0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660],
            ]
        ).T
    )


@lru_cache(maxsize=1)
def wall_palette() -> np.ndarray:
    """16 greedy max-min OKLab colours from a 13³ sRGB grid, L in [0.52, 0.78]."""
    grid = np.linspace(0.12, 0.92, 13)
    rgb = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T
    lab = srgb_to_oklab(rgb)
    mid = (lab[:, 0] >= 0.52) & (lab[:, 0] <= 0.78)
    rgb, lab = rgb[mid], lab[mid]
    index = int(np.argmax(np.linalg.norm(lab[:, 1:], axis=1)))
    selected = []
    distance = np.full(len(rgb), np.inf)
    for _ in range(16):
        selected.append(index)
        distance = np.minimum(distance, np.linalg.norm(lab - lab[index], axis=1))
        index = int(np.argmax(distance))
    palette = rgb[selected].copy()
    palette.flags.writeable = False
    return palette


@dataclass(frozen=True)
class WallFace:
    cell: tuple[int, int]
    normal: tuple[int, int]
    appearance: tuple[int, int, int]  # base palette index, pattern index, second index

    @property
    def name(self) -> str:
        axis = (
            ("xp" if self.normal[0] > 0 else "xm")
            if self.normal[0]
            else ("yp" if self.normal[1] > 0 else "ym")
        )
        return f"wall_decal_{self.cell[0]}_{self.cell[1]}_{axis}"


def neighboring_faces(a: WallFace, b: WallFace) -> bool:
    """Same/edge-adjacent wall cells, or faces bordering the same walkable cell."""
    return sum(abs(x - y) for x, y in zip(a.cell, b.cell, strict=True)) <= 1 or all(
        x + nx == y + ny for x, nx, y, ny in zip(a.cell, a.normal, b.cell, b.normal, strict=True)
    )


def unique_wall_faces(
    wall_mask: np.ndarray, walkable_mask: np.ndarray, seed: int
) -> tuple[WallFace, ...]:
    """Assign unused triples, maximizing minimum base-colour distance to neighbours.

    A private seed-local generator shuffles face order and breaks ties. Pattern
    colours must be at least 0.20 apart in OKLab; unused triples are finite, so
    custom mazes exceeding capacity fail explicitly instead of repeating looks.
    """
    faces = []
    for w, h in np.argwhere(wall_mask):
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            x, y = w + dx, h + dy
            if 0 <= x < wall_mask.shape[0] and 0 <= y < wall_mask.shape[1] and walkable_mask[x, y]:
                faces.append(WallFace((int(w), int(h)), (dx, dy), (0, 0, 0)))
    lab = srgb_to_oklab(wall_palette())
    distances = np.linalg.norm(lab[:, None] - lab[None, :], axis=-1)
    triples = np.array(
        [
            (c, p, s)
            for c in range(len(lab))
            for p in range(len(PATTERNS))
            for s in range(len(lab))
            if distances[c, s] >= 0.20
        ],
        dtype=int,
    )
    if len(faces) > len(triples):
        raise ValueError(f"unique walls need {len(faces)} appearances; capacity is {len(triples)}")
    rng = np.random.default_rng(seed)
    available = np.ones(len(triples), dtype=bool)
    assigned: dict[int, WallFace] = {}
    for i in rng.permutation(len(faces)):
        neighbors = [f.appearance[0] for f in assigned.values() if neighboring_faces(faces[i], f)]
        candidates = np.flatnonzero(available)
        if neighbors:
            scores = distances[triples[candidates, 0]][:, neighbors].min(axis=1)
            candidates = candidates[scores == scores.max()]
        choice = int(rng.choice(candidates))
        available[choice] = False
        base, pattern, second = map(int, triples[choice])
        assigned[i] = WallFace(faces[i].cell, faces[i].normal, (base, pattern, second))
    return tuple(assigned[i] for i in range(len(faces)))


def wall_decals_xml(faces: tuple[WallFace, ...], maze_scale: float = 1.0) -> str:
    """World-body boxes: z=-0.2..1.4 covers collision wall + raised visual wall.

    Base outward span is 0.0002..0.0012 beyond the wall plane; pattern span is
    0.0014..0.0024. Disjoint layers avoid z-fighting. No material, mass or contacts.
    """
    palette = wall_palette()
    geoms = []
    for face in faces:
        color, pattern, second = face.appearance
        rectangles = ((0.0, 1.0, 0.0, 1.0), *PATTERNS[pattern])
        axis = 0 if face.normal[0] else 1
        tangent = 1 - axis
        for layer, (left, right, bottom, top) in enumerate(rectangles):
            offset = 0.0007 if layer == 0 else 0.0019
            pos = [
                cell_center(face.cell[0], maze_scale, 1.0),
                cell_center(face.cell[1], maze_scale, 1.0),
                -0.2 + 0.8 * (bottom + top),
            ]
            pos[axis] += face.normal[axis] * maze_scale * (0.5 + offset)
            pos[tangent] += maze_scale * ((left + right) / 2 - 0.5)
            size = [0.0005 * maze_scale, 0.0005 * maze_scale, 0.8 * (top - bottom)]
            size[tangent] = maze_scale * (right - left) / 2
            rgba = [*palette[color if layer == 0 else second], 1.0]
            geoms.append(
                f'<geom name="{face.name}_{layer}" type="box" '
                f'pos="{" ".join(map(str, pos))}" size="{" ".join(map(str, size))}" '
                f'rgba="{" ".join(map(str, rgba))}" '
                'contype="0" conaffinity="0" mass="0"/>'
            )
    return "\n".join(geoms)

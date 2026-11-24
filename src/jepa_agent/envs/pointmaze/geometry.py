"""Shared horizontal maze coordinates and collision geometry (qpos space)."""

import numpy as np


def cell_center(cell, scale=1.0, offset=-0.2):
    return scale * (np.asarray(cell) + offset)


class MazeGeometry:
    def __init__(self, wall_mask, scale=1.0, radius=0.25, offset=-0.2):
        self.scale, self.radius, self.offset = scale, radius, offset
        self.walls = cell_center(np.argwhere(wall_mask), scale, offset)
        self.cells = np.argwhere(~wall_mask)

    def clearance(self, xy):
        if not len(self.walls):
            return float("inf")
        delta = np.maximum(np.abs(np.asarray(xy) - self.walls) - self.scale / 2, 0)
        return float(np.linalg.norm(delta, axis=-1).min() - self.radius)

    def sample(self, rng, clearance=0.10):
        cell = self.cells[rng.choice(len(self.cells))]
        for _ in range(10000):
            xy = cell_center(cell, self.scale, self.offset) + rng.uniform(-0.5, 0.5, 2) * self.scale
            if self.clearance(xy) >= clearance:
                return xy
        raise ValueError("selected walkable cell has no sample with required clearance")

    def rays(self, xy, heading, count=9, distance=4.0):
        if not len(self.walls):
            return np.full(count, distance)
        angles = heading + np.linspace(-np.pi / 2, np.pi / 2, count)
        result = []
        half = self.scale / 2 + self.radius
        # An expanded box includes conservative square corners and tiny solver
        # penetrations. From inside it, outward rays must be able to escape.
        offset = np.asarray(xy) - self.walls
        normal = offset - np.clip(offset, -self.scale / 2, self.scale / 2)
        inside = np.all(np.abs(offset) <= half, axis=1)
        for angle in angles:
            direction = np.array([np.cos(angle), np.sin(angle)])
            direction = np.where(np.abs(direction) < 1e-12, 1e-12, direction)
            a = (self.walls - half - xy) / direction
            b = (self.walls + half - xy) / direction
            enter = np.minimum(a, b).max(axis=1)
            leave = np.maximum(a, b).min(axis=1)
            hits = np.where((leave >= np.maximum(enter, 0)), np.maximum(enter, 0), distance)
            hits = np.where(inside & (normal @ direction > 1e-12), distance, hits)
            result.append(min(distance, float(hits.min())))
        return np.asarray(result)

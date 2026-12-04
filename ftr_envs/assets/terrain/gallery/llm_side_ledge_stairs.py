from __future__ import annotations

import numpy as np

from ftr_terrain_gen.obstacle_base import DifficultyParams, MeshObstacle, TileSpec
from ftr_terrain_gen.shapes import cell_centers


class LlmSideLedgeStairs(MeshObstacle):
    '''One-track staircase on half the lane; isolates roll-hold while climbing discrete steps.'''

    name = 'llm_side_ledge_stairs'

    def build_heightmap(self, tile: TileSpec, diff: DifficultyParams) -> np.ndarray:
        X, Y = cell_centers(tile)
        amp = float(diff.height)
        margin = 2.15
        x0 = -tile.width / 2.0 + margin
        x1 = tile.width / 2.0 - margin
        span = max(x1 - x0, 1e-6)
        u = np.clip((X - x0) / span, 0.0, 1.0)
        ramp_len = float(diff.extra.get('ramp_len', 0.6))
        ramp_len = max(ramp_len, 1e-3)
        window = np.clip((X - x0) / ramp_len, 0.0, 1.0) * np.clip((x1 - X) / ramp_len, 0.0, 1.0)
        n_steps = int(diff.extra.get('steps', 4))
        n_steps = max(n_steps, 1)
        s = 1.0 - np.abs(2.0 * u - 1.0)
        idx = np.minimum((s * n_steps).astype(np.int32), n_steps - 1)
        frac = (idx.astype(np.float32) + 1.0) / float(n_steps)
        side = float(diff.mirror_sign)
        trans = float(diff.extra.get('transition_width', 0.08))
        trans = max(trans, 1e-3)
        side_mask = 0.5 * (1.0 + side * np.tanh(Y / trans))
        h = tile.base_z + amp * side_mask * frac * window
        return np.clip(h, tile.base_z - 0.75, tile.base_z + 1.0).astype(np.float32)
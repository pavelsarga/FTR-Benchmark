from __future__ import annotations

import numpy as np

from ftr_terrain_gen.obstacle_base import DifficultyParams, MeshObstacle, TileSpec
from ftr_terrain_gen.shapes import cell_centers


class LlmBankedStaircase(MeshObstacle):
    """Discrete steps along travel with a lateral cross-slope, isolating roll-hold while climbing steps."""

    name = "llm_banked_staircase"

    def build_heightmap(self, tile: TileSpec, diff: DifficultyParams) -> np.ndarray:
        X, Y = cell_centers(tile)
        base = tile.base_z
        height = float(diff.height)
        num_steps = int(diff.extra.get("num_steps", 4))
        step_depth = float(diff.extra.get("step_depth", 0.35))
        bank_gain = float(diff.extra.get("bank_gain", 0.6))
        ramp_w = float(diff.extra.get("ramp_w", 0.25))

        # Available half-width along X after reserving 2.15 m flat pads at both ends.
        available = max(0.0, tile.width / 2.0 - 2.15)
        if available < 0.1:
            return np.full((tile.nx, tile.ny), base, dtype=np.float32)

        # Fit the staircase inside the available region.
        max_feature_len = 2.0 * available
        feature_len = min(num_steps * step_depth, max_feature_len)
        step_depth_eff = feature_len / num_steps
        x_start = -feature_len / 2.0
        x_end = feature_len / 2.0

        # Smooth window: 0 on pads, 1 over the feature.
        ramp_w = min(ramp_w, feature_len / 6.0)
        a = np.clip((X - x_start) / ramp_w, 0.0, 1.0)
        b = np.clip((x_end - X) / ramp_w, 0.0, 1.0)
        smooth_a = a * a * (3.0 - 2.0 * a)
        smooth_b = b * b * (3.0 - 2.0 * b)
        window = smooth_a * smooth_b

        # Stair profile: discrete steps rising along +X.
        step_idx = np.floor((X - x_start) / step_depth_eff)
        step_idx = np.clip(step_idx, 0, num_steps - 1)
        step_rise = height / num_steps
        stair_h = (step_idx + 1.0) * step_rise

        # Lateral bank: odd in Y, flips with mirror_sign.
        bank_h = bank_gain * height * (Y / (tile.depth / 2.0)) * diff.mirror_sign

        h = base + window * (stair_h + bank_h)
        return np.clip(h, base - 0.75, base + 1.0).astype(np.float32)

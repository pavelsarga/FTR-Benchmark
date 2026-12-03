"""NESM flip-margin diagnostic for every training / eval run, whatever the reward module.

The margin net (``marv_rl_training.nesm.online_reward``) predicts, per robot and control step, how
far (cm) the current flipper posture is from tipping on the terrain patch under it. This helper
only *measures*: it adds no reward (the ``nesm_margin`` module is what shapes with it) and keeps
its numbers apart from the traversal-quality (TQ) ones -- per-step stats under ``nesm/*`` in
``reward_info`` and the per-episode mean / worst step in ``extras["nesm_margin_episode"]`` /
``extras["nesm_margin_min_episode"]`` (cm, NaN while an episode runs), next to ``tq_episode``.

If the scorer cannot be built (no model file, synced flippers, a legacy rotated map, ...) the
metric switches itself off with one printed warning and the run goes on without it.
"""

from __future__ import annotations

from pathlib import Path

import torch


class NesmMetric:
    def __init__(self, env, *, model_path: str = "nesm/margin_net/margin_r9_n4_generated.ts",
                 threshold_cm: float = 10.0, scorer=None):
        self.env = env
        self.threshold_cm = float(threshold_cm)
        self.scorer = scorer
        self.enabled = True
        n = env.num_envs
        self._sum = torch.zeros(n, device=env.device)
        self._cnt = torch.zeros(n, device=env.device)
        self._min = torch.full((n,), float("inf"), device=env.device)
        if scorer is None:
            self._build(model_path)

    def _build(self, model_path: str) -> None:
        try:
            from marv_rl_training.nesm.online_reward import DEFAULT_MODEL, NesmOnlineReward

            path = Path(str(model_path))
            if not path.is_absolute():
                path = DEFAULT_MODEL.parents[2] / path  # workspace root
            self.scorer = NesmOnlineReward(self.env, model_path=path, margin_coef=0.0, tip_coef=0.0,
                                           threshold_cm=self.threshold_cm)
        except Exception as exc:  # a missing diagnostic must never stop a training run
            self.enabled = False
            print(f"[NESM metric] disabled: {type(exc).__name__}: {exc}", flush=True)

    def update(self, reuse: dict | None = None) -> dict[str, float]:
        """Fold this control step in; returns the per-step stats for ``reward_info`` ({} if off).

        ``reuse`` is the scorer output the reward module already computed this step (the
        ``nesm_margin`` module), so the net does not run twice."""
        if not self.enabled:
            return {}
        try:
            out = reuse if reuse is not None else self.scorer()
        except Exception as exc:
            self.enabled = False
            print(f"[NESM metric] disabled at runtime: {type(exc).__name__}: {exc}", flush=True)
            return {}
        env = self.env
        margin, finite = out["margin"], out["finite"]
        self.record(margin, finite)
        healthy = ~(env._explosion_mask | env._fail_mask) & finite
        if not healthy.any():
            return {}
        m = margin[healthy]
        return {"nesm/margin_cm": m.mean().item(), "nesm/margin_cm_min": m.min().item(),
                "nesm/frac_below_threshold": (m < self.threshold_cm).float().mean().item(),
                "nesm/frac_tipped": (m <= 0.0).float().mean().item()}

    def record(self, margin: torch.Tensor, finite: torch.Tensor) -> None:
        """Per-episode running mean / min; publish and clear for the episodes ending now (the same
        ``done`` the env's traversal-quality metric uses)."""
        env = self.env
        m = margin.detach().to(self._sum.device, torch.float32)
        ok = finite.to(self._sum.device) & torch.isfinite(m)
        self._sum += torch.where(ok, m, torch.zeros_like(m))
        self._cnt += ok.float()
        self._min = torch.where(ok, torch.minimum(self._min, m), self._min)
        done = env.reset_terminated | env.reset_time_outs
        nan = torch.full_like(self._sum, float("nan"))
        have = done & (self._cnt > 0)
        env.extras["nesm_margin_episode"] = torch.where(have, self._sum / self._cnt.clamp(min=1.0), nan)
        env.extras["nesm_margin_min_episode"] = torch.where(have, self._min, nan)
        self._sum[done] = 0.0
        self._cnt[done] = 0.0
        self._min[done] = float("inf")

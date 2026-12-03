"""NesmMetric per-episode margin stats — plain torch, no Isaac.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/FTR-Benchmark/tests/test_nesm_episode_margin.py
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_spec = importlib.util.spec_from_file_location(
    "nesm_metric", Path(__file__).resolve().parents[1] / "ftr_envs" / "tasks" / "crossing" / "nesm_metric.py"
)
nm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nm
_spec.loader.exec_module(nm)


def make(n=3, healthy=None):
    env = SimpleNamespace(
        num_envs=n, device=torch.device("cpu"), extras={},
        reset_terminated=torch.zeros(n, dtype=torch.bool), reset_time_outs=torch.zeros(n, dtype=torch.bool),
        _explosion_mask=torch.zeros(n, dtype=torch.bool), _fail_mask=torch.zeros(n, dtype=torch.bool))
    return env, nm.NesmMetric(env, scorer=object())


def step(env, metric, margin, finite=None, term=None, tout=None):
    n = len(margin)
    env.reset_terminated = torch.tensor(term or [False] * n)
    env.reset_time_outs = torch.tensor(tout or [False] * n)
    return metric.update(reuse={"margin": torch.tensor(margin), "finite": torch.tensor(finite or [True] * n)})


def test_nan_while_running_then_mean_and_min_at_episode_end():
    env, m = make()
    step(env, m, [20.0, 10.0, 5.0])
    assert torch.isnan(env.extras["nesm_margin_episode"]).all()
    step(env, m, [10.0, 30.0, 5.0], term=[True, False, False])   # robot 0 ends: mean 15, min 10
    e, w = env.extras["nesm_margin_episode"], env.extras["nesm_margin_min_episode"]
    assert e[0] == 15.0 and w[0] == 10.0 and torch.isnan(e[1:]).all()
    step(env, m, [40.0, 20.0, 8.0], tout=[False, True, False])   # robot 0 restarted, robot 1 ends
    e, w = env.extras["nesm_margin_episode"], env.extras["nesm_margin_min_episode"]
    assert torch.isnan(e[0]) and e[1] == 20.0 and w[1] == 10.0   # (10 + 30 + 20) / 3, min 10


def test_invalid_steps_are_skipped_and_all_invalid_episode_reports_nan():
    env, m = make(2)
    step(env, m, [float("nan"), 12.0], finite=[False, True])
    step(env, m, [float("nan"), 8.0], finite=[False, True], term=[True, True])
    e = env.extras["nesm_margin_episode"]
    assert torch.isnan(e[0]) and e[1] == 10.0 and env.extras["nesm_margin_min_episode"][1] == 8.0


def test_step_stats_use_nesm_keys_and_skip_unhealthy_robots():
    env, m = make(3)
    env._fail_mask = torch.tensor([False, False, True])
    s = step(env, m, [20.0, 5.0, -3.0])      # robot 2 failed: left out
    assert s["nesm/margin_cm"] == 12.5 and s["nesm/margin_cm_min"] == 5.0
    assert s["nesm/frac_below_threshold"] == 0.5 and s["nesm/frac_tipped"] == 0.0
    assert all(k.startswith("nesm/") and k.count("/") == 1 for k in s)  # flat keys: one level only


def test_build_failure_disables_instead_of_raising(tmp_path):
    env = SimpleNamespace(num_envs=2, device=torch.device("cpu"), extras={})
    metric = nm.NesmMetric(env, model_path=str(tmp_path / "missing.ts"))   # no model (or no marv_rl_training)
    assert metric.enabled is False and metric.update() == {}

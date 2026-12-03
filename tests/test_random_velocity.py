"""RandomVelocity unit tests — plain torch, no Isaac.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/FTR-Benchmark/tests/test_random_velocity.py
"""

import importlib.util
import sys
from pathlib import Path

import types

import torch

# velocity_control imports velocity_rules through the ftr_envs.tasks package, which pulls in
# Isaac Sim; RandomVelocity does not use it, so stand the import in with an empty module.
_stub = types.ModuleType("ftr_envs.tasks.crossing.velocity_rules")
_stub.Inputs = _stub.RuleSpeed = _stub.load_rule_config = None
for _name in ("ftr_envs", "ftr_envs.tasks", "ftr_envs.tasks.crossing"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules.setdefault(_stub.__name__, _stub)

_spec = importlib.util.spec_from_file_location(
    "velocity_control", Path(__file__).resolve().parents[1] / "ftr_envs" / "tasks" / "crossing" / "velocity_control.py"
)
vc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = vc
_spec.loader.exec_module(vc)


def test_without_max_accel_a_redraw_jumps():
    torch.manual_seed(0)
    c = vc.make_velocity_controller({"type": "random", "low": 0.1, "high": 0.6, "change_prob": 1.0, "history": 1}, 64, "cpu")
    v0 = c.v.clone()
    v1 = c(None, None)
    assert torch.equal(v1, c.target) and (v1 - v0).abs().max() > 0.1


def test_max_accel_ramps_to_target_within_bounds():
    torch.manual_seed(0)
    c = vc.make_velocity_controller({"type": "random", "low": 0.1, "high": 0.6, "change_prob": 0.05,
                                     "max_accel": 0.2, "step_dt": 0.1, "history": 1}, 256, "cpu")
    prev = c.v.clone()
    for _ in range(500):
        v = c(None, None)
        assert (v - prev).abs().max() <= 0.02 + 1e-6  # 0.2 m/s^2 * 0.1 s
        assert v.min() >= 0.1 - 1e-6 and v.max() <= 0.6 + 1e-6
        prev = v
    assert (prev - c.target).abs().max() < 0.6  # still following its targets


def test_reset_starts_at_drawn_speed():
    c = vc.make_velocity_controller({"type": "random", "low": 0.1, "high": 0.6, "max_accel": 0.2, "history": 1}, 8, "cpu")
    c.target[:] = 0.6
    c.v[:] = 0.1
    c.reset(torch.tensor([0, 1]))
    assert torch.equal(c.v[:2], c.target[:2])
    assert torch.all(c.v[2:] == 0.1)

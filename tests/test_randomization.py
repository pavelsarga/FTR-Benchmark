"""DomainRandomizer override / persistence unit tests — plain torch, no Isaac.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/FTR-Benchmark/tests/test_randomization.py
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

# load the module by path: importing the ftr_envs.tasks package would pull in Isaac Sim
_spec = importlib.util.spec_from_file_location(
    "randomization", Path(__file__).resolve().parents[1] / "ftr_envs" / "tasks" / "crossing" / "randomization.py"
)
rz = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rz  # @dataclass resolves annotations through sys.modules[cls.__module__]
_spec.loader.exec_module(rz)


class _FakeEnv:
    """Only the attributes DomainRandomizer.__init__ reads; no PhysX (setup() is not called)."""

    num_envs = 4
    device = torch.device("cpu")
    flipper_num = 4
    track_vel_max = 1.0
    step_dt = 0.02


RAW = {
    "flipper_up_deg": {"nominal": 60.0, "limits": [45.0, 80.0], "range": [55.0, 65.0]},
    "flipper_down_deg": [70.0, 90.0],
    "encoder_offset_deg": 2.0,
    "track_vel_max": [0.5, 0.7],
    "latency_s": {"nominal": 0.0, "limits": [0.0, 0.15], "range": [0.0, 0.05]},
    "mass_scale": [0.9, 1.15],
    "friction_scale": {"wheel": {"range": [0.8, 2.5], "log": True}, "flipper": {"range": [0.9, 2.5], "log": True}},
    "adr": {"enabled": True, "buffer": 4},
}


def make():
    return rz.DomainRandomizer(_FakeEnv(), RAW)


def test_valid_override_moves_limits_and_keeps_range():
    dr = make()
    s = dr.specs["flipper_up_deg"]
    report = dr.apply_overrides([{"key": "flipper_up_deg", "limit_lo": 50.0, "limit_hi": 70.0,
                                  "set_range": None, "reason": "too hard"}])
    assert len(report) == 1 and report[0]["applied"] and report[0]["error"] is None
    assert (s.limit_lo, s.limit_hi) == (50.0, 70.0)
    assert (s.lo, s.hi) == (55.0, 65.0)
    assert report[0]["old"] == {"limit_lo": 45.0, "limit_hi": 80.0, "range": [55.0, 65.0]}
    assert report[0]["new"] == {"limit_lo": 50.0, "limit_hi": 70.0, "range": [55.0, 65.0]}


def test_current_range_clamped_into_shrunk_limits():
    dr = make()
    s = dr.specs["flipper_up_deg"]
    dr.apply_overrides([{"key": "flipper_up_deg", "limit_lo": 50.0, "limit_hi": 58.0}])
    assert (s.lo, s.hi) == (55.0, 58.0)
    assert s.nominal == 58.0  # ADR invariant: nominal stays inside the range


def test_set_range_replaces_range_and_rebuilds_delay_buffer():
    dr = make()
    report = dr.apply_overrides([{"key": "latency_s", "limit_lo": 0.0, "limit_hi": 0.2,
                                  "set_range": [0.05, 0.2]}])
    assert report[0]["applied"]
    s = dr.specs["latency_s"]
    assert (s.limit_hi, s.lo, s.hi) == (0.2, 0.05, 0.2)
    assert dr.max_delay == 10  # ceil(0.2 / 0.02)


def test_unknown_key_reported_and_nothing_changed():
    dr = make()
    report = dr.apply_overrides([{"key": "does_not_exist", "limit_lo": 0.0, "limit_hi": 1.0}])
    assert report[0]["key"] == "does_not_exist" and not report[0]["applied"]
    assert "unknown" in report[0]["error"]


@pytest.mark.parametrize("bad", [
    "not-a-dict",
    {"key": "flipper_up_deg"},
    {"key": "flipper_up_deg", "limit_lo": 80.0, "limit_hi": 45.0},
    {"key": "flipper_up_deg", "limit_lo": float("nan"), "limit_hi": 80.0},
    {"key": "flipper_up_deg", "limit_lo": "45", "limit_hi": 80.0},
    {"key": None, "limit_lo": 45.0, "limit_hi": 80.0},
])
def test_malformed_entries_skipped(bad):
    dr = make()
    s = dr.specs["flipper_up_deg"]
    old = (s.limit_lo, s.limit_hi, s.lo, s.hi)
    report = dr.apply_overrides([bad])
    assert len(report) == 1 and not report[0]["applied"] and report[0]["error"]
    assert (s.limit_lo, s.limit_hi, s.lo, s.hi) == old


def test_set_range_outside_limits_rejected():
    dr = make()
    report = dr.apply_overrides([{"key": "flipper_up_deg", "limit_lo": 50.0, "limit_hi": 70.0,
                                  "set_range": [45.0, 65.0]}])
    assert not report[0]["applied"]
    assert dr.specs["flipper_up_deg"].limit_lo == 45.0  # not partly applied


def test_unlisted_specs_untouched():
    dr = make()
    before = {k: (s.lo, s.hi, s.limit_lo, s.limit_hi) for k, s in dr.specs.items()}
    dr.apply_overrides([{"key": "friction_scale.wheel", "limit_lo": 0.5, "limit_hi": 3.0}])
    for k, v in before.items():
        if k != "friction_scale.wheel":
            s = dr.specs[k]
            assert (s.lo, s.hi, s.limit_lo, s.limit_hi) == v


def test_envelope_reads_live_limits():
    dr = make()
    dr.nominal_low = torch.zeros(4)
    dr.nominal_high = torch.zeros(4)
    before = dr.envelope_bounds()[1][3].item()  # rear high = flipper_up_deg limit
    dr.apply_overrides([{"key": "flipper_up_deg", "limit_lo": 45.0, "limit_hi": 85.0}])
    after = dr.envelope_bounds()[1][3].item()
    assert after > before
    assert abs(after - torch.deg2rad(torch.tensor(85.0)).item()) < 1e-6


def test_generator_envelope_override_applied():
    """rotation.py writes dr_overrides.json with index + overrides, not a bare list."""
    dr = make()
    envelope = {"index": 5, "overrides": [
        {"key": "latency_s", "limit_lo": 0.0, "limit_hi": 0.12, "set_range": [0.0, 0.06]},
        {"key": "flipper_up_deg", "limit_lo": 50.0, "limit_hi": 70.0},
    ]}
    report = dr.apply_overrides(envelope)
    assert all(row["applied"] for row in report)
    assert dr.specs["latency_s"].limit_hi == 0.12
    assert dr.specs["latency_s"].hi == 0.06
    assert dr.specs["flipper_up_deg"].limit_lo == 50.0


def test_old_checkpoint_without_limits_restores_as_before():
    dr = make()
    old_state = {"ranges": {"flipper_up_deg": (50.0, 70.0)},
                 "adr_results": {"flipper_up_deg|0": [1.0, 0.0]}}
    dr.load_state_dict(old_state)
    s = dr.specs["flipper_up_deg"]
    assert (s.lo, s.hi) == (50.0, 70.0)
    assert (s.limit_lo, s.limit_hi) == (45.0, 80.0)  # config caps are kept
    assert dr._adr_results[("flipper_up_deg", 0)] == [1.0, 0.0]


def test_state_dict_roundtrip_keeps_limits_and_results():
    dr = make()
    dr.apply_overrides([{"key": "flipper_up_deg", "limit_lo": 40.0, "limit_hi": 75.0,
                         "set_range": [50.0, 70.0]}])
    dr._adr_results[("flipper_up_deg", 1)] = [1.0, 1.0]
    state = dr.state_dict()
    assert set(state) == {"ranges", "adr_results", "limits"}
    assert state["limits"]["flipper_up_deg"] == (40.0, 75.0)
    dr2 = make()
    dr2.load_state_dict(state)
    s = dr2.specs["flipper_up_deg"]
    assert (s.limit_lo, s.limit_hi, s.lo, s.hi) == (40.0, 75.0, 50.0, 70.0)
    assert dr2._adr_results[("flipper_up_deg", 1)] == [1.0, 1.0]


@pytest.mark.parametrize("key,lim,rng,nominal", [
    ("encoder_offset_deg", (-5.0, 5.0), [-4.0, 4.0], 0.0),  # symmetric: no-offset point
    ("mass_scale", (0.8, 1.3), [0.9, 1.2], 1.05),           # plain range: its middle
])
def test_override_promoting_plain_spec_to_adr_can_shrink(key, lim, rng, nominal):
    """The LLM proposer caps plain-range keys too; that makes them ADR specs with no nominal,
    and the first shrink then failed on min(None, x) (job 12129504)."""
    dr = make()
    assert not dr.specs[key].adr
    report = dr.apply_overrides([{"key": key, "limit_lo": lim[0], "limit_hi": lim[1], "set_range": rng}])
    assert report[0]["applied"]
    s = dr.specs[key]
    assert s.adr and s.nominal == pytest.approx(nominal)
    for side in (0, 1):
        dr._adr_results[(key, side)] = [0.0] * dr.adr_cfg["buffer"]  # all failed -> shrink
        dr._adr_update((key, side))
    assert s.lo <= s.nominal <= s.hi
    assert s.lo > rng[0] and s.hi < rng[1]


def test_resume_with_caps_on_plain_spec_can_shrink():
    """A checkpoint written after such an override restores the caps onto a fresh plain spec."""
    dr = make()
    dr.apply_overrides([{"key": "encoder_offset_deg", "limit_lo": -5.0, "limit_hi": 5.0, "set_range": [-4.0, 4.0]}])
    state = dr.state_dict()
    dr2 = make()
    dr2.load_state_dict(state)
    s = dr2.specs["encoder_offset_deg"]
    assert s.adr and s.nominal == 0.0
    dr2._adr_results[("encoder_offset_deg", 0)] = [0.0] * dr2.adr_cfg["buffer"]
    dr2._adr_update(("encoder_offset_deg", 0))
    assert -4.0 < s.lo <= 0.0


def test_delay_buffer_survives_an_inference_mode_eval():
    """train_diffusion's mid-training eval steps the env under torch.inference_mode; the delay
    buffer it rebinds there must still take the in-place writes of the next training reset and
    step (jobs 12124117/12124118 died on exactly that write)."""
    dr = make()
    dr.max_delay = 3
    dr.latency_steps = torch.tensor([0, 1, 2, 3])
    with torch.inference_mode():
        for _ in range(4):
            dr.delay(torch.ones(4, 6))
    dr.clear_delay(torch.tensor([0, 2]))
    out = dr.delay(torch.full((4, 6), 2.0))
    assert out.shape == (4, 6) and not dr._act_buf.is_inference()
    assert torch.equal(out[0], torch.full((6,), 2.0))   # latency 0: this step's action
    assert torch.equal(out[2], torch.zeros(6))          # cleared at reset, latency 2
    assert torch.equal(out[1], torch.ones(6))           # not reset: last step's action

"""Trainer-side dr_overrides.json loading, without importing the trainer's Isaac dependencies.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/FTR-Benchmark/tests/test_diffusion_dr_overrides.py -q

Extracts exactly the method's AST from train_diffusion.py and supplies a plain-torch randomizer.
"""
import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

BENCHMARK = Path(__file__).resolve().parents[1]
TRAINER = BENCHMARK.parent / "flipper_training" / "marv_rl_training" / "training" / "train_diffusion.py"
_cls = next(n for n in ast.parse(TRAINER.read_text()).body if isinstance(n, ast.ClassDef)
            and n.name == "FtrDiffusionTrainer")
_fn = next(n for n in _cls.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_dr_overrides")
ns = {"json": json}
exec(compile(ast.Module(body=[_fn], type_ignores=[]), str(TRAINER), "exec"), ns)
apply_file = ns["_apply_dr_overrides"]

spec = importlib.util.spec_from_file_location("randomization", BENCHMARK / "ftr_envs/tasks/crossing/randomization.py")
rz = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rz
spec.loader.exec_module(rz)


class _Env:
    num_envs = 2
    device = torch.device("cpu")
    flipper_num = 4
    track_vel_max = 1.0
    step_dt = 0.02


class _Logger:
    def __init__(self):
        self.info_messages = []
        self.warnings = []

    def info(self, text):
        self.info_messages.append(text)

    def warning(self, text):
        self.warnings.append(text)


def _trainer(tmp_path):
    dr = rz.DomainRandomizer(_Env(), {"latency_s": {"nominal": 0.0, "limits": [0.0, 0.15], "range": [0, 0.05]}})
    path = tmp_path / "dr_overrides.json"
    return SimpleNamespace(_domain_randomizer=lambda: dr, _dr_overrides_path=path,
                           _dr_overrides_mtime=None, term_logger=_Logger()), dr, path


def test_generator_envelope_applied_through_trainer_file_loader(tmp_path):
    trainer, dr, path = _trainer(tmp_path)
    # The actual validator output of ftr_terrain_gen.rotation --llm-config ..., not a hand shortcut
    path.write_text(json.dumps({"index": 5, "overrides": [
        {"key": "latency_s", "limit_lo": 0.0, "limit_hi": 0.12, "set_range": [0.0, 0.07], "reason": "..."},
    ]}))
    apply_file(trainer)
    assert dr.specs["latency_s"].limit_hi == 0.12
    assert dr.specs["latency_s"].hi == 0.07
    assert not trainer.term_logger.warnings


def test_bare_list_and_bad_shapes(tmp_path):
    trainer, dr, path = _trainer(tmp_path)
    path.write_text(json.dumps([{"key": "latency_s", "limit_lo": 0.0, "limit_hi": 0.2, "set_range": [0.03, 0.18]}]))
    apply_file(trainer)
    assert dr.specs["latency_s"].hi == 0.18
    path.write_text(json.dumps({"index": 5, "other": []}))
    apply_file(trainer)
    assert trainer.term_logger.warnings


def test_mtime_skips_second_read(tmp_path):
    trainer, dr, path = _trainer(tmp_path)
    path.write_text(json.dumps({"overrides": [{"key": "latency_s", "limit_lo": 0.0, "limit_hi": 0.2}]}))
    apply_file(trainer)
    stat = path.stat()
    path.write_text("not json")  # a changed file MUST be re-read; keep only the mtime unchanged here
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    apply_file(trainer)
    assert not trainer.term_logger.warnings, trainer.term_logger.warnings

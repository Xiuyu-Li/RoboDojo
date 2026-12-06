"""Unit tests for the pose backend CameraManager.get_camera_extrinsics reads from.

Runs offline: simulator-only modules are stubbed while the module loads.
"""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np

ACTIVE_BACKENDS: list[str] = []


@contextlib.contextmanager
def fake_use_backend(backend: str):
    ACTIVE_BACKENDS.append(backend)
    try:
        yield
    finally:
        ACTIVE_BACKENDS.pop()


class FakeTensor:
    """Stands in for the torch tensor that `wp.to_torch` returns."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def __getitem__(self, index):
        return FakeTensor(self.values[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeXform:
    """A camera housing whose USD pose stays at reset while its Fabric pose follows the arm."""

    POSITIONS = {"usd": (0.1, 0.2, 0.3), "usdrt": (0.13, 0.2, 0.33)}

    def get_world_poses(self):
        position = self.POSITIONS[ACTIVE_BACKENDS[-1]]
        half = np.sqrt(0.5)
        return FakeTensor([position]), FakeTensor([(half, 0.0, 0.0, half)])


def _module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _load_camera_manager_module():
    """Load the camera manager without starting Isaac Sim."""
    placeholder = type("Placeholder", (), {})
    backend_module = _module("isaacsim.core.experimental.utils.backend", use_backend=fake_use_backend)
    stubs = {
        "isaacsim": _module("isaacsim"),
        "isaacsim.core": _module("isaacsim.core"),
        "isaacsim.core.experimental": _module("isaacsim.core.experimental"),
        "isaacsim.core.experimental.prims": _module("isaacsim.core.experimental.prims", GeomPrim=placeholder),
        "isaacsim.core.experimental.utils": _module("isaacsim.core.experimental.utils", backend=backend_module),
        "isaacsim.core.experimental.utils.backend": backend_module,
        "isaacsim.core.experimental.utils.prim": _module("isaacsim.core.experimental.utils.prim", is_prim_valid=None),
        "isaacsim.core.experimental.utils.semantics": _module(
            "isaacsim.core.experimental.utils.semantics", add_labels=None, remove_all_labels=None
        ),
        "isaacsim.core.experimental.utils.stage": _module(
            "isaacsim.core.experimental.utils.stage", add_reference_to_stage=None, get_current_stage=None
        ),
        "isaacsim.sensors": _module("isaacsim.sensors"),
        "isaacsim.sensors.experimental": _module("isaacsim.sensors.experimental"),
        "isaacsim.sensors.experimental.rtx": _module("isaacsim.sensors.experimental.rtx", RtxCamera=placeholder),
        "omegaconf": _module("omegaconf", DictConfig=placeholder, OmegaConf=placeholder),
        "torch": _module("torch", device=placeholder, Tensor=placeholder),
        "warp": _module("warp", to_torch=lambda value: value),
        "env.environment.isaac.isaac_rl_env": _module("env.environment.isaac.isaac_rl_env", IsaacRLEnv=placeholder),
        "env.global_configs": _module("env.global_configs", ASSETS_PATH=""),
        "env.seeding": _module("env.seeding", seed_everywhere=None),
        "utils.rotations": _module("utils.rotations", euler_angles_to_quat=None),
    }
    module_path = Path(__file__).parents[1] / "env/camera_manager/camera_manager.py"
    spec = importlib.util.spec_from_file_location("camera_manager_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


camera_manager_module = _load_camera_manager_module()


def _extrinsics(use_fabric: bool) -> np.ndarray:
    manager = object.__new__(camera_manager_module.CameraManager)
    manager.cameras_xform = [[FakeXform()]]
    sim_cfg = types.SimpleNamespace(use_fabric=use_fabric)
    manager.sim = types.SimpleNamespace(cfg=types.SimpleNamespace(sim=sim_cfg))
    return manager.get_camera_extrinsics(0, 0)


def _expected(position) -> np.ndarray:
    # the fake orientation is 90 degrees about Z
    matrix = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    matrix[:3, 3] = position
    return matrix


def test_extrinsics_read_fabric_pose_when_fabric_is_enabled():
    matrix = _extrinsics(use_fabric=True)

    np.testing.assert_allclose(matrix, _expected(FakeXform.POSITIONS["usdrt"]), atol=1e-12)
    assert ACTIVE_BACKENDS == []


def test_extrinsics_read_usd_pose_when_fabric_is_disabled():
    matrix = _extrinsics(use_fabric=False)

    np.testing.assert_allclose(matrix, _expected(FakeXform.POSITIONS["usd"]), atol=1e-12)
    assert ACTIVE_BACKENDS == []

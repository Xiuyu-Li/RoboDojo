"""Focused tests for native render-product frame freshness."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from env.camera_manager.capture.render_sync import wait_for_latest_cameras


def _load_capture_manager_module():
    """Load the capture manager without starting Isaac Sim."""
    simulation_manager_module = types.ModuleType("isaacsim.core.simulation_manager")
    simulation_manager_module.SimulationManager = type("SimulationManager", (), {})
    rtx_module = types.ModuleType("isaacsim.sensors.experimental.rtx")
    rtx_module.RtxCamera = type("RtxCamera", (), {})
    rtx_module.TiledCameraSensor = type("TiledCameraSensor", (), {})
    omegaconf_module = types.ModuleType("omegaconf")
    omegaconf_module.DictConfig = type("DictConfig", (), {})
    omegaconf_module.OmegaConf = type("OmegaConf", (), {})
    warp_module = types.ModuleType("warp")
    warp_module.array = type("array", (), {})
    warp_module.uint8 = "uint8"
    warp_module.uint32 = "uint32"
    warp_module.float32 = "float32"
    torch_module = types.ModuleType("torch")
    torch_module.device = type("device", (), {})
    camera_manager_module = types.ModuleType("env.camera_manager.camera_manager")
    camera_manager_module.CameraManager = type("CameraManager", (), {})
    isaac_rl_env_module = types.ModuleType("env.environment.isaac.isaac_rl_env")
    isaac_rl_env_module.IsaacRLEnv = type("IsaacRLEnv", (), {})
    replicator_module = types.ModuleType("omni.replicator.core")
    stubs = {
        "isaacsim": types.ModuleType("isaacsim"),
        "isaacsim.core": types.ModuleType("isaacsim.core"),
        "isaacsim.core.simulation_manager": simulation_manager_module,
        "isaacsim.sensors": types.ModuleType("isaacsim.sensors"),
        "isaacsim.sensors.experimental": types.ModuleType("isaacsim.sensors.experimental"),
        "isaacsim.sensors.experimental.rtx": rtx_module,
        "omegaconf": omegaconf_module,
        "warp": warp_module,
        "torch": torch_module,
        "env.camera_manager.camera_manager": camera_manager_module,
        "env.environment.isaac.isaac_rl_env": isaac_rl_env_module,
        "omni": types.ModuleType("omni"),
        "omni.replicator": types.ModuleType("omni.replicator"),
        "omni.replicator.core": replicator_module,
    }
    module_path = Path(__file__).parents[1] / "env/camera_manager/capture/tiled_capture_manager.py"
    spec = importlib.util.spec_from_file_location("camera_capture_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


capture_module = _load_capture_manager_module()


class FakeFrameTimeAnnotator:
    def __init__(self, backend):
        self.backend = backend

    def get_data(self):
        if self.backend.frame_time is None:
            return {}
        return {"simulationTime": self.backend.frame_time}


class FakeMovingTargetBackend:
    """Change the rendered target only when a render-product tick advances."""

    def __init__(self, simulation_time, frame_time=0.1, tick_period=0.1, stale_passes=0):
        self.simulation_time = simulation_time
        self.frame_time = frame_time
        self.tick_period = tick_period
        self.stale_passes = stale_passes
        self.render_count = 0
        self.frame_index = 1
        self.frame_time_annotator = FakeFrameTimeAnnotator(self)

    def render(self):
        self.render_count += 1
        if self.render_count <= self.stale_passes:
            return
        if self.tick_period == 0.0:
            tick_due = self.frame_time is None or self.simulation_time > self.frame_time + 1e-9
        else:
            tick_due = self.frame_time is None or self.simulation_time >= self.frame_time + self.tick_period - 1e-9
        if tick_due:
            self.frame_time = self.simulation_time
            self.frame_index += 1

    def get_data(self, annotator_name, out):
        assert annotator_name == "rgba"
        pixels = np.full((1, 2, 2, 4), self.frame_index, dtype=np.uint8)
        return types.SimpleNamespace(numpy=lambda: pixels), {"frame": self.frame_index}


class FakeEnv:
    def __init__(self, backend):
        self.backend = backend

    def render(self):
        self.backend.render()


def _make_manager(backend):
    manager = object.__new__(capture_module.TiledCaptureManager)
    manager.tiled_cameras = [backend]
    manager.annotator_type = [["rgb"]]
    manager.camera_names = [["head"]]
    manager.cameras = [[object()]]
    manager.num_envs = 1
    manager._output_buffers = {0: {"rgb": None}}
    manager._frame_time_annotators = [backend.frame_time_annotator]
    manager._tick_periods = [backend.tick_period]
    manager._last_frame_times = [backend.frame_time]
    manager._cached_frames = {}
    manager._cached_frame_simulation_time = None
    return manager


class CameraFrameSyncTests(unittest.TestCase):
    def _capture(self, backend, max_passes=4):
        manager = _make_manager(backend)
        with patch.object(
            capture_module.SimulationManager,
            "get_simulation_time",
            side_effect=lambda: backend.simulation_time,
            create=True,
        ):
            passes = wait_for_latest_cameras(FakeEnv(backend), manager, max_passes=max_passes)
            data = manager.step()
        return passes, data

    def test_due_tick_rejects_stale_pixels(self):
        backend = FakeMovingTargetBackend(simulation_time=0.2, stale_passes=4)
        manager = _make_manager(backend)
        with (
            patch.object(
                capture_module.SimulationManager,
                "get_simulation_time",
                return_value=backend.simulation_time,
                create=True,
            ),
            self.assertRaisesRegex(RuntimeError, "fresh.*timestamp"),
        ):
            wait_for_latest_cameras(FakeEnv(backend), manager, max_passes=2)

    def test_due_tick_waits_for_changed_frame_and_preserves_payload_shape(self):
        backend = FakeMovingTargetBackend(simulation_time=0.2, stale_passes=1)
        passes, data = self._capture(backend)
        self.assertEqual(passes, 2)
        self.assertEqual(data[0]["rgb"][0]["data"].shape, (2, 2, 4))
        self.assertTrue(np.all(data[0]["rgb"][0]["data"] == 2))
        self.assertEqual(data[0]["rgb"][0]["info"], {"frame": 2})

    def test_slow_camera_reuses_latest_frame_before_next_tick(self):
        backend = FakeMovingTargetBackend(simulation_time=0.15)
        passes, data = self._capture(backend)
        self.assertEqual(passes, 1)
        self.assertEqual(backend.frame_index, 1)
        self.assertTrue(np.all(data[0]["rgb"][0]["data"] == 1))

    def test_direct_capture_rejects_stale_due_frame(self):
        backend = FakeMovingTargetBackend(simulation_time=0.2, tick_period=0.0)
        manager = _make_manager(backend)
        with (
            patch.object(
                capture_module.SimulationManager,
                "get_simulation_time",
                return_value=backend.simulation_time,
                create=True,
            ),
            self.assertRaisesRegex(RuntimeError, "fresh frame"),
        ):
            manager.step()

    def test_auto_camera_reuses_frame_without_physics_advance(self):
        backend = FakeMovingTargetBackend(simulation_time=0.1, tick_period=0.0)
        passes, data = self._capture(backend)
        self.assertEqual(passes, 1)
        self.assertEqual(backend.frame_index, 1)
        self.assertTrue(np.all(data[0]["rgb"][0]["data"] == 1))


if __name__ == "__main__":
    unittest.main()

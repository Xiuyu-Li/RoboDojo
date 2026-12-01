"""Regression tests for garments spawned by later evaluation layouts."""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from env.global_configs import ASSETS_PATH
from env.scene_manager.objects.garment_mesh import weld_surface_vertices
from utils.path import resolve_path


def test_published_layout_resolves_its_garment_material():
    material = "Material/Garment/test/Fabric045_1K_JPG.usd"
    assert resolve_path(f"$Luminis_ASSETS/{material}") == str(Path(ASSETS_PATH) / material)


def test_welded_garment_retains_original_render_vertex_positions():
    points = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 3, 4]])

    solver_points, solver_faces, render_to_simulation = weld_surface_vertices(points, faces)

    np.testing.assert_array_equal(solver_points, points[[0, 1, 2, 4]])
    np.testing.assert_array_equal(solver_faces, [[0, 1, 2], [0, 1, 3]])
    np.testing.assert_array_equal(solver_points[render_to_simulation], points)


def _module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class _Device:
    def __init__(self, value):
        self.type = str(value).split(":", maxsplit=1)[0]


class _Tensor:
    pass


class _DictConfig(dict):
    pass


class _Object:
    pass


class _LayoutManager:
    pass


class _IsaacRLEnv:
    pass


def _load_scene_manager(events: list, stage_state: dict):
    @contextmanager
    def use_stage(stage):
        events.append(("stage_enter", stage))
        stage_state["active"] = True
        try:
            yield
        finally:
            stage_state["active"] = False
            events.append(("stage_exit", stage))

    object_modules = {
        "articulation": "ArticulationObject",
        "background": "Background",
        "dynamic": "DynamicObject",
        "fluid": "FluidObject",
        "garment": "GarmentObject",
        "geometry": "GeometryObject",
        "ground": "Ground",
        "light": "Light",
        "rigid": "RigidObject",
        "room": "Room",
        "table": "Table",
    }
    modules = {
        "isaaclab": _module("isaaclab"),
        "isaaclab.sim": _module("isaaclab.sim", use_stage=use_stage),
        "omegaconf": _module("omegaconf", DictConfig=_DictConfig),
        "pxr": _module("pxr", Gf=_Object()),
        "torch": _module(
            "torch",
            Tensor=_Tensor,
            device=_Device,
            int32="int32",
            tensor=lambda values, **_kwargs: values,
        ),
        "env.environment.isaac.isaac_rl_env": _module("env.environment.isaac.isaac_rl_env", IsaacRLEnv=_IsaacRLEnv),
        "env.global_configs": _module("env.global_configs"),
        "env.scene_manager.layout_manager": _module("env.scene_manager.layout_manager", LayoutManager=_LayoutManager),
        "env.scene_manager.objects.primitives": _module("env.scene_manager.objects.primitives", PRIMITIVE_MAP={}),
        "env.scene_manager.objects.sim_api": _module(
            "env.scene_manager.objects.sim_api",
            delete_prim=lambda *_args: None,
            get_current_stage=lambda: None,
            is_prim_path_valid=lambda _path: False,
        ),
        "env.seeding": _module("env.seeding", seed_everywhere=lambda _seed: None),
        "utils.path": _module("utils.path"),
    }
    for module_name, class_name in object_modules.items():
        full_name = f"env.scene_manager.objects.{module_name}"
        modules[full_name] = _module(full_name, **{class_name: _Object})

    path = Path(__file__).parents[1] / "env" / "scene_manager" / "scene_manager.py"
    spec = importlib.util.spec_from_file_location("garment_lifecycle_scene_manager", path)
    scene_manager = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(scene_manager)
    return scene_manager


class GarmentLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.stage_state = {"active": False}
        self.scene_manager_module = _load_scene_manager(self.events, self.stage_state)
        self.manager = self.scene_manager_module.SceneManager.__new__(self.scene_manager_module.SceneManager)
        self.manager._background = None
        self.manager.setup_scene = False
        self.manager.num_envs = 1
        self.manager.device = _Device("cuda:0")
        self.manager.pending_initialization = []
        self.manager._tables = [None]
        self.manager._set_env_seed = lambda _env_id: None
        self.manager.relocate_stale_objects = lambda _env_id: self.events.append("relocate_stale")

        test = self

        class Garment:
            def __init__(self, model_idx: int, physics_ready: bool = False):
                self.model_idx = model_idx
                self.physics_ready = physics_ready
                self.initialized = False

            def initialize(self):
                if not self.physics_ready:
                    raise RuntimeError("garment initialized before PHYSICS_READY")
                self.initialized = True
                test.events.append(("initialize", self.model_idx))

        self.Garment = Garment
        self.scene_manager_module.GarmentObject = Garment

        class SimulationContext:
            stage = "fold_clothes_random_stage"

            def step(inner_self, render):
                test.assertFalse(render)
                test.assertTrue(test.stage_state["active"])
                test.events.append("physics_step")

            def reset(inner_self):
                test.assertTrue(test.stage_state["active"])
                test.events.append("physics_reset")
                for obj in test.manager.pending_initialization:
                    if isinstance(obj, Garment):
                        obj.physics_ready = True

        class IsaacRLEnv:
            sim = SimulationContext()

            @staticmethod
            def sim_step():
                test.events.append("sim_step")

        self.manager.sim = IsaacRLEnv()

    def test_new_garment_in_second_layout_initializes_after_physics_ready(self):
        first_layout_garment = self.Garment(model_idx=6, physics_ready=True)
        first_layout_garment.initialize()
        second_layout_garment = self.Garment(model_idx=7)

        def load_second_layout(env_id):
            self.assertEqual(env_id, 0)
            self.events.append("load_Top_Long_00007")
            self.manager.pending_initialization.append(second_layout_garment)

        self.manager.reload_env_scene = load_second_layout
        self.manager.reload_envs([0])

        self.assertTrue(second_layout_garment.initialized)
        self.assertEqual(
            self.events,
            [
                ("initialize", 6),
                "load_Top_Long_00007",
                ("stage_enter", "fold_clothes_random_stage"),
                "physics_step",
                "physics_reset",
                ("stage_exit", "fold_clothes_random_stage"),
                ("initialize", 7),
                "sim_step",
                "relocate_stale",
            ],
        )

    def test_layout_without_a_new_garment_does_not_reset_physics(self):
        self.manager.reload_env_scene = lambda _env_id: self.events.append("reuse_Top_Long_00006")

        self.manager.reload_envs([0])

        self.assertEqual(self.events, ["reuse_Top_Long_00006", "sim_step", "relocate_stale"])

    def test_new_rigid_body_initializes_after_physics_processes_the_layout(self):
        test = self

        class Rigid:
            def initialize(inner_self):
                test.assertIn("physics_step", test.events)
                test.events.append("initialize_rigid")

        self.manager.reload_env_scene = lambda _env_id: self.manager.pending_initialization.append(Rigid())
        self.manager.reload_envs([0])

        self.assertIn("initialize_rigid", self.events)
        self.assertNotIn("physics_reset", self.events)


if __name__ == "__main__":
    unittest.main()

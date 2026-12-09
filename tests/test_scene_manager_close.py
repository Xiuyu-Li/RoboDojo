"""Unit tests for SceneManager.close() with rigid objects, articulations and geometry.

Runs offline: the module is loaded under a temporary name with simulator-only modules
stubbed, so nothing stays in ``sys.modules`` afterwards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import patch

MODULE_PATH = Path(__file__).parents[1] / "env/scene_manager/scene_manager.py"


class PhysicsView:
    """Shared PhysX simulation view: deleting a physics prim invalidates it."""

    def __init__(self):
        self.valid = True
        self.deleted_prims: list[str] = []
        self.live_calls: list[str] = []

    def delete_prim(self, path: str):
        self.deleted_prims.append(path)
        self.valid = False

    def live_call(self, name: str):
        if not self.valid:
            raise RuntimeError("Simulation view object is invalidated")
        self.live_calls.append(name)


def _load_scene_manager(view: PhysicsView):
    """Load scene_manager.py with fake objects whose live calls go through ``view``."""

    class FakeArticulationObject:
        def __init__(self, prim_path: str):
            self.prim_path = prim_path
            self.usd_prim_path = prim_path
            self._link_transform_view = object()

        def relocate_offscreen(self):
            view.live_call(f"relocate_offscreen {self.prim_path}")

    class FakeRigidObject:
        def __init__(self, prim_path: str):
            self.prim_path = prim_path

        def destroy(self):
            view.live_call(f"destroy {self.prim_path}")

    class FakeGeometryObject:
        def __init__(self, prim_path: str, kinematic: bool = False):
            self.prim_path = prim_path
            self.physics_config = {"kinematic": kinematic}

        def destroy(self):  # reads get_disable_simulations() on the live view
            view.live_call(f"destroy {self.prim_path}")

    class FakeBase:
        pass

    def _mod(name: str, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        return module

    stubs = {
        "isaaclab": _mod("isaaclab"),
        "isaaclab.sim": _mod("isaaclab.sim"),
        "omegaconf": _mod("omegaconf", DictConfig=dict),
        "pxr": _mod("pxr", Gf=FakeBase()),
        "torch": _mod("torch", Tensor=FakeBase, device=lambda d: types.SimpleNamespace(type=d.split(":")[0])),
        "env.environment.isaac.isaac_rl_env": _mod("env.environment.isaac.isaac_rl_env", IsaacRLEnv=FakeBase),
        "env.global_configs": _mod("env.global_configs"),
        "env.scene_manager.layout_manager": _mod("env.scene_manager.layout_manager", LayoutManager=FakeBase),
        "env.scene_manager.objects.articulation": _mod(
            "env.scene_manager.objects.articulation", ArticulationObject=FakeArticulationObject
        ),
        "env.scene_manager.objects.background": _mod("env.scene_manager.objects.background", Background=FakeBase),
        "env.scene_manager.objects.dynamic": _mod("env.scene_manager.objects.dynamic", DynamicObject=FakeBase),
        "env.scene_manager.objects.fluid": _mod("env.scene_manager.objects.fluid", FluidObject=FakeBase),
        "env.scene_manager.objects.garment": _mod("env.scene_manager.objects.garment", GarmentObject=FakeBase),
        "env.scene_manager.objects.geometry": _mod(
            "env.scene_manager.objects.geometry", GeometryObject=FakeGeometryObject
        ),
        "env.scene_manager.objects.ground": _mod("env.scene_manager.objects.ground", Ground=FakeBase),
        "env.scene_manager.objects.light": _mod("env.scene_manager.objects.light", Light=FakeBase),
        "env.scene_manager.objects.primitives": _mod("env.scene_manager.objects.primitives", PRIMITIVE_MAP={}),
        "env.scene_manager.objects.rigid": _mod("env.scene_manager.objects.rigid", RigidObject=FakeRigidObject),
        "env.scene_manager.objects.room": _mod("env.scene_manager.objects.room", Room=FakeBase),
        "env.scene_manager.objects.sim_api": _mod(
            "env.scene_manager.objects.sim_api",
            delete_prim=view.delete_prim,
            get_current_stage=lambda: None,
            is_prim_path_valid=lambda _p: True,
        ),
        "env.scene_manager.objects.table": _mod("env.scene_manager.objects.table", Table=FakeBase),
        "env.seeding": _mod("env.seeding", seed_everywhere=lambda _s: None),
        "utils.path": _mod("utils.path"),
    }
    spec = importlib.util.spec_from_file_location("scene_manager_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    fakes = types.SimpleNamespace(
        Articulation=FakeArticulationObject, Rigid=FakeRigidObject, Geometry=FakeGeometryObject
    )
    return module, fakes


def _empty_manager(module, device: str):
    manager = module.SceneManager.__new__(module.SceneManager)
    manager.num_envs = 1
    manager.device = types.SimpleNamespace(type=device)
    manager.layout_manager = types.SimpleNamespace(close=lambda: None)
    manager.pending_initialization = []
    manager.setup_scene = True
    manager._rigid_and_dynamic_objects = [{}]
    manager._articulation_objects = [{}]
    manager._garment_objects = [{}]
    manager._geometry_objects = [{}]
    manager._fluid_objects = [{}]
    manager._parked_objects = [{}]
    manager._lights = [{}]
    manager._rooms = [None]
    manager._tables = [None]
    manager._grounds = [{}]
    manager._background = None
    return manager


def test_scene_manager_close_deletes_articulation_without_calling_relocate_offscreen():
    view = PhysicsView()
    module, fakes = _load_scene_manager(view)
    manager = _empty_manager(module, "cuda")
    bread = fakes.Rigid("/World/envs/env_0/rigid/bread/bread_0_1")
    active_toaster = fakes.Articulation("/World/envs/env_0/articulation/toaster/toaster_1_7")
    parked_toaster = fakes.Articulation("/World/envs/env_0/articulation/toaster/toaster_0_6")

    # Outside close(), delete_scene_object(art) still parks via relocate_offscreen()
    manager.delete_scene_object(active_toaster)
    assert view.live_calls == [f"relocate_offscreen {active_toaster.prim_path}"]
    view.live_calls.clear()

    manager._rigid_and_dynamic_objects = [{"bread_0_1": bread}]
    manager._articulation_objects = [{"toaster_1_7": active_toaster}]
    manager._parked_objects = [{"toaster_0_6": ("articulation", parked_toaster)}]

    # close() deletes bread (invalidating the view) and tears down both
    # active and parked articulations without invoking live physics views.
    manager.close()

    assert view.live_calls == []
    assert active_toaster._link_transform_view is None
    assert parked_toaster._link_transform_view is None
    assert view.deleted_prims == [bread.prim_path, active_toaster.prim_path, parked_toaster.prim_path]
    assert manager._articulation_objects == [{}]
    assert manager._parked_objects == [{}]


def test_scene_manager_close_on_cpu_deletes_geometry_after_articulation_without_live_calls():
    view = PhysicsView()
    module, fakes = _load_scene_manager(view)
    manager = _empty_manager(module, "cpu")
    bread = fakes.Rigid("/World/envs/env_0/rigid/bread/bread_0_1")
    toaster = fakes.Articulation("/World/envs/env_0/articulation/toaster/toaster_1_7")
    shelf = fakes.Geometry("/World/envs/env_0/geometry/shelf/shelf_0_2", kinematic=True)

    # Outside close(), CPU geometry is still hidden with destroy()
    manager.delete_scene_object(shelf)
    assert view.live_calls == [f"destroy {shelf.prim_path}"]
    view.live_calls.clear()

    manager._rigid_and_dynamic_objects = [{"bread_0_1": bread}]
    manager._articulation_objects = [{"toaster_1_7": toaster}]
    manager._geometry_objects = [{"shelf_0_2": shelf}]

    # close() deletes the articulation before the kinematic geometry; the
    # geometry must not read the invalidated view.
    manager.close()

    assert view.live_calls == []
    assert view.deleted_prims == [bread.prim_path, toaster.prim_path, shelf.prim_path]
    assert manager._rigid_and_dynamic_objects == [{}]
    assert manager._articulation_objects == [{}]
    assert manager._geometry_objects == [{}]

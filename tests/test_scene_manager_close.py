"""Unit test for SceneManager.close() with rigid objects and articulations.

Runs offline: simulator-only modules are stubbed inside the test.
"""

from __future__ import annotations

import importlib
import sys
import types


def test_scene_manager_close_deletes_articulation_without_calling_relocate_offscreen(monkeypatch):
    deleted_prims: list[str] = []
    relocated: list[str] = []
    sim_view_valid = {"ok": True}

    def fake_delete_prim(path: str):
        deleted_prims.append(path)
        if "/rigid/" in path:
            sim_view_valid["ok"] = False

    class FakeArticulationObject:
        def __init__(self, prim_path: str):
            self.prim_path = prim_path
            self.usd_prim_path = prim_path
            self._link_transform_view = object()

        def relocate_offscreen(self):
            if not sim_view_valid["ok"]:
                raise RuntimeError("Simulation view object is invalidated")
            relocated.append(self.prim_path)

    class FakeRigidObject:
        def __init__(self, prim_path: str):
            self.prim_path = prim_path

        def destroy(self):
            sim_view_valid["ok"] = False

    class FakeBase:
        pass

    def _mod(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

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
        "env.scene_manager.objects.geometry": _mod("env.scene_manager.objects.geometry", GeometryObject=FakeBase),
        "env.scene_manager.objects.ground": _mod("env.scene_manager.objects.ground", Ground=FakeBase),
        "env.scene_manager.objects.light": _mod("env.scene_manager.objects.light", Light=FakeBase),
        "env.scene_manager.objects.primitives": _mod("env.scene_manager.objects.primitives", PRIMITIVE_MAP={}),
        "env.scene_manager.objects.rigid": _mod("env.scene_manager.objects.rigid", RigidObject=FakeRigidObject),
        "env.scene_manager.objects.room": _mod("env.scene_manager.objects.room", Room=FakeBase),
        "env.scene_manager.objects.sim_api": _mod(
            "env.scene_manager.objects.sim_api",
            delete_prim=fake_delete_prim,
            get_current_stage=lambda: None,
            is_prim_path_valid=lambda _p: True,
        ),
        "env.scene_manager.objects.table": _mod("env.scene_manager.objects.table", Table=FakeBase),
        "env.seeding": _mod("env.seeding", seed_everywhere=lambda _s: None),
        "utils.path": _mod("utils.path"),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "env.scene_manager.scene_manager", raising=False)
    sm_mod = importlib.import_module("env.scene_manager.scene_manager")

    manager = sm_mod.SceneManager.__new__(sm_mod.SceneManager)
    manager.num_envs = 1
    manager.device = types.SimpleNamespace(type="cuda")
    manager.layout_manager = types.SimpleNamespace(close=lambda: None)
    manager.pending_initialization = []
    manager.setup_scene = True

    bread = FakeRigidObject("/World/envs/env_0/rigid/bread/bread_0_1")
    active_toaster = FakeArticulationObject("/World/envs/env_0/articulation/toaster/toaster_1_7")
    parked_toaster = FakeArticulationObject("/World/envs/env_0/articulation/toaster/toaster_0_6")

    # Outside close(), delete_scene_object(art) still parks via relocate_offscreen()
    manager.delete_scene_object(active_toaster)
    assert relocated == [active_toaster.prim_path]
    relocated.clear()

    manager._rigid_and_dynamic_objects = [{"bread_0_1": bread}]
    manager._articulation_objects = [{"toaster_1_7": active_toaster}]
    manager._garment_objects = [{}]
    manager._geometry_objects = [{}]
    manager._fluid_objects = [{}]
    manager._parked_objects = [{"toaster_0_6": ("articulation", parked_toaster)}]
    manager._lights = [{}]
    manager._rooms = [None]
    manager._tables = [None]
    manager._grounds = [{}]
    manager._background = None

    # close() deletes bread (invalidating simulationView) and tears down both
    # active and parked articulations without invoking live physics views.
    manager.close()

    assert relocated == []
    assert active_toaster._link_transform_view is None
    assert parked_toaster._link_transform_view is None
    assert deleted_prims == [
        bread.prim_path,
        active_toaster.prim_path,
        parked_toaster.prim_path,
    ]
    assert manager._articulation_objects == [{}]
    assert manager._parked_objects == [{}]

from pxr import Usd, UsdPhysics

from verifier.config import SCENE_USD


def test_usd_scene_contains_robot_stone_and_physics():
    stage = Usd.Stage.Open(str(SCENE_USD))
    assert stage is not None
    geometry = "/the_final_strike/Geometry"
    stone = stage.GetPrimAtPath(f"{geometry}/stone")
    head = stage.GetPrimAtPath(f"{geometry}/arm/link_1/link_2/link_3/link_4/link_5/link_6/pusher/pusher_head")
    assert stone.IsValid() and stone.HasAPI(UsdPhysics.RigidBodyAPI)
    assert head.IsValid()
    mass = stage.GetPrimAtPath(f"{geometry}/stone/stone_body").GetAttribute("physics:mass")
    assert mass.IsAuthored()
    assert 0.35 <= float(mass.Get()) <= 0.85

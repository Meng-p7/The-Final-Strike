"""Build the canonical OpenUSD scene from the locked MJCF/STL source assets.

This is an offline asset tool, not part of the simulation runtime. The generated
USD component is self-contained and is the only scene loaded by v2.
"""
from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import mujoco
import mujoco_usd_converter
from pxr import Usd, UsdPhysics

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "assets" / "source" / "i2rt_yam"
GENERATED = ROOT / "assets" / "source" / "generated"
USD_OUT = ROOT / "assets" / "usd" / "the_final_strike"

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
STICK_LEN = 0.20
PLATE_HALF = (0.012, 0.085, 0.024)
PRONG_HALF = (0.045, 0.012, 0.024)
PRONG_POS_Y = 0.088
PRONG_POS_X = 0.030
PRONG_YAW_DEG = 14.0
HEAD_QUAT = (-0.24117276, 0.0, 0.97048220, 0.0)


def _add_pusher(spec: mujoco.MjSpec) -> None:
    link_6 = spec.body("link_6")
    pusher = link_6.add_body(name="pusher", pos=[0, 0, 0.1347], quat=[1, 0, 0, -1])
    pusher.add_geom(
        name="stick",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.014, STICK_LEN / 2, 0],
        pos=[0, 0, STICK_LEN / 2],
        rgba=[0.15, 0.15, 0.18, 1],
        density=500,
    )
    pusher.add_site(name="pusher_tip", pos=[0, 0, STICK_LEN], size=[0.004], rgba=[1, 0, 0, 1], group=4)
    head = pusher.add_body(name="pusher_head", pos=[0, 0, STICK_LEN], quat=HEAD_QUAT)
    head.add_site(name="push_frame", pos=[0, 0, 0], size=[0.004], rgba=[0, 1, 0, 1], group=4)
    yaw = math.radians(PRONG_YAW_DEG)
    geoms = [
        dict(name="head_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PLATE_HALF),
             pos=[-PLATE_HALF[0], 0, 0], quat=[1, 0, 0, 0]),
        dict(name="prong_left", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PRONG_HALF),
             pos=[PRONG_POS_X, PRONG_POS_Y, 0],
             quat=[math.cos(yaw / 2), 0, 0, -math.sin(yaw / 2)]),
        dict(name="prong_right", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PRONG_HALF),
             pos=[PRONG_POS_X, -PRONG_POS_Y, 0],
             quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
        dict(name="head_neck", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.014, 0.05, 0],
             pos=[-0.01, 0, 0.055], quat=[1, 0, 0, 0]),
    ]
    for geom in geoms:
        geom.setdefault("rgba", [0.85, 0.55, 0.10, 1])
        geom.setdefault("density", 400)
        geom.setdefault("friction", [0.4, 0.005, 0.001])
        geom.setdefault("contype", 2)
        geom.setdefault("conaffinity", 2)
        head.add_geom(**geom)
    for name, pos in {
        "front_left": [0.077, 0.110, 0],
        "front_right": [0.077, -0.110, 0],
        "plate_left": [0.0, 0.085, 0],
        "plate_right": [0.0, -0.085, 0],
    }.items():
        head.add_site(name=name, pos=pos, size=[0.003], rgba=[1, 1, 0, 1], group=4)


def _add_world(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    world.add_light(name="key_light", pos=[-0.8, -1.2, 2.8], dir=[0.3, 0.4, -1.0],
                    diffuse=[0.95, 0.97, 1.0], specular=[0.5, 0.5, 0.5])
    world.add_light(name="fill_light", pos=[1.8, 1.4, 1.8], dir=[-0.4, -0.3, -1.0],
                    diffuse=[0.8, 0.86, 1.0], intensity=0.6)
    x0, x1, y0, y1 = -1.05, 2.35, -0.65, 0.65
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    world.add_geom(name="ice", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.05], pos=[cx, cy, -0.05],
                   rgba=[0.80, 0.88, 0.94, 1], friction=[0.15, 0.02, 0.005], contype=1, conaffinity=1)
    world.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1],
                   pos=[0, 0, -0.101], rgba=[0.25, 0.28, 0.32, 1], contype=0, conaffinity=0)
    for name, pos, size in [
        ("wall_back", [x0, cy, 0.03], [0.02, (y1 - y0) / 2, 0.03]),
        ("wall_front", [x1, cy, 0.03], [0.02, (y1 - y0) / 2, 0.03]),
        ("wall_left", [cx, y0, 0.03], [(x1 - x0) / 2, 0.02, 0.03]),
        ("wall_right", [cx, y1, 0.03], [(x1 - x0) / 2, 0.02, 0.03]),
    ]:
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                       rgba=[0.30, 0.34, 0.40, 1], friction=[0.3, 0.01, 0.001])
    world.add_geom(name="redline", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, (y1 - y0) / 2, 0.0008],
                   pos=[0.0, cy, 0.0008], rgba=[0.85, 0.10, 0.10, 1], contype=0, conaffinity=0)
    for i, (radius, rgba) in enumerate([
        (0.30, [0.92, 0.92, 0.95, 1]),
        (0.20, [0.20, 0.35, 0.75, 1]),
        (0.08, [0.85, 0.10, 0.10, 1]),
    ]):
        world.add_geom(name=f"house_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[radius, 0.0006 + i * 0.0004], pos=[1.65, 0.0, 0.0006 + i * 0.0004],
                       rgba=rgba, contype=0, conaffinity=0)
    world.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.10, 0.05],
                   pos=[-0.72, 0.0, 0.05], rgba=[0.35, 0.35, 0.38, 1], contype=0, conaffinity=0)


def _add_stone(spec: mujoco.MjSpec) -> None:
    stone = spec.worldbody.add_body(name="stone", pos=[-0.36, 0.0, 0.0225])
    stone.add_freejoint(name="stone_free")
    stone.add_geom(name="stone_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[0.055, 0.0225], mass=0.60, rgba=[0.55, 0.55, 0.60, 1],
                   friction=[0.15, 0.02, 0.005], contype=1, conaffinity=1)
    stone.add_geom(name="stone_band", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[0.055 * 0.55, 0.045 * 0.5], pos=[0, 0, 0.045 * 0.55],
                   rgba=[0.75, 0.20, 0.15, 1], contype=0, conaffinity=0, density=0)


def _normalize_text_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.rstrip() + "\n")


def build_source() -> Path:
    GENERATED.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(SOURCE / "yam.xml"))
    spec.modelname = "the_final_strike"
    spec.compiler.meshdir = "../i2rt_yam/assets"
    spec.body("arm").pos = [-0.72, 0.0, 0.10]
    _add_pusher(spec)
    _add_world(spec)
    _add_stone(spec)
    output = GENERATED / "the_final_strike.xml"
    output.write_text(spec.to_xml(), encoding="utf-8")
    _normalize_text_file(output)
    return output


def convert_to_usd(source_xml: Path) -> Path:
    if USD_OUT.exists():
        shutil.rmtree(USD_OUT)
    USD_OUT.parent.mkdir(parents=True, exist_ok=True)
    converter = mujoco_usd_converter.Converter(
        layer_structure=True,
        scene=True,
        comment="The Final Strike v2 canonical OpenUSD scene",
    )
    asset = converter.convert(str(source_xml), str(USD_OUT))
    if asset is None or not Path(asset.path).exists():
        raise RuntimeError("MuJoCo USD conversion did not produce an asset")
    for usda_path in USD_OUT.rglob("*.usda"):
        _normalize_text_file(usda_path)
    return Path(asset.path)


def validate_usd(usd_path: Path) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Could not open generated USD stage: {usd_path}")
    geometry = "/the_final_strike/Geometry"
    required = [
        "/the_final_strike",
        f"{geometry}/stone",
        f"{geometry}/arm/link_1/link_2/link_3/link_4/link_5/link_6/pusher/pusher_head",
    ]
    missing = [path for path in required if not stage.GetPrimAtPath(path)]
    if missing:
        raise RuntimeError(f"Generated USD is missing required prims: {missing}")
    stone = stage.GetPrimAtPath(f"{geometry}/stone")
    stone_body = stage.GetPrimAtPath(f"{geometry}/stone/stone_body")
    if not stone.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Stone prim is missing UsdPhysics.RigidBodyAPI")
    mass_attr = stone_body.GetAttribute("physics:mass")
    if not mass_attr.IsAuthored():
        raise RuntimeError("Stone mass is not authored in USD")
    return {
        "usd_path": str(usd_path.relative_to(ROOT)),
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "prim_count": len(list(stage.Traverse())),
        "stone_mass": float(mass_attr.Get()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    usd_path = USD_OUT / "the_final_strike.usda"
    if not args.validate_only:
        source_xml = build_source()
        usd_path = convert_to_usd(source_xml)
    report = validate_usd(usd_path)
    print(f"USD asset ready: {report['usd_path']}")
    print(f"default prim: {report['default_prim']}; prims: {report['prim_count']}; stone mass: {report['stone_mass']}")


if __name__ == "__main__":
    main()

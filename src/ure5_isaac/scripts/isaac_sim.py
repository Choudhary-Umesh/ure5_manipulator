"""Isaac Sim backend for the URE5 pick-and-place stack, run with Isaac Sim's python.sh.

  ~/isaacsim/python.sh isaac_sim.py [--headless]

Needs a shell with ROS 2 Jazzy and this workspace sourced (isaac.launch.py starts it that way).
Builds the stage and presses Play:
  - the robot: ure5.urdf.xacro -> URDF (ros2_control and gazebo tags removed) -> USD, cached by URDF hash
  - the retail_store world from its SDF: box collisions, OBJ/GLB visuals converted to USD (cached),
    items as rigid bodies with the SDF masses
  - the wrist RGB-D camera on wrist_camera_optical_frame, same topics as the Gazebo camera bridge
  - an action graph that publishes /clock, the camera and the item poses on /tf, and hosts
    ros2_control's controller_manager in-process (config/controllers.yaml)
"""
import argparse
import glob
import hashlib
import math
import os
import subprocess
import xml.etree.ElementTree as ET

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--world", help="world SDF (default: ure5_gazebo retail_store.sdf)")
parser.add_argument("--controllers", help="ros2_control YAML (default: ure5_isaac config/controllers.yaml)")
parser.add_argument("--cache", default=os.path.expanduser("~/.cache/ure5_isaac"))
parser.add_argument("--record", help="save overview camera frames (JPEG, 30 per sim second) to this directory")
args, _ = parser.parse_known_args()
simulation_app = SimulationApp({"headless": args.headless})

import carb
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.graph.core as og
import omni.kit.app
import omni.usd
import usdrt.Sdf
from ament_index_python.packages import get_package_share_directory
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

PHYSICS_DT = 1.0 / 120.0
ROBOT_PATH = "/World/ur"
# Drive gains (stiffness N m/rad, damping N m s/rad). Calibration knobs: the arm only has to track
# JTC position setpoints; the RG6 effort limit (15 N m on the outer links, from the URDF) sets the squeeze.
ARM_GAINS = (2.0e4, 300.0)
FINGER_GAINS = (200.0, 2.0)
PAD_FRICTION = 1.5
# UR's ur_simulation_gz initial_positions.yaml (arm pointing up, clear of the shelf).
INITIAL = {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.57, "elbow_joint": 0.0,
           "wrist_1_joint": -1.57, "wrist_2_joint": 0.0, "wrist_3_joint": 0.0}
# Wrist camera, as in ure5_description/urdf/wrist_camera.xacro: 640x480, hfov 1.2 rad, 15 Hz.
CAM_W, CAM_H, CAM_HFOV, CAM_SKIP = 640, 480, 1.2, 3


def share(pkg, *path):
    return os.path.join(get_package_share_directory(pkg), *path)


def enable(*exts):
    manager = omni.kit.app.get_app().get_extension_manager()
    for ext in exts:
        manager.set_extension_enabled_immediate(ext, True)


# ---------------------------------------------------------------- robot

def robot_usd():
    """ure5.urdf.xacro -> URDF -> USD. Re-imports only when the expanded URDF changes."""
    xacro = share("ure5_description", "urdf", "ure5.urdf.xacro")
    root = ET.fromstring(subprocess.check_output(["xacro", xacro, "name:=ur", "ur_type:=ur5e"], text=True))
    for tag in ("ros2_control", "gazebo"):  # Gazebo-only; the in-process controller manager builds its own
        for elem in root.findall(tag):
            root.remove(elem)
    # Massless links (base_link, flange, tool0, rg6_tcp, camera frames) don't become rigid bodies, their
    # fixed joints are dropped, and the controller manager's USD -> URDF export then stops at the pedestal.
    for link in root.findall("link"):
        if link.find("inertial") is None and link.get("name") != "world":
            ET.SubElement(link, "inertial").extend([
                ET.Element("mass", value="0.01"),
                ET.Element("inertia", ixx="1e-5", iyy="1e-5", izz="1e-5", ixy="0", ixz="0", iyz="0")])
    urdf = ET.tostring(root, encoding="unicode")
    out = os.path.join(args.cache, "robot", hashlib.sha1(urdf.encode()).hexdigest()[:12])
    cached = glob.glob(os.path.join(out, "**", "ur.usd*"), recursive=True)
    if cached:
        return cached[0]
    os.makedirs(out, exist_ok=True)
    urdf_path = os.path.join(out, "ur.urdf")
    with open(urdf_path, "w") as f:
        f.write(urdf)
    enable("omni.scene.optimizer.core", "isaacsim.robot.schema", "isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig

    config = URDFImporterConfig()
    config.urdf_path = urdf_path
    config.usd_path = out
    config.merge_fixed_joints = False  # keep wrist_camera_optical_frame and rg6_tcp as prims
    config.fix_base = True
    config.robot_type = "Manipulator"
    config.joint_drive_type = "force"
    config.joint_target_type = "position"
    return URDFImporter(config).import_urdf()


def find_prim(stage, root, name):
    return next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == name), None)


def configure_robot(stage):
    """Drive gains, start pose and fingertip friction (the URDF's gazebo tags were dropped)."""
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH)):
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        kp, kd = FINGER_GAINS if name.startswith("rg6_") else ARM_GAINS
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(kp * math.pi / 180)  # USD angular drive gains are per degree
        drive.CreateDampingAttr(kd * math.pi / 180)
        start = math.degrees(INITIAL.get(name, 0.0))
        drive.CreateTargetPositionAttr(start)
        PhysxSchema.JointStateAPI.Apply(prim, "angular").CreatePositionAttr(start)

    material = UsdShade.Material.Define(stage, "/World/Looks/rg6_pad")
    pad = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    pad.CreateStaticFrictionAttr(PAD_FRICTION)
    pad.CreateDynamicFrictionAttr(PAD_FRICTION)
    for tip in ("rg6_l_tip", "rg6_r_tip"):
        for prim in Usd.PrimRange(find_prim(stage, ROBOT_PATH, tip)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def prune_to_control_tree(root, control_joint_names):
    """Keep the one URDF tree (from a link with no parent joint) that holds every controlled joint.

    Replaces isaacsim.ros2.control's _prune_to_control_tree, which starts from every controlled joint's
    parent link that is not itself a controlled joint's child. With the RG6 that includes rg6_g_main
    (reached from the arm over fixed joints), so it drops rg6_g_main_joint and the URDF gets two roots.
    """
    joints = root.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    out = {}
    for j in joints:
        out.setdefault(j.find("parent").get("link"), []).append(j)
    for top in [link.get("name") for link in root.findall("link") if link.get("name") not in children]:
        links, names, queue = {top}, set(), [top]
        while queue:
            for j in out.get(queue.pop(), []):
                links.add(j.find("child").get("link"))
                names.add(j.get("name"))
                queue.append(j.find("child").get("link"))
        if set(control_joint_names) <= names:
            for j in joints:
                if j.get("name") not in names:
                    root.remove(j)
            for link in root.findall("link"):
                if link.get("name") not in links:
                    root.remove(link)
            return


# ---------------------------------------------------------------- world

def pose_matrix(text):
    """SDF pose 'x y z roll pitch yaw' -> 4x4 (column vectors), as in ure5_moveit_config shelf_scene.py."""
    x, y, z, r, p, yw = [float(v) for v in (text or "0 0 0 0 0 0").split()]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(yw), np.sin(yw)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = [x, y, z]
    return m


def set_matrix(prim, m, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))  # Gf uses row vectors
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))


def find_model(uri):
    name = uri.replace("model://", "")
    for d in os.environ.get("GZ_SIM_RESOURCE_PATH", "").split(":"):
        if d and os.path.isfile(os.path.join(d, name, "model.sdf")):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{uri} not on GZ_SIM_RESOURCE_PATH")


def mesh_usd(src):
    """OBJ/GLB -> USD with omni.kit.asset_converter, cached next to the robot USD."""
    st = os.stat(src)
    out = os.path.join(args.cache, "meshes", hashlib.sha1(f"{src}{st.st_mtime}".encode()).hexdigest()[:12] + ".usd")
    if os.path.isfile(out):
        return out
    enable("omni.kit.asset_converter")
    import omni.kit.asset_converter as converter

    ctx = converter.AssetConverterContext()
    ctx.use_meter_as_world_unit = True
    task = converter.get_instance().create_converter_task(src, out, None, ctx)
    if not simulation_app.run_coroutine(task.wait_until_finished()):
        carb.log_warn(f"mesh conversion failed for {src}: {task.get_error_message()}")
        return None
    return out


def color(elem):
    rgba = elem.findtext("material/diffuse") if elem is not None else None
    return Gf.Vec3f(*[float(v) for v in rgba.split()[:3]]) if rgba else Gf.Vec3f(0.6, 0.6, 0.6)


def add_box(stage, path, m, dims, rgb=None, collide=False, friction=None):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    set_matrix(cube.GetPrim(), m, scale=dims)
    if rgb is not None:
        cube.CreateDisplayColorAttr([rgb])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if rgb is None:
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)  # collision only, not rendered
        if friction is not None:
            material = UsdShade.Material.Define(stage, path + "_material")
            api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            api.CreateStaticFrictionAttr(friction)
            api.CreateDynamicFrictionAttr(friction)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def add_geometry(stage, path, elem, m, model_dir, collide):
    geom = elem.find("geometry")
    if geom.find("box") is not None:
        dims = [float(v) for v in geom.findtext("box/size").split()]
        add_box(stage, path, m, dims, rgb=None if collide else color(elem), collide=collide,
                friction=float(elem.findtext("surface/friction/ode/mu")) if elem.findtext("surface/friction/ode/mu") else None)
    elif geom.find("plane") is not None:
        sx, sy = [float(v) for v in (geom.findtext("plane/size") or "20 20").split()]
        add_box(stage, path, m @ pose_matrix("0 0 -0.01 0 0 0"), [sx, sy, 0.02],
                rgb=None if collide else color(elem), collide=collide)
    elif geom.find("mesh") is not None and not collide:
        usd = mesh_usd(os.path.join(model_dir, geom.findtext("mesh/uri").replace("model://", "")))
        if usd:
            scale = geom.findtext("mesh/scale")
            set_matrix(stage.DefinePrim(path, "Xform"), m, scale=[float(v) for v in scale.split()] if scale else None)
            # Child prim, so the converted asset's own root transform (GLB up-axis fix) is kept.
            stage.DefinePrim(f"{path}/mesh", "Xform").GetReferences().AddReference(usd)
    else:
        carb.log_warn(f"{path}: unsupported {'collision' if collide else 'visual'} geometry, skipped")


def add_model(stage, name, model, model_dir, world_m, static):
    """A model prim in the world frame. Single-link models are the link (so a dynamic item is one rigid
    body named after the model, and its /tf frame is the model name, origin at the bottom centre)."""
    path = f"/World/{name}"
    links = model.findall("link")
    model_m = world_m @ pose_matrix(model.findtext("pose"))
    for link in links:
        link_m = model_m @ pose_matrix(link.findtext("pose"))
        lpath = path if len(links) == 1 else f"{path}/{link.get('name')}"
        if len(links) > 1:
            stage.DefinePrim(path, "Xform")
        prim = stage.DefinePrim(lpath, "Xform")
        set_matrix(prim, link_m)
        if not static:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            inertial = link.find("inertial")
            if inertial is not None:
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr(float(inertial.findtext("mass")))
                mass.CreateCenterOfMassAttr(Gf.Vec3f(*pose_matrix(inertial.findtext("pose"))[:3, 3]))
                i = inertial.find("inertia")
                if i is not None:
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(i.findtext(k)) for k in ("ixx", "iyy", "izz")]))
        for kind, collide in (("collision", True), ("visual", False)):
            for k, elem in enumerate(link.findall(kind)):
                add_geometry(stage, f"{lpath}/{kind}_{k}", elem, pose_matrix(elem.findtext("pose")), model_dir, collide)


def is_static(*elems):  # an <include>'s own <static> overrides the model's
    flags = [e.findtext("static") for e in elems if e.findtext("static") is not None]
    return bool(flags) and flags[0].strip() in ("true", "1")


def build_world(stage, world_file):
    """Every model of the SDF world. Returns the dynamic models' prim paths (the items)."""
    world = ET.parse(world_file).getroot().find("world")
    items = []
    for model in world.findall("model"):
        add_model(stage, model.get("name"), model, os.path.dirname(world_file), np.eye(4), is_static(model))
    for inc in world.findall("include"):
        model_dir = find_model(inc.findtext("uri"))
        model = ET.parse(os.path.join(model_dir, "model.sdf")).getroot().find("model")
        name = inc.findtext("name") or model.get("name")
        static = is_static(inc, model)
        add_model(stage, name, model, model_dir, pose_matrix(inc.findtext("pose")), static)
        if not static:
            items.append(f"/World/{name}")
    UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(3500)
    floor_material(stage, "/World/floor/visual_0")
    return items


def floor_material(stage, floor):
    """NVIDIA Concrete_Polished from the Isaac asset server, projected in world space (tiles at real scale)."""
    from isaacsim.storage.native import get_assets_root_path

    try:
        root = get_assets_root_path()
    except RuntimeError as e:
        carb.log_warn(f"no Isaac asset server ({e}); floor keeps its SDF colour")
        return
    material = UsdShade.Material.Define(stage, "/World/Looks/floor")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/floor/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(f"{root}/NVIDIA/Materials/Base/Masonry/Concrete_Polished.mdl", "mdl")
    shader.SetSourceAssetSubIdentifier("Concrete_Polished", "mdl")
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(floor)).Bind(material)


# ---------------------------------------------------------------- camera and graph

def add_camera(stage):
    """USD camera on wrist_camera_optical_frame. USD cameras look down -Z with +Y up; the optical frame
    looks down +Z with +Y down, so the camera is the frame turned 180 deg about X."""
    frame = find_prim(stage, ROBOT_PATH, "wrist_camera_optical_frame")
    if frame is None:
        raise RuntimeError("wrist_camera_optical_frame not in the robot USD (merged fixed joints?)")
    camera = UsdGeom.Camera.Define(stage, frame.GetPath().AppendChild("isaac_camera"))
    UsdGeom.XformCommonAPI(camera).SetRotate((180, 0, 0))
    aperture = 20.955
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateVerticalApertureAttr(aperture * CAM_H / CAM_W)
    camera.CreateFocalLengthAttr(aperture / (2 * math.tan(CAM_HFOV / 2)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 10.0))
    return str(camera.GetPath())


def overview_recorder(stage, eye=(-0.9, -1.5, 1.9), target=(0.4, 0.15, 0.9), size=(1280, 720)):
    """Fixed camera over the cell (robot, shelf front, totes) with an RGB annotator on it."""
    import omni.replicator.core as rep

    eye, target = np.array(eye), np.array(target)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    m = np.eye(4)  # USD camera: looks down -Z, +Y up
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(right, forward), -forward, eye
    camera = UsdGeom.Camera.Define(stage, "/World/overview_camera")
    camera.CreateFocalLengthAttr(18.0)
    set_matrix(camera.GetPrim(), m)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(rep.create.render_product(str(camera.GetPath()), size))
    return rgb


def build_graph(camera, items, controllers):
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/ROS2Graph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("Tick", "omni.graph.action.OnPlaybackTick"),
                ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("Clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("ItemTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                ("Control", "isaacsim.ros2.control.ROS2ControlManager"),
                ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("Rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("Depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
            ],
            keys.CONNECT: [
                ("Tick.outputs:tick", "Clock.inputs:execIn"),
                ("SimTime.outputs:simulationTime", "Clock.inputs:timeStamp"),
                ("Tick.outputs:tick", "ItemTF.inputs:execIn"),
                ("SimTime.outputs:simulationTime", "ItemTF.inputs:timeStamp"),
                ("Tick.outputs:tick", "Control.inputs:execIn"),
                ("Tick.outputs:tick", "RenderProduct.inputs:execIn"),
                *[(f"RenderProduct.outputs:{o}", f"{n}.inputs:{i}")
                  for n in ("Rgb", "Depth", "Info")
                  for o, i in (("execOut", "execIn"), ("renderProductPath", "renderProductPath"))],
            ],
            keys.SET_VALUES: [
                ("ItemTF.inputs:targetPrims", [usdrt.Sdf.Path(p) for p in items]),
                ("Control.inputs:targetPrim", [usdrt.Sdf.Path(ROBOT_PATH)]),
                ("Control.inputs:controllerConfig", controllers),
                # robot_state_publisher publishes /robot_description from the xacro (same as Gazebo).
                ("Control.inputs:publishRobotDescription", False),
                ("RenderProduct.inputs:cameraPrim", [usdrt.Sdf.Path(camera)]),
                ("RenderProduct.inputs:width", CAM_W),
                ("RenderProduct.inputs:height", CAM_H),
                ("Rgb.inputs:type", "rgb"),
                ("Rgb.inputs:topicName", "/wrist_camera/color/image_raw"),
                ("Depth.inputs:type", "depth"),  # 32FC1, metres, like the Gazebo bridge
                ("Depth.inputs:topicName", "/wrist_camera/depth/image_raw"),
                ("Info.inputs:topicName", "/wrist_camera/camera_info"),
                *[(f"{n}.inputs:{k}", v) for n in ("Rgb", "Depth", "Info")
                  for k, v in (("frameId", "wrist_camera_optical_frame"), ("frameSkipCount", CAM_SKIP))],
            ],
        },
    )


def main():
    enable("isaacsim.ros2.core", "isaacsim.ros2.bridge", "isaacsim.ros2.control")
    simulation_app.update()
    import isaacsim.ros2.control.urdf_synth as urdf_synth

    # ponytail: patches a private Isaac 6.2 function; drop it once isaacsim.ros2.control fixes the pruning.
    urdf_synth._prune_to_control_tree = prune_to_control_tree
    world_file = args.world or share("ure5_gazebo", "worlds", "retail_store.sdf")
    controllers = args.controllers or share("ure5_isaac", "config", "controllers.yaml")
    robot = robot_usd()

    stage_utils.create_new_stage()
    stage_utils.set_stage_units(meters_per_unit=1.0)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    robot_prim = stage.DefinePrim(ROBOT_PATH, "Xform")
    robot_prim.GetReferences().AddReference(robot)
    # The importer puts physics in a variant set with no default selection (no physics at all).
    robot_prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    configure_robot(stage)
    items = build_world(stage, world_file)
    camera = add_camera(stage)
    recorder = overview_recorder(stage) if args.record else None
    simulation_app.update()
    build_graph(camera, items, controllers)

    SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
    app_utils.play()
    carb.log_warn(f"URE5 Isaac scene playing: robot {robot}, {len(items)} items")
    next_frame = 0
    while simulation_app.is_running():
        simulation_app.update()
        if recorder is not None and SimulationManager.get_simulation_time() >= next_frame / 30:
            from PIL import Image

            frame = recorder.get_data()
            if frame is not None and frame.size:
                os.makedirs(args.record, exist_ok=True)
                Image.fromarray(frame[..., :3]).save(os.path.join(args.record, f"{next_frame:06d}.jpg"), quality=90)
                next_frame += 1
    app_utils.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate a YOLO detection dataset of the shelf items from Gazebo, labelled automatically.

It starts a headless Gazebo server (in its own GZ_PARTITION, so it never clashes with a running
sim) on a copy of ure5_gazebo/worlds/retail_store.sdf with two changes:
  - every item gets a gz Label plugin, so a boundingbox_camera can report its 2D box
  - a free "camera rig" carries an RGB camera and a boundingbox_camera with the same intrinsics as
    the wrist camera (640x480, hfov 1.2), at the same pose, so boxes match image pixels exactly
The robot is not spawned. The rig is placed where the wrist camera is when the gripper is at a
pre-grasp/grasp pose in front of the shelf or at the `ready` pose.

Per scene it randomises which items are on the shelf, their board, position and yaw, the lights and
the camera pose, then saves one image plus its YOLO label file into train/val/test (70/20/10).

Needs a sourced workspace (for ure5_gazebo and GZ_SIM_RESOURCE_PATH):
  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  python3 src/ure5_perception/training/gen_dataset.py --scenes 1500   # writes training/dataset/
"""
import argparse
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# Own partition per run, so neither a running sim nor another generator run can answer our requests.
os.environ["GZ_PARTITION"] = f"ure5_datagen_{os.getpid()}"  # must be set before the gz Node is created
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V  # noqa: E402
from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.light_pb2 import Light  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.transport13 import Node  # noqa: E402

# Class order defines YOLO class ids (0..N-1). Gazebo label = class id + 1 (label 0 is background).
CLASSES = ["potted_meat_can", "cracker_box", "mustard_bottle", "coke_can", "coffee_jar", "lotion_bottle"]
# Yaw that turns the narrow side toward the robot (same as retail_store.sdf).
BASE_YAW = {"cracker_box": math.pi / 2}

WORLD = "retail_store"
BOARDS_Z = [0.686, 0.991, 1.295]      # top surface of the item boards (see retail_store.sdf header)
ITEM_X = (0.78, 0.92)                 # shelf front face is x = 0.75
ITEM_Y = (-0.36, 0.36)                # shelf inner width is about 0.90
MIN_GAP_Y = 0.13                      # centre spacing of items on one board
IMG_W, IMG_H, HFOV = 640, 480, 1.2    # match wrist_camera.xacro
CAM_OFFSET = (-0.21, 0.065)           # wrist camera relative to rg6_tcp (x back, z up) with gripper level
CAM_PITCH = -0.15                     # wrist camera looks 0.15 rad up (negative pitch = up)
MIN_BOX_PX = 20                      # drop slivers smaller than this (items cut off at the image edge)
SPLITS = [("train", 0.7), ("val", 0.2), ("test", 0.1)]

RIG = f"""
    <model name="datagen_camera">
      <static>true</static>
      <pose>0.4 0 0.8 0 0 0</pose>
      <link name="link">
        <sensor name="rgb" type="camera">
          <topic>/datagen/image</topic>
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <camera>
            <horizontal_fov>{HFOV}</horizontal_fov>
            <image><width>{IMG_W}</width><height>{IMG_H}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>3.0</far></clip>
            <noise><type>gaussian</type><mean>0</mean><stddev>0.005</stddev></noise>
          </camera>
        </sensor>
        <sensor name="boxes" type="boundingbox_camera">
          <topic>/datagen/boxes</topic>
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <box_type>2d</box_type>
          <camera>
            <horizontal_fov>{HFOV}</horizontal_fov>
            <image><width>{IMG_W}</width><height>{IMG_H}</height></image>
            <clip><near>0.1</near><far>3.0</far></clip>
          </camera>
        </sensor>
      </link>
    </model>
"""


def build_world() -> str:
    from ament_index_python.packages import get_package_share_directory
    src = Path(get_package_share_directory("ure5_gazebo"), "worlds", "retail_store.sdf").read_text()
    for cid, name in enumerate(CLASSES):
        label = (f"<uri>model://{name}</uri><name>{name}</name>"
                 f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                 f"<label>{cid + 1}</label></plugin>")
        src, n = re.subn(rf"<uri>model://{name}</uri>", label, src, count=1)
        if n != 1:
            sys.exit(f"item {name} not found in retail_store.sdf")
    return src.replace("</world>", RIG + "</world>")


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)  # w x y z


def add_pose(msg, name, xyz, rpy):
    p = msg.pose.add()
    p.name = name
    p.position.x, p.position.y, p.position.z = xyz
    q = quat(*rpy)
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = q


def sample_scene(rng):
    """Item poses (present items on boards, absent ones parked behind the camera) and a camera pose."""
    poses = Pose_V()
    present = rng.sample(CLASSES, rng.randint(3, len(CLASSES)))
    placed = {b: [] for b in range(len(BOARDS_Z))}
    for i, name in enumerate(CLASSES):
        if name not in present:
            add_pose(poses, name, (-10.0, 2.0 * i, 0.01), (0, 0, 0))
            continue
        for _ in range(50):
            board, y = rng.randrange(len(BOARDS_Z)), rng.uniform(*ITEM_Y)
            if all(abs(y - o) > MIN_GAP_Y for o in placed[board]):
                break
        placed[board].append(y)
        yaw = BASE_YAW.get(name, 0.0) + rng.uniform(-0.6, 0.6) + (math.pi if rng.random() < 0.2 else 0.0)
        add_pose(poses, name, (rng.uniform(*ITEM_X), y, BOARDS_Z[board] + 0.002), (0, 0, yaw))

    # Camera where the wrist camera is when the arm can look at the shelf: sample a gripper TCP pose
    # (pre-grasp/grasp at an item's height, or the `ready` pose), then add the fixed TCP->camera
    # offset. With the gripper level the camera is upright and looks CAM_PITCH up.
    if rng.random() < 0.15:
        tcp = (0.62, rng.uniform(-0.10, 0.10), 1.05)  # ready pose (pedestal 0.85 m)
    else:
        boards = [b for b, ys in placed.items() if ys] or [1]
        bz = BOARDS_Z[rng.choice(boards)]
        tcp = (rng.uniform(0.60, 0.70), rng.uniform(-0.30, 0.30), bz + rng.uniform(0.03, 0.10))
    yaw = rng.uniform(-0.2, 0.2)
    dx, dz = CAM_OFFSET
    cam_xyz = (tcp[0] + dx * math.cos(yaw), tcp[1] + dx * math.sin(yaw), tcp[2] + dz)
    cam_rpy = (rng.uniform(-0.05, 0.05), CAM_PITCH + rng.uniform(-0.08, 0.08), yaw)
    add_pose(poses, "datagen_camera", cam_xyz, cam_rpy)
    return poses


def set_lights(node, rng):
    sun = Light(name="sun", type=Light.DIRECTIONAL)
    sun.diffuse.r = sun.diffuse.g = sun.diffuse.b = rng.uniform(0.4, 1.0)
    sun.diffuse.a = 1.0
    sun.direction.x, sun.direction.y, sun.direction.z = rng.uniform(-0.8, 0.2), rng.uniform(-0.5, 0.5), -1.0
    sun.cast_shadows = True
    lamp = Light(name="ceiling_light", type=Light.POINT)
    lamp.diffuse.r = lamp.diffuse.g = lamp.diffuse.b = rng.uniform(0.3, 1.0)
    lamp.diffuse.a = 1.0
    lamp.pose.position.x, lamp.pose.position.y, lamp.pose.position.z = rng.uniform(0, 0.6), rng.uniform(-0.5, 0.5), 2.6
    for light in (sun, lamp):
        node.request(f"/world/{WORLD}/light_config", light, Light, Boolean, 1000)


class Sync:
    """Latest RGB image and boxes, matched by sim timestamp."""

    def __init__(self, node):
        self.lock = threading.Lock()
        self.images, self.boxes = {}, {}
        node.subscribe(Image, "/datagen/image", lambda m: self._put(self.images, m))
        node.subscribe(AnnotatedAxisAligned2DBox_V, "/datagen/boxes", lambda m: self._put(self.boxes, m))

    def _put(self, store, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self.lock:
            store[round(t, 4)] = msg
            for k in sorted(store)[:-20]:  # keep the last 20 only
                del store[k]

    def latest_time(self):
        with self.lock:
            return max(self.images, default=None)

    def pair_after(self, t_min, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                common = sorted(t for t in self.images if t in self.boxes and t >= t_min)
                if common:
                    return self.images[common[0]], self.boxes[common[0]]
            time.sleep(0.02)
        return None


def to_yolo(boxes_msg):
    lines = []
    for ab in boxes_msg.annotated_box:
        cid = ab.label - 1
        if not 0 <= cid < len(CLASSES):
            continue
        x0, y0 = max(ab.box.min_corner.x, 0), max(ab.box.min_corner.y, 0)
        x1, y1 = min(ab.box.max_corner.x, IMG_W - 1), min(ab.box.max_corner.y, IMG_H - 1)
        w, h = x1 - x0, y1 - y0
        if w < MIN_BOX_PX or h < MIN_BOX_PX:
            continue
        lines.append(f"{cid} {(x0 + w / 2) / IMG_W:.6f} {(y0 + h / 2) / IMG_H:.6f} {w / IMG_W:.6f} {h / IMG_H:.6f}")
    return lines


def write_data_yaml(out: Path):
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "dataset"),
                    help="output folder (default: dataset/ next to this script)")
    ap.add_argument("--scenes", type=int, default=1500, help="number of images (default: 1500)")
    ap.add_argument("--seed", type=int, default=0, help="random seed; use another seed for a fresh test set")
    ap.add_argument("--settle", type=float, default=0.3, help="sim seconds to wait after moving things")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    for split, _ in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    write_data_yaml(out)

    world = Path(tempfile.mkdtemp(prefix="ure5_datagen_")) / "datagen.sdf"
    world.write_text(build_world())
    server = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", str(world)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        node = Node()
        sync = Sync(node)
        print("waiting for Gazebo to start rendering...", flush=True)
        if sync.pair_after(0.0, timeout=120) is None:
            sys.exit("no camera images from Gazebo after 120 s")

        counts = {s: 0 for s, _ in SPLITS}
        start = time.time()
        for i in range(args.scenes):
            ok, _ = node.request(f"/world/{WORLD}/set_pose_vector", sample_scene(rng), Pose_V, Boolean, 2000)
            if not ok:
                print(f"scene {i}: set_pose_vector failed, skipping", flush=True)
                continue
            set_lights(node, rng)
            t_now = sync.latest_time() or 0.0
            pair = sync.pair_after(t_now + args.settle)
            if pair is None:
                print(f"scene {i}: no image, skipping", flush=True)
                continue
            img_msg, box_msg = pair
            img = np.frombuffer(img_msg.data, np.uint8).reshape(img_msg.height, img_msg.width, 3)
            split = rng.choices([s for s, _ in SPLITS], [w for _, w in SPLITS])[0]
            stem = f"{args.seed:02d}_{i:05d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(to_yolo(box_msg)) + "\n")
            counts[split] += 1
            if (i + 1) % 50 == 0:
                rate = (i + 1) / (time.time() - start)
                print(f"{i + 1}/{args.scenes} scenes ({rate:.1f}/s) {counts}", flush=True)
        print(f"done: {counts} -> {out.resolve()}")
    finally:
        # `gz sim` forks the real server as a child, so stop the whole process group.
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()

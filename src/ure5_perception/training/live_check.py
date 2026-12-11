#!/usr/bin/env python3
"""
Live check of the trained detector on the real wrist camera in the running sim.

Moves the arm to `ready` and to one look pose per item board (gripper level, rg6_tcp at
x LOOK_X, z = board top + LOOK_DZ), grabs a wrist camera frame at each, runs YOLO on it, prints
the detections, saves an annotated image per pose and publishes it on /perception/annotated_image
(view with: ros2 run rqt_image_view rqt_image_view /perception/annotated_image).

Run with the sim up WITHOUT the orchestrator (it would fight over the arm):
  ros2 launch ure5_bringup sim.launch.py orchestrator:=false detector:=none
  source ~/yolo_venv/bin/activate && source install/setup.bash
  python src/ure5_perception/training/live_check.py
"""
import argparse
import threading
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO
from ure5_orchestrator.motion import Motion

HERE = Path(__file__).resolve().parent
GRASP_Q = (0.5, -0.5, 0.5, -0.5)          # gripper level, approach +x, camera on top (xyzw)
BOARDS_Z = [0.686, 0.991, 1.295]
# Pre-grasp x; TCP 4 cm above the board puts the camera (6.5 cm higher, looking 0.15 rad up) low
# enough that items are seen whole, from the board surface to above the tallest item.
LOOK_X, LOOK_DZ = 0.67, 0.04
ANNOTATED_TOPIC = "/perception/annotated_image"  # detections drawn on the frame, one per pose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(HERE.parent / "models" / "items_yolo26n.pt"))
    ap.add_argument("--out", default=str(HERE / "live_check"), help="folder for annotated images")
    ap.add_argument("--conf", type=float, default=0.5, help="minimum detection confidence")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    rclpy.init()
    node = Node("live_check")
    latest = {}
    node.create_subscription(Image, "/wrist_camera/color/image_raw", lambda m: latest.update(img=m), 10)
    annotated_pub = node.create_publisher(Image, ANNOTATED_TOPIC, 1)
    # Re-send the latest annotated frame at 2 Hz, so a viewer opened at any time still shows it.
    node.create_timer(0.5, lambda: "annotated" in latest and annotated_pub.publish(latest["annotated"]))
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    motion = Motion(node)
    print("waiting for MoveIt and the arm controller...", flush=True)
    motion.wait_until_ready()

    poses = [("ready", None)] + [(f"board_{z:.3f}", (LOOK_X, 0.0, z + LOOK_DZ)) for z in BOARDS_Z]
    bridge = CvBridge()
    for name, xyz in poses:
        print(f"\n== {name}", flush=True)
        try:
            motion.to_ready() if xyz is None else motion.to_pose(xyz, GRASP_Q)
        except Exception as e:  # noqa: BLE001  report and carry on with the next pose
            print(f"   move failed: {e}")
            continue
        time.sleep(1.0)                       # let the arm settle, then take a fresh frame
        latest.pop("img", None)
        while "img" not in latest:
            time.sleep(0.05)
        img = bridge.imgmsg_to_cv2(latest["img"], "bgr8")
        res = model(img, conf=args.conf, verbose=False)[0]
        for b in res.boxes:
            x0, y0, x1, y1 = (int(v) for v in b.xyxy[0])
            print(f"   {res.names[int(b.cls)]:<16} conf {float(b.conf):.2f}  box ({x0},{y0})-({x1},{y1})")
        if not len(res.boxes):
            print("   no detections")
        annotated = res.plot()
        cv2.imwrite(str(out / f"{name}.png"), annotated)
        msg = bridge.cv2_to_imgmsg(annotated, "bgr8")
        msg.header = latest["img"].header
        latest["annotated"] = msg
        annotated_pub.publish(msg)
    print(f"\nannotated images in {out}")
    motion.to_ready()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

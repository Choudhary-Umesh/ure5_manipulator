"""YOLO item detector: serves /detect_items (ure5_interfaces/DetectItems) from the wrist RGB-D camera.

Per request, using frames taken after the request arrived (the arm is still at its look pose):
  1. YOLO (models/items_yolo26n.pt, trained on Gazebo renders, see training/) on the RGB image.
     Highest-confidence box per requested class. Boxes cut off at the left, right or top edge are
     ignored (wrong centre; the orchestrator tries another look pose). A box cut off only at the
     bottom (base hidden by the board or the fingertips) is kept: its top edge is still true, so
     the centre height is taken as top - known height / 2.
  2. Front-face depth = median valid depth in the middle of the box (edges mix in background).
  3. Box centre pixel + depth -> 3D point on the item's front face (camera intrinsics), then to
     the world frame with TF at the image time (looked up before inference).
  4. Orientation: items stand upright, so only yaw 0 or 90 deg is considered: whichever makes the
     product's known size match the measured front-face width (box width x depth / fx).
     Centre = front face + half the item's depth along +x (the approach / viewing direction).
  5. sizes[] = the product's known bounding box from its model.sdf (catalogue data, not measured).

Also publishes the last annotated frame on /perception/annotated_image.
Runs under the Python that has ultralytics (~/yolo_venv, see README); ure5_bringup does that
with detector:=yolo.
"""
import math
import os
import threading
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO
from ure5_interfaces.srv import DetectItems

EDGE_PX = 3          # boxes within this many pixels of the border count as cut off
CORE = 0.3           # fraction of the box (around its centre) used for the depth median


def model_size(model_name):
    """(x, y, z) of the product's collision primitive in its model.sdf (box, or cylinder 2r x 2r x l)."""
    for d in os.environ.get('GZ_SIM_RESOURCE_PATH', '').split(':'):
        path = os.path.join(d, model_name, 'model.sdf')
        if d and os.path.isfile(path):
            geom = ET.parse(path).getroot().find('model/link/collision/geometry')
            if geom is not None and geom.find('box') is not None:
                return tuple(float(v) for v in geom.find('box/size').text.split())
            if geom is not None and geom.find('cylinder') is not None:
                r, h = float(geom.findtext('cylinder/radius')), float(geom.findtext('cylinder/length'))
                return (2 * r, 2 * r, h)
    return None


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        default_model = os.path.join(get_package_share_directory('ure5_perception'), 'models', 'items_yolo26n.pt')
        self.declare_parameter('model', default_model)
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('frame', 'world')
        self.model = YOLO(self.get_parameter('model').value)
        # Warm up: the first CPU inference takes seconds longer than the rest.
        self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)
        self.conf = self.get_parameter('confidence').value
        self.frame = self.get_parameter('frame').value
        self.bridge = CvBridge()
        self.tf = Buffer(cache_time=Duration(seconds=30.0))
        TransformListener(self.tf, self)
        self.lock = threading.Condition()
        self.rgb = self.depth = self.info = None
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, '/wrist_camera/color/image_raw', lambda m: self._put('rgb', m), 2, callback_group=cb)
        self.create_subscription(Image, '/wrist_camera/depth/image_raw', lambda m: self._put('depth', m), 2, callback_group=cb)
        self.create_subscription(CameraInfo, '/wrist_camera/camera_info', lambda m: self._put('info', m), 2, callback_group=cb)
        self.annotated_pub = self.create_publisher(Image, '/perception/annotated_image', 1)
        self.create_service(DetectItems, '/detect_items', self.on_detect, callback_group=cb)
        self.sizes = {}
        self.get_logger().info(f'YOLO detector ready on /detect_items, classes {list(self.model.names.values())}')

    def _put(self, key, msg):
        with self.lock:
            setattr(self, key, msg)
            self.lock.notify_all()

    def _fresh_frames(self, after, timeout=5.0):
        """Latest RGB + depth both stamped at or after `after` (so taken once the arm had stopped)."""
        def ok():
            return (self.rgb is not None and self.depth is not None and self.info is not None
                    and Time.from_msg(self.rgb.header.stamp) >= after
                    and Time.from_msg(self.depth.header.stamp) >= after)
        with self.lock:
            if not self.lock.wait_for(ok, timeout):
                return None
            return self.rgb, self.depth, self.info

    def on_detect(self, req, res):
        frames = self._fresh_frames(self.get_clock().now())
        for _ in req.items:
            res.found.append(False)
            res.poses.append(PoseStamped())
            res.sizes.append(Vector3())
        if frames is None:
            self.get_logger().warn('no fresh camera frames, reporting nothing found')
            return res
        rgb_msg, depth_msg, info = frames
        # Camera pose at the image time, looked up before inference: a slow predict could otherwise
        # push the image time out of the TF cache.
        try:
            cam_to_world = self.tf.lookup_transform(self.frame, rgb_msg.header.frame_id,
                                                    Time.from_msg(rgb_msg.header.stamp), Duration(seconds=1.0))
        except Exception as e:  # noqa: BLE001  TF not available: report nothing found
            self.get_logger().warn(f'TF {rgb_msg.header.frame_id} -> {self.frame} failed ({e}), reporting nothing found')
            return res
        bgr = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')  # ultralytics expects OpenCV (BGR) order
        depth = self.bridge.imgmsg_to_cv2(depth_msg, '32FC1')
        h, w = depth.shape
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]

        result = self.model.predict(bgr, conf=self.conf, verbose=False)[0]
        best = {}  # class name -> (conf, (x0, y0, x1, y1))
        for xyxy, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            name = self.model.names[int(cls)]
            if conf > best.get(name, (0, None))[0]:
                best[name] = (conf, xyxy)

        notes = []
        for i, name in enumerate(req.items):
            if name not in best:
                notes.append(f'{name}=not seen')
                continue
            conf, (x0, y0, x1, y1) = best[name]
            if x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= w - 1 - EDGE_PX:
                notes.append(f'{name}=cut off at image edge')
                continue
            # Only the base cut off (bottom edge: the board or the fingertips hide it): left, right
            # and top edges are still true, so measure the item's top edge and use its known height.
            base_cut = y1 >= h - 1 - EDGE_PX
            u = (x0 + x1) / 2
            v = y0 + (y1 - y0) * 0.25 if base_cut else (y0 + y1) / 2   # depth sampled on visible face
            bw, bh = (x1 - x0) * CORE / 2, (y1 - y0) * CORE / 4 if base_cut else (y1 - y0) * CORE / 2
            core = depth[int(v - bh):int(v + bh) + 1, int(u - bw):int(u + bw) + 1]
            core = core[np.isfinite(core) & (core > 0.05)]
            if core.size < 5:
                notes.append(f'{name}=no depth')
                continue
            d = float(np.median(core))
            front = PointStamped()
            front.header = rgb_msg.header
            v_ref = y0 if base_cut else (y0 + y1) / 2    # top edge, or box centre
            front.point.x, front.point.y, front.point.z = (u - cx) * d / fx, (v_ref - cy) * d / fy, d
            front_w = do_transform_point(front, cam_to_world).point
            if name not in self.sizes:
                self.sizes[name] = model_size(name)
            size = self.sizes[name]
            if size is None:
                notes.append(f'{name}=unknown size')
                continue
            face_w = (x1 - x0) * d / fx                                 # measured front-face width
            # Only trust the width for clearly non-square items (>2 cm difference, e.g. cracker_box);
            # near-square ones (coke_can, coffee_jar) could flip on noise, so keep them at 0 deg.
            rotated = abs(size[0] - size[1]) > 0.02 and abs(face_w - size[0]) < abs(face_w - size[1])
            yaw = math.pi / 2 if rotated else 0.0
            depth_x = size[0] if yaw == 0.0 else size[1]               # item extent along +x
            ps = PoseStamped()
            ps.header.frame_id = self.frame
            ps.header.stamp = rgb_msg.header.stamp
            ps.pose.position.x = front_w.x + depth_x / 2
            ps.pose.position.y = front_w.y
            ps.pose.position.z = front_w.z - size[2] / 2 if base_cut else front_w.z
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            res.found[i], res.poses[i] = True, ps
            res.sizes[i] = Vector3(x=size[0], y=size[1], z=size[2])
            p = ps.pose.position
            notes.append(f'{name}=({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) conf {conf:.2f} yaw {math.degrees(yaw):.0f}'
                         + (' (base cut off, z from top edge)' if base_cut else ''))

        out = self.bridge.cv2_to_imgmsg(result.plot(), 'bgr8')  # plot() draws on the BGR input
        out.header = rgb_msg.header
        self.annotated_pub.publish(out)
        self.get_logger().info('detect ' + ', '.join(notes))
        return res


def main():
    rclpy.init()
    executor = MultiThreadedExecutor()
    executor.add_node(YoloDetector())
    executor.spin()


if __name__ == '__main__':
    main()

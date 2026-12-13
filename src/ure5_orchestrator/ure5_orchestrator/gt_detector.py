"""Ground-truth stand-in for the item detector: serves /detect_items from Gazebo's true model poses.

Lets the orchestrator be built and tested before the trained YOLO detector exists, and gives the
reference poses for measuring that detector's accuracy. Same interface as the real detector
(ure5_interfaces/srv/DetectItems), so swapping it out is a launch-file change.

pose_source 'gazebo' (default) reads Gazebo's /world/retail_store/pose/info directly with the
gz-transport Python bindings (ros_gz_bridge's Pose_V -> TFMessage conversion drops the model names).
It must run in the same GZ_PARTITION as the simulation. pose_source 'tf' looks up world -> <item> on
/tf instead (Isaac Sim publishes the item frames, ure5_isaac). Item sizes come from each model.sdf
collision primitive (models have their origin at the bottom centre, so the centre is half the height above it).
"""
import os
import types
import xml.etree.ElementTree as ET

import rclpy
from geometry_msgs.msg import PoseStamped, Vector3
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from ure5_interfaces.srv import DetectItems


def model_size(model_name):
    """(x, y, z) of the item's collision primitive (box, or cylinder as 2r x 2r x length), or None."""
    for d in os.environ.get('GZ_SIM_RESOURCE_PATH', '').split(':'):
        path = os.path.join(d, model_name, 'model.sdf')
        if d and os.path.isfile(path):
            geom = ET.parse(path).getroot().find('model/link/collision/geometry')
            if geom is None:
                return None
            if geom.find('box') is not None:
                return tuple(float(v) for v in geom.find('box/size').text.split())
            if geom.find('cylinder') is not None:
                r, h = float(geom.findtext('cylinder/radius')), float(geom.findtext('cylinder/length'))
                return (2 * r, 2 * r, h)
    return None


class GroundTruthDetector(Node):
    def __init__(self):
        super().__init__('gt_detector')
        self.poses = {}
        self.sizes = {}
        self.declare_parameter('world', 'retail_store')
        self.declare_parameter('pose_source', 'gazebo')
        if self.get_parameter('pose_source').value == 'tf':
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        else:
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode
            self.tf_buffer = None
            self.gz = GzNode()  # keep a reference, or the subscription is dropped
            topic = f"/world/{self.get_parameter('world').value}/pose/info"
            if not self.gz.subscribe(Pose_V, topic, self.on_poses):
                raise RuntimeError(f'cannot subscribe to gz topic {topic}')
        self.create_service(DetectItems, '/detect_items', self.on_detect)
        self.get_logger().info('ground-truth detector ready on /detect_items')

    def on_poses(self, msg):  # gz-transport thread; dict assignment is atomic
        for p in msg.pose:
            self.poses[p.name] = p

    def pose(self, name):
        """Item origin pose in world (an object with .position and .orientation), or None."""
        if self.tf_buffer is None:
            return self.poses.get(name)
        try:
            tf = self.tf_buffer.lookup_transform('world', name, Time()).transform
        except Exception:
            return None
        return types.SimpleNamespace(position=tf.translation, orientation=tf.rotation)

    def on_detect(self, req, res):
        for name in req.items:
            if name not in self.sizes:
                self.sizes[name] = model_size(name)
            t, size = self.pose(name), self.sizes[name]
            ps = PoseStamped()
            ps.header.frame_id = 'world'
            ps.header.stamp = self.get_clock().now().to_msg()
            found = t is not None and size is not None
            if found:
                ps.pose.position.x = t.position.x
                ps.pose.position.y = t.position.y
                ps.pose.position.z = t.position.z + size[2] / 2
                o = t.orientation
                ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = o.x, o.y, o.z, o.w
            res.found.append(found)
            res.poses.append(ps)
            res.sizes.append(Vector3(x=size[0], y=size[1], z=size[2]) if found else Vector3())
        self.get_logger().info('detect ' + ', '.join(
            f'{n}={"(%.3f, %.3f, %.3f)" % (p.pose.position.x, p.pose.position.y, p.pose.position.z) if f else "NOT FOUND"}'
            for n, f, p in zip(req.items, res.found, res.poses)))
        return res


def main():
    rclpy.init()
    rclpy.spin(GroundTruthDetector())


if __name__ == '__main__':
    main()

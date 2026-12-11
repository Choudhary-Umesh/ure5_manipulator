#!/usr/bin/env python3
"""Load the static obstacles of a Gazebo world into the MoveIt planning scene, then exit.

Reads the world SDF given as the first argument. For every model or <include> that is static (the
<include>'s own <static> wins over the model's), or whose name is listed with --include a,b, it adds that model's box and plane collisions as MoveIt collision objects in the "world" frame.
So the shelf geometry has one source of truth, the Gazebo model. Items are dynamic and are
left out (perception finds them).
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive


def pose_matrix(text):
    x, y, z, r, p, yw = [float(v) for v in (text or '0 0 0 0 0 0').split()]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(yw), np.sin(yw)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = [x, y, z]
    return m


def to_pose(m):
    q = np.empty(4)  # rotation matrix to quaternion (x, y, z, w)
    t = np.trace(m[:3, :3])
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q[:] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m[:3, :3])))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q[i] = s / 4
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    p = Pose()
    p.position.x, p.position.y, p.position.z = m[:3, 3]
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


def find_model(uri):
    name = uri.replace('model://', '')
    for d in os.environ.get('GZ_SIM_RESOURCE_PATH', '').split(':'):
        if d and os.path.isfile(os.path.join(d, name, 'model.sdf')):
            return os.path.join(d, name, 'model.sdf')
    return None


def collision_objects(world_file, frame='world', include=()):
    objects = []
    world = ET.parse(world_file).getroot().find('world')
    def is_static(*elems):   # an <include>'s own <static> overrides the model's
        flags = [e.findtext('static') for e in elems if e.findtext('static') is not None]
        return bool(flags) and flags[0].strip() in ('true', '1')

    sources = [(m, np.eye(4), m.get('name'), is_static(m)) for m in world.findall('model')]
    for inc in world.findall('include'):
        path = find_model(inc.findtext('uri'))
        if path:
            model = ET.parse(path).getroot().find('model')
            sources.append((model, pose_matrix(inc.findtext('pose')), inc.findtext('name') or model.get('name'),
                            is_static(inc, model)))
    for model, inc_pose, name, static in sources:
        if not static and name not in include:
            continue
        obj = CollisionObject(id=name, operation=CollisionObject.ADD)
        obj.header.frame_id = frame
        model_pose = inc_pose @ pose_matrix(model.findtext('pose'))
        for link in model.findall('link'):
            link_pose = model_pose @ pose_matrix(link.findtext('pose'))
            for col in link.findall('collision'):
                geom = col.find('geometry')
                pose = link_pose @ pose_matrix(col.findtext('pose'))
                if geom.find('box') is not None:
                    dims = [float(v) for v in geom.find('box').findtext('size').split()]
                elif geom.find('plane') is not None:  # ground plane as a thin slab just below z=0
                    sx, sy = [float(v) for v in (geom.find('plane').findtext('size') or '20 20').split()]
                    dims = [sx, sy, 0.02]
                    pose = pose @ pose_matrix('0 0 -0.011 0 0 0')
                else:
                    continue  # meshes, cylinders etc. are not needed for the current world
                obj.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=dims))
                obj.primitive_poses.append(to_pose(pose))
        if obj.primitives:
            objects.append(obj)
    return objects


def main():
    rclpy.init()
    node = Node('shelf_scene')
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    include = args[args.index('--include') + 1].split(',') if '--include' in args else []
    world_file = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or args[i - 1] != '--include')][0]
    objects = collision_objects(world_file, include=include)
    client = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    while not client.wait_for_service(timeout_sec=2.0):
        node.get_logger().info('waiting for move_group /apply_planning_scene')
    req = ApplyPlanningScene.Request(scene=PlanningScene(is_diff=True))
    req.scene.world.collision_objects = objects
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future)
    ok = future.result() is not None and future.result().success
    summary = ', '.join(f'{o.id} ({len(o.primitives)} boxes)' for o in objects)
    node.get_logger().info(('added ' if ok else 'FAILED to add ') + summary)
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

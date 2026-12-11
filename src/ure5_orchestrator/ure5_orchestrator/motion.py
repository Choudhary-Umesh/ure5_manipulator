"""Blocking MoveIt helpers for the orchestrator, built on move_group's MoveGroup action and /compute_ik.

Call these from a worker thread while a (multi-threaded) executor spins the node.
Pattern that plans reliably here: compute IK seeded with the current joints, then
plan OMPL to that JOINT goal. Use Pilz LIN for the straight moves into and out of the shelf.
"""
import threading

from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint, OrientationConstraint,
                             PositionConstraint)
from moveit_msgs.srv import GetPositionIK
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

GROUP = 'ur_manipulator'
TIP = 'rg6_tcp'
FRAME = 'world'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
READY = dict(zip(JOINTS, [-0.52, -1.676, 2.491, -0.815, 1.05, 3.142]))  # SRDF group_state "ready"


class MotionError(RuntimeError):
    pass


def _wait(future, timeout):
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise MotionError('timed out waiting for MoveIt')
    return future.result()


class Motion:
    def __init__(self, node, velocity_scaling=0.3):
        self.node = node
        self.scaling = velocity_scaling
        self.move = ActionClient(node, MoveGroup, '/move_action')
        self.ik_client = node.create_client(GetPositionIK, '/compute_ik')
        self.joints = {}
        node.create_subscription(JointState, '/joint_states',
                                 lambda m: self.joints.update(zip(m.name, m.position)), 10)

    def wait_until_ready(self, timeout=120.0):
        """Block until move_group, IK and the arm controller are up and joint states arrive."""
        from control_msgs.action import FollowJointTrajectory
        ctrl = ActionClient(self.node, FollowJointTrajectory,
                            '/scaled_joint_trajectory_controller/follow_joint_trajectory')
        for what, ok in (('move_group', lambda: self.move.wait_for_server(timeout_sec=timeout)),
                         ('compute_ik', lambda: self.ik_client.wait_for_service(timeout_sec=timeout)),
                         ('arm controller', lambda: ctrl.wait_for_server(timeout_sec=timeout))):
            if not ok():
                raise MotionError(f'{what} not available after {timeout:.0f} s')
        ctrl.destroy()

    # --- goals -------------------------------------------------------------------------------
    def _execute(self, request_fill, pipeline='ompl', planner='', timeout=90.0):
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = GROUP
        r.pipeline_id, r.planner_id = pipeline, planner
        r.num_planning_attempts = 3
        r.allowed_planning_time = 5.0
        r.max_velocity_scaling_factor = self.scaling
        r.max_acceleration_scaling_factor = self.scaling
        request_fill(r)
        goal.planning_options.plan_only = False
        handle = _wait(self.move.send_goal_async(goal), 10.0)
        if not handle.accepted:
            raise MotionError('move_group rejected the goal')
        code = _wait(handle.get_result_async(), timeout).result.error_code.val
        if code != 1:
            raise MotionError(f'MoveIt error code {code}')

    def to_joints(self, target, retries=2):
        """Plan (OMPL) and execute to a joint configuration {name: position}.
        OMPL is randomised: a 5 s search sometimes misses a path that the next one finds, so
        planning-only failures (FAILURE, PLANNING_FAILED, INVALID_MOTION_PLAN) are retried."""
        def fill(r):
            r.goal_constraints = [Constraints(joint_constraints=[
                JointConstraint(joint_name=k, position=v, tolerance_above=0.005,
                                tolerance_below=0.005, weight=1.0) for k, v in target.items()])]
        for attempt in range(retries + 1):
            try:
                return self._execute(fill)
            except MotionError as e:
                if attempt == retries or not any(f'code {c}' in str(e) for c in (99999, -1, -2)):
                    raise
                self.node.get_logger().info(f'planning failed ({e}), retrying')

    def to_ready(self):
        self.to_joints(READY)

    def ik(self, xyz, quat, seed=None):
        """Collision-aware IK for rg6_tcp, seeded with `seed` (default: current joints). None if no solution."""
        req = GetPositionIK.Request()
        q = req.ik_request
        q.group_name, q.ik_link_name, q.avoid_collisions = GROUP, TIP, True
        q.timeout.sec = 1
        seed = seed or {k: self.joints.get(k, READY[k]) for k in JOINTS}
        q.robot_state.joint_state.name = list(seed)
        q.robot_state.joint_state.position = list(seed.values())
        q.pose_stamped = _pose(xyz, quat)
        res = _wait(self.ik_client.call_async(req), 10.0)
        if res.error_code.val != 1:
            return None
        sol = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        return {k: sol[k] for k in JOINTS}

    def to_pose(self, xyz, quat):
        """IK, then a joint-space OMPL move (robust, see module doc). Tries the IK solution nearest
        the current joints first, then the one nearest `ready` (a different wrist configuration
        that is often easier to reach)."""
        errors = []
        for seed_name, seed in (('current', None), ('ready', READY)):
            target = self.ik(xyz, quat, seed)
            if target is None:
                errors.append(f'{seed_name}: no collision-free IK')
                continue
            try:
                self.to_joints(target)
                return
            except MotionError as e:
                errors.append(f'{seed_name}: {e}')
        raise MotionError(f'cannot reach {tuple(round(v, 3) for v in xyz)} ({"; ".join(errors)})')

    def lin(self, xyz, quat):
        """Straight-line (Pilz LIN) move of rg6_tcp to a pose."""
        def fill(r):
            pc = PositionConstraint(link_name=TIP, weight=1.0)
            pc.header.frame_id = FRAME
            p = Pose()
            p.position.x, p.position.y, p.position.z = xyz
            p.orientation.w = 1.0
            pc.constraint_region = BoundingVolume(
                primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.002])],
                primitive_poses=[p])
            oc = OrientationConstraint(link_name=TIP, weight=1.0)
            oc.header.frame_id = FRAME
            oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = quat
            oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = 0.01
            r.goal_constraints = [Constraints(position_constraints=[pc], orientation_constraints=[oc])]
        self._execute(fill, pipeline='pilz_industrial_motion_planner', planner='LIN')


def _pose(xyz, quat):
    ps = PoseStamped()
    ps.header.frame_id = FRAME
    ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = xyz
    ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = quat
    return ps

"""RG6 gripper node: /gripper/grip (std_srvs/SetBool), true = close, false = open.

Drives the six RG6 finger joints through gripper_controller (position_controllers/
JointGroupPositionController, ure5_bringup/config/controllers.yaml). The real RG6 is one closed
parallel linkage with one motor. Gazebo's DART engine has no mimic joints, so this node closes the
linkage itself. At 100 Hz it sends both outer links (l_out, r_out mirrored) one shared setpoint that
ramps toward the target but never runs more than LEAD ahead of the fingers' measured mean, so both
fingers close at the same rate and centre the item; the tips and inner links follow their own side's
MEASURED outer angle (upstream mimic multipliers), so the pads stay parallel when an item stops them.
(Making r_out follow the measured l_out instead left it up to 0.55 rad behind: the left finger reached
the item alone and shoved it 3-6 cm sideways, out of the grasp.)

Each call blocks until the outer links stop moving, then reports:
  close  success if the fingers stopped short of fully closed (an item is between them);
         failure "nothing grasped" if they closed all the way, or "did not close" if they never moved
  open   success once the fingers are open

Interfaces
  srv  /gripper/grip                   std_srvs/SetBool
  pub  /gripper_controller/commands    std_msgs/Float64MultiArray (joint order of controllers.yaml)
  sub  /joint_states                   sensor_msgs/JointState
"""
import time

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool

# rg6_l_out_joint angle (rad). Pad gap from the URDF meshes, 0.4 = 136 mm, 0 = 93 mm, -0.55 = about
# 10 mm (the pads touch near -0.58). The narrowest item is 56 mm (about -0.25).
OPEN, CLOSED = 0.4, -0.55
GRASP_MARGIN = 0.05           # rad short of CLOSED that still counts as "stopped on an item"
STILL_VEL, STILL_TIME, START_TIME, TIMEOUT = 0.02, 0.3, 2.0, 8.0   # rad/s, s, s, s (wall time)
RATE, LEAD = 1.5, 0.1         # setpoint ramp (rad/s, wall) and max lead over the fingers' measured mean (rad)
JOINTS = ['rg6_l_out_joint', 'rg6_r_out_joint', 'rg6_l_tip_joint',
          'rg6_r_tip_joint', 'rg6_l_inner_joint', 'rg6_r_inner_joint']   # controllers.yaml order


class Gripper(Node):
    def __init__(self):
        super().__init__('gripper')
        self.target = OPEN
        self.setpoint = None          # shared outer-link setpoint, l_out convention
        self.last = time.monotonic()
        self.pos, self.vel = {}, {}
        self.cmd = self.create_publisher(Float64MultiArray, '/gripper_controller/commands', 10)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.create_timer(0.01, self.send, callback_group=MutuallyExclusiveCallbackGroup())
        # Own callback group, so /joint_states and the timer keep running while a call waits.
        self.create_service(SetBool, '/gripper/grip', self.on_grip,
                            callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info('gripper ready on /gripper/grip')

    def on_joints(self, msg):
        for i, name in enumerate(msg.name):
            if name in JOINTS:
                self.pos[name] = msg.position[i]
                self.vel[name] = msg.velocity[i] if msg.velocity else 0.0

    def closing(self):
        """Both fingers' mean angle in the l_out convention (r_out mirrors l_out)."""
        return (self.pos['rg6_l_out_joint'] - self.pos['rg6_r_out_joint']) / 2

    def send(self):
        """Outer links to the ramped setpoint s (l_out s, r_out -s); tips and inner links to their own
        side's measured outer angle (l_tip ql, l_inner -ql, r_tip and r_inner qr)."""
        if 'rg6_l_out_joint' not in self.pos or 'rg6_r_out_joint' not in self.pos:
            return
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.1), now
        m = self.closing()
        s = m if self.setpoint is None else self.setpoint
        s += max(-RATE * dt, min(RATE * dt, self.target - s))
        self.setpoint = s = max(m - LEAD, min(m + LEAD, s))
        ql, qr = self.pos['rg6_l_out_joint'], self.pos['rg6_r_out_joint']
        self.cmd.publish(Float64MultiArray(data=[s, -s, ql, qr, -ql, qr]))

    def wait_still(self):
        """Wait for the fingers to start moving (up to START_TIME; the sim can run slower than wall
        time), then until they have been still for STILL_TIME. False on timeout."""
        start = still_since = time.monotonic()
        p0 = self.pos[JOINTS[0]]
        started = abs(p0 - self.target) < 0.02   # already there, nothing to wait for
        while time.monotonic() - start < TIMEOUT:
            time.sleep(0.05)
            now = time.monotonic()
            started = started or abs(self.pos[JOINTS[0]] - p0) > 0.02 or now - start > START_TIME
            moving = abs(self.vel.get(JOINTS[0], 1.0)) > STILL_VEL
            # Still only counts once the setpoint is done: at the target, or held LEAD past the fingers
            # (an item stops them). A stalled ramp (sim or node hiccup) is not "stopped on an item".
            s = self.setpoint
            done = s is not None and (abs(s - self.target) < 1e-3 or abs(s - self.closing()) > LEAD - 0.01)
            if moving or not started or not done:
                still_since = now
            elif now - still_since >= STILL_TIME:
                return True
        return False

    def on_grip(self, req, res):
        if 'rg6_l_out_joint' not in self.pos or 'rg6_r_out_joint' not in self.pos:
            res.success, res.message = False, 'no finger joints in /joint_states (gripper_controller running?)'
            return res
        self.target = CLOSED if req.data else OPEN
        still = self.wait_still()
        pos = self.closing()
        if req.data:
            if pos > OPEN - GRASP_MARGIN:   # never left open: controller down, or something blocking
                res.success, res.message = False, f'fingers did not close, at {pos:.3f} rad'
            else:
                res.success = pos > CLOSED + GRASP_MARGIN
                res.message = (f'holding, fingers stopped at {pos:.3f} rad' if res.success
                               else f'nothing grasped, fingers closed to {pos:.3f} rad')
        else:
            res.success = abs(pos - OPEN) < GRASP_MARGIN
            res.message = f'open at {pos:.3f} rad' if res.success else f'did not open, at {pos:.3f} rad'
        if not still:
            res.message += f' (still moving after {TIMEOUT:.0f} s)'
        self.get_logger().info(f'{"close" if req.data else "open"}: {res.message}')
        return res


def main():
    rclpy.init()
    executor = MultiThreadedExecutor()
    executor.add_node(Gripper())
    executor.spin()


if __name__ == '__main__':
    main()

"""Order orchestrator: a py_trees behavior tree that picks the ordered items and places them in a tote.

Interfaces
  sub  /order          ure5_interfaces/Order        items to pick, in order; destination tote
  pub  /order_status   ure5_interfaces/OrderStatus  progress events
  cli  /detect_items   ure5_interfaces/DetectItems  perception (YOLO detector or gt_detector)
  cli  /gripper/grip   std_srvs/SetBool             true = close, false = open (optional until the
                                                    gripper is actuated; skipped if not available)
  MoveIt               via ure5_orchestrator.motion (move_group action, /compute_ik)

Tree, built per order (all Sequences/Selectors with memory, so finished steps are not re-run):

  order (Sequence)
  ├── scan                                         visit LOOK_POSES, detect all ordered items not yet
  │                                                found, stop once all are found; never fails
  ├── item <name> (Selector)                       one per ordered item
  │   ├── pick and place <name> (Sequence)
  │   │   locate (scanned pose; fails fast if not found) -> ready -> pre-grasp
  │   │   -> refine (re-detect from pre-grasp; optional, keeps the scanned pose if not seen)
  │   │   -> approach (LIN) -> grasp -> retreat (LIN) -> carry (via ready) -> above tote -> release -> ready
  │   └── recover <name>                           report ITEM_FAILED, open gripper, back out of the
  │                                                shelf (LIN) if it failed in there, go to ready
  │                                                (retried once); never fails
  └── order done                                   ORDER_DONE, listing the failed items

The shelf is scanned once per order: picking an item doesn't move the others, so the scanned poses stay
valid. Each new order rescans. A failed item does not stop the order: its Selector falls back to
recovery and the next item runs.
Each step runs its (blocking) MoveIt or service call in a worker thread and reports RUNNING until it
finishes, so the tree keeps ticking.
"""
import math
import threading
import time
from collections import deque

import py_trees
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import SetBool
from ure5_interfaces.msg import Order, OrderStatus
from ure5_interfaces.srv import DetectItems

from ure5_orchestrator.motion import READY, Motion, MotionError, _wait

GRASP_Q = (0.5, -0.5, 0.5, -0.5)   # rg6_tcp: approach +x (into the shelf), gripper level, camera on top
PRE_GRASP_BACKOFF = 0.15           # m in front of the grasp point (-x)
FINGER_REACH = 0.04                # m behind the TCP the finger pads reach before the gripper body;
                                   # deeper items are gripped this far in from their front face
# Place points: rg6_tcp 10 cm above the tote rim (ure5_gazebo/README.md). Items are spread along x.
TOTES = {'tote_1': (0.351, 0.48, 0.971), 'tote_2': (-0.151, 0.48, 0.971)}
SLOT_OFFSETS_X = (-0.1, 0.0, 0.1)
# Shelf scan for detection. The wrist camera (above the gripper, 0.15 rad up) sees one board at a
# time and about +-0.28 m sideways, so it can't see the whole shelf from `ready` (the 0.686 board is
# out of view). Look poses: rg6_tcp at the pre-grasp x, 4 cm above each board top, gripper level,
# at two y offsets so the views overlap and cover the shelf's +-0.36 m. Visited in order, once per
# order, until every ordered item is found. TCP 4 cm above the board puts whole items in frame.
BOARDS_Z = (0.991, 1.295, 0.686)   # middle board first: it is nearest the `ready` pose
LOOK_X, LOOK_DZ, LOOK_YS = 0.67, 0.04, (0.15, -0.15)
LOOK_POSES = [(LOOK_X, y, z + LOOK_DZ) for z in BOARDS_Z for y in LOOK_YS]


class Step(py_trees.behaviour.Behaviour):
    """Runs fn() in a worker thread. SUCCESS if it returns without raising, FAILURE otherwise."""

    def __init__(self, name, fn, logger):
        super().__init__(name)
        self.fn, self.logger = fn, logger
        self.thread, self.error = None, None

    def initialise(self):
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.fn()
        except Exception as e:  # noqa: BLE001  any failure fails the step; the reason is reported
            self.error = e

    def update(self):
        if self.thread.is_alive():
            return py_trees.common.Status.RUNNING
        if self.error is not None:
            self.logger.warn(f'{self.name} failed: {self.error}')
            self.feedback_message = str(self.error)
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS


class Orchestrator(Node):
    def __init__(self):
        super().__init__('orchestrator')
        self.declare_parameter('default_tote', 'tote_1')
        self.declare_parameter('velocity_scaling', 0.3)
        self.declare_parameter('refine_at_pregrasp', True)   # re-detect each item from its pre-grasp pose
        self.motion = Motion(self, self.get_parameter('velocity_scaling').value)
        self.detect_client = self.create_client(DetectItems, '/detect_items')
        self.grip_client = self.create_client(SetBool, '/gripper/grip')
        self.status_pub = self.create_publisher(OrderStatus, '/order_status', 10)
        self.orders = deque()
        self.tree = None
        self.ready = False
        self.create_subscription(Order, '/order', self.on_order, 10)
        threading.Thread(target=self._startup, daemon=True).start()
        self.create_timer(0.1, self.tick)

    # --- plumbing ---------------------------------------------------------------------------
    def _startup(self):
        """Wait for MoveIt and the controller, then move to ready. Retries until it works, so a
        slow-starting simulation never leaves an orchestrator that accepts orders but never runs them."""
        while rclpy.ok():
            try:
                self.get_logger().info('waiting for MoveIt, IK and the arm controller...')
                self.motion.wait_until_ready()
                self.motion.to_ready()
                break
            except MotionError as e:
                self.get_logger().warn(f'startup: {e}; retrying in 5 s')
                time.sleep(5.0)
        self.ready = True
        self.get_logger().info('at ready pose, waiting for orders on /order')

    def status(self, order, item, state, message=''):
        self.status_pub.publish(OrderStatus(order_id=order.order_id, item=item, state=state, message=message))
        self.get_logger().info(f'[{order.order_id or "-"}] {item or "order"}: {state} {message}'.rstrip())

    def on_order(self, msg):
        tote = msg.tote or self.get_parameter('default_tote').value
        if tote not in TOTES:
            self.status(msg, '', 'ORDER_DONE', f'rejected: unknown tote {tote!r}, known {sorted(TOTES)}')
            return
        if not msg.items:
            self.status(msg, '', 'ORDER_DONE', 'rejected: no items')
            return
        msg.tote = tote
        self.orders.append(msg)
        self.status(msg, '', 'ACCEPTED', f'{list(msg.items)} -> {tote} ({len(self.orders)} in queue)')

    def tick(self):
        if not self.ready:
            return
        if self.tree is None:
            if not self.orders:
                return
            self.order = self.orders.popleft()
            self.tree = py_trees.trees.BehaviourTree(self.build_tree(self.order))
        self.tree.tick()
        if self.tree.root.status == py_trees.common.Status.FAILURE:   # only on an unexpected error
            tip = self.tree.root.tip()
            self.status(self.order, '', 'ORDER_DONE', f'aborted at {tip.name}: {tip.feedback_message}')
        if self.tree.root.status in (py_trees.common.Status.SUCCESS, py_trees.common.Status.FAILURE):
            self.tree = None

    # --- behaviours ---------------------------------------------------------------------------
    def build_tree(self, order):
        root = py_trees.composites.Sequence(f'order {order.order_id}', memory=True)
        found = {}                          # item -> (Pose, size): filled once by scan, read by every item
        failures = []                       # items that went to recover, reported in ORDER_DONE
        root.add_child(Step('scan', lambda: self.scan(order, found), self.get_logger()))
        refine = self.get_parameter('refine_at_pregrasp').value
        for i, item in enumerate(order.items):
            target = {}                     # grasp point, filled by locate (and refine), read by the motion steps
            place = TOTES[order.tote]
            place = (place[0] + SLOT_OFFSETS_X[i % len(SLOT_OFFSETS_X)], place[1], place[2])
            steps = [
                ('locate', lambda it=item, t=target: self.locate(order, it, found, t)),
                ('ready', self.motion.to_ready),
                ('pre-grasp', lambda t=target: self.motion.to_pose(self.offset(t, -PRE_GRASP_BACKOFF), GRASP_Q)),
                *([('refine', lambda it=item, t=target: self.refine(order, it, t))] if refine else []),
                ('approach', lambda t=target: self.motion.lin(self.offset(t, 0.0), GRASP_Q)),
                ('grasp', lambda it=item: self.grip(order, it, True)),
                ('retreat', lambda t=target: self.motion.lin(self.offset(t, -PRE_GRASP_BACKOFF), GRASP_Q)),
                ('carry', self.motion.to_ready),
                ('above tote', lambda it=item, p=place: self.to_tote(order, it, p)),
                ('release', lambda it=item: self.grip(order, it, False)),
                ('ready', self.motion.to_ready),
                ('done', lambda it=item: self.status(order, it, 'ITEM_DONE')),
            ]
            seq = py_trees.composites.Sequence(f'pick and place {item}', memory=True,
                                               children=[Step(f'{item}: {n}', f, self.get_logger()) for n, f in steps])
            recover = Step(f'{item}: recover', lambda it=item, s=seq, t=target: self.recover(order, it, s, t, failures),
                           self.get_logger())
            root.add_child(py_trees.composites.Selector(f'item {item}', memory=True, children=[seq, recover]))
        root.add_child(Step('order done', lambda: self.status(
            order, '', 'ORDER_DONE', f'failed {failures}' if failures else 'all items delivered'), self.get_logger()))
        return root

    @staticmethod
    def offset(target, dx):
        x, y, z = target['xyz']
        return (x + dx, y, z)

    def detect(self, items):
        """One /detect_items call: {item: (Pose, size)} for the items found in the current camera view."""
        res = _wait(self.detect_client.call_async(DetectItems.Request(items=list(items))), 30.0)
        return {it: (ps.pose, size) for it, ok, ps, size in zip(items, res.found, res.poses, res.sizes) if ok}

    def scan(self, order, found):
        """Visit LOOK_POSES once, asking for every ordered item not found yet; stop when all are found.
        Never fails: items it doesn't find fail on their own in `locate`, and the rest of the order runs."""
        wanted = list(dict.fromkeys(order.items))
        if not self.detect_client.wait_for_service(timeout_sec=5.0):
            self.status(order, '', 'DETECTING', '/detect_items not available')
            return
        looks = 0
        for look in LOOK_POSES:
            missing = [it for it in wanted if it not in found]
            if not missing:
                break
            try:
                self.motion.to_pose(look, GRASP_Q)
                looks += 1
                found.update(self.detect(missing))
            except Exception as e:  # noqa: BLE001  an unreachable look pose or detector error shouldn't end the scan
                self.get_logger().warn(f'scan: skipping look pose {look}: {e}')
        missing = [it for it in wanted if it not in found]
        self.status(order, '', 'DETECTING', f'scan done after {looks} look poses: found {sorted(found)}'
                    + (f', missing {missing}' if missing else ''))

    def locate(self, order, item, found, target):
        if item not in found:
            raise MotionError(f'{item} not found on the shelf')
        self.set_grasp(order, item, *found[item], target)

    def refine(self, order, item, target):
        """At pre-grasp the camera is about 0.3 m from the item: re-detect it there for a closer pose.
        Keeps the scanned pose (with a warning) if the item isn't seen."""
        try:
            fresh = self.detect([item])
        except MotionError as e:
            fresh = {}
            self.get_logger().warn(f'{item}: refine failed ({e})')
        if item in fresh:
            self.set_grasp(order, item, *fresh[item], target)
        else:
            self.get_logger().warn(f'{item}: not seen at pre-grasp, keeping the scanned pose')

    def set_grasp(self, order, item, pose, size, target):
        p, q = pose.position, pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        depth = abs(math.cos(yaw)) * size.x + abs(math.sin(yaw)) * size.y   # extent along the approach (x)
        grasp_x = p.x - max(0.0, depth / 2 - FINGER_REACH)                    # don't push deep items
        target['xyz'] = (grasp_x, p.y, p.z)
        self.status(order, item, 'PICKING',
                    f'centre ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}), depth {depth:.3f} m, grasp x {grasp_x:.3f}')

    def to_tote(self, order, item, place):
        self.status(order, item, 'PLACING', f'{order.tote} at ({place[0]:.3f}, {place[1]:.3f}, {place[2]:.3f})')
        # A direct OMPL move from `ready` to the place pose often fails (the arm swings up to 107 deg
        # past the pedestal, conveyor and totes). So: first turn `ready` about the base to face the
        # place point (only the pan joint moves), then tip the gripper down with the same heading,
        # which is a short move to an IK solution next to the current joints.
        heading = math.atan2(place[1], place[0])   # `ready` has the TCP on the +x axis (heading 0)
        self.motion.to_joints(dict(READY, shoulder_pan_joint=READY['shoulder_pan_joint'] + heading))
        yaw = heading - math.pi / 2                # gripper down = the grasp orientation tipped 90 deg
        self.motion.to_pose(place, (math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0))

    def grip(self, order, item, close):
        if not self.grip_client.wait_for_service(timeout_sec=0.5):
            self.get_logger().info(f'{item}: no /gripper/grip service, skipping {"grasp" if close else "release"}')
            return
        res = _wait(self.grip_client.call_async(SetBool.Request(data=close)), 15.0)
        if not res.success:
            raise MotionError(f'gripper {"close" if close else "open"} failed: {res.message}')

    def recover(self, order, item, seq, target, failures):
        """Report ITEM_FAILED, open the gripper and get back to `ready`. Never raises: the order goes on
        to the next item even if the arm is stuck (that item's own `ready` step then tries again)."""
        failed = next((c for c in seq.children if c.status == py_trees.common.Status.FAILURE), None)
        failures.append(item)
        self.status(order, item, 'ITEM_FAILED', f'{failed.name}: {failed.feedback_message}' if failed else '')
        try:
            self.grip(order, item, False)
        except MotionError as e:
            self.get_logger().warn(f'{item}: recover open failed: {e}')
        # Failed inside the shelf: back straight out first. OMPL from there to `ready` clips the boards.
        in_shelf = failed is not None and failed.name.split(': ')[-1] in ('approach', 'grasp', 'retreat')
        for attempt in range(2):
            if (in_shelf or attempt) and 'xyz' in target:
                try:
                    self.motion.lin(self.offset(target, -PRE_GRASP_BACKOFF), GRASP_Q)
                except MotionError as e:
                    self.get_logger().warn(f'{item}: recover retreat failed: {e}')
            try:
                self.motion.to_ready()
                return
            except MotionError as e:
                self.get_logger().warn(f'{item}: recover to ready failed (attempt {attempt + 1}): {e}')
        self.get_logger().error(f'{item}: could not get back to ready, going on with the order')


def main():
    rclpy.init()
    node = Orchestrator()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()


if __name__ == '__main__':
    main()

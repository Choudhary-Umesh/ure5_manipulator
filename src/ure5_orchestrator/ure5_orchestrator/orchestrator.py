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
  │   │   -> approach (LIN) -> grasp -> lift (1 cm, LIN) -> attach (item to rg6_tcp in MoveIt)
  │   │   -> retreat (LIN, until the item clears the shelf) -> carry (CARRY pose)
  │   │   -> above tote (first free slot, gripper level) -> lower (LIN) -> release
  │   │   -> detach (item stays in the scene, in the tote) -> raise (LIN) -> ready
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
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene, PlanningSceneWorld, RobotState
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import SetBool
from ure5_interfaces.msg import Order, OrderStatus
from ure5_interfaces.srv import DetectItems

from ure5_orchestrator.motion import READY, Motion, MotionError, _wait

GRASP_Q = (0.5, -0.5, 0.5, -0.5)   # rg6_tcp: approach +x (into the shelf), gripper level, camera on top
PRE_GRASP_BACKOFF = 0.15           # m in front of the grasp point (-x)
SHELF_FRONT_X = 0.75               # shelf front face (ure5_gazebo world); a pulled item clears it by
RETREAT_CLEARANCE = 0.03           # this much before the arm turns away
CARRY = (0.55, 0.0, 1.05)          # rg6_tcp between shelf and tote: `ready` (x 0.62) pulled back so a
                                   # held deep item (up to 12 cm ahead of the TCP) clears the shelf
LIFT = 0.01                        # m the item is raised off its board before it is pulled out, so it
                                   # doesn't drag (dragging pitches tall items into the board above)
GRIPPER_LINKS = ['rg6_base_link', 'rg6_g_main', 'rg6_l_out', 'rg6_r_out', 'rg6_l_tip', 'rg6_r_tip',
                 'rg6_l_inner', 'rg6_r_inner', 'rg6_tcp']   # may touch the held item (SRDF group "gripper")
FINGER_REACH = 0.04                # m behind the TCP the finger pads reach before the gripper body;
                                   # deeper items are gripped this far in from their front face
# Totes (shallow trays, ure5_gazebo/README.md): centre (x, y) and the direction (deg, world yaw) the
# level gripper points while placing. tote_1 is approached along +y (away from the robot); tote_2 along
# -x, because pointing +y there puts the wrist next to the robot base, where no IK exists.
TOTES = {'tote_1': (0.351, 0.48, 90.0), 'tote_2': (-0.151, 0.48, 180.0)}
TOTE_FLOOR_Z, TOTE_HALF_X, TOTE_HALF_Y = 0.7213, 0.20, 0.15   # rim at z 0.7413
# Items are placed upright: the gripper stays level as at the grasp, so the item is lowered straight
# down and released 1 cm above the floor. Slots: columns across the approach direction, 13 cm apart
# (15 cm when only two fit), so the opened fingers (136 mm) clear a neighbouring item; rows along it,
# filled far row first, because the gripper body passes over the nearer rows to reach it.


def yawed(q, yaw):
    """Quaternion q (x, y, z, w) turned by yaw (rad) about world z."""
    s, c = math.sin(yaw / 2), math.cos(yaw / 2)
    x, y, z, w = q
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def tote_slots(tote):
    """[(row, along, across)]: item centre offsets from the tote centre along and across the approach."""
    yaw = math.radians(TOTES[tote][2])
    half_a = abs(math.cos(yaw)) * TOTE_HALF_X + abs(math.sin(yaw)) * TOTE_HALF_Y   # along the approach
    half_c = abs(math.sin(yaw)) * TOTE_HALF_X + abs(math.cos(yaw)) * TOTE_HALF_Y   # across it
    cols = (-0.13, 0.0, 0.13) if half_c >= 0.2 - 1e-6 else (-0.075, 0.075)
    rows = ('far', 'mid', 'near') if half_a >= 0.2 - 1e-6 else ('far', 'near')
    return [(row, half_a, c) for row in rows for c in cols]


WALL_GAP, PLACE_GAP = 0.02, 0.01   # m: item to tote wall (detection error and grip slip are up to 2 cm), and released above the floor
HOVER_Z = 0.98   # item bottom while moving over a tote: above the tallest item already in it (22 cm + floor),
                 # so only the final straight-down LIN passes next to placed items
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
        self.scene_client = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.held_count = 0
        self.used_slots = {tote: set() for tote in TOTES}   # filled slot indices per tote, kept across orders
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
            steps = [
                ('locate', lambda it=item, t=target: self.locate(order, it, found, t)),
                ('ready', self.motion.to_ready),
                ('pre-grasp', lambda t=target: self.motion.to_pose(self.offset(t, -PRE_GRASP_BACKOFF), GRASP_Q)),
                *([('refine', lambda it=item, t=target: self.refine(order, it, t))] if refine else []),
                ('approach', lambda t=target: self.motion.lin(self.offset(t, 0.0), GRASP_Q)),
                ('grasp', lambda it=item: self.grip(order, it, True)),
                ('lift', lambda t=target: self.motion.lin(self.offset(t, 0.0, LIFT), GRASP_Q)),
                ('attach', lambda it=item, t=target: self.attach(it, t)),
                ('retreat', lambda t=target: self.motion.lin(self.offset(t, -t['retreat'], LIFT), GRASP_Q)),
                ('carry', self.carry),
                ('above tote', lambda it=item, t=target: self.to_tote(order, it, t)),
                ('lower', lambda t=target: self.lower(t)),
                ('release', lambda it=item: self.grip(order, it, False)),
                ('detach', lambda t=target: (self.detach(t['id'], keep=True), t.update(placed=True))),
                ('raise', lambda t=target: self.motion.lin(t['above'], t['q'])),
                ('ready', self.motion.to_ready),
                ('done', lambda it=item, t=target: self.status(order, it, 'ITEM_DONE', f'{order.tote} slot {t["slot"]}')),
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
    def offset(target, dx, dz=0.0):
        x, y, z = target['xyz']
        return (x + dx, y, z + dz)

    def apply_scene(self, scene):
        if not self.scene_client.wait_for_service(timeout_sec=5.0):
            raise MotionError('/apply_planning_scene not available')
        if not _wait(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0).success:
            raise MotionError('planning scene update rejected')

    def attach(self, item, target):
        """Attach the held item to rg6_tcp in MoveIt's planning scene (a box of its known size at its
        detected pose, raised by LIFT), so the carry and place are planned with it. Shrunk 5 mm per side,
        so detection error doesn't put it inside the board or the pads at the start of the next plan."""
        pose, size = target['pose'], target['size']
        self.held_count += 1
        target['id'] = f'{item}#{self.held_count}'   # unique: earlier copies stay in the scene, in a tote
        box = CollisionObject(id=target['id'], operation=CollisionObject.ADD)
        box.header.frame_id = 'world'
        box.primitives = [SolidPrimitive(type=SolidPrimitive.BOX,
                                         dimensions=[max(size.x - 0.01, 0.01), max(size.y - 0.01, 0.01), max(size.z - 0.01, 0.01)])]
        p = pose.position
        lifted = Pose(position=Point(x=p.x, y=p.y, z=p.z + LIFT), orientation=pose.orientation)
        box.primitive_poses = [lifted]
        held = AttachedCollisionObject(link_name='rg6_tcp', object=box, touch_links=GRIPPER_LINKS)
        self.apply_scene(PlanningScene(is_diff=True, robot_state=RobotState(is_diff=True, attached_collision_objects=[held])))

    def detach(self, obj_id, keep=False):
        """Detach the held item from the gripper. keep: leave it in the planning scene where it is (placed
        in a tote, so later placements avoid it); otherwise remove it."""
        held = AttachedCollisionObject(link_name='rg6_tcp', object=CollisionObject(id=obj_id, operation=CollisionObject.REMOVE))
        self.apply_scene(PlanningScene(is_diff=True, robot_state=RobotState(is_diff=True, attached_collision_objects=[held])))
        if keep:
            return
        gone = CollisionObject(id=obj_id, operation=CollisionObject.REMOVE)
        gone.header.frame_id = 'world'
        self.apply_scene(PlanningScene(is_diff=True, world=PlanningSceneWorld(collision_objects=[gone])))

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
                self.level_move(look)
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
        target['pose'], target['size'], target['depth'] = pose, size, depth
        # Pull back until the item's far end is clear of the shelf (deep items like cracker_box stick
        # out 12 cm in front of the TCP, so the pre-grasp backoff alone leaves them at the shelf face).
        target['retreat'] = max(PRE_GRASP_BACKOFF, p.x + depth / 2 + RETREAT_CLEARANCE - SHELF_FRONT_X)
        self.status(order, item, 'PICKING',
                    f'centre ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}), depth {depth:.3f} m, grasp x {grasp_x:.3f}')

    def level_move(self, xyz):
        """Straight (LIN) move with the gripper level, falling back to a joint-space plan if LIN fails.
        Used for CARRY (a joint-space plan swung the held item through 70 deg next to the shelf) and
        between look poses (one swung the wrist down onto the conveyor's edge)."""
        try:
            self.motion.lin(xyz, GRASP_Q)
        except MotionError as e:
            self.get_logger().info(f'LIN to {tuple(round(v, 3) for v in xyz)} failed ({e}), planning in joint space')
            self.motion.to_pose(xyz, GRASP_Q)

    def carry(self):
        self.level_move(CARRY)

    def to_tote(self, order, item, target):
        """Pick the first free slot of the order's tote that can be reached, and move above it."""
        cx, cy, yaw_deg = TOTES[order.tote]
        yaw = math.radians(yaw_deg)
        ax, ay = math.cos(yaw), math.sin(yaw)                     # approach direction (gripper points along it)
        size, depth = target['size'], target['depth']
        ahead = target['pose'].position.x - target['xyz'][0]     # item centre is this far ahead of the TCP
        target['q'] = yawed(GRASP_Q, yaw)
        # A direct OMPL move from CARRY to the tote often fails (the arm swings up to 107 deg past the
        # pedestal, conveyor and totes). So first turn `ready` about the base to face the tote (only the
        # pan joint moves from `ready`), then a short IK + OMPL move to above the slot.
        self.motion.to_joints(dict(READY, shoulder_pan_joint=READY['shoulder_pan_joint'] + math.atan2(cy, cx)))
        errors = []
        for n, (row, half_a, across) in enumerate(tote_slots(order.tote)):
            if n in self.used_slots[order.tote]:
                continue
            along = {'far': half_a - WALL_GAP - depth / 2, 'mid': 0.0, 'near': -half_a + WALL_GAP + depth / 2}[row]
            ix, iy = cx + along * ax - across * ay, cy + along * ay + across * ax   # item centre
            x, y = ix - ahead * ax, iy - ahead * ay                                  # TCP
            target['place'] = (x, y, TOTE_FLOOR_Z + PLACE_GAP + size.z / 2)   # the TCP is at mid-height
            target['above'] = (x, y, HOVER_Z + size.z / 2)
            try:
                self.motion.to_pose(target['above'], target['q'])
            except MotionError as e:
                errors.append(f'slot {n}: {e}')
                continue
            self.used_slots[order.tote].add(n)
            target['slot'] = n
            self.status(order, item, 'PLACING', f'{order.tote} slot {n} ({row} row) at ({ix:.3f}, {iy:.3f})')
            return
        raise MotionError(f'{order.tote} has no reachable free slot' + (f' ({"; ".join(errors)})' if errors else ' (full)'))

    def lower(self, target):
        """LIN straight down to release the item PLACE_GAP above the tote floor. For short items the
        gripper body (0.26 m behind the fingertips, about 4 cm below the TCP) can hit the near rim, so
        if that is in collision, stop up to 3 cm higher (a short item then drops at most 3-4 cm)."""
        x, y, z = target['place']
        for extra in (0.0, 0.01, 0.02, 0.03):
            try:
                self.motion.lin((x, y, z + extra), target['q'])
                return
            except MotionError as e:
                err = e
        raise err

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
        try:
            if 'id' in target and not target.get('placed'):   # still held: drop it from the scene
                self.detach(target['id'])
        except MotionError as e:
            self.get_logger().warn(f'{item}: recover detach failed: {e}')
        # Failed inside the shelf: back straight out first. OMPL from there to `ready` clips the boards.
        in_shelf = failed is not None and failed.name.split(': ')[-1] in ('approach', 'grasp', 'lift', 'attach', 'retreat')
        for attempt in range(2):
            if in_shelf and 'xyz' in target:
                try:
                    self.motion.lin(self.offset(target, -target.get('retreat', PRE_GRASP_BACKOFF), LIFT), GRASP_Q)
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

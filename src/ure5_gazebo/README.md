# ure5_gazebo

Gazebo Harmonic world and models for the UR5e retail pick-and-place cell.

`worlds/retail_store.sdf`: the robot (spawned separately) stands at the world origin and faces +x. The shelf is in front of it, and the conveyor with two order totes is on its left (+y).

## Layout

All poses are in the world frame. UR `base_link` sits at world (0, 0, 0.85) with the same axes (`pedestal_height` default 0.85 m in `ure5.urdf.xacro`), so to get a pose in `base_link`, subtract 0.85 from z. If the pedestal height changes, the `base_link` numbers below change with it. The UR `base` frame is `base_link` rotated 180° about z.

| Object | Model | World pose (x, y, z, yaw) | Size (m) |
|---|---|---|---|
| Shelf | `picking_shelves` | 0.95, 0, 0, 90° | 0.90 wide × 0.44 deep × 1.9 tall. Board tops at z 0.076 / 0.381 / 0.686 / 0.991 / 1.295 / 1.600 / 1.905; items on 0.686, 0.991, 1.295 (two each). Boards 0.381–1.600 are IK-reachable with a horizontal grasp |
| Conveyor | `conveyor` | 0.10, 0.48, 0, 0° | 1.004 × 0.505 × 0.706 (belt top) |
| Tote 1 (shelf end) | `tote` as `tote_1` | 0.351, 0.48, 0.7063, 0° | outside 0.43 × 0.33 × 0.035 (shallow tray); inside 0.40 × 0.30; floor top z 0.7213, rim z 0.7413 |
| Tote 2 (far end) | `tote` as `tote_2` | -0.151, 0.48, 0.7063, 0° | same as tote 1 |

Model origins are at the bottom centre. Every item and the tote can be placed by setting z to the surface height.

## MoveIt planning scene

`ure5_moveit_config/scripts/shelf_scene.py` reads every static model's box and plane collisions from this world SDF and adds them to the MoveIt planning scene, so the world file is the only source of shelf, conveyor and tote geometry.

## Moving the belt (not implemented)

Gazebo Harmonic can drive the conveyor surface with the `gz::sim::systems::TrackController` system (`gz-sim-track-controller-system`, example in gz-sim8 `worlds/conveyor.sdf`). Put the plugin on the `conveyor` model with `<link>belt</link>`, then publish a `gz.msgs.Double` speed to `/model/conveyor/link/belt/track_cmd_vel` (bridge it from ROS 2 with `ros_gz_bridge`). The model is static, and the example conveyor is static too.

## Model sources and licenses

| Model dir | Source | License | Changes |
|---|---|---|---|
| `picking_shelves` | Gazebo Fuel `OpenRobotics/Picking_Shelves` (Cole Biesemeyer) | CC-BY 4.0 | made static, renamed |
| `conveyor` | mesh from Gazebo Fuel `Open-RMF/conveyor_block` (Cole Biesemeyer) | CC-BY 4.0 | two modules in one model, mesh stretched 1.4× in z, one box collision, inertial added |
| `tote` | built for this project | same as this package | 5 box parts |
| `coke_can` | Gazebo Fuel `OpenRobotics/Coke` (Roselle Carmen) | CC-BY 4.0 | dynamic, real mass, square-prism collision (flat gripper pads can't hold a cylinder steady) |
| `cracker_box`, `mustard_bottle`, `potted_meat_can` | Gazebo Fuel `Gambit/*` (YCB object set, SDF by Adwait Naik) | CC-BY 4.0 | real mass (upstream masses were about 1000× too small), box collision, unique texture/material names |
| `coffee_jar`, `lotion_bottle`, `cereal_box` | Google Scanned Objects via Gazebo Fuel `GoogleResearch/*` | CC-BY 4.0 | real mass, box collision, unique texture/material names |

Each downloaded item needs a texture file name and an `.mtl` material name that no other model uses. Gazebo caches textures by name, so two models with `texture.png` / `material_0` both render with whichever loaded first.

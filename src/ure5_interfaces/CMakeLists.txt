cmake_minimum_required(VERSION 3.8)
project(ure5_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Order.msg"
  "msg/OrderStatus.msg"
  "srv/DetectItems.srv"
  DEPENDENCIES geometry_msgs
)

ament_package()

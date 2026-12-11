cmake_minimum_required(VERSION 3.8)
project(ure5_moveit_config)

find_package(ament_cmake REQUIRED)

install(DIRECTORY srdf launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/shelf_scene.py DESTINATION lib/${PROJECT_NAME})

ament_package()

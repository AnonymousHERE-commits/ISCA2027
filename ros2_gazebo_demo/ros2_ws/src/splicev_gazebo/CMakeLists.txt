cmake_minimum_required(VERSION 3.16)
project(splicev_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config worlds DESTINATION share/${PROJECT_NAME})

# worlds/ on GZ_SIM_RESOURCE_PATH, so `gz sim examples/<id>/world.sdf` resolves
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

ament_package()

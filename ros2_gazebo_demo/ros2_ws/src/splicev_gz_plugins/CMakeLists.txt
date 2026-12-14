cmake_minimum_required(VERSION 3.16)
project(splicev_gz_plugins LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# ROS 2 Jazzy ships Gazebo Harmonic through vendor packages that provide unversioned CMake
# packages (gz-sim, gz-plugin, ...); a plain Harmonic install provides the versioned ones
# (gz-sim8, gz-plugin2, ...).  Target names differ between the two and across gz-cmake
# releases, so the first existing candidate is used.
find_package(gz_sim_vendor QUIET)
if(gz_sim_vendor_FOUND)
  foreach(pkg sim plugin transport msgs math common)
    find_package(gz_${pkg}_vendor REQUIRED)
  endforeach()
  find_package(gz-sim REQUIRED)
  find_package(gz-plugin REQUIRED COMPONENTS register)
  find_package(gz-transport REQUIRED)
  find_package(gz-msgs REQUIRED)
  find_package(gz-math REQUIRED)
  find_package(gz-common REQUIRED)
else()
  find_package(gz-sim8 REQUIRED)
  find_package(gz-plugin2 REQUIRED COMPONENTS register)
  find_package(gz-transport13 REQUIRED)
  find_package(gz-msgs10 REQUIRED)
  find_package(gz-math7 REQUIRED)
  find_package(gz-common5 REQUIRED)
endif()

function(splicev_pick_target out)
  foreach(candidate ${ARGN})
    if(TARGET ${candidate})
      set(${out} ${candidate} PARENT_SCOPE)
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "none of the CMake targets ${ARGN} exists")
endfunction()

splicev_pick_target(GZ_SIM_T gz-sim::gz-sim gz-sim::core gz-sim8::gz-sim8 gz-sim8::core)
splicev_pick_target(GZ_PLUGIN_T gz-plugin::register gz-plugin2::register)
splicev_pick_target(GZ_TRANSPORT_T gz-transport::gz-transport gz-transport::core gz-transport13::gz-transport13
                    gz-transport13::core)
splicev_pick_target(GZ_MSGS_T gz-msgs::gz-msgs gz-msgs::core gz-msgs10::gz-msgs10 gz-msgs10::core)
splicev_pick_target(GZ_MATH_T gz-math::gz-math gz-math::core gz-math7::gz-math7 gz-math7::core)
splicev_pick_target(GZ_COMMON_T gz-common::gz-common gz-common::core gz-common5::gz-common5 gz-common5::core)
set(GZ_LIBS ${GZ_SIM_T} ${GZ_PLUGIN_T} ${GZ_TRANSPORT_T} ${GZ_MSGS_T} ${GZ_MATH_T} ${GZ_COMMON_T})
message(STATUS "splicev_gz_plugins links ${GZ_LIBS}")

set(SPLICEV_PLUGINS
  splicev_pedestrian_script:src/PedestrianScript.cc
  splicev_command_watchdog:src/CommandWatchdog.cc
  splicev_perception_markers:src/PerceptionMarkers.cc
)
foreach(entry ${SPLICEV_PLUGINS})
  string(REPLACE ":" ";" pair ${entry})
  list(GET pair 0 target)
  list(GET pair 1 source)
  add_library(${target} SHARED ${source})
  target_link_libraries(${target} PRIVATE ${GZ_LIBS})
  install(TARGETS ${target} LIBRARY DESTINATION lib)
endforeach()

# GZ_SIM_SYSTEM_PLUGIN_PATH += <install>/lib, so worlds can name the plugins by file name
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

if(BUILD_TESTING)
  find_package(ament_lint_auto QUIET)
endif()

ament_package()

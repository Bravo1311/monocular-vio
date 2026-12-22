cmake_minimum_required(VERSION 3.8)
project(gtsam_vio)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(GTSAM REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories(include)

# ---- vio core: pure GTSAM logic, zero ROS deps ----
# Deliberately free of rclcpp: used by the Python bindings now and by a ROS 2
# node later, and testable on its own.
add_library(vio_core
  src/pose_conversions.cpp
  src/incremental_bundle_adjustment.cpp
  src/landmark_manager.cpp
  src/vio_core.cpp
)
target_link_libraries(vio_core gtsam gtsam_unstable Eigen3::Eigen)

# ---- tests ----
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_pose_conversions test/test_pose_conversions.cpp)
  target_link_libraries(test_pose_conversions vio_core)

  ament_add_gtest(test_incremental_bundle_adjustment test/test_incremental_bundle_adjustment.cpp)
  target_link_libraries(test_incremental_bundle_adjustment vio_core)

  ament_add_gtest(test_landmark_manager test/test_landmark_manager.cpp)
  target_link_libraries(test_landmark_manager vio_core)

  ament_add_gtest(test_vio_core test/test_vio_core.cpp)
  target_link_libraries(test_vio_core vio_core)
endif()

install(TARGETS
  vio_core
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)

ament_package()

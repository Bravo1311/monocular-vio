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
# pybind11 needs the Python headers; ament_cmake_python only asks for the interpreter.
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
# pybind11 >= 2.12 is required for NumPy 2 (older ones segfault converting arrays).
# The image installs it with pip into the venv; ask that Python where it is.
execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 2.12 CONFIG REQUIRED)

include_directories(include)

# ---- vio core: pure GTSAM logic, zero ROS deps ----
# Deliberately free of rclcpp: used by the Python bindings now and by a ROS 2
# node later, and testable on its own.
add_library(vio_core
  src/pose_conversions.cpp
  src/incremental_bundle_adjustment.cpp
  src/landmark_manager.cpp
  src/vio_core.cpp
  src/imu_preintegration.cpp
)
target_link_libraries(vio_core gtsam gtsam_unstable Eigen3::Eigen)
# Linked into the Python module (a shared object) below.
set_target_properties(vio_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- Python module gtsam_vio_py: VioCore for the Python frontend (lesson 8.4) ----
pybind11_add_module(gtsam_vio_py src/bindings.cpp)
target_link_libraries(gtsam_vio_py PRIVATE vio_core)
set(VIO_PYTHON_INSTALL_DIR "lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages")
install(TARGETS gtsam_vio_py DESTINATION "${VIO_PYTHON_INSTALL_DIR}")
# `source install/setup.bash` puts that directory on PYTHONPATH.
ament_environment_hooks("${ament_cmake_package_templates_ENVIRONMENT_HOOK_PYTHONPATH}")

# ---- tests ----
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_pose_conversions test/test_pose_conversions.cpp)
  target_link_libraries(test_pose_conversions vio_core)

  ament_add_gtest(test_incremental_bundle_adjustment test/test_incremental_bundle_adjustment.cpp)
  target_link_libraries(test_incremental_bundle_adjustment vio_core)

  ament_add_gtest(test_landmark_manager test/test_landmark_manager.cpp)
  target_link_libraries(test_landmark_manager vio_core)

  ament_add_gtest(test_imu_preintegration test/test_imu_preintegration.cpp)
  target_link_libraries(test_imu_preintegration vio_core)

  ament_add_gtest(test_visual_inertial test/test_visual_inertial.cpp)
  target_link_libraries(test_visual_inertial vio_core)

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

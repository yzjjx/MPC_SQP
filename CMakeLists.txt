cmake_minimum_required(VERSION 3.16)
project(franka_single_shooting_sqp LANGUAGES CXX)

find_package(Eigen3 REQUIRED CONFIG)
find_package(pinocchio REQUIRED CONFIG)
# The C API used here follows acados v0.6.1.
find_package(acados REQUIRED CONFIG)
find_package(Franka REQUIRED CONFIG)
find_package(Threads REQUIRED)

add_executable(franka_mpc
    src/main.cpp
    src/examples_common.cpp
    src/mpc_solver.cpp
    src/Control_Dynamics.cpp
    src/cost_ffun.cpp
    src/nonlcon.cpp)
target_compile_features(franka_mpc PRIVATE cxx_std_20)
target_include_directories(franka_mpc PRIVATE include)
target_compile_definitions(franka_mpc PRIVATE FRANKA_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(franka_mpc PRIVATE Eigen3::Eigen pinocchio::pinocchio
    acados Franka::Franka Threads::Threads)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Resolve indirect dependencies of the CMake packages in the same prefixes.
    target_link_options(franka_mpc PRIVATE "LINKER:--disable-new-dtags")
endif()

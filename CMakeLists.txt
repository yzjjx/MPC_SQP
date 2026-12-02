cmake_minimum_required(VERSION 3.16)
project(franka_single_shooting_sqp LANGUAGES CXX)

find_package(Eigen3 REQUIRED CONFIG)
# The C API used here follows acados v0.6.1.
find_package(acados REQUIRED CONFIG HINTS
    "$ENV{ACADOS_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/_deps/acados-install")

# Add the robotpkg prefix after acados has resolved its own BLASFEO dependency.
if(IS_DIRECTORY "/opt/openrobots")
    list(APPEND CMAKE_PREFIX_PATH "/opt/openrobots")
endif()
find_package(pinocchio REQUIRED CONFIG)
find_package(Franka REQUIRED CONFIG)
find_package(Threads REQUIRED)

add_executable(franka_mpc
    src/main.cpp
    src/examples_common.cpp
    src/mpc_solver.cpp
    src/Control_Dynamics.cpp
    src/cost_ffun.cpp
    src/nonlcon.cpp)
set_target_properties(franka_mpc PROPERTIES OUTPUT_NAME franka_MPC_Trapezoidal)
target_compile_features(franka_mpc PRIVATE cxx_std_20)
target_include_directories(franka_mpc PRIVATE include)
target_compile_definitions(franka_mpc PRIVATE FRANKA_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(franka_mpc PRIVATE Eigen3::Eigen pinocchio::pinocchio
    acados Franka::Franka Threads::Threads)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Resolve indirect dependencies of the CMake packages in the same prefixes.
    target_link_options(franka_mpc PRIVATE "LINKER:--disable-new-dtags")
endif()

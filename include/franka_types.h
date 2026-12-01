#pragma once

#include <Eigen/Core>

namespace franka_mpc {

inline constexpr int kJoints = 7;
inline constexpr int kStateDim = 2 * kJoints;
inline constexpr int kAugmentedDim = kStateDim + kJoints;
inline constexpr int kNodes = 41;
inline constexpr int kIntervals = kNodes - 1;
inline constexpr double kStep = 0.002;  // s

using JointVector = Eigen::Matrix<double, kJoints, 1>;
using State = Eigen::Matrix<double, kStateDim, 1>;
using AugmentedState = Eigen::Matrix<double, kAugmentedDim, 1>;
using ReferenceWindow = Eigen::Matrix<double, kNodes, kStateDim>;
using TorqueWindow = Eigen::Matrix<double, kIntervals, kJoints>;

}  // namespace franka_mpc

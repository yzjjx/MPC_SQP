#pragma once

#include <Eigen/Core>
#include <limits>

namespace franka_mpc {

inline constexpr int kJoints = 7;
inline constexpr int kStateDim = 2 * kJoints;
inline constexpr int kAugmentedDim = kStateDim + kJoints;
inline constexpr double kPredictionHorizonSeconds = 0.08;
inline constexpr int kNodes = 41;
static_assert(kNodes >= 2, "The prediction grid needs at least two nodes.");
static_assert(kPredictionHorizonSeconds > 0.0 &&
              kPredictionHorizonSeconds <= std::numeric_limits<double>::max(),
              "The prediction horizon must be finite and positive.");

inline constexpr int kIntervals = kNodes - 1;
inline constexpr double kStep = kPredictionHorizonSeconds / kIntervals;

using JointVector = Eigen::Matrix<double, kJoints, 1>;
using State = Eigen::Matrix<double, kStateDim, 1>;
using AugmentedState = Eigen::Matrix<double, kAugmentedDim, 1>;
using ReferenceWindow = Eigen::Matrix<double, kNodes, kStateDim>;
using TorqueWindow = Eigen::Matrix<double, kIntervals, kJoints>;

}  // namespace franka_mpc

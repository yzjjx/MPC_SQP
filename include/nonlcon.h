#pragma once

#include "franka_types.h"

namespace franka_mpc {

inline constexpr int kInequalities = 2 * kJoints;
using ConstraintVector = Eigen::Matrix<double, kInequalities, 1>;

struct ConstraintValues {
    ConstraintVector g;    // g <= 0
    Eigen::VectorXd geq;   // geq == 0
};

ConstraintValues nonlcon(const JointVector& torque, const JointVector& effort_limit);

}  // namespace franka_mpc

#include "nonlcon.h"

namespace franka_mpc {
// 等式约束为空
ConstraintValues nonlcon(const JointVector& torque, const JointVector& effort_limit)
{
    ConstraintVector g;
    g << -torque - effort_limit, torque - effort_limit;
    // The measured initial state and all subsequent states are set by rollout.
    return {g, Eigen::VectorXd{}};
}

}  // namespace franka_mpc

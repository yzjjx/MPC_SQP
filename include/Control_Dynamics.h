#pragma once

#include "franka_types.h"

#include <pinocchio/config.hpp>
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
#include <pinocchio/multibody.hpp>
#else
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#endif
#include <string>

namespace franka_mpc {

class ControlDynamics {
public:
    using AccelerationJacobian = Eigen::Matrix<double, kJoints, kAugmentedDim>;

    explicit ControlDynamics(const std::string& urdf);

    // x = [q, dq, tau_previous], u = tau. Gravity is compensated by FCI.
    AugmentedState step(const AugmentedState& x, const JointVector& u, double dt = kStep);
    AccelerationJacobian accelerationJacobian(const State& x, const JointVector& u);
    JointVector inverseDynamics(const State& x, const JointVector& acceleration);
    JointVector effortLimits() const;

private:
    pinocchio::Model model_;
    pinocchio::Data data_;
};

}  // namespace franka_mpc

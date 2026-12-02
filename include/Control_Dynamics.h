#pragma once

#include "franka_types.h"

#include <pinocchio/config.hpp>
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
#include <pinocchio/multibody.hpp>
#else
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#endif
#include <array>
#include <string>

namespace franka_mpc {

class ControlDynamics {
public:
    using AccelerationJacobian = Eigen::Matrix<double, kJoints, kAugmentedDim>;
    using Rk4Stages = std::array<State, 4>;
    using StageJacobians = std::array<AccelerationJacobian, 4>;
    using StepJacobian = Eigen::Matrix<double, kStateDim, kStateDim + kJoints>;

    explicit ControlDynamics(const std::string& urdf);

    // x = [q, dq, tau_previous], u = tau. Gravity is compensated by FCI.
    AugmentedState step(const AugmentedState& x, const JointVector& u);
    AugmentedState step(const AugmentedState& x, const JointVector& u, Rk4Stages& stages);
    AccelerationJacobian accelerationJacobian(const State& x, const JointVector& u);
    // Derivative of the RK4 [q, dq] update with respect to [q, dq, u].
    static StepJacobian rk4StepJacobian(const StageJacobians& acceleration);
    JointVector inverseDynamics(const State& x, const JointVector& acceleration);
    JointVector effortLimits() const;

private:
    pinocchio::Model model_;
    pinocchio::Data data_;
};

}  // namespace franka_mpc

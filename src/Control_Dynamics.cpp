#include "Control_Dynamics.h"

#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <stdexcept>

namespace franka_mpc {
namespace {

pinocchio::Model loadModel(const std::string& urdf)
{
    pinocchio::Model model;
    pinocchio::urdf::buildModel(urdf, model);
    if (model.nq != kJoints || model.nv != kJoints) {
        throw std::invalid_argument("Expected a seven-joint Franka URDF");
    }
    model.gravity.setZero();
    return model;
}

}  // namespace

ControlDynamics::ControlDynamics(const std::string& urdf) : model_(loadModel(urdf)), data_(model_)
{
}

AugmentedState ControlDynamics::step(const AugmentedState& x, const JointVector& u, double dt)
{
    const auto q = x.head<kJoints>();
    const auto dq = x.segment<kJoints>(kJoints);
    const JointVector ddq = pinocchio::aba(model_, data_, q, dq, u);
    AugmentedState next;
    next << q + dt * dq, dq + dt * ddq, u;
    return next;
}

ControlDynamics::AccelerationJacobian ControlDynamics::accelerationJacobian(const State& x,
                                                                             const JointVector& u)
{
    pinocchio::computeABADerivatives(model_, data_, x.head<kJoints>(), x.tail<kJoints>(), u);
    AccelerationJacobian jacobian;
    jacobian.leftCols<kJoints>() = data_.ddq_dq;
    jacobian.middleCols<kJoints>(kJoints) = data_.ddq_dv;
    jacobian.rightCols<kJoints>() = data_.Minv.selfadjointView<Eigen::Upper>();
    return jacobian;
}

JointVector ControlDynamics::effortLimits() const
{
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
    return model_.upperEffortLimit;
#else
    return model_.effortLimit;
#endif
}

JointVector ControlDynamics::inverseDynamics(const State& x, const JointVector& acceleration)
{
    return pinocchio::rnea(model_, data_, x.head<kJoints>(), x.tail<kJoints>(), acceleration);
}

}  // namespace franka_mpc

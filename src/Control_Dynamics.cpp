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

AugmentedState ControlDynamics::step(const AugmentedState& x, const JointVector& u)
{
    Rk4Stages stages;
    return step(x, u, stages);
}

AugmentedState ControlDynamics::step(const AugmentedState& x, const JointVector& u, Rk4Stages& stages)
{
    const auto flow = [&](const State& state) {
        State slope;
        slope.head<kJoints>() = state.tail<kJoints>();
        slope.tail<kJoints>() = pinocchio::aba(model_, data_, state.head<kJoints>(), state.tail<kJoints>(), u);
        return slope;
    };
    stages[0] = x.head<kStateDim>();
    const State k1 = flow(stages[0]);
    stages[1] = stages[0] + (0.5 * kStep) * k1;
    const State k2 = flow(stages[1]);
    stages[2] = stages[0] + (0.5 * kStep) * k2;
    const State k3 = flow(stages[2]);
    stages[3] = stages[0] + kStep * k3;
    const State k4 = flow(stages[3]);
    AugmentedState next;
    next << stages[0] + (kStep / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), u;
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

ControlDynamics::StepJacobian ControlDynamics::rk4StepJacobian(const StageJacobians& acceleration)
{
    // Each stage depends on the initial state and on the same held torque.
    const auto slopeJacobian = [](const AccelerationJacobian& ddq, const StepJacobian& stage) {
        StepJacobian slope;
        slope.topRows<kJoints>() = stage.bottomRows<kJoints>();
        slope.bottomRows<kJoints>().noalias() = ddq.leftCols<kStateDim>() * stage;
        slope.bottomRightCorner<kJoints, kJoints>() += ddq.rightCols<kJoints>();
        return slope;
    };
    const StepJacobian initial = StepJacobian::Identity();
    const StepJacobian k1 = slopeJacobian(acceleration[0], initial);
    const StepJacobian k2 = slopeJacobian(acceleration[1], initial + (0.5 * kStep) * k1);
    const StepJacobian k3 = slopeJacobian(acceleration[2], initial + (0.5 * kStep) * k2);
    const StepJacobian k4 = slopeJacobian(acceleration[3], initial + kStep * k3);
    return initial + (kStep / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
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

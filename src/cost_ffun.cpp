#include "cost_ffun.h"

namespace franka_mpc {
namespace {

const State kTrackingWeights = (State() << 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0,
                                           0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished();
constexpr double kTorqueChangeWeight = 1e-4;
constexpr double kTorqueChangeCurvature = 2.0 * kTorqueChangeWeight;

}  // namespace

double cost_ffun(const AugmentedState& x, const State& reference)
{
    const State error = x.head<kStateDim>() - reference;
    return error.dot(kTrackingWeights.cwiseProduct(error));
}

double cost_ffun(const AugmentedState& x, const JointVector& torque, const State& reference)
{
    return cost_ffun(x, reference) + kTorqueChangeWeight * (torque - x.tail<kJoints>()).squaredNorm();
}

void cost_ffun_gradient(const AugmentedState& x, const State& reference, Eigen::Ref<Eigen::VectorXd> Lx)
{
    Lx.head<kStateDim>() = 2.0 * kTrackingWeights.cwiseProduct(x.head<kStateDim>() - reference);
    Lx.tail<kJoints>().setZero();
}

void cost_ffun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu)
{
    cost_ffun_gradient(x, reference, Lx);
    Lu = kTorqueChangeCurvature * (torque - x.tail<kJoints>());
    Lx.tail<kJoints>() = -Lu;
}

void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx)
{
    Lxx.setZero();
    Lxx.diagonal().head<kStateDim>() = 2.0 * kTrackingWeights;
}

void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, Eigen::Ref<Eigen::MatrixXd> Lxu,
                       Eigen::Ref<Eigen::MatrixXd> Luu)
{
    cost_ffun_hessian(Lxx);
    Lxx.diagonal().tail<kJoints>().setConstant(kTorqueChangeCurvature);
    Lxu.setZero();
    Lxu.bottomRows<kJoints>().diagonal().setConstant(-kTorqueChangeCurvature);
    Luu.setZero();
    Luu.diagonal().setConstant(kTorqueChangeCurvature);
}

}  // namespace franka_mpc

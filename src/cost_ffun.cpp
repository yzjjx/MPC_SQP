#include "cost_ffun.h"

namespace franka_mpc {
namespace {

constexpr double kTorqueChangeWeight = 1e-4;
constexpr double kTorqueChangeCurvature = 2.0 * kTorqueChangeWeight;

}  // namespace

const TrackingQ& defaultTrackingQ()
{
    static const TrackingQ Q((State() << 1, 1, 1, 1, 1, 1, 10,
                                         0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    return Q;
}

double cost_ffun(const AugmentedState& x, const State& reference, const TrackingQ& Q)
{
    const State error = x.head<kStateDim>() - reference;
    return error.dot(Q * error);
}

double cost_ffun(const AugmentedState& x, const JointVector& torque, const State& reference, const TrackingQ& Q)
{
    return cost_ffun(x, reference, Q) + kTorqueChangeWeight * (torque - x.tail<kJoints>()).squaredNorm();
}

void cost_ffun_gradient(const AugmentedState& x, const State& reference, Eigen::Ref<Eigen::VectorXd> Lx,
                        const TrackingQ& Q)
{
    Lx.head<kStateDim>() = 2.0 * (Q * (x.head<kStateDim>() - reference));
    Lx.tail<kJoints>().setZero();
}

void cost_ffun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu, const TrackingQ& Q)
{
    cost_ffun_gradient(x, reference, Lx, Q);
    Lu = kTorqueChangeCurvature * (torque - x.tail<kJoints>());
    Lx.tail<kJoints>() = -Lu;
}

void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, const TrackingQ& Q)
{
    Lxx.setZero();
    Lxx.diagonal().head<kStateDim>() = 2.0 * Q.diagonal();
}

void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, Eigen::Ref<Eigen::MatrixXd> Lxu,
                       Eigen::Ref<Eigen::MatrixXd> Luu, const TrackingQ& Q)
{
    cost_ffun_hessian(Lxx, Q);
    Lxx.diagonal().tail<kJoints>().setConstant(kTorqueChangeCurvature);
    Lxu.setZero();
    Lxu.bottomRows<kJoints>().diagonal().setConstant(-kTorqueChangeCurvature);
    Luu.setZero();
    Luu.diagonal().setConstant(kTorqueChangeCurvature);
}

}  // namespace franka_mpc

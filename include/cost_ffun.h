#pragma once

#include "franka_types.h"

namespace franka_mpc {

using TrackingQ = Eigen::DiagonalMatrix<double, kStateDim>;
const TrackingQ& defaultTrackingQ();

// The reference state is [q_ref, dq_ref]. The terminal cost has no torque term.
double cost_ffun(const AugmentedState& x, const State& reference, const TrackingQ& Q = defaultTrackingQ());
double cost_ffun(const AugmentedState& x, const JointVector& torque, const State& reference,
                 const TrackingQ& Q = defaultTrackingQ());

void cost_ffun_gradient(const AugmentedState& x, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, const TrackingQ& Q = defaultTrackingQ());
void cost_ffun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu,
                        const TrackingQ& Q = defaultTrackingQ());
void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, const TrackingQ& Q = defaultTrackingQ());
void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, Eigen::Ref<Eigen::MatrixXd> Lxu,
                       Eigen::Ref<Eigen::MatrixXd> Luu, const TrackingQ& Q = defaultTrackingQ());

}  // namespace franka_mpc

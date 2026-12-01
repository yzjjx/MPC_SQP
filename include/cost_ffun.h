#pragma once

#include "franka_types.h"

namespace franka_mpc {

// The reference state is [q_ref, dq_ref]. The terminal cost has no torque term.
double cost_ffun(const AugmentedState& x, const State& reference);
double cost_ffun(const AugmentedState& x, const JointVector& torque, const State& reference);

void cost_ffun_gradient(const AugmentedState& x, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx);
void cost_ffun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu);
void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx);
void cost_ffun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, Eigen::Ref<Eigen::MatrixXd> Lxu,
                       Eigen::Ref<Eigen::MatrixXd> Luu);

}  // namespace franka_mpc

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

    // 创建构造函数
    explicit ControlDynamics(const std::string& urdf);

    // x = [q, dq, tau_previous]
    // 函数用来进行显式欧拉积分，AugmentedState Eigen，21*1的矩阵
    AugmentedState step(const AugmentedState& x, const JointVector& u, double dt = kStep);

    // 计算加速度雅可比矩阵
    AccelerationJacobian accelerationJacobian(const State& x, const JointVector& u);

    // 进行RNEA计算，优化器初始变量计算
    JointVector inverseDynamics(const State& x, const JointVector& acceleration);

    JointVector effortLimits() const;

private:
    pinocchio::Model model_;
    pinocchio::Data data_;
};

}  // namespace franka_mpc

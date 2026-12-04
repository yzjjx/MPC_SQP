#include "Control_Dynamics.h"

#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <stdexcept>

// 定义命名空间，例如：pinocchio:: 表示去 Pinocchio 的命名空间里找
namespace franka_mpc {
namespace {
// 加载模型
pinocchio::Model loadModel(const std::string& urdf)
{
    pinocchio::Model model;
    pinocchio::urdf::buildModel(urdf, model);
    model.gravity.setZero();
    return model;
}

}  // namespace

// 创建构造函数
ControlDynamics::ControlDynamics(const std::string& urdf)
    : model_(loadModel(urdf)), // 从 URDF 加载机器人模型，初始化成员 model_
    data_(model_)// 用这个模型初始化成员 data_
{
}

// 计算下一状态,step为函数名字，
AugmentedState ControlDynamics::step(const AugmentedState& x, const JointVector& u, double dt)
{
    // 取得x的前7项和后7项，得到关节位置q和速度dq
    const auto q = x.head<kJoints>();
    const auto dq = x.segment<kJoints>(kJoints);
    
    // 关节加速度ddq使用pincchio的ABA算法计算，输入为模型、数据、关节位置q、速度dq和控制输入u
    const JointVector ddq = pinocchio::aba(model_, data_, q, dq, u);
    
    // 显式欧拉，变量类型定义可以在include\franka_types.h文件找到
    AugmentedState next;
    next << q + dt * dq, dq + dt * ddq, u;
    return next;
}

// 计算加速度雅可比矩阵，返回7*21矩阵，关节加速度对关节角、关节速度和力矩的敏感度
ControlDynamics::AccelerationJacobian ControlDynamics::accelerationJacobian(const State& x,
                                                                             const JointVector& u)
{
    pinocchio::computeABADerivatives(model_, data_, x.head<kJoints>(), x.tail<kJoints>(), u);
    AccelerationJacobian jacobian;
    // 关节角q变化时，加速度如何变化
    jacobian.leftCols<kJoints>() = data_.ddq_dq;
    // 关节速度dq变化时，加速度如何变化
    jacobian.middleCols<kJoints>(kJoints) = data_.ddq_dv;
    // 关节力矩u变化时，加速度如何变化
    // 根据 Minv 的上三角读出完整的对称矩阵
    jacobian.rightCols<kJoints>() = data_.Minv.selfadjointView<Eigen::Upper>();
    return jacobian;
}

// 读取关节力矩限制
JointVector ControlDynamics::effortLimits() const
{
// 如果编译的Pinocchio版本在4.00以上，使用model_.upperEffortLimit，否则使用model_.effortLimit
// #if 让预处理器根据条件保留一段代码。
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
    return model_.upperEffortLimit;
#else
    return model_.effortLimit;
#endif
}

// 计算逆动力学RNEA,用来在循环开前使用期望位置和期望速度推导期望加速去，从而计算关节初始力矩，保证关节初始力矩的一定准确性
JointVector ControlDynamics::inverseDynamics(const State& x, const JointVector& acceleration)
{
    return pinocchio::rnea(model_, data_, x.head<kJoints>(), x.tail<kJoints>(), acceleration);
}

}  // namespace franka_mpc

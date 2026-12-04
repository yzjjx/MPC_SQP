#include "cost_fun.h"

// namespace franka_mpc 理解成 C++ 里的一个逻辑文件夹。不同 .cpp 文件里
// 的函数，只要都写在 namespace franka_mpc { ... } 里，它们的名字就都归到 franka_mpc 下面
namespace franka_mpc {
namespace {

constexpr double kTorqueChangeWeight = 1e-4;
constexpr double kTorqueChangeCurvature = 2.0 * kTorqueChangeWeight;

}  // namespace

// 代价函数权重矩阵Q，Q为对角矩阵
const TrackingQ& defaultTrackingQ()
{
    static const TrackingQ Q((State() << 1, 1, 1, 1, 1, 1, 10,
                                         0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    return Q;
}

// 代价函数计算
double cost_fun(const AugmentedState& x, const State& reference, const TrackingQ& Q)
{
    const State error = x.head<kStateDim>() - reference;
    // .dot() 是 Eigen 向量的点积函数，先矩阵惩罚Q*error，即14*14矩阵乘14*1矩阵，得到14*1矩阵，再与error点积，得到一个标量
    return error.dot(Q * error);
}

// 代价函数再加上力矩平滑项
double cost_fun(const AugmentedState& x, const JointVector& torque, const State& reference, const TrackingQ& Q)
{
    return cost_fun(x, reference, Q) + kTorqueChangeWeight * (torque - x.tail<kJoints>()).squaredNorm();
}

// 计算代价函数的梯度，这一步只算跟踪代价对增广状态的梯度 Lx
void cost_fun_gradient(const AugmentedState& x, const State& reference, Eigen::Ref<Eigen::VectorXd> Lx,
                        const TrackingQ& Q)
{
    Lx.head<kStateDim>() = 2.0 * (Q * (x.head<kStateDim>() - reference));
    Lx.tail<kJoints>().setZero();
}

// 力矩对于代价函数的梯度，与上面的函数一块拼起来构成完整的梯度计算Lx
void cost_fun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,
                        Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu, const TrackingQ& Q)
{
    cost_fun_gradient(x, reference, Lx, Q);
    Lu = kTorqueChangeCurvature * (torque - x.tail<kJoints>());
    Lx.tail<kJoints>() = -Lu;
}

// 计算代价函数的Hessian
void cost_fun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, const TrackingQ& Q)
{
    Lxx.setZero();
    Lxx.diagonal().head<kStateDim>() = 2.0 * Q.diagonal();
}


void cost_fun_hessian(Eigen::Ref<Eigen::MatrixXd> Lxx, Eigen::Ref<Eigen::MatrixXd> Lxu,
                       Eigen::Ref<Eigen::MatrixXd> Luu, const TrackingQ& Q)
{
    cost_fun_hessian(Lxx, Q);
    Lxx.diagonal().tail<kJoints>().setConstant(kTorqueChangeCurvature);
    Lxu.setZero();
    Lxu.bottomRows<kJoints>().diagonal().setConstant(-kTorqueChangeCurvature);
    Luu.setZero();
    Luu.diagonal().setConstant(kTorqueChangeCurvature);
}

}  // namespace franka_mpc

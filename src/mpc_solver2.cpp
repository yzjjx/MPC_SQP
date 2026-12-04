#include "mpc_solver.h"

#include "cost_fun.h"
#include "nonlcon.h"

#include <acados_c/ocp_nlp_interface.h>
#include <blasfeo_d_aux.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace franka_mpc {
namespace {

constexpr double kTorqueMargin = 1e-6;
constexpr int kDecisionDim = kJoints * kIntervals;
using ControlSequence = Eigen::Matrix<double, kJoints, kIntervals>;  // 每列是一步的七个力矩。
using StateMatrix = Eigen::Matrix<double, kAugmentedDim, kAugmentedDim>;
using InputMatrix = Eigen::Matrix<double, kAugmentedDim, kJoints>;
using TorqueMatrix = Eigen::Matrix<double, kJoints, kJoints>;

class MpcSolver2 final : public MpcController {
public:
    MpcSolver2(const std::string& urdf, const TrackingQ& Q)
        : dynamics_(urdf), effort_limit_(dynamics_.effortLimits()), tracking_q_(Q)
    {
        if (!Q.diagonal().allFinite() || Q.diagonal().minCoeff() < 0.0 ||
            !effort_limit_.allFinite() || effort_limit_.minCoeff() <= kTorqueMargin) {
            throw std::invalid_argument("Invalid tracking weights or joint torque limits");
        }
        for (int k = 0; k < kNodes; ++k) times_[k] = k * kStep;
        setupSqp();
    }

    // main.cpp 的实机循环每调用一次 solve，就执行 MATLAB for 循环的一轮。
    JointVector solve(double time, const State& measured, const JointVector& previous_torque,
                      const ReferenceWindow& reference, const TorqueWindow* torque_guess) override
    {
        timing_ = {};
        const auto start = std::chrono::steady_clock::now();
        if (!measured.allFinite() || !previous_torque.allFinite() || !reference.allFinite() || !std::isfinite(time)) {
            throw std::invalid_argument("Non-finite MPC input");
        }
        initial_ << measured, previous_torque;
        reference_ = reference;

        // 第一次给 w0 赋初值，之后使用上一轮末尾平移好的 w0。
        if (!result_) {
            if (torque_guess) w0_ = torque_guess->transpose();
            else w0_.colwise() = previous_torque;
            if (!w0_.allFinite()) throw std::invalid_argument("Non-finite initial torque guess");
            const JointVector limit = effort_limit_.array() - kTorqueMargin;
            w0_ = w0_.cwiseMax(-limit.replicate(1, kIntervals)).cwiseMin(limit.replicate(1, kIntervals));
        }

        // w_star = fmincon(objective, w0, ...)，初始状态来自本轮测量。
        const ControlSequence w_star = solveSqp(w0_);
        result_ = predictedResult(time, w_star);

        // w0 = [w_star(:,2:end), w_star(:,end)]。当前只执行第一组力矩。
        w0_.leftCols(kIntervals - 1) = w_star.rightCols(kIntervals - 1);
        w0_.col(kIntervals - 1) = w_star.col(kIntervals - 1);
        timing_.total = {std::chrono::steady_clock::now() - start, 1};
        return w_star.col(0);
    }

    int firstHoldSteps() const override { return 1; }
    const PredictionTimes& predictionTimes() const override { return times_; }

    JointVector referenceTorque(const State& state, const JointVector& acceleration) override
    {
        const JointVector torque = dynamics_.inverseDynamics(state, acceleration);
        if (!torque.allFinite()) throw std::runtime_error("Non-finite reference torque");
        return torque;
    }

private:
    // 对应 MATLAB 的 options 和约束定义，在控制循环开始前配置一次。
    void setupSqp()
    {
        const JointVector limit = effort_limit_.array() - kTorqueMargin;
        std::unique_ptr<ocp_nlp_plan_t, decltype(&ocp_nlp_plan_destroy)> plan(
            ocp_nlp_plan_create(1), ocp_nlp_plan_destroy);
        plan->nlp_solver = SQP;
        plan->ocp_qp_solver_plan.qp_solver = FULL_CONDENSING_HPIPM;
        plan->nlp_dynamics[0] = DISCRETE_MODEL;
        plan->nlp_cost[0] = EXTERNAL;
        plan->nlp_cost[1] = LINEAR_LS;
        plan->nlp_constraints[0] = BGH;
        plan->nlp_constraints[1] = BGH;
        plan->regularization = NO_REGULARIZE;
        plan->globalization = MERIT_BACKTRACKING;

        config_.reset(ocp_nlp_config_create(*plan));
        dims_.reset(ocp_nlp_dims_create(config_.get()));
        const int zero_dims[2] = {0, 0};
        const int input_dims[2] = {kDecisionDim, 0};
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nx", zero_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nu", input_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nz", zero_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "ns", zero_dims);
        const int bound_count = kDecisionDim;
        ocp_nlp_dims_set_constraints(config_.get(), dims_.get(), 0, "nbu", &bound_count);
        const int terminal_residual_dim = 0;
        ocp_nlp_dims_set_cost(config_.get(), dims_.get(), 1, "ny", &terminal_residual_dim);

        in_.reset(ocp_nlp_in_create(config_.get(), dims_.get()));
        out_.reset(ocp_nlp_out_create(config_.get(), dims_.get()));
        double duration = kPredictionHorizonSeconds;
        double cost_scaling = 1.0;
        ocp_nlp_in_set(config_.get(), dims_.get(), in_.get(), 0, "Ts", &duration);
        ocp_nlp_cost_model_set(config_.get(), dims_.get(), in_.get(), 0, "scaling", &cost_scaling);
        ocp_nlp_dynamics_model_set(config_.get(), dims_.get(), in_.get(), 0, "disc_dyn_fun", &empty_dynamics_);
        ocp_nlp_dynamics_model_set(config_.get(), dims_.get(), in_.get(), 0, "disc_dyn_fun_jac", &empty_dynamics_);
        ocp_nlp_cost_model_set(config_.get(), dims_.get(), in_.get(), 0, "ext_cost_fun", &value_callback_.function);
        ocp_nlp_cost_model_set(config_.get(), dims_.get(), in_.get(), 0, "ext_cost_fun_jac", &gradient_callback_.function);
        ocp_nlp_cost_model_set(config_.get(), dims_.get(), in_.get(), 0, "ext_cost_fun_jac_hess", &hessian_callback_.function);

        std::array<int, kDecisionDim> indices;
        std::iota(indices.begin(), indices.end(), 0);
        ControlSequence upper = limit.replicate(1, kIntervals);
        ControlSequence lower = -upper;
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "idxbu", indices.data());
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "lbu", lower.data());
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "ubu", upper.data());

        opts_.reset(ocp_nlp_solver_opts_create(config_.get(), dims_.get()));
        int max_iter = 300;
        double optimality_tol = 1e-3, constraint_tol = 1e-7;
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "max_iter", &max_iter);
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "tol_stat", &optimality_tol);
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "tol_comp", &optimality_tol);
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "tol_eq", &constraint_tol);
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "tol_ineq", &constraint_tol);
        solver_.reset(ocp_nlp_solver_create(config_.get(), dims_.get(), opts_.get(), in_.get()));
        const int status = ocp_nlp_precompute(solver_.get(), in_.get(), out_.get());
        if (status != ACADOS_SUCCESS) {
            throw std::runtime_error("acados precompute failed with status " + std::to_string(status));
        }
    }

    ControlSequence solveSqp(const ControlSequence& w0)
    {
        callback_error_ = nullptr;
        ControlSequence controls = w0;
        std::array<double, 2 * kDecisionDim> multipliers{};
        ocp_nlp_out_set(config_.get(), dims_.get(), out_.get(), in_.get(), 0, "lam", multipliers.data());
        ocp_nlp_out_set(config_.get(), dims_.get(), out_.get(), in_.get(), 0, "u", controls.data());

        const auto start = std::chrono::steady_clock::now();
        const int status = ocp_nlp_solve(solver_.get(), in_.get(), out_.get());
        timing_.sqp = {std::chrono::steady_clock::now() - start, 1};
        timing_.sqp_status = status;
        ocp_nlp_get(solver_.get(), "sqp_iter", &timing_.sqp_iterations);
        ocp_nlp_get(solver_.get(), "time_qp", &timing_.qp_seconds);
        if (callback_error_) std::rethrow_exception(callback_error_);
        if (status != ACADOS_SUCCESS) throw std::runtime_error("SQP failed with status " + std::to_string(status));
        ocp_nlp_out_get(config_.get(), dims_.get(), out_.get(), 0, "u", controls.data());
        if (!controls.allFinite()) throw std::runtime_error("Non-finite SQP solution");
        return controls;
    }

    MpcResult predictedResult(double time, const ControlSequence& controls)
    {
        MpcResult next;
        next.time = time;
        next.converged = true;
        next.cost = rollout(controls);
        if (!std::isfinite(next.cost)) throw std::runtime_error("Non-finite predicted trajectory");
        next.torque = controls.transpose();
        next.constraint_violation = 0.0;
        for (int k = 0; k < kIntervals; ++k) {
            const auto bounds = nonlcon(controls.col(k), effort_limit_);
            next.constraint_violation = std::max(next.constraint_violation, bounds.g.maxCoeff());
        }
        if (next.constraint_violation > 0.0) throw std::runtime_error("SQP torque exceeds joint limits");
        for (int k = 0; k < kNodes; ++k) next.states.row(k) = states_[k].head<kStateDim>().transpose();
        return next;
    }

    double rollout(const ControlSequence& controls)
    {
        states_[0] = initial_;
        double cost = 0.0;
        for (int k = 0; k < kIntervals; ++k) {
            const JointVector torque = controls.col(k);
            cost += cost_fun(states_[k], torque, reference_.row(k).transpose(), tracking_q_);
            states_[k + 1] = dynamics_.step(states_[k], torque, kStep);
            if (!states_[k + 1].allFinite() || !std::isfinite(cost)) {
                return std::numeric_limits<double>::infinity();
            }
        }
        return cost + cost_fun(states_.back(), reference_.row(kIntervals).transpose(), tracking_q_);
    }

    enum class Derivatives { none, gradient, hessian };

    struct CostCallback {
        external_function_generic function;
        MpcSolver2* solver;
        Derivatives derivatives;
    };

    static std::size_t workspaceSize(void*) noexcept { return 0; }
    static void setWorkspace(void*, void*) noexcept {}
    static void emptyDynamics(void*, ext_fun_arg_t*, void**, ext_fun_arg_t*, void**) noexcept {}

    static void evaluateCost(void* callback, ext_fun_arg_t*, void** in, ext_fun_arg_t*, void** out) noexcept
    {
        // acados passes the address of the first member of CostCallback.
        static_assert(std::is_standard_layout_v<CostCallback>);
        const auto& binding = *static_cast<CostCallback*>(callback);
        auto& solver = *binding.solver;
        auto& value = *static_cast<double*>(out[0]);
        const auto* input = static_cast<const blasfeo_dvec_args*>(in[1]);
        ControlSequence controls;
        blasfeo_unpack_dvec(kDecisionDim, input->x, input->xi, controls.data(), 1);
        try {
            if (solver.callback_error_) std::rethrow_exception(solver.callback_error_);
            value = solver.rollout(controls);
            if (binding.derivatives == Derivatives::none) return;

            if (!std::isfinite(value)) throw std::runtime_error("Non-finite Franka rollout in acados");
            const bool with_hessian = binding.derivatives == Derivatives::hessian;
            solver.differentiate(controls, with_hessian);
            blasfeo_pack_dvec(kDecisionDim, solver.gradient_.data(), 1, static_cast<blasfeo_dvec*>(out[1]), 0);
            if (with_hessian) {
                blasfeo_pack_dmat(kDecisionDim, kDecisionDim, solver.hessian_.data(), kDecisionDim,
                                  static_cast<blasfeo_dmat*>(out[2]), 0, 0);
            }
        } catch (...) {
            solver.callback_error_ = std::current_exception();
            value = std::numeric_limits<double>::quiet_NaN();
            if (binding.derivatives != Derivatives::none) {
                blasfeo_dvecse(kDecisionDim, value, static_cast<blasfeo_dvec*>(out[1]), 0);
            }
            if (binding.derivatives == Derivatives::hessian) {
                blasfeo_dgese(kDecisionDim, kDecisionDim, 0.0, static_cast<blasfeo_dmat*>(out[2]), 0, 0);
            }
        }
    }

    // S = dx_k/dw，由前向递推得到。每一项的梯度和 Gauss-Newton Hessian 直接累加。
    void differentiate(const ControlSequence& controls, bool with_hessian)
    {
        Eigen::MatrixXd S = Eigen::MatrixXd::Zero(kAugmentedDim, kDecisionDim);
        gradient_.setZero();
        StateMatrix Lxx;
        InputMatrix Lxu;
        TorqueMatrix Luu;
        if (with_hessian) {
            hessian_.setZero();
            cost_fun_hessian(Lxx, Lxu, Luu, tracking_q_);
        }
        for (int k = 0; k <= kIntervals; ++k) {
            const AugmentedState& x = states_[k];
            const State ref = reference_.row(k).transpose();
            AugmentedState Lx;
            if (k == kIntervals) {
                cost_fun_gradient(x, ref, Lx, tracking_q_);
                gradient_.noalias() += S.transpose() * Lx;
                if (with_hessian) {
                    cost_fun_hessian(Lxx, tracking_q_);
                    hessian_.noalias() += S.transpose() * Lxx.diagonal().asDiagonal() * S;
                }
                break;
            }

            const int j = k * kJoints;
            const JointVector torque = controls.col(k);
            JointVector Lu;
            cost_fun_gradient(x, torque, ref, Lx, Lu, tracking_q_);
            gradient_.noalias() += S.transpose() * Lx;
            gradient_.segment<kJoints>(j) += Lu;
            if (with_hessian) {
                hessian_.noalias() += S.transpose() * Lxx.diagonal().asDiagonal() * S;
                const Eigen::MatrixXd cross = S.transpose() * Lxu;
                hessian_.middleCols<kJoints>(j) += cross;
                hessian_.middleRows<kJoints>(j) += cross.transpose();
                hessian_.block<kJoints, kJoints>(j, j) += Luu;
            }

            // 对 step 的显式欧拉更新求导，包括把本步力矩存入增广状态。
            const auto da = dynamics_.accelerationJacobian(x.head<kStateDim>(), torque);
            StateMatrix A = StateMatrix::Zero();
            A.topLeftCorner<kStateDim, kStateDim>().setIdentity();
            A.block<kJoints, kJoints>(0, kJoints).diagonal().setConstant(kStep);
            A.block<kJoints, kStateDim>(kJoints, 0) += kStep * da.leftCols<kStateDim>();
            S = (A * S).eval();
            S.block<kJoints, kJoints>(kJoints, j) += kStep * da.rightCols<kJoints>();
            S.block<kJoints, kJoints>(kStateDim, j).setIdentity();
        }
        if (!gradient_.allFinite() || (with_hessian && !hessian_.allFinite())) {
            throw std::runtime_error("Non-finite SQP cost derivatives");
        }
    }

    ControlDynamics dynamics_;
    const JointVector effort_limit_;
    const TrackingQ tracking_q_;
    PredictionTimes times_{};
    ControlSequence w0_;
    AugmentedState initial_;
    ReferenceWindow reference_;
    std::array<AugmentedState, kNodes> states_;
    Eigen::Matrix<double, kDecisionDim, 1> gradient_;
    Eigen::MatrixXd hessian_{kDecisionDim, kDecisionDim};
    std::exception_ptr callback_error_;

    external_function_generic empty_dynamics_{&emptyDynamics, &workspaceSize, &setWorkspace};
    CostCallback value_callback_{{&evaluateCost, &workspaceSize, &setWorkspace}, this, Derivatives::none};
    CostCallback gradient_callback_{{&evaluateCost, &workspaceSize, &setWorkspace}, this, Derivatives::gradient};
    CostCallback hessian_callback_{{&evaluateCost, &workspaceSize, &setWorkspace}, this, Derivatives::hessian};

    std::unique_ptr<ocp_nlp_config, decltype(&ocp_nlp_config_destroy)> config_{nullptr, ocp_nlp_config_destroy};
    std::unique_ptr<ocp_nlp_dims, decltype(&ocp_nlp_dims_destroy)> dims_{nullptr, ocp_nlp_dims_destroy};
    std::unique_ptr<ocp_nlp_in, decltype(&ocp_nlp_in_destroy)> in_{nullptr, ocp_nlp_in_destroy};
    std::unique_ptr<ocp_nlp_out, decltype(&ocp_nlp_out_destroy)> out_{nullptr, ocp_nlp_out_destroy};
    std::unique_ptr<void, decltype(&ocp_nlp_solver_opts_destroy)> opts_{nullptr, ocp_nlp_solver_opts_destroy};
    std::unique_ptr<ocp_nlp_solver, decltype(&ocp_nlp_solver_destroy)> solver_{nullptr, ocp_nlp_solver_destroy};
};

}  // namespace

std::unique_ptr<MpcController> makeSolver2(const std::string& urdf, const TrackingQ& Q, double /*control_hold_s*/)
{
    return std::make_unique<MpcSolver2>(urdf, Q);
}

}  // namespace franka_mpc

#include "mpc_solver.h"

#include "cost_ffun.h"
#include "nonlcon.h"

#include <acados_c/ocp_nlp_interface.h>
#include <blasfeo_d_aux.h>

#include <algorithm>
#include <array>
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
using ControlSequence = Eigen::Matrix<double, kJoints, Eigen::Dynamic>;
using StateMatrix = Eigen::Matrix<double, kAugmentedDim, kAugmentedDim>;
using InputMatrix = Eigen::Matrix<double, kAugmentedDim, kJoints>;
using TorqueMatrix = Eigen::Matrix<double, kJoints, kJoints>;
using StateInputCoupling = Eigen::Matrix<double, kAugmentedDim, Eigen::Dynamic>;

int holdSteps(double hold_s)
{
    if (!std::isfinite(hold_s) || hold_s <= 0.0) {
        throw std::invalid_argument("MPC hold time must be finite and positive");
    }
    if (hold_s >= kPredictionHorizonSeconds) return kIntervals;
    if (kIntervals == 1) throw std::invalid_argument("A hold shorter than the horizon requires at least three nodes");
    // Reserve a tail interval whenever the first command ends before the horizon.
    const double steps = std::clamp(hold_s / kStep, 1.0, static_cast<double>(kIntervals - 1));
    // Round up to cover the hold on the prediction grid, allowing floating-point roundoff.
    return static_cast<int>(std::ceil(steps - 4.0 * std::numeric_limits<double>::epsilon() * steps));
}

PredictionTimes predictionGrid(double hold_s, int held_steps)
{
    // Put a node exactly at the end of the first command. Subdivide each side uniformly.
    const double boundary = std::min(hold_s, kPredictionHorizonSeconds);
    PredictionTimes times{};
    for (int k = 1; k <= held_steps; ++k) {
        times[k] = boundary * (static_cast<double>(k) / held_steps);
    }
    for (int k = held_steps + 1; k <= kIntervals; ++k) {
        const double fraction = static_cast<double>(k - held_steps) / (kIntervals - held_steps);
        times[k] = std::lerp(boundary, kPredictionHorizonSeconds, fraction);
    }
    return times;
}

class ScopedTimer {
public:
    explicit ScopedTimer(TimingMetric& metric) : metric_(metric) {}
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;
    ~ScopedTimer()
    {
        metric_.elapsed += std::chrono::steady_clock::now() - start_;
        ++metric_.calls;
    }

private:
    TimingMetric& metric_;
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

}  // namespace

class MpcSolver::AcadosSolver {
public:
    AcadosSolver(ControlDynamics& dynamics, const JointVector& limit, const TrackingQ& Q, MpcTiming& timing,
                 double hold_s)
        : dynamics_(dynamics), tracking_q_(Q), timing_(timing), first_hold_steps_(holdSteps(hold_s)),
          times_(predictionGrid(hold_s, first_hold_steps_)),
          control_count_(kIntervals - first_hold_steps_ + 1), decision_dim_(kJoints * control_count_),
          controls_(kJoints, control_count_), callback_controls_(kJoints, control_count_),
          gradient_(kJoints, control_count_), hessian_(decision_dim_, decision_dim_),
          coupling_(kAugmentedDim, decision_dim_), coupling_scratch_(kAugmentedDim, decision_dim_)
    {
        // One acados stage holds the full torque sequence in u. Robot states are
        // eliminated through rollout, so both acados state dimensions are zero.
        std::unique_ptr<ocp_nlp_plan_t, decltype(&ocp_nlp_plan_destroy)> plan(
            ocp_nlp_plan_create(1), ocp_nlp_plan_destroy);
        plan->nlp_solver = SQP_RTI;
        plan->ocp_qp_solver_plan.qp_solver = FULL_CONDENSING_HPIPM;
        plan->nlp_dynamics[0] = DISCRETE_MODEL;
        plan->nlp_cost[0] = EXTERNAL;
        plan->nlp_cost[1] = LINEAR_LS;
        plan->nlp_constraints[0] = BGH;
        plan->nlp_constraints[1] = BGH;
        plan->regularization = NO_REGULARIZE;
        plan->globalization = FIXED_STEP;

        config_.reset(ocp_nlp_config_create(*plan));
        dims_.reset(ocp_nlp_dims_create(config_.get()));
        const int zero_dims[2] = {0, 0};
        const int input_dims[2] = {decision_dim_, 0};
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nx", zero_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nu", input_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "nz", zero_dims);
        ocp_nlp_dims_set_opt_vars(config_.get(), dims_.get(), "ns", zero_dims);
        const int bound_count = decision_dim_;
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

        std::array<int, kJoints * kIntervals> indices;
        std::iota(indices.begin(), indices.begin() + decision_dim_, 0);
        ControlSequence upper = limit.replicate(1, control_count_);
        ControlSequence lower = -upper;
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "idxbu", indices.data());
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "lbu", lower.data());
        ocp_nlp_constraints_model_set(config_.get(), dims_.get(), in_.get(), out_.get(), 0, "ubu", upper.data());

        opts_.reset(ocp_nlp_solver_opts_create(config_.get(), dims_.get()));
        int rti_phase = 0;  // Prepare and apply one update using the same measured initial state.
        ocp_nlp_solver_opts_set(config_.get(), opts_.get(), "rti_phase", &rti_phase);
        solver_.reset(ocp_nlp_solver_create(config_.get(), dims_.get(), opts_.get(), in_.get()));
        const int status = ocp_nlp_precompute(solver_.get(), in_.get(), out_.get());
        if (status != ACADOS_SUCCESS) {
            throw std::runtime_error("acados SQP_RTI precompute failed with status " + std::to_string(status));
        }
    }

    int firstHoldSteps() const { return first_hold_steps_; }
    const PredictionTimes& predictionTimes() const { return times_; }
    int controlBlock(int step) const { return std::max(0, step - first_hold_steps_ + 1); }
    ControlSequence& controls() { return controls_; }

    int solve(const AugmentedState& initial, const ReferenceWindow& reference, ControlSequence& controls)
    {
        initial_ = initial;
        reference_ = reference;
        callback_error_ = nullptr;
        std::array<double, 2 * kJoints * kIntervals> multipliers{};
        ocp_nlp_out_set(config_.get(), dims_.get(), out_.get(), in_.get(), 0, "lam", multipliers.data());
        ocp_nlp_out_set(config_.get(), dims_.get(), out_.get(), in_.get(), 0, "u", controls.data());
        int status;
        {
            const ScopedTimer timer(timing_.sqp);
            status = ocp_nlp_solve(solver_.get(), in_.get(), out_.get());
        }
        timing_.sqp_status = status;
        ocp_nlp_get(solver_.get(), "sqp_iter", &timing_.sqp_iterations);
        ocp_nlp_get(solver_.get(), "time_qp", &timing_.qp_seconds);
        ocp_nlp_get(solver_.get(), "time_preparation", &timing_.preparation_seconds);
        ocp_nlp_get(solver_.get(), "time_feedback", &timing_.feedback_seconds);
        if (callback_error_) std::rethrow_exception(callback_error_);

        if (status != ACADOS_SUCCESS) {
            throw std::runtime_error("acados SQP_RTI failed with status " + std::to_string(status));
        }
        ocp_nlp_out_get(config_.get(), dims_.get(), out_.get(), 0, "u", controls.data());
        return status;
    }

    double rollout(const ControlSequence& controls)
    {
        const ScopedTimer timer(timing_.rollout);
        states_[0] = initial_;
        double cost = 0.0;
        for (int k = 0; k < kIntervals; ++k) {
            const JointVector torque = controls.col(controlBlock(k));
            cost += cost_ffun(states_[k], torque, reference_.row(k).transpose(), tracking_q_);
            {
                const ScopedTimer step_timer(timing_.integration_step);
                states_[k + 1] = dynamics_.step(states_[k], torque, times_[k + 1] - times_[k]);
            }
            if (!states_[k + 1].allFinite() || !std::isfinite(cost)) {
                return std::numeric_limits<double>::infinity();
            }
        }
        return cost + cost_ffun(states_.back(), reference_.row(kIntervals).transpose(), tracking_q_);
    }

    ReferenceWindow predictedStates() const
    {
        ReferenceWindow predicted;
        for (int k = 0; k < kNodes; ++k) {
            predicted.row(k) = states_[k].head<kStateDim>().transpose();
        }
        return predicted;
    }

private:
    enum class Derivatives { none, gradient, hessian };

    struct CostCallback {
        external_function_generic function;
        AcadosSolver* solver;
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
        auto& controls = solver.callback_controls_;
        const int decision_dim = solver.decision_dim_;
        blasfeo_unpack_dvec(decision_dim, input->x, input->xi, controls.data(), 1);
        try {
            if (solver.callback_error_) std::rethrow_exception(solver.callback_error_);
            value = solver.rollout(controls);
            if (binding.derivatives == Derivatives::none) return;

            if (!std::isfinite(value)) throw std::runtime_error("Non-finite Franka rollout in acados SQP_RTI");
            const bool with_hessian = binding.derivatives == Derivatives::hessian;
            solver.differentiate(controls, with_hessian);
            const ScopedTimer pack_timer(solver.timing_.derivative_pack);
            blasfeo_pack_dvec(decision_dim, solver.gradient_.data(), 1, static_cast<blasfeo_dvec*>(out[1]), 0);
            if (with_hessian) {
                blasfeo_pack_dmat(decision_dim, decision_dim, solver.hessian_.data(), decision_dim,
                                  static_cast<blasfeo_dmat*>(out[2]), 0, 0);
            }
        } catch (...) {
            solver.callback_error_ = std::current_exception();
            value = std::numeric_limits<double>::quiet_NaN();
            if (binding.derivatives != Derivatives::none) {
                blasfeo_dvecse(decision_dim, value, static_cast<blasfeo_dvec*>(out[1]), 0);
            }
            if (binding.derivatives == Derivatives::hessian) {
                blasfeo_dgese(decision_dim, decision_dim, 0.0, static_cast<blasfeo_dmat*>(out[2]), 0, 0);
            }
        }
    }

    void differentiate(const ControlSequence& controls, bool with_hessian)
    {
        const ScopedTimer timer(timing_.cost_derivatives);
        AugmentedState p;
        {
            const ScopedTimer gradient_timer(timing_.cost_gradient);
            cost_ffun_gradient(states_.back(), reference_.row(kIntervals).transpose(), p, tracking_q_);
        }

        StateMatrix P, Lxx;
        InputMatrix Lxu;
        TorqueMatrix Luu;
        if (with_hessian) {
            const ScopedTimer local_timer(timing_.local_hessian);
            cost_ffun_hessian(P, tracking_q_);
            cost_ffun_hessian(Lxx, Lxu, Luu, tracking_q_);
        }

        // Differentiate the rollout in reverse. p and P are the state gradient
        // and Gauss-Newton curvature with the remaining torques held fixed.
        // coupling_ holds their mixed state/torque Hessian blocks.
        for (int k = kIntervals - 1; k >= 0; --k) {
            const int block = controlBlock(k);
            const bool shared_with_next_step = k < first_hold_steps_ - 1;
            const JointVector torque = controls.col(block);
            const AugmentedState& x = states_[k];
            ControlDynamics::AccelerationJacobian acceleration;
            {
                const ScopedTimer jacobian_timer(timing_.dynamics_jacobian);
                acceleration = dynamics_.accelerationJacobian(x.head<kStateDim>(), torque);
            }
            StateMatrix A;
            InputMatrix B;
            {
                const ScopedTimer assembly_timer(timing_.jacobian_assembly);
                const double dt = times_[k + 1] - times_[k];
                A.setZero();
                A.topLeftCorner<kStateDim, kStateDim>().setIdentity();
                A.block<kJoints, kJoints>(0, kJoints).diagonal().setConstant(dt);
                A.block<kJoints, kStateDim>(kJoints, 0) += dt * acceleration.leftCols<kStateDim>();
                B.setZero();
                B.middleRows<kJoints>(kJoints) = dt * acceleration.rightCols<kJoints>();
                B.bottomRows<kJoints>().setIdentity();
            }
            {
                const ScopedTimer gradient_timer(timing_.cost_gradient);
                AugmentedState Lx;
                JointVector Lu;
                cost_ffun_gradient(x, torque, reference_.row(k).transpose(), Lx, Lu, tracking_q_);
                if (shared_with_next_step) {
                    gradient_.col(block) += Lu + B.transpose() * p;
                } else {
                    gradient_.col(block) = Lu + B.transpose() * p;
                }
                p = (Lx + A.transpose() * p).eval();
            }

            if (!with_hessian) continue;
            // When the next integration step uses this same torque, the downstream
            // cost already depends on it directly as well as through the next state.
            const int offset = block * kJoints;
            const int remaining = decision_dim_ - offset - kJoints;
            auto current = coupling_.middleCols<kJoints>(offset);
            auto future = coupling_.rightCols(remaining);
            InputMatrix PB;
            {
                const ScopedTimer assembly_timer(timing_.hessian_assembly);
                PB.noalias() = P * B;
                auto diagonal = hessian_.block<kJoints, kJoints>(offset, offset);
                if (shared_with_next_step) {
                    const TorqueMatrix cross = B.transpose() * current;
                    diagonal += Luu + B.transpose() * PB + cross + cross.transpose();
                } else {
                    diagonal = Luu + B.transpose() * PB;
                }
                if (remaining > 0) {
                    auto upper = hessian_.block(offset, offset + kJoints, kJoints, remaining);
                    if (shared_with_next_step) {
                        upper.noalias() += B.transpose() * future;
                    } else {
                        upper.noalias() = B.transpose() * future;
                    }
                    hessian_.block(offset + kJoints, offset, remaining, kJoints) = upper.transpose();
                }
            }
            const ScopedTimer propagation_timer(timing_.hessian_propagation);
            if (remaining > 0) {
                auto propagated = coupling_scratch_.leftCols(remaining);
                propagated.noalias() = A.transpose() * future;
                future = propagated;
            }
            if (shared_with_next_step) {
                PB += current;
            }
            current = Lxu + A.transpose() * PB;
            const StateMatrix PA = P * A;
            P = Lxx + A.transpose() * PA;
        }
        if (!gradient_.allFinite() || (with_hessian && !hessian_.allFinite())) {
            throw std::runtime_error("Non-finite Franka cost derivatives in acados SQP_RTI");
        }
    }

    ControlDynamics& dynamics_;
    const TrackingQ tracking_q_;
    MpcTiming& timing_;
    const int first_hold_steps_;
    const PredictionTimes times_;
    const int control_count_, decision_dim_;
    AugmentedState initial_;
    ReferenceWindow reference_;
    std::array<AugmentedState, kNodes> states_;
    ControlSequence controls_, callback_controls_;
    ControlSequence gradient_;
    Eigen::MatrixXd hessian_;
    StateInputCoupling coupling_, coupling_scratch_;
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

MpcSolver::MpcSolver(const std::string& urdf, const TrackingQ& Q, double control_hold_s)
    : dynamics_(urdf), effort_limit_(dynamics_.effortLimits())
{
    if (!Q.diagonal().allFinite() || (Q.diagonal().array() < 0.0).any()) {
        throw std::invalid_argument("Tracking Q weights must be finite and nonnegative");
    }
    if (!effort_limit_.allFinite() || effort_limit_.minCoeff() <= kTorqueMargin) {
        throw std::invalid_argument("Invalid Franka torque limits in the URDF");
    }
    const JointVector limit = effort_limit_.array() - kTorqueMargin;
    acados_ = std::make_unique<AcadosSolver>(dynamics_, limit, Q, timing_, control_hold_s);
}

MpcSolver::~MpcSolver() = default;

int MpcSolver::firstHoldSteps() const
{
    return acados_->firstHoldSteps();
}

const PredictionTimes& MpcSolver::predictionTimes() const
{
    return acados_->predictionTimes();
}

JointVector MpcSolver::solve(double time, const State& measured, const JointVector& previous_torque,
                             const ReferenceWindow& reference, const TorqueWindow* torque_guess)
{
    timing_ = {};
    const ScopedTimer total_timer(timing_.total);
    if (!std::isfinite(time) || !measured.allFinite() || !previous_torque.allFinite() || !reference.allFinite()) {
        throw std::invalid_argument("Non-finite MPC input");
    }

    TorqueWindow step_guess;
    if (result_ && time >= result_->time) {
        // Sample the previous piecewise-constant plan at the new interval start times.
        const auto& times = predictionTimes();
        const double elapsed = time - result_->time;
        int previous_step = 0;
        for (int k = 0; k < kIntervals; ++k) {
            const double target = elapsed + times[k];
            while (previous_step + 1 < kIntervals && times[previous_step + 1] <= target + 1e-12) {
                ++previous_step;
            }
            step_guess.row(k) = result_->torque.row(previous_step);
        }
    } else if (torque_guess) {
        if (!torque_guess->allFinite()) throw std::invalid_argument("Non-finite torque guess");
        step_guess = *torque_guess;
    } else {
        step_guess.rowwise() = previous_torque.transpose();
    }
    auto& controls = acados_->controls();
    const int tail_count = kIntervals - firstHoldSteps();
    controls.col(0) = step_guess.topRows(firstHoldSteps()).colwise().mean().transpose();
    controls.rightCols(tail_count) = step_guess.bottomRows(tail_count).transpose();
    const JointVector limit = effort_limit_.array() - kTorqueMargin;
    controls = controls.cwiseMax(-limit.replicate(1, controls.cols())).cwiseMin(limit.replicate(1, controls.cols()));

    AugmentedState initial;
    initial << measured, previous_torque;
    const int status = acados_->solve(initial, reference, controls);
    if (!controls.allFinite()) throw std::runtime_error("Non-finite acados torque");

    MpcResult next;
    next.time = time;
    next.converged = status == ACADOS_SUCCESS;
    next.constraint_violation = 0.0;
    for (int k = 0; k < kIntervals; ++k) {
        const JointVector torque = controls.col(acados_->controlBlock(k));
        next.torque.row(k) = torque.transpose();
        next.constraint_violation = std::max(next.constraint_violation, nonlcon(torque, effort_limit_).g.maxCoeff());
    }
    next.cost = acados_->rollout(controls);
    if (next.constraint_violation > 0.0 || !std::isfinite(next.cost)) {
        throw std::runtime_error("acados SQP_RTI could not return a finite, torque-feasible rollout");
    }
    next.states = acados_->predictedStates();
    result_ = next;
    return controls.col(0);
}

JointVector MpcSolver::referenceTorque(const State& state, const JointVector& acceleration)
{
    const JointVector torque = dynamics_.inverseDynamics(state, acceleration);
    if (!torque.allFinite()) throw std::runtime_error("Non-finite Pinocchio reference torque");
    return torque;
}

}  // namespace franka_mpc

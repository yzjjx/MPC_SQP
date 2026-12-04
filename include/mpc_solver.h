#pragma once

#include "Control_Dynamics.h"
#include "cost_ffun.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>

namespace franka_mpc {

using PredictionTimes = std::array<double, kNodes>;  // Seconds relative to the measured state.

struct TimingMetric {
    std::chrono::steady_clock::duration elapsed{};
    std::size_t calls = 0;
};

struct MpcTiming {
    TimingMetric total, sqp, rollout, integration_step, dynamics_jacobian, cost_derivatives;
    // These and dynamics_jacobian are disjoint sections inside cost_derivatives.
    TimingMetric jacobian_assembly, cost_gradient, local_hessian, hessian_assembly, hessian_propagation;
    TimingMetric derivative_pack;  // BLASFEO output conversion after differentiate() returns.
    double preparation_seconds = 0.0, feedback_seconds = 0.0;
    double qp_seconds = 0.0;
    int sqp_iterations = 0;
    std::optional<int> sqp_status;
};

struct MpcResult {
    ReferenceWindow states;  // Predicted [q, dq], starting with the measurement.
    TorqueWindow torque;
    double time;
    double cost;
    double constraint_violation;
    bool converged;  // Legacy log field: RTI step succeeded, without an NLP convergence test.
};

class MpcSolver {
public:
    explicit MpcSolver(const std::string& urdf, const TrackingQ& Q = defaultTrackingQ(),
                       double control_hold_s = kStep);
    ~MpcSolver();

    // Return the first torque in the plan. Each reference row is [q_ref, dq_ref].
    JointVector solve(double time, const State& measured, const JointVector& previous_torque,
                      const ReferenceWindow& reference, const TorqueWindow* torque_guess = nullptr);
    JointVector referenceTorque(const State& state, const JointVector& acceleration);
    int firstHoldSteps() const;
    const PredictionTimes& predictionTimes() const;
    const std::optional<MpcResult>& result() const { return result_; }
    const MpcTiming& timing() const { return timing_; }

private:
    class AcadosSolver;

    ControlDynamics dynamics_;
    const JointVector effort_limit_;
    std::optional<MpcResult> result_;
    MpcTiming timing_;
    std::unique_ptr<AcadosSolver> acados_;
};

}  // namespace franka_mpc

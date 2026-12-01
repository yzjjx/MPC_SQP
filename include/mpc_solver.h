#pragma once

#include "Control_Dynamics.h"

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>

namespace franka_mpc {

struct TimingMetric {
    std::chrono::steady_clock::duration elapsed{};
    std::size_t calls = 0;
};

struct MpcTiming {
    TimingMetric total, sqp, rollout, integration_step, dynamics_jacobian, cost_derivatives;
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
    bool converged;
};

class MpcSolver {
public:
    explicit MpcSolver(const std::string& urdf);
    ~MpcSolver();

    // Return the first torque in the plan. Each reference row is [q_ref, dq_ref].
    JointVector solve(double time, const State& measured, const JointVector& previous_torque,
                      const ReferenceWindow& reference, const TorqueWindow* torque_guess = nullptr);
    JointVector referenceTorque(const State& state, const JointVector& acceleration);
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

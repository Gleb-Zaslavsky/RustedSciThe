use super::algorithm::{
    Lsode2AlgorithmController, Lsode2AlgorithmSnapshot, Lsode2ControllerExecutionCapabilities,
    Lsode2ControllerMode, Lsode2MethodFamily, Lsode2SwitchDecision, Lsode2SwitchReason,
    Lsode2SwitchTelemetry,
};
use super::config::{
    Lsode2JacobianBackend, Lsode2LinearSolverBackend, Lsode2LinearSystemStructure,
    Lsode2NativeExecutionConfig, Lsode2ProblemConfig, Lsode2ResidualJacobianSource,
    Lsode2ResolvedPlan, Lsode2StopComparator, Lsode2SymbolicAssemblyBackend,
    Lsode2SymbolicExecutionMode,
};
use super::linear_backends::{FaerSparseBdfLinearBackend, FaithfulBandedBdfLinearBackend};
use super::native_integration::{
    Lsode2NativeEventError, Lsode2NativeIntegrationLimits, Lsode2NativeIntegrationSummary,
    Lsode2NativePartialState, Lsode2NativeTerminationKind,
    run_native_integration_for_method_with_policy_optional_callbacks_events_and_samples,
};
use super::native_jacobian::{
    NativeJacobianStorage, compile_native_sparse_aot_jacobian_with_parameter_handle_and_telemetry,
    compile_native_symbolic_jacobian_with_parameter_handle_and_telemetry_and_policy,
};
use super::native_preflight::{
    Lsode2NativeStepProbeSummary, run_native_step_preflight,
    run_native_step_preflight_with_prepared_callbacks,
};
use super::native_step_engine::{
    Lsode2NativeStepAttemptReport, Lsode2NativeStepEngine, Lsode2NativeStepMethod,
    PreparedNativeCallbacks,
};
use super::statistics::Lsode2NativeStatistics;
use crate::Utils::postprocessing::{
    PostprocessDataset, PostprocessError, PostprocessPlan, PostprocessReport,
};
use crate::numerical::BDF::BDF_api::{
    BdfCancelledSnapshot, BdfSolveError, BdfSolverOptions, ODEsolver as BdfOdeSolver,
};
use crate::numerical::CancellationToken;
use crate::numerical::interpolation::nordsieck_dense_history::{
    DenseHistoryError, NordsieckDenseHistory,
};
use crate::numerical::interpolation::trajectory_sampling::{SampleGrid, SampleGridError};
use crate::numerical::ivp_constraints::{
    IvpStateBoundViolation, IvpStateBounds, IvpStateBoundsConfigError,
};
use crate::numerical::ivp_events::{
    IvpEventConfigError, IvpEventDefinition, IvpEventEvaluationError, IvpEventMonitor,
    IvpEventOccurrence, IvpEventOptions, PreparedIvpEvents,
};
use crate::numerical::logging::SolverLogGuard;
pub use crate::numerical::logging::SolverLogLevel;
use crate::symbolic::ivp_telemetry::{
    IvpColdStage, IvpTelemetryExecution, IvpTelemetrySnapshot, IvpWarmStage,
};
use crate::symbolic::symbolic_ivp::{
    IvpBackendError, IvpNativeNumericalCause, IvpNativeNumericalStage, IvpSymbolicAssemblyBackend,
};
use crate::symbolic::symbolic_ivp_generated::IvpBackendStatistics;
use nalgebra::{DMatrix, DVector};
use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default)]
struct Lsode2SwitchTelemetryHints {
    stiffness_ratio: Option<f64>,
    adams_step_size_cap_estimate: Option<f64>,
    bdf_step_size_cap_estimate: Option<f64>,
}

impl Lsode2SwitchTelemetryHints {
    fn absorb(&mut self, telemetry: Lsode2SwitchTelemetry) {
        if let Some(value) = telemetry
            .stiffness_ratio
            .filter(|value| value.is_finite() && *value > 0.0)
        {
            self.stiffness_ratio = Some(
                self.stiffness_ratio
                    .map_or(value, |current| current.max(value)),
            );
        }
        if let Some(value) = telemetry
            .adams_step_size_cap_estimate
            .filter(|value| value.is_finite() && *value > 0.0)
        {
            self.adams_step_size_cap_estimate = Some(
                self.adams_step_size_cap_estimate
                    .map_or(value, |current| current.max(value)),
            );
        }
        if let Some(value) = telemetry
            .bdf_step_size_cap_estimate
            .filter(|value| value.is_finite() && *value > 0.0)
        {
            self.bdf_step_size_cap_estimate = Some(
                self.bdf_step_size_cap_estimate
                    .map_or(value, |current| current.max(value)),
            );
        }
    }

    fn apply_to(self, mut telemetry: Lsode2SwitchTelemetry) -> Lsode2SwitchTelemetry {
        let stiffness_missing_or_placeholder = match telemetry.stiffness_ratio {
            None => true,
            Some(value) => !value.is_finite() || value <= 0.0,
        };
        if stiffness_missing_or_placeholder {
            telemetry.stiffness_ratio = self.stiffness_ratio;
        }
        if telemetry.adams_step_size_cap_estimate.is_none() {
            telemetry.adams_step_size_cap_estimate = self.adams_step_size_cap_estimate;
        }
        if telemetry.bdf_step_size_cap_estimate.is_none() {
            telemetry.bdf_step_size_cap_estimate = self.bdf_step_size_cap_estimate;
        }
        telemetry
    }
}

/// Error type for the LSODE2 facade.
#[derive(Debug)]
pub enum Lsode2Error {
    UnsupportedBackend(&'static str),
    InvalidConfig(String),
    GeneratedBackend(IvpBackendError),
    NativeNumericalFailure {
        stage: IvpNativeNumericalStage,
        cause: IvpNativeNumericalCause,
    },
    NativeStep(String),
    NativeIntegrationLimitsExhausted {
        final_t: f64,
        t_bound: f64,
        attempted_steps: usize,
        accepted_steps: usize,
        max_step_attempts: usize,
        max_accepted_steps: usize,
    },
    Bridge(BdfSolveError),
    StateBoundsConfiguration(IvpStateBoundsConfigError),
    StateBoundsMustBeSetBeforePreparation,
    StateBoundViolation(IvpStateBoundViolation),
    EventConfiguration(IvpEventConfigError),
    EventEvaluation(IvpEventEvaluationError),
    EventScan(Lsode2NativeEventError),
    Sampling(Lsode2SamplingError),
    Cancelled {
        snapshot: Box<Lsode2CancelledSnapshot>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Lsode2SamplingError {
    Grid(SampleGridError),
    IntervalMismatch {
        configured_start: f64,
        configured_end: f64,
        grid_start: f64,
        grid_end: f64,
    },
    UnsupportedExecutionRoute,
    MustBeConfiguredBeforePreparation,
    DenseOutput(super::state::Lsode2DenseOutputError),
    DenseHistory(DenseHistoryError),
    SampleBufferSizeOverflow {
        times: usize,
        variables: usize,
    },
    InconsistentSampleBuffers {
        times: usize,
        expected_values: usize,
        actual_values: usize,
    },
}

impl fmt::Display for Lsode2SamplingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grid(error) => write!(formatter, "invalid LSODE2 sample grid: {error}"),
            Self::IntervalMismatch {
                configured_start,
                configured_end,
                grid_start,
                grid_end,
            } => write!(
                formatter,
                "LSODE2 sample grid interval [{grid_start}, {grid_end}] does not match configured interval [{configured_start}, {configured_end}]"
            ),
            Self::UnsupportedExecutionRoute => formatter.write_str(
                "LSODE2 native sampling requires the accepted-step NativeSolve execution route",
            ),
            Self::MustBeConfiguredBeforePreparation => formatter
                .write_str("LSODE2 sample grid must be configured before solver preparation"),
            Self::DenseOutput(error) => {
                write!(formatter, "LSODE2 sample dense output failed: {error}")
            }
            Self::DenseHistory(error) => {
                write!(formatter, "LSODE2 retained dense history failed: {error}")
            }
            Self::SampleBufferSizeOverflow { times, variables } => write!(
                formatter,
                "LSODE2 sampled output size overflows for {times} times and {variables} variables",
            ),
            Self::InconsistentSampleBuffers {
                times,
                expected_values,
                actual_values,
            } => write!(
                formatter,
                "LSODE2 sampled output has {times} times and {actual_values} values; expected {expected_values}",
            ),
        }
    }
}

impl std::error::Error for Lsode2SamplingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Grid(error) => Some(error),
            Self::DenseOutput(error) => Some(error),
            Self::DenseHistory(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lsode2CancellationRoute {
    NativeIntegration,
    BdfBridge,
}

#[derive(Debug, Clone)]
pub struct Lsode2CancelledSnapshot {
    pub route: Lsode2CancellationRoute,
    pub current_time: f64,
    pub current_state: Vec<f64>,
    pub accepted_times: Vec<f64>,
    pub accepted_states: Vec<Vec<f64>>,
    pub native_statistics: Lsode2NativeStatistics,
    pub callback_statistics: IvpBackendStatistics,
    pub telemetry: IvpTelemetrySnapshot,
}

impl fmt::Display for Lsode2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedBackend(message) => write!(f, "{message}"),
            Self::InvalidConfig(message) => write!(f, "{message}"),
            Self::GeneratedBackend(err) => write!(f, "{err}"),
            Self::NativeNumericalFailure { stage, cause } => {
                write!(f, "LSODE2 native numerical failure at {stage:?}: {cause:?}")
            }
            Self::NativeStep(message) => write!(f, "{message}"),
            Self::NativeIntegrationLimitsExhausted {
                final_t,
                t_bound,
                attempted_steps,
                accepted_steps,
                max_step_attempts,
                max_accepted_steps,
            } => write!(
                f,
                "LSODE2 native integration exhausted its step limits at t={final_t} before t_bound={t_bound} (attempted {attempted_steps}/{max_step_attempts}, accepted {accepted_steps}/{max_accepted_steps})"
            ),
            Self::Bridge(error) => write!(f, "LSODE2 BDF bridge solve failed: {error}"),
            Self::StateBoundsConfiguration(error) => {
                write!(f, "invalid LSODE2 state bounds: {error}")
            }
            Self::StateBoundsMustBeSetBeforePreparation => {
                f.write_str("LSODE2 state bounds must be set before preparation")
            }
            Self::StateBoundViolation(violation) => {
                write!(f, "LSODE2 state bounds violated: {violation}")
            }
            Self::EventConfiguration(error) => write!(f, "invalid LSODE2 event setup: {error}"),
            Self::EventEvaluation(error) => write!(f, "LSODE2 event evaluation failed: {error}"),
            Self::EventScan(error) => write!(f, "LSODE2 accepted-step event scan failed: {error}"),
            Self::Sampling(error) => error.fmt(f),
            Self::Cancelled { snapshot } => write!(
                f,
                "LSODE2 solve cancelled at t={} after {} accepted sample(s)",
                snapshot.current_time,
                snapshot.accepted_times.len().saturating_sub(1)
            ),
        }
    }
}

impl std::error::Error for Lsode2Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::GeneratedBackend(error) => Some(error),
            Self::Bridge(error) => Some(error),
            Self::StateBoundsConfiguration(error) => Some(error),
            Self::StateBoundViolation(violation) => Some(violation),
            Self::EventConfiguration(error) => Some(error),
            Self::EventEvaluation(error) => Some(error),
            Self::EventScan(error) => Some(error),
            Self::Sampling(error) => Some(error),
            Self::UnsupportedBackend(_)
            | Self::InvalidConfig(_)
            | Self::NativeNumericalFailure { .. }
            | Self::NativeStep(_)
            | Self::NativeIntegrationLimitsExhausted { .. }
            | Self::StateBoundsMustBeSetBeforePreparation
            | Self::Cancelled { .. } => None,
        }
    }
}

impl From<IvpBackendError> for Lsode2Error {
    fn from(value: IvpBackendError) -> Self {
        match value {
            IvpBackendError::NativeNumericalFailure { stage, cause } => {
                Self::NativeNumericalFailure { stage, cause }
            }
            other => Self::GeneratedBackend(other),
        }
    }
}

/// Compact user-facing snapshot produced after an LSODE2 solve.
#[derive(Debug, Clone)]
pub struct Lsode2SolveSummary {
    pub method: &'static str,
    pub jacobian_backend: &'static str,
    pub linear_solver_backend: &'static str,
    pub linear_solver_reason: &'static str,
    pub resolved_source: &'static str,
    pub resolved_structure: &'static str,
    pub status: String,
    pub time_points: usize,
    pub variable_count: usize,
    pub final_t: Option<f64>,
    pub final_y: Option<DVector<f64>>,
    pub max_abs_solution: f64,
    pub algorithm: Lsode2AlgorithmSnapshot,
    pub statistics: IvpBackendStatistics,
    pub native_statistics: Lsode2NativeStatistics,
    pub evaluation_telemetry: Lsode2EvaluationTelemetry,
    pub native_step_probe: Option<Lsode2NativeStepProbeSummary>,
    pub native_integration_preview: Option<Lsode2NativeIntegrationSummary>,
    pub native_integration_solve: Option<Lsode2NativeIntegrationSummary>,
    pub native_termination_kind: Option<&'static str>,
}

/// Counter/timer scope selected for user-facing LSODE2 solve diagnostics.
///
/// Bridge/BDF and faithful-native routes count different execution layers.  The
/// bridge counters describe BDF-level residual/Jacobian callbacks, while native
/// counters describe the faithful native nonlinear inner loop.  This view makes
/// the active scope explicit so story tests do not compare unrelated counters
/// as if they were the same physical event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lsode2TelemetryScope {
    None,
    BridgeBdfCallbacks,
    NativeFaithfulInnerLoop,
}

impl Lsode2TelemetryScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::BridgeBdfCallbacks => "bridge_bdf_callbacks",
            Self::NativeFaithfulInnerLoop => "native_faithful_inner_loop",
        }
    }

    pub fn counter_note(self) -> &'static str {
        match self {
            Self::None => "no solver evaluation counters were recorded",
            Self::BridgeBdfCallbacks => {
                "residual/jacobian counters are BDF-level callback evaluations"
            }
            Self::NativeFaithfulInnerLoop => {
                "residual/jacobian counters are faithful native nonlinear inner-loop evaluations"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lsode2EvaluationTelemetry {
    pub scope: Lsode2TelemetryScope,
    pub residual_evaluations: usize,
    pub jacobian_evaluations: usize,
    pub linear_solves: usize,
    pub residual_ms_total: f64,
    pub jacobian_ms_total: f64,
    pub linear_ms_total: f64,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
}

impl Default for Lsode2EvaluationTelemetry {
    fn default() -> Self {
        Self {
            scope: Lsode2TelemetryScope::None,
            residual_evaluations: 0,
            jacobian_evaluations: 0,
            linear_solves: 0,
            residual_ms_total: 0.0,
            jacobian_ms_total: 0.0,
            linear_ms_total: 0.0,
            accepted_steps: 0,
            rejected_steps: 0,
        }
    }
}

impl Lsode2EvaluationTelemetry {
    fn from_statistics(
        status: &str,
        statistics: &IvpBackendStatistics,
        native: &Lsode2NativeStatistics,
    ) -> Self {
        let native_status =
            status == "finished_native_faithful" || status == "finished_native_faithful_partial";
        // BridgeSolve may execute a bounded native probe before delegating the
        // actual solve to BDF. Probe activity is diagnostic context, not the
        // user-facing evaluation scope for the completed solve.
        if native_status {
            return Self {
                scope: Lsode2TelemetryScope::NativeFaithfulInnerLoop,
                residual_evaluations: native.native_residual_calls,
                jacobian_evaluations: native.native_jacobian_calls,
                linear_solves: native.native_linear_solve_calls,
                residual_ms_total: native.native_residual_ms_total,
                jacobian_ms_total: native.native_jacobian_ms_total,
                linear_ms_total: native.native_linear_solve_ms_total,
                accepted_steps: native.native_step_accepts,
                rejected_steps: native.native_step_rejects_error_test
                    + native.native_step_rejects_nonlinear,
            };
        }

        let bridge_has_activity = statistics.solve_calls > 0
            || statistics.step_calls > 0
            || statistics.residual_calls > 0
            || statistics.jacobian_calls > 0
            || native.bridge_solve_calls > 0
            || native.bridge_step_calls > 0;
        if bridge_has_activity {
            return Self {
                scope: Lsode2TelemetryScope::BridgeBdfCallbacks,
                residual_evaluations: statistics.residual_calls.max(native.bridge_residual_calls),
                jacobian_evaluations: statistics.jacobian_calls.max(native.bridge_jacobian_calls),
                linear_solves: statistics.bdf_nlu_total.max(native.bridge_bdf_nlu_total),
                residual_ms_total: if statistics.residual_ms_total > 0.0 {
                    statistics.residual_ms_total
                } else {
                    native.bridge_residual_ms_total
                },
                jacobian_ms_total: if statistics.jacobian_ms_total > 0.0 {
                    statistics.jacobian_ms_total
                } else {
                    native.bridge_jacobian_ms_total
                },
                linear_ms_total: 0.0,
                accepted_steps: native.bridge_accepted_steps,
                rejected_steps: 0,
            };
        }

        Self::default()
    }
}

/// First LSODE2 solver facade.
///
/// This is intentionally a thin wrapper over the tested `BDF` implementation.
/// The wrapper gives us a stable LSODE2 configuration API while the next
/// milestones replace the dense-only internals with sparse/banded production
/// linear backends.
pub struct Lsode2Solver {
    config: Lsode2ProblemConfig,
    resolved_plan: Lsode2ResolvedPlan,
    inner: BdfOdeSolver,
    algorithm: Lsode2AlgorithmController,
    backend_prepared: bool,
    bridge_prepared: bool,
    native_callbacks: Option<PreparedNativeCallbacks>,
    native_statistics: Lsode2NativeStatistics,
    native_step_probe: Option<Lsode2NativeStepProbeSummary>,
    native_integration_preview: Option<Lsode2NativeIntegrationSummary>,
    native_integration_solve: Option<Lsode2NativeIntegrationSummary>,
    native_override_status: Option<String>,
    native_override_result: Option<(DVector<f64>, DMatrix<f64>)>,
    last_native_failure_state: Option<Lsode2NativePartialState>,
    last_native_switch_telemetry: Option<Lsode2SwitchTelemetry>,
    switch_telemetry_hints: Lsode2SwitchTelemetryHints,
    logging_level: SolverLogLevel,
    state_bounds: Option<IvpStateBounds>,
    events: Option<IvpEventMonitor>,
    sample_grid: Option<SampleGrid>,
    sampled_result: Option<(DVector<f64>, DMatrix<f64>)>,
}

impl Lsode2Solver {
    pub fn new(mut config: Lsode2ProblemConfig) -> Result<Self, Lsode2Error> {
        config.sync_legacy_backend_from_policy();
        validate_supported_backend_routes(&config)?;
        validate_parameter_config(&config)?;
        validate_controller_config(&config)?;
        validate_stop_condition_config(&config)?;
        if let Some(grid) = config.sample_grid.as_ref() {
            let (grid_start, grid_end) = grid.interval();
            if (grid_start, grid_end) != (config.t0, config.t_bound) {
                return Err(Lsode2Error::Sampling(
                    Lsode2SamplingError::IntervalMismatch {
                        configured_start: config.t0,
                        configured_end: config.t_bound,
                        grid_start,
                        grid_end,
                    },
                ));
            }
            if !matches!(
                config.native_execution,
                Lsode2NativeExecutionConfig::NativeSolve { .. }
            ) {
                return Err(Lsode2Error::Sampling(
                    Lsode2SamplingError::UnsupportedExecutionRoute,
                ));
            }
        }
        if config.dense_history_config.is_some()
            && !matches!(
                config.native_execution,
                Lsode2NativeExecutionConfig::NativeSolve { .. }
            )
        {
            return Err(Lsode2Error::Sampling(
                Lsode2SamplingError::UnsupportedExecutionRoute,
            ));
        }
        let resolved_plan = config.resolve_plan();
        let sample_grid = config.sample_grid.clone();

        let mut options = BdfSolverOptions::for_bdf(
            config.eq_system.clone(),
            config.values.clone(),
            config.arg.clone(),
            config.t0,
            config.y0.clone(),
            config.t_bound,
            config.max_step,
            config.rtol,
            config.atol,
            config.jac_sparsity.clone(),
            config.vectorized,
            config.first_step,
        )
        .with_max_bdf_order(config.controller.max_bdf_order)
        .with_generated_backend_config(config.backend.generated_backend.clone())
        .with_symbolic_assembly_backend(match config.residual_jacobian_source {
            Lsode2ResidualJacobianSource::Symbolic { assembly, .. } => match assembly {
                Lsode2SymbolicAssemblyBackend::ExprLegacy => IvpSymbolicAssemblyBackend::ExprLegacy,
                Lsode2SymbolicAssemblyBackend::AtomView => IvpSymbolicAssemblyBackend::AtomView,
            },
            Lsode2ResidualJacobianSource::Analytical => IvpSymbolicAssemblyBackend::ExprLegacy,
        })
        .with_lambdify_execution_policy(config.lambdify_execution_policy);
        if let Some(parameters) = config.equation_parameters.clone() {
            options = options.with_equation_parameters(parameters);
        }
        if let Some(values) = config.equation_parameter_values.clone() {
            options = options.with_equation_parameter_values(values);
        }

        let mut inner = BdfOdeSolver::new_with_options(options);
        if let Some(legacy_stop_conditions) = bridge_compatible_stop_conditions(&config) {
            inner.set_stop_condition(legacy_stop_conditions);
        }
        install_native_jacobian_factory(&mut inner, &config);
        install_linear_backend_factory(&mut inner, resolved_plan.linear_solver.to_backend());

        let controller_capabilities = controller_execution_capabilities(&config);
        Ok(Self {
            algorithm: Lsode2AlgorithmController::new_with_capabilities(
                config.controller,
                controller_capabilities,
            ),
            config,
            resolved_plan,
            inner,
            backend_prepared: false,
            bridge_prepared: false,
            native_callbacks: None,
            native_statistics: Lsode2NativeStatistics::default(),
            native_step_probe: None,
            native_integration_preview: None,
            native_integration_solve: None,
            native_override_status: None,
            native_override_result: None,
            last_native_failure_state: None,
            last_native_switch_telemetry: None,
            switch_telemetry_hints: Lsode2SwitchTelemetryHints::default(),
            logging_level: SolverLogLevel::Off,
            state_bounds: None,
            events: None,
            sample_grid,
            sampled_result: None,
        })
    }

    /// Sets the Rust-side message threshold for this solver. Enabled messages
    /// are persisted to the shared timestamped solver log.
    pub fn set_logging_level(&mut self, level: SolverLogLevel) {
        self.logging_level = level;
        self.inner.set_logging_level(level);
    }

    /// Builder-style per-instance logging configuration.
    pub fn with_logging_level(mut self, level: SolverLogLevel) -> Self {
        self.set_logging_level(level);
        self
    }

    /// Returns the per-instance Rust logging threshold.
    pub fn logging_level(&self) -> SolverLogLevel {
        self.logging_level
    }

    /// Prepare event expressions for the native LSODE2 accepted-step route.
    /// Bridge/probe routes are rejected because their accepted trajectory does
    /// not expose this solver's native continuous interpolant contract.
    pub fn try_set_events(
        &mut self,
        definitions: Vec<IvpEventDefinition>,
        options: IvpEventOptions,
    ) -> Result<(), Lsode2Error> {
        if !matches!(
            self.config.native_execution,
            Lsode2NativeExecutionConfig::NativeSolve { .. }
        ) {
            return Err(Lsode2Error::UnsupportedBackend(
                "LSODE2 events require the native_solve execution route",
            ));
        }
        let parameters = self
            .config
            .equation_parameters
            .as_deref()
            .unwrap_or_default();
        let prepared = PreparedIvpEvents::prepare(
            definitions,
            &self.config.arg,
            &self.config.values,
            parameters,
        )
        .map_err(Lsode2Error::EventConfiguration)?;
        let parameter_values = self
            .config
            .equation_parameter_values
            .as_ref()
            .map_or(&[][..], DVector::as_slice);
        let events = IvpEventMonitor::new(
            prepared,
            options,
            parameter_values,
            self.config.values.len(),
        )
        .map_err(Lsode2Error::EventEvaluation)?;
        self.events = Some(events);
        Ok(())
    }

    pub fn clear_events(&mut self) {
        self.events = None;
    }

    pub fn events_configured(&self) -> bool {
        self.events.is_some()
    }

    /// Configure solver-native output sampling. This is supported only by the
    /// accepted-step NativeSolve route and must be set before preparation.
    pub fn try_set_sample_grid(&mut self, grid: SampleGrid) -> Result<(), Lsode2SamplingError> {
        if self.backend_prepared || self.bridge_prepared {
            return Err(Lsode2SamplingError::MustBeConfiguredBeforePreparation);
        }
        if !matches!(
            self.config.native_execution,
            Lsode2NativeExecutionConfig::NativeSolve { .. }
        ) {
            return Err(Lsode2SamplingError::UnsupportedExecutionRoute);
        }
        let (grid_start, grid_end) = grid.interval();
        if (grid_start, grid_end) != (self.config.t0, self.config.t_bound) {
            return Err(Lsode2SamplingError::IntervalMismatch {
                configured_start: self.config.t0,
                configured_end: self.config.t_bound,
                grid_start,
                grid_end,
            });
        }
        self.sample_grid = Some(grid);
        self.config.sample_grid = self.sample_grid.clone();
        self.sampled_result = None;
        Ok(())
    }

    pub fn clear_sample_grid(&mut self) {
        self.sample_grid = None;
        self.config.sample_grid = None;
        self.sampled_result = None;
    }

    pub fn with_sample_grid(mut self, grid: SampleGrid) -> Result<Self, Lsode2SamplingError> {
        self.try_set_sample_grid(grid)?;
        Ok(self)
    }

    /// Borrow the optional solver-native sampled output without copying.
    pub fn sampled_result_ref(&self) -> Option<(&DVector<f64>, &DMatrix<f64>)> {
        self.sampled_result
            .as_ref()
            .map(|(times, states)| (times, states))
    }

    /// Borrow the bounded native dense history retained for the last solve.
    pub fn dense_history_ref(&self) -> Option<&NordsieckDenseHistory> {
        self.native_integration_solve
            .as_ref()
            .and_then(|summary| summary.dense_history.as_ref())
    }

    /// Evaluate arbitrary ordered times covered by the retained native history.
    pub fn sample_dense_history_at(
        &self,
        times: &[f64],
    ) -> Result<DMatrix<f64>, Lsode2SamplingError> {
        self.dense_history_ref()
            .ok_or(Lsode2SamplingError::DenseHistory(
                DenseHistoryError::NoRetainedSegments,
            ))?
            .sample_at(times)
            .map_err(Lsode2SamplingError::DenseHistory)
    }

    pub fn supports_event_monitor(&self) -> bool {
        matches!(
            self.config.native_execution,
            Lsode2NativeExecutionConfig::NativeSolve { .. }
        )
    }

    pub fn event_occurrences(&self) -> Option<&[IvpEventOccurrence]> {
        self.events.as_ref().map(IvpEventMonitor::occurrences)
    }

    pub(crate) fn reset_event_attempt(&mut self) {
        if let Some(events) = &mut self.events {
            events.reset_attempt();
        }
    }

    pub(crate) fn clear_last_native_failure_state(&mut self) {
        self.last_native_failure_state = None;
    }

    pub(crate) fn last_native_failure_state(&self) -> Option<&Lsode2NativePartialState> {
        self.last_native_failure_state.as_ref()
    }

    pub(crate) fn retain_native_limits_failure(&mut self) {
        let Some(summary) = self.native_integration_solve.as_ref().filter(|summary| {
            summary.termination_kind == Lsode2NativeTerminationKind::LimitsExhausted
        }) else {
            return;
        };
        self.last_native_failure_state = Some(Lsode2NativePartialState {
            final_t: summary.final_t,
            final_h: summary.final_h,
            final_y: summary.final_y.clone(),
            accepted_t_history: summary.accepted_t_history.clone(),
            accepted_y_history: summary.accepted_y_history.clone(),
            attempted_steps: summary.attempted_steps,
            accepted_steps: summary.accepted_steps,
            rejected_steps: summary.rejected_steps,
            total_iterations: summary.total_iterations,
        });
        self.native_override_result = None;
        self.sampled_result = None;
    }

    pub fn config(&self) -> &Lsode2ProblemConfig {
        &self.config
    }

    /// Configure optional hard bounds for all callback states before prepare.
    ///
    /// The guard covers native LSODE2 trial states and the BDF bridge route.
    /// An out-of-bounds state is returned as a typed error before the user
    /// callback evaluates it; bounds do not clip or project solver states.
    pub fn try_set_state_bounds(
        &mut self,
        bounds: Option<IvpStateBounds>,
    ) -> Result<(), Lsode2Error> {
        if self.backend_prepared {
            return Err(Lsode2Error::StateBoundsMustBeSetBeforePreparation);
        }
        if let Some(bounds) = &bounds {
            bounds
                .validate_dimension(self.config.y0.len())
                .map_err(Lsode2Error::StateBoundsConfiguration)?;
            if let Some(violation) = bounds.violation(self.config.t0, self.config.y0.as_slice()) {
                return Err(Lsode2Error::StateBoundViolation(violation));
            }
        }
        self.inner
            .try_set_state_bounds(bounds.clone())
            .map_err(Lsode2Error::Bridge)?;
        self.state_bounds = bounds;
        Ok(())
    }

    pub fn with_state_bounds(mut self, bounds: IvpStateBounds) -> Result<Self, Lsode2Error> {
        self.try_set_state_bounds(Some(bounds))?;
        Ok(self)
    }

    /// Replaces the structural problem configuration transactionally.
    ///
    /// A replacement invalidates prepared callbacks, generated bridges,
    /// Jacobian layouts and solver factors. The candidate is fully validated
    /// and constructed before it replaces `self`, so a failed reconfiguration
    /// leaves the current prepared solver usable and untouched.
    pub fn reconfigure(&mut self, config: Lsode2ProblemConfig) -> Result<(), Lsode2Error> {
        let replacement = Self::new(config)?;
        *self = replacement;
        Ok(())
    }

    /// Restarts a prepared LSODE2 runtime from a new state and interval.
    ///
    /// The BDF bridge retains prepared symbolic/generated callbacks and only
    /// rebuilds mutable integration history, Jacobian values, and factors.
    /// Native callback state and lifecycle telemetry remain attached to the
    /// same prepared model.
    pub fn try_restart_with_initial_state(
        &mut self,
        t0: f64,
        y0: DVector<f64>,
        t_bound: f64,
    ) -> Result<(), Lsode2Error> {
        if !t0.is_finite() || !t_bound.is_finite() || t0 == t_bound {
            return Err(Lsode2Error::InvalidConfig(
                "restart interval must be finite and nonzero".to_string(),
            ));
        }
        if y0.is_empty() || y0.iter().any(|value| !value.is_finite()) {
            return Err(Lsode2Error::InvalidConfig(
                "restart state must be nonempty and finite".to_string(),
            ));
        }
        if y0.len() != self.config.y0.len() {
            return Err(Lsode2Error::InvalidConfig(
                "restart state dimension differs from the prepared problem".to_string(),
            ));
        }
        if let Some(bounds) = &self.state_bounds {
            if let Some(violation) = bounds.violation(t0, y0.as_slice()) {
                return Err(Lsode2Error::StateBoundViolation(violation));
            }
        }
        if let Some(grid) = &self.sample_grid {
            let (grid_start, grid_end) = grid.interval();
            if (grid_start, grid_end) != (t0, t_bound) {
                return Err(Lsode2Error::Sampling(
                    Lsode2SamplingError::IntervalMismatch {
                        configured_start: t0,
                        configured_end: t_bound,
                        grid_start,
                        grid_end,
                    },
                ));
            }
        }

        // The LSODE facade may have prepared only its native callback layer.
        // The restart path delegates mutable integration state to the BDF
        // bridge, so make that bridge prepared before handing it the segment.
        self.prepare()?;
        self.prepare_bridge()?;
        self.inner
            .try_restart_with_initial_state(t0, y0.clone(), t_bound)
            .map_err(|error| Lsode2Error::InvalidConfig(error.to_string()))?;
        self.config.t0 = t0;
        self.config.y0 = y0;
        self.config.t_bound = t_bound;
        self.native_override_result = None;
        self.native_override_status = None;
        self.native_integration_preview = None;
        self.native_integration_solve = None;
        self.sampled_result = None;
        Ok(())
    }

    /// Starts a fresh solve from a new initial state on the configured
    /// interval, retaining the current parameter binding and prepared route.
    pub fn try_solve_with_initial_state(
        &mut self,
        y0: DVector<f64>,
    ) -> Result<Lsode2SolveSummary, Lsode2Error> {
        let (t0, t_bound) = (self.config.t0, self.config.t_bound);
        self.try_restart_with_initial_state(t0, y0, t_bound)?;
        self.solve_with_summary()
    }

    /// Returns the generated-backend resolver after preparation.
    ///
    /// AOT preparation may publish a new resolver snapshot inside the BDF
    /// engine. Exposing that snapshot lets process-isolated producers publish
    /// provenance without rebuilding the artifact in a consumer process.
    pub fn generated_backend_config(
        &self,
    ) -> &crate::symbolic::symbolic_ivp_generated::SymbolicIvpGeneratedBackendConfig {
        self.inner.generated_backend_config()
    }

    /// Returns the typed opt-in telemetry snapshot for the current solve.
    ///
    /// The snapshot remains available after a typed solve error, which allows
    /// callers to inspect the partial lifecycle leading to the failure.
    pub fn telemetry_snapshot(&self) -> IvpTelemetrySnapshot {
        self.config.telemetry.snapshot()
    }

    /// Prepares symbolic residual/Jacobian callbacks and linear backend wiring.
    ///
    /// This is separated from [`Self::solve`] so benchmark and diagnostic code
    /// can measure backend preparation independently from time integration.
    /// Repeated calls are cheap no-ops unless a future mutator invalidates the
    /// prepared backend.
    pub fn prepare(&mut self) -> Result<(), Lsode2Error> {
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        if !self.backend_prepared {
            let _prepare_scope = self
                .config
                .telemetry
                .scoped_cold_stage(IvpColdStage::SolverPreparation);
            let started = Instant::now();
            let bridge_required_before_solve = matches!(
                self.config.native_execution,
                Lsode2NativeExecutionConfig::BridgeSolve
                    | Lsode2NativeExecutionConfig::Disabled
                    | Lsode2NativeExecutionConfig::ProbeBeforeBridge { .. }
            );
            {
                let _native_scope = self
                    .config
                    .telemetry
                    .scoped_cold_stage(IvpColdStage::NativeCallbackPreparation);
                self.native_callbacks =
                    Lsode2NativeStepEngine::prepare_callbacks_for_config(&self.config)
                        .map_err(Lsode2Error::from)?
                        .map(|callbacks| match &self.state_bounds {
                            Some(bounds) => callbacks.with_state_bounds(bounds.clone()),
                            None => callbacks,
                        });
            }
            if bridge_required_before_solve {
                self.prepare_bridge()?;
            }
            // Callback preparation may update the shared snapshot while
            // compiling individual residual/Jacobian components. Publish the
            // selected route only after the complete native preparation so a
            // later compatibility callback cannot overwrite AOT provenance.
            self.config
                .telemetry
                .set_execution(telemetry_execution_for_config(&self.config));
            self.native_statistics
                .record_backend_prepare_duration(started.elapsed());
            self.native_statistics
                .sync_from_bridge(&self.inner.get_statistics());
            self.backend_prepared = true;
        }
        Ok(())
    }

    fn prepare_bridge(&mut self) -> Result<(), Lsode2Error> {
        if !self.bridge_prepared {
            let _bridge_scope = self
                .config
                .telemetry
                .scoped_cold_stage(IvpColdStage::BridgePreparation);
            if self.config.backend.jacobian_backend == Lsode2JacobianBackend::SymbolicGenerated {
                if let Some(callbacks) = self.native_callbacks.as_ref() {
                    let residual = callbacks.bridge_residual();
                    let parameter_values_handle = callbacks.parameter_values_handle();
                    let jacobian_factory = callbacks.bridge_jacobian_factory();
                    self.inner.set_prepared_generated_callbacks(
                        residual,
                        parameter_values_handle,
                        jacobian_factory,
                    );
                }
            }
            self.inner.try_generate()?;
            self.bridge_prepared = true;
        }
        Ok(())
    }

    pub fn is_prepared(&self) -> bool {
        self.backend_prepared
    }

    pub fn solve(&mut self) -> Result<(), Lsode2Error> {
        self.solve_internal(None)
    }

    /// Runs LSODE2 with cooperative cancellation at native accepted-step
    /// boundaries or through the BDF bridge's native safe checkpoint.
    pub fn solve_with_cancellation_token(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<(), Lsode2Error> {
        self.solve_internal(Some(cancellation))
    }

    fn solve_internal(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Lsode2Error> {
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        self.sampled_result = None;
        self.last_native_failure_state = None;
        if let Some(events) = self.events.as_mut() {
            events.reset_attempt();
            let parameter_values = self
                .config
                .equation_parameter_values
                .as_ref()
                .map_or(&[][..], DVector::as_slice);
            events
                .set_parameters(parameter_values)
                .map_err(Lsode2Error::EventEvaluation)?;
        }
        if let Some(callbacks) = &self.native_callbacks {
            callbacks.clear_state_bound_violation();
        }
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            let route = match self.config.native_execution {
                Lsode2NativeExecutionConfig::BridgeSolve
                | Lsode2NativeExecutionConfig::Disabled => Lsode2CancellationRoute::BdfBridge,
                Lsode2NativeExecutionConfig::NativeSolve { .. }
                | Lsode2NativeExecutionConfig::ProbeBeforeBridge { .. } => {
                    Lsode2CancellationRoute::NativeIntegration
                }
            };
            return Err(self.cancelled_from_current_state(
                route,
                self.config.t0,
                self.config.y0.as_slice(),
                &[self.config.t0],
                &[self.config.y0.as_slice().to_vec()],
            ));
        }
        self.native_integration_preview = None;
        self.native_integration_solve = None;
        let mut decision = self.algorithm_switch_decision_stateful();
        self.algorithm.record_switch_decision(decision);
        self.native_statistics.record_algorithm_decision(&decision);
        match self.config.native_execution {
            Lsode2NativeExecutionConfig::NativeSolve {
                max_step_attempts,
                max_accepted_steps,
            } => {
                self.prepare()?;
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    return Err(self.cancelled_from_current_state(
                        Lsode2CancellationRoute::NativeIntegration,
                        self.config.t0,
                        self.config.y0.as_slice(),
                        &[self.config.t0],
                        &[self.config.y0.as_slice().to_vec()],
                    ));
                }
                if self.should_run_switch_probe_before_full_native_solve(decision) {
                    self.run_switch_probe_before_full_native_solve(decision, cancellation)?;
                    decision = self.algorithm_switch_decision_stateful();
                    self.algorithm.record_switch_decision(decision);
                    self.native_statistics.record_algorithm_decision(&decision);
                }
                let _solve_scope = self.config.telemetry.scoped_warm_stage(IvpWarmStage::Solve);
                let started = Instant::now();
                let limits =
                    Lsode2NativeIntegrationLimits::new(max_step_attempts, max_accepted_steps);
                let maybe_solve_summary =
                    if self.config.controller.mode == Lsode2ControllerMode::AutomaticAdamsBdf {
                        self.run_native_integration_internal_with_method_and_cancellation(
                            limits,
                            true,
                            None,
                            cancellation,
                            true,
                            self.sample_grid.clone(),
                            true,
                        )?
                    } else {
                        let native_method = native_method_for_decision(&decision);
                        self.run_native_integration_internal_with_method_and_cancellation(
                            limits,
                            false,
                            Some(native_method),
                            cancellation,
                            true,
                            self.sample_grid.clone(),
                            true,
                        )?
                    };
                if let Some(solve_summary) = maybe_solve_summary {
                    self.native_step_probe =
                        Some(native_step_probe_from_integration_summary(&solve_summary));
                    let _result_assembly_scope = self
                        .config
                        .telemetry
                        .scoped_warm_stage(IvpWarmStage::NativeResultAssembly);
                    self.native_override_result =
                        Some(native_result_from_integration_summary(&solve_summary));
                    self.native_override_status = Some(
                        status_for_native_termination_kind(solve_summary.termination_kind)
                            .to_string(),
                    );
                    if let (Some(times), Some(rows)) = (
                        solve_summary.sampled_t_history.as_ref(),
                        solve_summary.sampled_y_history.as_ref(),
                    ) {
                        let expected_values = times
                            .len()
                            .checked_mul(self.config.values.len())
                            .ok_or_else(|| {
                                Lsode2Error::Sampling(
                                    Lsode2SamplingError::SampleBufferSizeOverflow {
                                        times: times.len(),
                                        variables: self.config.values.len(),
                                    },
                                )
                            })?;
                        if expected_values != rows.len() {
                            return Err(Lsode2Error::Sampling(
                                Lsode2SamplingError::InconsistentSampleBuffers {
                                    times: times.len(),
                                    expected_values,
                                    actual_values: rows.len(),
                                },
                            ));
                        }
                        let values =
                            DMatrix::from_row_slice(times.len(), self.config.values.len(), rows);
                        self.sampled_result = Some((DVector::from_vec(times.clone()), values));
                    }
                    self.native_integration_solve = Some(solve_summary);
                    self.native_statistics
                        .record_solve_duration(started.elapsed());
                    return Ok(());
                }
                if self.sample_grid.is_some() {
                    return Err(Lsode2Error::Sampling(
                        Lsode2SamplingError::UnsupportedExecutionRoute,
                    ));
                }
                if self.events.is_some() {
                    return Err(Lsode2Error::UnsupportedBackend(
                        "LSODE2 native integration did not provide an event-capable route; bridge fallback is disabled when events are configured",
                    ));
                }
                // Keep bridge path reachable as an explicit fallback when
                // native faithful integration is unavailable for a given route.
                self.prepare_bridge()?;
                self.native_step_probe = self.run_native_step_probe()?;
            }
            Lsode2NativeExecutionConfig::BridgeSolve | Lsode2NativeExecutionConfig::Disabled => {
                self.prepare()?;
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    return Err(self.cancelled_from_current_state(
                        Lsode2CancellationRoute::BdfBridge,
                        self.config.t0,
                        self.config.y0.as_slice(),
                        &[self.config.t0],
                        &[self.config.y0.as_slice().to_vec()],
                    ));
                }
                self.native_step_probe = self.run_native_step_probe()?;
            }
            Lsode2NativeExecutionConfig::ProbeBeforeBridge {
                max_step_attempts,
                max_accepted_steps,
            } => {
                self.prepare()?;
                let native_method = native_method_for_decision(&decision);
                let preview = self.run_native_integration_internal_with_method_and_cancellation(
                    Lsode2NativeIntegrationLimits::new(max_step_attempts, max_accepted_steps),
                    false,
                    Some(native_method),
                    cancellation,
                    false,
                    None,
                    false,
                )?;
                self.native_integration_preview = preview.clone();
                self.native_step_probe = preview
                    .as_ref()
                    .map(native_step_probe_from_integration_summary);
                // ProbeBeforeBridge must always continue to the bridge solve path.
            }
        }

        let started = Instant::now();
        let _solve_scope = self.config.telemetry.scoped_warm_stage(IvpWarmStage::Solve);
        let bridge_accepted_before = self.native_statistics.bridge_accepted_steps;
        let bridge_solve_calls_before = self.native_statistics.bridge_solve_calls;
        let bridge_result = match cancellation {
            Some(cancellation) => self
                .inner
                .try_solve_with_cancellation_token(cancellation.clone()),
            None => self.inner.try_solve(),
        };
        if let Some(violation) = self
            .native_callbacks
            .as_ref()
            .and_then(PreparedNativeCallbacks::take_state_bound_violation)
        {
            return Err(Lsode2Error::StateBoundViolation(violation));
        }
        if let Err(error) = bridge_result {
            self.native_statistics
                .sync_from_bridge(&self.inner.get_statistics());
            match error {
                BdfSolveError::Cancelled { snapshot } => {
                    return Err(self.cancelled_from_bridge_snapshot(&snapshot));
                }
                BdfSolveError::Configuration(
                    crate::numerical::BDF::BDF_solver::BdfConfigurationError::StateBoundViolation(
                        violation,
                    ),
                )
                | BdfSolveError::Step(
                    crate::numerical::BDF::BDF_solver::BdfStepError::StateBoundViolation(violation),
                ) => return Err(Lsode2Error::StateBoundViolation(violation)),
                other => return Err(Lsode2Error::Bridge(other)),
            }
        }
        self.native_statistics
            .record_solve_duration(started.elapsed());
        self.native_statistics
            .sync_from_bridge(&self.inner.get_statistics());
        self.native_override_status = None;
        self.native_override_result = None;
        // The BDF telemetry may be disabled, but this facade still knows that
        // it invoked the bridge solve and must report that lifecycle event.
        self.native_statistics.bridge_solve_calls = self
            .native_statistics
            .bridge_solve_calls
            .max(bridge_solve_calls_before.saturating_add(1));
        let bridge_accepted_after = self.inner.get_result().0.len();
        self.native_statistics.bridge_accepted_steps = bridge_accepted_after;
        let accepted_steps_delta = bridge_accepted_after.saturating_sub(bridge_accepted_before);
        self.algorithm
            .record_accepted_steps_for_switch_probe(accepted_steps_delta);
        Ok(())
    }

    fn cancelled_from_current_state(
        &self,
        route: Lsode2CancellationRoute,
        current_time: f64,
        current_state: &[f64],
        accepted_times: &[f64],
        accepted_states: &[Vec<f64>],
    ) -> Lsode2Error {
        Lsode2Error::Cancelled {
            snapshot: Box::new(Lsode2CancelledSnapshot {
                route,
                current_time,
                current_state: current_state.to_vec(),
                accepted_times: accepted_times.to_vec(),
                accepted_states: accepted_states.to_vec(),
                native_statistics: self.native_statistics(),
                callback_statistics: self.statistics(),
                telemetry: self.telemetry_snapshot(),
            }),
        }
    }

    fn cancelled_from_native_partial(&self, partial: Lsode2NativePartialState) -> Lsode2Error {
        self.cancelled_from_current_state(
            Lsode2CancellationRoute::NativeIntegration,
            partial.final_t,
            &partial.final_y,
            &partial.accepted_t_history,
            &partial.accepted_y_history,
        )
    }

    fn cancelled_from_bridge_snapshot(&self, bdf: &BdfCancelledSnapshot) -> Lsode2Error {
        let (times, values) = self.inner.get_result_ref();
        let accepted_times = if times.is_empty() {
            vec![bdf.current_time]
        } else {
            times.as_slice().to_vec()
        };
        let accepted_states = if values.nrows() == 0 {
            vec![bdf.current_state.clone()]
        } else {
            (0..values.nrows())
                .map(|row| values.row(row).iter().copied().collect())
                .collect()
        };
        self.cancelled_from_current_state(
            Lsode2CancellationRoute::BdfBridge,
            bdf.current_time,
            &bdf.current_state,
            &accepted_times,
            &accepted_states,
        )
    }

    /// Solves the problem and returns a compact diagnostics/result snapshot.
    pub fn solve_with_summary(&mut self) -> Result<Lsode2SolveSummary, Lsode2Error> {
        self.solve()?;
        Ok(self.summary())
    }

    pub fn solve_panicking(&mut self) {
        self.solve().expect("LSODE2 solve should succeed");
    }

    pub fn get_result(&self) -> (DVector<f64>, DMatrix<f64>) {
        let (times, values) = self.result_ref();
        (times.clone(), values.clone())
    }

    /// Borrow the retained time-by-state result without cloning large arrays.
    pub fn get_result_ref(&self) -> (&DVector<f64>, &DMatrix<f64>) {
        self.result_ref()
    }

    /// Moves the current accepted trajectory out for an explicit transaction
    /// commit, avoiding a second full trajectory allocation.
    pub(crate) fn take_result(&mut self) -> (DVector<f64>, DMatrix<f64>) {
        match self.native_override_result.take() {
            Some(result) => result,
            None => self.inner.take_result(),
        }
    }

    fn result_ref(&self) -> (&DVector<f64>, &DMatrix<f64>) {
        match self.native_override_result.as_ref() {
            Some((times, values)) => (times, values),
            None => self.inner.get_result_ref(),
        }
    }

    /// Converts the current LSODE2 result into the unified postprocessing dataset.
    pub fn postprocess_dataset(&self) -> Result<PostprocessDataset, PostprocessError> {
        let (axis, values) = self.get_result();
        PostprocessDataset::new(
            self.config.arg.clone(),
            self.config.values.clone(),
            axis,
            values,
        )
    }

    /// Executes a declarative postprocessing plan using the modern facade.
    pub fn execute_postprocessing(
        &self,
        plan: &PostprocessPlan,
    ) -> Result<PostprocessReport, PostprocessError> {
        let dataset = self.postprocess_dataset()?;
        plan.execute(&dataset)
    }

    pub fn status(&self) -> &str {
        self.native_override_status
            .as_deref()
            .unwrap_or_else(|| self.inner.get_status())
    }

    /// Compatibility status accessor for older examples. New code should use
    /// [`Self::status`] and handle the solver-owned string directly.
    pub fn get_status(&self) -> Option<String> {
        Some(self.status().to_owned())
    }

    pub fn statistics(&self) -> IvpBackendStatistics {
        let bridge = self.inner.get_statistics();
        let bridge_has_activity = bridge.solve_calls > 0
            || bridge.step_calls > 0
            || bridge.residual_calls > 0
            || bridge.jacobian_calls > 0;
        if bridge_has_activity {
            return bridge;
        }

        let native = &self.native_statistics;
        let native_has_activity = native.solve_calls > 0
            || native.backend_prepare_calls > 0
            || native.native_step_attempts > 0
            || native.native_residual_calls > 0
            || native.native_jacobian_calls > 0
            || native.native_linear_solve_calls > 0;
        if !native_has_activity {
            return bridge;
        }

        IvpBackendStatistics {
            backend_prepare_calls: native
                .backend_prepare_calls
                .max(native.bridge_prepare_calls),
            backend_prepare_ms_total: if native.backend_prepare_ms_total > 0.0 {
                native.backend_prepare_ms_total
            } else {
                native.bridge_prepare_ms_total
            },
            solve_calls: native.solve_calls.max(native.bridge_solve_calls),
            solve_ms_total: if native.solve_ms_total > 0.0 {
                native.solve_ms_total
            } else {
                native.bridge_solve_ms_total
            },
            integration_loop_ms_total: bridge.integration_loop_ms_total,
            bdf_step_ms_total: bridge.bdf_step_ms_total,
            output_collection_ms_total: bridge.output_collection_ms_total,
            result_assembly_ms_total: bridge.result_assembly_ms_total,
            linear_factorization_ms_total: bridge.linear_factorization_ms_total,
            linear_matrix_assembly_ms_total: bridge.linear_matrix_assembly_ms_total,
            linear_solve_ms_total: bridge.linear_solve_ms_total,
            bdf_step_snapshot_ms_total: 0.0,
            bdf_step_predictor_setup_ms_total: 0.0,
            bdf_newton_rhs_assembly_ms_total: 0.0,
            bdf_newton_correction_norm_ms_total: 0.0,
            bdf_newton_state_update_ms_total: 0.0,
            bdf_step_error_estimate_ms_total: 0.0,
            bdf_step_nordsieck_update_ms_total: 0.0,
            step_calls: native.bridge_step_calls.max(native.native_step_attempts),
            accepted_steps_total: bridge.accepted_steps_total,
            candidate_step_attempts_total: bridge.candidate_step_attempts_total,
            rejected_step_attempts_total: bridge.rejected_step_attempts_total,
            bdf_order_changes_total: 0,
            linear_solve_attempts_total: bridge.linear_solve_attempts_total,
            nonlinear_solve_calls: native.bridge_nonlinear_solve_calls.max(
                native.native_nonlinear_converged_count + native.native_nonlinear_continue_count,
            ),
            nonlinear_iterations_total: native.bridge_nonlinear_iterations_total,
            residual_calls: native
                .bridge_residual_calls
                .max(native.native_residual_calls),
            residual_ms_total: if native.native_residual_ms_total > 0.0 {
                native.native_residual_ms_total
            } else {
                native.bridge_residual_ms_total
            },
            jacobian_calls: native
                .bridge_jacobian_calls
                .max(native.native_jacobian_calls),
            jacobian_ms_total: if native.native_jacobian_ms_total > 0.0 {
                native.native_jacobian_ms_total
            } else {
                native.bridge_jacobian_ms_total
            },
            bdf_nfev_total: native.bridge_bdf_nfev_total,
            bdf_njev_total: native
                .bridge_bdf_njev_total
                .max(native.native_jacobian_calls),
            bdf_nlu_total: native
                .bridge_bdf_nlu_total
                .max(native.native_linear_solve_calls),
        }
    }

    /// Compatibility statistics accessor for older examples. The native API
    /// returns a concrete snapshot because a prepared solver always owns one.
    pub fn get_statistics(&self) -> Option<IvpBackendStatistics> {
        Some(self.statistics())
    }

    /// Returns LSODE2-native statistics collected at the facade level.
    ///
    /// During the current bridge milestone this includes:
    /// - explicit LSODE2 prepare/solve timings,
    /// - Adams/BDF controller decisions,
    /// - a synchronized mirror of bridge/BDF backend counters.
    ///
    /// Future native LSODE2 steps will additionally populate native step,
    /// nonlinear, Jacobian-refresh, and explicit linear-solve counters here.
    pub fn native_statistics(&self) -> Lsode2NativeStatistics {
        self.native_statistics.clone()
    }

    pub fn native_step_probe(&self) -> Option<&Lsode2NativeStepProbeSummary> {
        self.native_step_probe.as_ref()
    }

    pub fn native_integration_preview(&self) -> Option<&Lsode2NativeIntegrationSummary> {
        self.native_integration_preview.as_ref()
    }

    pub fn native_integration_solve(&self) -> Option<&Lsode2NativeIntegrationSummary> {
        self.native_integration_solve.as_ref()
    }

    /// Runs the current native sparse/banded step engine for a bounded number
    /// of step attempts and returns its multi-step summary.
    pub fn run_native_integration_preview(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        self.run_native_integration_probe(limits)
    }

    /// Preferred API name for a bounded native-step integration probe.
    pub fn run_native_integration_probe(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        self.run_native_integration_internal(limits, true)
    }

    pub fn run_native_integration_preview_for_family(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
        family: Lsode2MethodFamily,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        self.run_native_integration_probe_for_family(limits, family)
    }

    /// Preferred API name for a bounded native-step integration probe with an
    /// explicit method family override.
    pub fn run_native_integration_probe_for_family(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
        family: Lsode2MethodFamily,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        let method = match family {
            Lsode2MethodFamily::Bdf => Lsode2NativeStepMethod::BdfLike,
            Lsode2MethodFamily::Adams => Lsode2NativeStepMethod::AdamsLike,
        };
        self.run_native_integration_internal_with_method(limits, true, Some(method))
    }

    fn run_native_integration_internal(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
        record_decision: bool,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        self.run_native_integration_internal_with_method(limits, record_decision, None)
    }

    fn run_native_integration_internal_with_method(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
        record_decision: bool,
        method_override: Option<Lsode2NativeStepMethod>,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        self.run_native_integration_internal_with_method_and_cancellation(
            limits,
            record_decision,
            method_override,
            None,
            false,
            None,
            false,
        )
    }

    fn run_native_integration_internal_with_method_and_cancellation(
        &mut self,
        limits: Lsode2NativeIntegrationLimits,
        record_decision: bool,
        method_override: Option<Lsode2NativeStepMethod>,
        cancellation: Option<&CancellationToken>,
        include_events: bool,
        sample_grid: Option<SampleGrid>,
        primary_solve: bool,
    ) -> Result<Option<Lsode2NativeIntegrationSummary>, Lsode2Error> {
        let lsoda_probe_flow_enabled = self.lsoda_probe_flow_enabled();
        let decision = if record_decision {
            self.algorithm_switch_decision_stateful()
        } else {
            self.algorithm_switch_decision()
        };
        if record_decision {
            self.algorithm.record_switch_decision(decision);
            self.native_statistics.record_algorithm_decision(&decision);
        }
        let method = method_override.unwrap_or_else(|| native_method_for_decision(&decision));
        let events = include_events
            .then_some(&mut self.events)
            .and_then(Option::as_mut);
        let mut probe_config = None;
        if !include_events && self.config.dense_history_config.is_some() {
            let mut probe = self.config.clone();
            probe.dense_history_config = None;
            probe_config = Some(probe);
        }
        let integration_config = probe_config.as_ref().unwrap_or(&self.config);
        let outcome = if lsoda_probe_flow_enabled
            && record_decision
            && method_override.is_none()
            && self.config.controller.mode == Lsode2ControllerMode::AutomaticAdamsBdf
        {
            let config = integration_config;
            let algorithm = &mut self.algorithm;
            let native_statistics = &mut self.native_statistics;
            let last_native_switch_telemetry = &mut self.last_native_switch_telemetry;
            let switch_telemetry_hints = self.switch_telemetry_hints;
            let policy = |report: &Lsode2NativeStepAttemptReport,
                          current: Lsode2NativeStepMethod| {
                let family = method_family_from_native_step_method(current);
                native_statistics
                    .record_native_method_cost_sample(family, report.iterations.max(1) as f64);
                *last_native_switch_telemetry = Some(report.telemetry);
                if report.accepted() {
                    algorithm.record_accepted_steps_for_switch_probe(1);
                }
                let mut telemetry = Lsode2SwitchTelemetry::default()
                    .with_accepted_steps(native_statistics.native_step_accepts + 1)
                    .with_rejected_steps(
                        native_statistics.native_step_rejects_error_test
                            + native_statistics.native_step_rejects_nonlinear,
                    )
                    .with_convergence_failures(native_statistics.native_step_rejects_nonlinear)
                    .with_adams_cost_samples(native_statistics.native_adams_cost_samples)
                    .with_bdf_cost_samples(native_statistics.native_bdf_cost_samples);
                if let Some(cost) = native_statistics.adams_step_cost_estimate() {
                    telemetry = telemetry.with_adams_step_cost_estimate(cost);
                }
                if let Some(cost) = native_statistics.bdf_step_cost_estimate() {
                    telemetry = telemetry.with_bdf_step_cost_estimate(cost);
                }
                if telemetry
                    .stiffness_ratio
                    .is_none_or(|ratio| !ratio.is_finite() || ratio <= 0.0)
                {
                    telemetry.stiffness_ratio = report.telemetry.stiffness_ratio;
                }
                if telemetry.adams_step_size_cap_estimate.is_none() {
                    telemetry.adams_step_size_cap_estimate =
                        report.telemetry.adams_step_size_cap_estimate;
                }
                if telemetry.bdf_step_size_cap_estimate.is_none() {
                    telemetry.bdf_step_size_cap_estimate =
                        report.telemetry.bdf_step_size_cap_estimate;
                }
                telemetry = switch_telemetry_hints.apply_to(telemetry);
                let decision = algorithm.switch_decision_stateful(telemetry);
                algorithm.record_switch_decision_at(decision, report.accepted_t());
                native_statistics.record_algorithm_decision(&decision);
                decision.executed_family().map(native_method_for_family)
            };
            run_native_integration_for_method_with_policy_optional_callbacks_events_and_samples(
                config,
                limits,
                method,
                self.native_callbacks.as_ref(),
                policy,
                cancellation,
                events,
                sample_grid.as_ref(),
                primary_solve,
            )
            .map_err(Lsode2Error::from)?
        } else {
            let callbacks = self.native_callbacks.as_ref();
            run_native_integration_for_method_with_policy_optional_callbacks_events_and_samples(
                integration_config,
                limits,
                method,
                callbacks,
                |_, _| None,
                cancellation,
                events,
                sample_grid.as_ref(),
                primary_solve,
            )
            .map_err(Lsode2Error::from)?
        };
        if let Some(summary) = &outcome.summary {
            let family = method_family_from_native_step_method(method);
            let cost =
                integration_method_cost_estimate(&outcome.statistics, summary.accepted_steps);
            if lsoda_probe_flow_enabled {
                self.native_statistics
                    .record_native_method_cost_sample(family, cost);
                for report in &summary.attempt_reports {
                    self.absorb_native_switch_telemetry(report.telemetry);
                }
            }
        }
        merge_native_statistics(&mut self.native_statistics, &outcome.statistics);
        self.last_native_failure_state = outcome.failed_state;
        if let Some(violation) = outcome.state_bound_violation {
            return Err(Lsode2Error::StateBoundViolation(violation));
        }
        if let Some(error) = outcome.event_error {
            return Err(Lsode2Error::EventScan(error));
        }
        if let Some(partial) = outcome.cancelled_state {
            return Err(self.cancelled_from_native_partial(partial));
        }
        if lsoda_probe_flow_enabled {
            if let Some(summary) = &outcome.summary {
                self.algorithm
                    .record_accepted_steps_for_switch_probe(summary.accepted_steps);
            }
        }
        Ok(outcome.summary)
    }

    fn lsoda_probe_flow_enabled(&self) -> bool {
        self.config.controller.mode == Lsode2ControllerMode::AutomaticAdamsBdf
    }

    pub fn statistics_report(&self) -> String {
        format!(
            "{} | {}",
            self.inner.statistics_report(),
            self.native_statistics.table_report()
        )
    }

    pub fn bdf_max_order_cap(&self) -> usize {
        // NativeSolve deliberately does not materialize the bridge BDF
        // instance.  Reading the low-level default in that state used to
        // report 5 even when the public controller was capped at a lower
        // order.  The configured cap is the stable API contract for both
        // native and bridge execution; once the bridge exists it receives
        // this same value during generation.
        self.config.controller.max_bdf_order
    }

    pub fn bdf_current_order(&self) -> usize {
        self.inner.bdf_current_order()
    }

    pub fn bdf_equal_step_count(&self) -> usize {
        self.inner.bdf_equal_step_count()
    }

    pub fn algorithm_snapshot(&self) -> Lsode2AlgorithmSnapshot {
        self.algorithm.snapshot_with_bdf_runtime(
            Some(self.bdf_current_order()),
            Some(self.bdf_max_order_cap()),
            Some(self.bdf_equal_step_count()),
        )
    }

    /// Returns the current controller method-family decision for current
    /// runtime telemetry.
    ///
    /// This method makes the active Adams/BDF decision and any temporary
    /// fallback visible without forcing users to inspect the full solve
    /// summary.
    pub fn algorithm_switch_decision(&self) -> Lsode2SwitchDecision {
        self.algorithm
            .switch_decision(self.algorithm_switch_telemetry_from_runtime())
    }

    fn algorithm_switch_decision_stateful(&mut self) -> Lsode2SwitchDecision {
        let telemetry = self.algorithm_switch_telemetry_from_runtime();
        self.algorithm.switch_decision_stateful(telemetry)
    }

    /// Returns the controller decision for explicit telemetry.
    ///
    /// Story tests and future adaptive integration code can use this to probe
    /// the same policy with suspected-stiffness or convergence-failure signals.
    pub fn algorithm_switch_decision_with_telemetry(
        &self,
        telemetry: Lsode2SwitchTelemetry,
    ) -> Lsode2SwitchDecision {
        self.algorithm.switch_decision(telemetry)
    }

    fn algorithm_switch_telemetry_from_runtime(&self) -> Lsode2SwitchTelemetry {
        let accepted_steps = self
            .native_statistics
            .native_step_accepts
            .max(self.native_statistics.bridge_accepted_steps);
        let rejected_steps = self.native_statistics.native_step_rejects_error_test
            + self.native_statistics.native_step_rejects_nonlinear;
        let convergence_failures = self.native_statistics.native_step_rejects_nonlinear;

        let mut telemetry = Lsode2SwitchTelemetry::default()
            .with_accepted_steps(accepted_steps)
            .with_rejected_steps(rejected_steps)
            .with_convergence_failures(convergence_failures);
        if let Some(cost) = self.native_statistics.adams_step_cost_estimate() {
            telemetry = telemetry.with_adams_step_cost_estimate(cost);
        }
        if let Some(cost) = self.native_statistics.bdf_step_cost_estimate() {
            telemetry = telemetry.with_bdf_step_cost_estimate(cost);
        }
        telemetry = telemetry
            .with_adams_cost_samples(self.native_statistics.native_adams_cost_samples)
            .with_bdf_cost_samples(self.native_statistics.native_bdf_cost_samples);
        if let Some(native) = self.last_native_switch_telemetry {
            if telemetry.stiffness_ratio.is_none() {
                telemetry.stiffness_ratio = native.stiffness_ratio;
            }
            if telemetry.adams_step_size_cap_estimate.is_none() {
                telemetry.adams_step_size_cap_estimate = native.adams_step_size_cap_estimate;
            }
            if telemetry.bdf_step_size_cap_estimate.is_none() {
                telemetry.bdf_step_size_cap_estimate = native.bdf_step_size_cap_estimate;
            }
        }
        self.switch_telemetry_hints.apply_to(telemetry)
    }

    fn should_run_switch_probe_before_full_native_solve(
        &self,
        decision: Lsode2SwitchDecision,
    ) -> bool {
        self.config.controller.mode == Lsode2ControllerMode::AutomaticAdamsBdf
            && (decision.reason == Lsode2SwitchReason::SwitchProbeWarmup
                || decision.reason == Lsode2SwitchReason::InsufficientCostEvidence)
            && !decision.uses_fallback
            && decision.executed_family().is_some()
    }

    fn probe_method_for_switch_choreography(
        &self,
        decision: &Lsode2SwitchDecision,
    ) -> Lsode2NativeStepMethod {
        if decision.reason != Lsode2SwitchReason::InsufficientCostEvidence {
            return native_method_for_decision(decision);
        }

        let min_samples = self.config.controller.min_cost_samples_for_switch.max(1);
        let adams_samples = self.native_statistics.native_adams_cost_samples;
        let bdf_samples = self.native_statistics.native_bdf_cost_samples;

        // Strictly targeted evidence collection:
        // when cost-evidence gate is the only blocker, probe the family that
        // is currently missing samples, instead of always running symmetric
        // cross-family probes.
        if adams_samples < min_samples && bdf_samples >= min_samples {
            return Lsode2NativeStepMethod::AdamsLike;
        }
        if bdf_samples < min_samples && adams_samples >= min_samples {
            return Lsode2NativeStepMethod::BdfLike;
        }

        native_method_for_decision(decision)
    }

    fn probe_limits_for_switch_choreography(
        &self,
        decision: &Lsode2SwitchDecision,
    ) -> Lsode2NativeIntegrationLimits {
        if decision.reason == Lsode2SwitchReason::SwitchProbeWarmup {
            // ICOUNT-like warmup gate: consume enough accepted steps to open
            // probe window deterministically in one bounded integration pass.
            let probe_accepted_steps = self
                .config
                .controller
                .method_switch_probe_steps
                .saturating_add(1)
                .max(1);
            let probe_attempt_steps = probe_accepted_steps.saturating_mul(4).max(1);
            return Lsode2NativeIntegrationLimits::new(probe_attempt_steps, probe_accepted_steps);
        }

        // Cost-evidence gate: collect one additional accepted sample from the
        // targeted family.
        Lsode2NativeIntegrationLimits::new(8, 1)
    }

    fn run_switch_probe_before_full_native_solve(
        &mut self,
        decision: Lsode2SwitchDecision,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Lsode2Error> {
        // LSODA-first choreography:
        // - warmup gate: run one bounded probe to open the ICOUNT-like window;
        // - cost-evidence gate: run one targeted probe for the missing family.
        let limits = self.probe_limits_for_switch_choreography(&decision);
        let probe_method = self.probe_method_for_switch_choreography(&decision);
        let _probe_summary = self.run_native_integration_internal_with_method_and_cancellation(
            limits,
            false,
            Some(probe_method),
            cancellation,
            true,
            None,
            false,
        )?;
        // The controller probe is auxiliary work, not the user's solve.
        // Let terminal events bound the probe safely, then discard its event
        // occurrences so the real integration starts with fresh event history.
        if let Some(events) = self.events.as_mut() {
            events.reset_attempt();
        }
        Ok(())
    }

    /// Builds a snapshot from the current solver result and statistics.
    ///
    /// This is useful for story/benchmark tables: callers do not need to know
    /// the internal `(t_result, y_result)` layout just to print final values and
    /// counters.
    pub fn summary(&self) -> Lsode2SolveSummary {
        let _summary_scope = self
            .config
            .telemetry
            .scoped_warm_stage(IvpWarmStage::Summary);
        let (t, y) = self.result_ref();
        let final_t = (!t.is_empty()).then(|| t[t.len() - 1]);
        let final_y = (y.nrows() > 0).then(|| {
            DVector::from_iterator(y.ncols(), (0..y.ncols()).map(|col| y[(y.nrows() - 1, col)]))
        });
        let max_abs_solution = y.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let statistics = self.statistics();
        let native_statistics = self.native_statistics();
        let status = self.status().to_string();
        let evaluation_telemetry =
            Lsode2EvaluationTelemetry::from_statistics(&status, &statistics, &native_statistics);

        Lsode2SolveSummary {
            method: self.config.method.label(),
            jacobian_backend: self.config.backend.jacobian_backend.label(),
            linear_solver_backend: self.resolved_plan.linear_solver.label(),
            linear_solver_reason: self.resolved_plan.linear_solver_reason,
            resolved_source: self.resolved_plan.source.label(),
            resolved_structure: self.resolved_plan.structure.label(),
            status,
            time_points: t.len(),
            variable_count: y.ncols(),
            final_t,
            final_y,
            max_abs_solution,
            algorithm: self.algorithm_snapshot(),
            statistics,
            native_statistics,
            evaluation_telemetry,
            native_step_probe: self.native_step_probe.clone(),
            native_integration_preview: self.native_integration_preview.clone(),
            native_integration_solve: self.native_integration_solve.clone(),
            native_termination_kind: self
                .native_integration_solve
                .as_ref()
                .map(|summary| summary.termination_kind.label()),
        }
    }

    /// Updates numeric values for symbolic equation parameters.
    ///
    /// Prepared residual/Jacobian callbacks keep a shared numeric parameter
    /// binding, so a rebind does not rebuild symbolic plans or compiled
    /// artifacts. The next solve creates fresh mutable integration state while
    /// retaining the immutable callback plan.
    pub fn set_parameter_values(&mut self, values: DVector<f64>) -> Result<(), Lsode2Error> {
        let expected = self
            .config
            .equation_parameters
            .as_ref()
            .map_or(0, |parameters| parameters.len());
        if expected != values.len() {
            return Err(Lsode2Error::GeneratedBackend(
                IvpBackendError::ParameterCountMismatch {
                    expected,
                    actual: values.len(),
                },
            ));
        }

        self.config.equation_parameter_values = Some(values.clone());
        self.inner.set_parameter_values(values.clone())?;
        if let Some(callbacks) = self.native_callbacks.as_ref() {
            callbacks
                .rebind_parameter_values(&values)
                .map_err(Lsode2Error::from)?;
        }
        self.config.telemetry.record_parameter_bind();
        Ok(())
    }

    /// Starts a fresh solve from a new initial state using the configured time
    /// interval. Prepared symbolic callbacks and generated artifacts are reused.
    pub fn try_solve_with_parameter_values(
        &mut self,
        y0: DVector<f64>,
        values: DVector<f64>,
    ) -> Result<Lsode2SolveSummary, Lsode2Error> {
        let t0 = self.config.t0;
        let t_bound = self.config.t_bound;
        self.try_solve_with_parameter_values_in_interval(t0, y0, t_bound, values)
    }

    /// Starts a fresh solve from a new initial state and interval while
    /// retaining the prepared symbolic/AOT route.
    pub fn try_solve_with_parameter_values_in_interval(
        &mut self,
        t0: f64,
        y0: DVector<f64>,
        t_bound: f64,
        values: DVector<f64>,
    ) -> Result<Lsode2SolveSummary, Lsode2Error> {
        self.set_parameter_values(values)?;
        self.try_restart_with_initial_state(t0, y0, t_bound)?;
        self.solve()?;
        Ok(self.summary())
    }

    fn run_native_step_probe(
        &mut self,
    ) -> Result<Option<Lsode2NativeStepProbeSummary>, Lsode2Error> {
        let outcome = match self.native_callbacks.as_ref() {
            Some(callbacks) => {
                run_native_step_preflight_with_prepared_callbacks(&self.config, callbacks)
            }
            None => run_native_step_preflight(&self.config),
        }
        .map_err(Lsode2Error::from)?;
        merge_native_statistics(&mut self.native_statistics, &outcome.statistics);
        if let Some(summary) = outcome.summary.as_ref() {
            if self.lsoda_probe_flow_enabled() {
                self.absorb_native_switch_telemetry(summary.telemetry);
            }
        }
        Ok(outcome.summary)
    }

    fn absorb_native_switch_telemetry(&mut self, telemetry: Lsode2SwitchTelemetry) {
        self.last_native_switch_telemetry = Some(telemetry);
        self.switch_telemetry_hints.absorb(telemetry);
    }
}

pub(super) fn telemetry_execution_for_config(
    config: &Lsode2ProblemConfig,
) -> IvpTelemetryExecution {
    match config.residual_jacobian_source {
        Lsode2ResidualJacobianSource::Symbolic {
            execution: Lsode2SymbolicExecutionMode::Aot { .. },
            ..
        } => IvpTelemetryExecution::Aot,
        Lsode2ResidualJacobianSource::Symbolic {
            execution: Lsode2SymbolicExecutionMode::PreparedAtom,
            ..
        } => IvpTelemetryExecution::PreparedAtom,
        Lsode2ResidualJacobianSource::Symbolic { .. }
        | Lsode2ResidualJacobianSource::Analytical => IvpTelemetryExecution::Lambdify,
    }
}

fn native_method_for_decision(decision: &Lsode2SwitchDecision) -> Lsode2NativeStepMethod {
    // Mirror controller choreography: execute the family that is actually
    // runnable on the current path (fallback-aware), not merely preferred.
    // This keeps native stepping aligned with controller fallback semantics.
    let family = decision
        .executed_family()
        .unwrap_or(decision.preferred_family);
    native_method_for_family(family)
}

fn native_method_for_family(family: Lsode2MethodFamily) -> Lsode2NativeStepMethod {
    match family {
        Lsode2MethodFamily::Adams => Lsode2NativeStepMethod::AdamsLike,
        Lsode2MethodFamily::Bdf => Lsode2NativeStepMethod::BdfLike,
    }
}

fn method_family_from_native_step_method(method: Lsode2NativeStepMethod) -> Lsode2MethodFamily {
    match method {
        Lsode2NativeStepMethod::BdfLike => Lsode2MethodFamily::Bdf,
        Lsode2NativeStepMethod::AdamsLike => Lsode2MethodFamily::Adams,
    }
}

fn integration_method_cost_estimate(
    run_stats: &Lsode2NativeStatistics,
    accepted_steps: usize,
) -> f64 {
    let acc = accepted_steps.max(1) as f64;
    let residual_density = run_stats.native_residual_calls as f64 / acc;
    let jacobian_density = run_stats.native_jacobian_calls as f64 / acc;
    let linear_density = run_stats.native_linear_solve_calls as f64 / acc;
    let nonlinear_reject_density = run_stats.native_step_rejects_nonlinear as f64 / acc;
    let correction_continue_density = run_stats.native_nonlinear_continue_count as f64 / acc;
    residual_density
        + 2.0 * jacobian_density
        + 2.5 * linear_density
        + 1.5 * nonlinear_reject_density
        + 0.5 * correction_continue_density
}

fn merge_native_statistics(dst: &mut Lsode2NativeStatistics, src: &Lsode2NativeStatistics) {
    dst.native_step_attempts += src.native_step_attempts;
    dst.native_step_accepts += src.native_step_accepts;
    dst.native_step_rejects_error_test += src.native_step_rejects_error_test;
    dst.native_step_rejects_nonlinear += src.native_step_rejects_nonlinear;
    dst.native_nonlinear_continue_count += src.native_nonlinear_continue_count;
    dst.native_nonlinear_converged_count += src.native_nonlinear_converged_count;
    dst.native_nonlinear_diverged_count += src.native_nonlinear_diverged_count;
    dst.native_nonlinear_iteration_limit_count += src.native_nonlinear_iteration_limit_count;
    dst.native_stale_jacobian_retry_count += src.native_stale_jacobian_retry_count;
    dst.native_jacobian_refresh_requests += src.native_jacobian_refresh_requests;
    dst.native_linear_solve_calls += src.native_linear_solve_calls;
    dst.native_linear_solve_ms_total += src.native_linear_solve_ms_total;
    dst.native_residual_calls += src.native_residual_calls;
    dst.native_residual_ms_total += src.native_residual_ms_total;
    dst.native_jacobian_calls += src.native_jacobian_calls;
    dst.native_jacobian_ms_total += src.native_jacobian_ms_total;
    dst.native_jcur_current_count += src.native_jcur_current_count;
    dst.native_jcur_stale_count += src.native_jcur_stale_count;
    dst.native_ipup_up_to_date_count += src.native_ipup_up_to_date_count;
    dst.native_ipup_needs_update_count += src.native_ipup_needs_update_count;
    dst.native_predictor_ipup_trigger_none_count += src.native_predictor_ipup_trigger_none_count;
    dst.native_predictor_ipup_trigger_predictor_rc_ccmax_count +=
        src.native_predictor_ipup_trigger_predictor_rc_ccmax_count;
    dst.native_predictor_ipup_trigger_predictor_msbp_count +=
        src.native_predictor_ipup_trigger_predictor_msbp_count;
    dst.native_predictor_ipup_trigger_predictor_rc_ccmax_and_msbp_count +=
        src.native_predictor_ipup_trigger_predictor_rc_ccmax_and_msbp_count;
    dst.native_predictor_ipup_trigger_failure_path_count +=
        src.native_predictor_ipup_trigger_failure_path_count;
    dst.native_ipup_trigger_none_count += src.native_ipup_trigger_none_count;
    dst.native_ipup_trigger_predictor_rc_ccmax_count +=
        src.native_ipup_trigger_predictor_rc_ccmax_count;
    dst.native_ipup_trigger_predictor_msbp_count += src.native_ipup_trigger_predictor_msbp_count;
    dst.native_ipup_trigger_predictor_rc_ccmax_and_msbp_count +=
        src.native_ipup_trigger_predictor_rc_ccmax_and_msbp_count;
    dst.native_ipup_trigger_failure_path_count += src.native_ipup_trigger_failure_path_count;
    dst.native_kflag_ok_count += src.native_kflag_ok_count;
    dst.native_kflag_error_test_failure_count += src.native_kflag_error_test_failure_count;
    dst.native_kflag_repeated_error_test_failure_count +=
        src.native_kflag_repeated_error_test_failure_count;
    dst.native_kflag_convergence_failure_count += src.native_kflag_convergence_failure_count;
    dst.native_kflag_repeated_convergence_failure_count +=
        src.native_kflag_repeated_convergence_failure_count;
    dst.native_icf_none_count += src.native_icf_none_count;
    dst.native_icf_refresh_requested_count += src.native_icf_refresh_requested_count;
    dst.native_icf_refresh_did_not_recover_count += src.native_icf_refresh_did_not_recover_count;
    dst.native_iret_normal_flow_count += src.native_iret_normal_flow_count;
    dst.native_iret_rescale_history_count += src.native_iret_rescale_history_count;
    dst.native_iret_retry_after_error_test_failure_count +=
        src.native_iret_retry_after_error_test_failure_count;
    dst.native_iret_restart_with_derivative_refresh_count +=
        src.native_iret_restart_with_derivative_refresh_count;
    dst.native_redo_none_count += src.native_redo_none_count;
    dst.native_redo_corrector_refresh_same_step_count +=
        src.native_redo_corrector_refresh_same_step_count;
    dst.native_redo_corrector_failure_retry_count += src.native_redo_corrector_failure_retry_count;
    dst.native_redo_error_test_retry_count += src.native_redo_error_test_retry_count;
    dst.native_redo_repeated_error_reset_count += src.native_redo_repeated_error_reset_count;
    dst.native_redo_history_or_step_size_changed_count +=
        src.native_redo_history_or_step_size_changed_count;
    dst.native_ialth_zero_count += src.native_ialth_zero_count;
    dst.native_ialth_positive_count += src.native_ialth_positive_count;
    dst.native_ialth_sum += src.native_ialth_sum;
}

fn native_step_probe_from_integration_summary(
    summary: &Lsode2NativeIntegrationSummary,
) -> Lsode2NativeStepProbeSummary {
    Lsode2NativeStepProbeSummary {
        outcome: summary.last_report.outcome_label(),
        accepted: summary.last_report.accepted(),
        iterations: summary.total_iterations,
        attempted_steps: summary.attempted_steps,
        accepted_steps: summary.accepted_steps,
        rejected_steps: summary.rejected_steps,
        t_trial: summary.first_report.predicted.t_trial,
        h_trial: summary.first_report.predicted.h_trial,
        final_t: summary.final_t,
        final_h: summary.final_h,
        telemetry: summary.last_report.telemetry,
    }
}

fn native_result_from_integration_summary(
    summary: &Lsode2NativeIntegrationSummary,
) -> (DVector<f64>, DMatrix<f64>) {
    let t_result = DVector::from_vec(summary.accepted_t_history.clone());
    let rows = summary.accepted_y_history.len();
    let cols = summary.accepted_y_history.first().map_or(0, Vec::len);
    let mut y_result = DMatrix::zeros(rows, cols);
    for (row, values) in summary.accepted_y_history.iter().enumerate() {
        for (col, value) in values.iter().copied().enumerate() {
            y_result[(row, col)] = value;
        }
    }
    (t_result, y_result)
}

fn status_for_native_termination_kind(kind: Lsode2NativeTerminationKind) -> &'static str {
    match kind {
        Lsode2NativeTerminationKind::ReachedTBound
        | Lsode2NativeTerminationKind::ReachedStopCondition
        | Lsode2NativeTerminationKind::ReachedTBoundAndStopCondition => "finished_native_faithful",
        Lsode2NativeTerminationKind::ReachedTerminalEvent => "finished_native_terminal_event",
        Lsode2NativeTerminationKind::LimitsExhausted => "finished_native_faithful_partial",
    }
}

fn validate_supported_backend_routes(config: &Lsode2ProblemConfig) -> Result<(), Lsode2Error> {
    match config.backend.jacobian_backend {
        Lsode2JacobianBackend::SymbolicGenerated => {}
        Lsode2JacobianBackend::AnalyticClosure => {
            if config.analytical_callbacks.is_none() {
                return Err(Lsode2Error::InvalidConfig(
                    "LSODE2 analytical route requires residual and jacobian callbacks".to_string(),
                ));
            }
            if !matches!(
                config.native_execution,
                Lsode2NativeExecutionConfig::NativeSolve { .. }
            ) {
                return Err(Lsode2Error::UnsupportedBackend(
                    "LSODE2 analytical route is currently native-only; set native_solve execution mode",
                ));
            }
        }
        Lsode2JacobianBackend::FiniteDifference => {
            if config.analytical_callbacks.is_none() {
                return Err(Lsode2Error::InvalidConfig(
                    "LSODE2 finite-difference Jacobian backend requires analytical residual callback route".to_string(),
                ));
            }
            if !matches!(
                config.native_execution,
                Lsode2NativeExecutionConfig::NativeSolve { .. }
            ) {
                return Err(Lsode2Error::UnsupportedBackend(
                    "LSODE2 finite-difference Jacobian backend is currently native-only; set native_solve execution mode",
                ));
            }
        }
    }

    Ok(())
}

fn validate_parameter_config(config: &Lsode2ProblemConfig) -> Result<(), Lsode2Error> {
    match (
        config.equation_parameters.as_ref(),
        config.equation_parameter_values.as_ref(),
    ) {
        (Some(parameters), Some(values)) if parameters.len() != values.len() => Err(
            Lsode2Error::GeneratedBackend(IvpBackendError::ParameterCountMismatch {
                expected: parameters.len(),
                actual: values.len(),
            }),
        ),
        (Some(parameters), None) if !parameters.is_empty() => Err(Lsode2Error::GeneratedBackend(
            IvpBackendError::MissingParameterValues {
                expected: parameters.len(),
            },
        )),
        (None, Some(values)) if !values.is_empty() => Err(Lsode2Error::GeneratedBackend(
            IvpBackendError::ParameterCountMismatch {
                expected: 0,
                actual: values.len(),
            },
        )),
        _ => Ok(()),
    }
}

fn validate_controller_config(config: &Lsode2ProblemConfig) -> Result<(), Lsode2Error> {
    config
        .controller
        .validate()
        .map_err(Lsode2Error::InvalidConfig)?;
    let plan = config
        .controller
        .execution_plan_with_capabilities(controller_execution_capabilities(config));
    if !plan.is_executable_now() {
        return Err(Lsode2Error::UnsupportedBackend(plan.message));
    }
    Ok(())
}

fn validate_stop_condition_config(config: &Lsode2ProblemConfig) -> Result<(), Lsode2Error> {
    for condition in &config.stop_conditions {
        if !condition.target.is_finite() {
            return Err(Lsode2Error::InvalidConfig(format!(
                "LSODE2 stop condition target for `{}` must be finite",
                condition.variable
            )));
        }
        if matches!(condition.comparator, Lsode2StopComparator::AbsDistance)
            && !condition.tolerance.is_finite()
        {
            return Err(Lsode2Error::InvalidConfig(format!(
                "LSODE2 stop condition tolerance for `{}` must be finite",
                condition.variable
            )));
        }
        if !config.values.iter().any(|name| name == &condition.variable) {
            return Err(Lsode2Error::InvalidConfig(format!(
                "LSODE2 stop condition references unknown variable `{}`",
                condition.variable
            )));
        }
    }
    Ok(())
}

fn bridge_compatible_stop_conditions(config: &Lsode2ProblemConfig) -> Option<HashMap<String, f64>> {
    if config.stop_conditions.is_empty() {
        return None;
    }

    // Bridge BDF path supports scalar stop map semantics only.
    // We forward all configured conditions as target values so bridge mode can
    // still stop early when thresholds are approached.
    let mut conditions = HashMap::with_capacity(config.stop_conditions.len());
    for stop in &config.stop_conditions {
        conditions.insert(stop.variable.clone(), stop.target);
    }
    Some(conditions)
}

fn controller_execution_capabilities(
    config: &Lsode2ProblemConfig,
) -> Lsode2ControllerExecutionCapabilities {
    let adams_engine_available = matches!(
        config.native_execution,
        Lsode2NativeExecutionConfig::ProbeBeforeBridge { .. }
            | Lsode2NativeExecutionConfig::NativeSolve { .. }
    ) && matches!(
        config.backend.linear_solver_backend,
        Lsode2LinearSolverBackend::Dense
            | Lsode2LinearSolverBackend::SparseFaer
            | Lsode2LinearSolverBackend::BandedFaithful
    );
    Lsode2ControllerExecutionCapabilities {
        adams_engine_available,
    }
}

fn install_linear_backend_factory(inner: &mut BdfOdeSolver, backend: Lsode2LinearSolverBackend) {
    match backend {
        Lsode2LinearSolverBackend::Dense => {}
        Lsode2LinearSolverBackend::SparseFaer => {
            inner
                .set_bdf_linear_backend_factory(|| Box::new(FaerSparseBdfLinearBackend::default()));
        }
        Lsode2LinearSolverBackend::BandedFaithful => {
            inner.set_bdf_linear_backend_factory(|| {
                Box::new(FaithfulBandedBdfLinearBackend::default())
            });
        }
    }
}

fn install_native_jacobian_factory(inner: &mut BdfOdeSolver, config: &Lsode2ProblemConfig) {
    if config.backend.jacobian_backend != Lsode2JacobianBackend::SymbolicGenerated {
        return;
    }

    let storage = match config.backend.linear_solver_backend {
        Lsode2LinearSolverBackend::Dense => return,
        Lsode2LinearSolverBackend::SparseFaer => NativeJacobianStorage::SparseTriplets,
        Lsode2LinearSolverBackend::BandedFaithful => match config.linear_system_structure {
            Lsode2LinearSystemStructure::BandedAuto => {
                NativeJacobianStorage::Banded { bandwidth: None }
            }
            Lsode2LinearSystemStructure::Banded { kl, ku } => NativeJacobianStorage::Banded {
                bandwidth: Some((kl, ku)),
            },
            _ => NativeJacobianStorage::Banded { bandwidth: None },
        },
    };

    let equations = config.eq_system.clone();
    let variables = config.values.clone();
    let time_arg = config.arg.clone();
    let equation_parameters = config.equation_parameters.clone();
    let equation_parameter_values = config.equation_parameter_values.clone();
    let generated_backend = config.backend.generated_backend.clone();
    let symbolic_assembly_backend = match config.residual_jacobian_source {
        Lsode2ResidualJacobianSource::Symbolic { assembly, .. } => assembly,
        Lsode2ResidualJacobianSource::Analytical => Lsode2SymbolicAssemblyBackend::ExprLegacy,
    };
    let telemetry = config.telemetry.clone();
    let execution_policy = config.lambdify_execution_policy;
    let use_sparse_aot_jacobian = matches!(
        config.residual_jacobian_source,
        Lsode2ResidualJacobianSource::Symbolic {
            execution: Lsode2SymbolicExecutionMode::Aot { .. },
            ..
        }
    );
    inner.set_bdf_native_jacobian_factory(move |parameter_values_handle| {
        if use_sparse_aot_jacobian {
            compile_native_sparse_aot_jacobian_with_parameter_handle_and_telemetry(
                &equations,
                &variables,
                time_arg.as_str(),
                equation_parameters.as_deref(),
                equation_parameter_values.clone(),
                parameter_values_handle,
                storage,
                generated_backend.clone(),
                match symbolic_assembly_backend {
                    Lsode2SymbolicAssemblyBackend::ExprLegacy => {
                        IvpSymbolicAssemblyBackend::ExprLegacy
                    }
                    Lsode2SymbolicAssemblyBackend::AtomView => IvpSymbolicAssemblyBackend::AtomView,
                },
                telemetry.clone(),
            )
            .expect("LSODE2 AOT sparse Jacobian backend should prepare compiled callbacks")
        } else {
            compile_native_symbolic_jacobian_with_parameter_handle_and_telemetry_and_policy(
                &equations,
                &variables,
                time_arg.as_str(),
                equation_parameters.as_deref(),
                parameter_values_handle,
                storage,
                match symbolic_assembly_backend {
                    Lsode2SymbolicAssemblyBackend::ExprLegacy => {
                        IvpSymbolicAssemblyBackend::ExprLegacy
                    }
                    Lsode2SymbolicAssemblyBackend::AtomView => IvpSymbolicAssemblyBackend::AtomView,
                },
                telemetry.clone(),
                execution_policy,
            )
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical::LSODE2::{
        Lsode2ControllerConfig, Lsode2MethodFamily, Lsode2SwitchReason,
    };
    use crate::symbolic::ivp_telemetry::IvpTelemetry;
    use crate::symbolic::symbolic_engine::Expr;

    #[test]
    fn native_prepare_defers_bridge_generation_until_fallback() {
        let telemetry = IvpTelemetry::detailed();
        let config = Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_string()],
            "t".to_string(),
            0.0,
            DVector::from_vec(vec![1.0]),
            1.0,
            0.02,
            1.0e-6,
            1.0e-8,
        )
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(64, 64)
        .with_telemetry(telemetry.clone());
        let mut solver = Lsode2Solver::new(config).expect("native test config should build");

        solver.prepare().expect("native preparation should succeed");

        let snapshot = telemetry.snapshot();
        assert_eq!(
            snapshot.cold_stage(IvpColdStage::SolverPreparation).calls,
            1
        );
        assert_eq!(
            snapshot
                .cold_stage(IvpColdStage::NativeCallbackPreparation)
                .calls,
            1
        );
        assert_eq!(
            snapshot.cold_stage(IvpColdStage::BridgePreparation).calls,
            0
        );
    }

    #[test]
    fn evaluation_telemetry_uses_bridge_scope_for_bridge_bdf_counters() {
        let statistics = IvpBackendStatistics {
            solve_calls: 1,
            step_calls: 7,
            residual_calls: 11,
            residual_ms_total: 1.25,
            jacobian_calls: 5,
            jacobian_ms_total: 0.75,
            bdf_nlu_total: 4,
            ..IvpBackendStatistics::default()
        };
        let mut native = Lsode2NativeStatistics::default();
        native.bridge_accepted_steps = 6;

        let telemetry =
            Lsode2EvaluationTelemetry::from_statistics("finished", &statistics, &native);

        assert_eq!(telemetry.scope, Lsode2TelemetryScope::BridgeBdfCallbacks);
        assert_eq!(telemetry.scope.label(), "bridge_bdf_callbacks");
        assert!(telemetry.scope.counter_note().contains("BDF-level"));
        assert_eq!(telemetry.residual_evaluations, 11);
        assert_eq!(telemetry.jacobian_evaluations, 5);
        assert_eq!(telemetry.linear_solves, 4);
        assert_eq!(telemetry.accepted_steps, 6);
        assert_eq!(telemetry.rejected_steps, 0);
        assert_eq!(telemetry.residual_ms_total, 1.25);
        assert_eq!(telemetry.jacobian_ms_total, 0.75);
        assert_eq!(telemetry.linear_ms_total, 0.0);
    }

    #[test]
    fn evaluation_telemetry_prefers_native_scope_for_faithful_native_runs() {
        let statistics = IvpBackendStatistics {
            solve_calls: 1,
            residual_calls: 999,
            jacobian_calls: 777,
            bdf_nlu_total: 333,
            ..IvpBackendStatistics::default()
        };
        let mut native = Lsode2NativeStatistics::default();
        native.native_step_attempts = 12;
        native.native_step_accepts = 10;
        native.native_step_rejects_error_test = 1;
        native.native_step_rejects_nonlinear = 1;
        native.native_residual_calls = 42;
        native.native_residual_ms_total = 3.5;
        native.native_jacobian_calls = 9;
        native.native_jacobian_ms_total = 2.0;
        native.native_linear_solve_calls = 8;
        native.native_linear_solve_ms_total = 1.25;

        let telemetry = Lsode2EvaluationTelemetry::from_statistics(
            "finished_native_faithful",
            &statistics,
            &native,
        );

        assert_eq!(
            telemetry.scope,
            Lsode2TelemetryScope::NativeFaithfulInnerLoop
        );
        assert_eq!(telemetry.scope.label(), "native_faithful_inner_loop");
        assert!(telemetry.scope.counter_note().contains("inner-loop"));
        assert_eq!(telemetry.residual_evaluations, 42);
        assert_eq!(telemetry.jacobian_evaluations, 9);
        assert_eq!(telemetry.linear_solves, 8);
        assert_eq!(telemetry.accepted_steps, 10);
        assert_eq!(telemetry.rejected_steps, 2);
        assert_eq!(telemetry.residual_ms_total, 3.5);
        assert_eq!(telemetry.jacobian_ms_total, 2.0);
        assert_eq!(telemetry.linear_ms_total, 1.25);
    }

    #[test]
    fn native_method_selector_uses_executable_family_when_fallback_is_active() {
        let decision = Lsode2SwitchDecision {
            preferred_family: Lsode2MethodFamily::Adams,
            executable_family: Some(Lsode2MethodFamily::Bdf),
            uses_fallback: true,
            reason: Lsode2SwitchReason::AdamsEngineUnavailable,
            message: "test fallback",
        };

        let method = native_method_for_decision(&decision);
        assert_eq!(method, Lsode2NativeStepMethod::BdfLike);
    }

    #[test]
    fn native_method_selector_uses_preferred_family_when_executable_is_not_set() {
        let decision = Lsode2SwitchDecision {
            preferred_family: Lsode2MethodFamily::Bdf,
            executable_family: None,
            uses_fallback: false,
            reason: Lsode2SwitchReason::FixedController,
            message: "test fixed controller",
        };

        let method = native_method_for_decision(&decision);
        assert_eq!(method, Lsode2NativeStepMethod::BdfLike);
    }

    #[test]
    fn native_cancellation_keeps_last_accepted_step_and_does_not_build_summary() {
        let config = Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_string()],
            "t".to_string(),
            0.0,
            DVector::from_vec(vec![1.0]),
            1.0,
            0.02,
            1.0e-6,
            1.0e-8,
        )
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(128, 128);
        let token = CancellationToken::new();
        let outcome = super::super::native_integration::
            run_native_integration_for_method_with_policy_and_optional_callbacks(
                &config,
                Lsode2NativeIntegrationLimits::new(128, 128),
                Lsode2NativeStepMethod::BdfLike,
                None,
                |_, _| {
                    token.cancel();
                    None
                },
                Some(&token),
                false,
            )
            .expect("cooperative cancellation is a normal partial outcome");

        assert!(outcome.summary.is_none());
        let partial = outcome.cancelled_state.expect("partial state is retained");
        assert_eq!(partial.accepted_steps, 1);
        assert_eq!(partial.accepted_t_history.len(), 2);
        assert_eq!(partial.accepted_y_history.len(), 2);
        assert!(partial.final_t > config.t0);
        assert_eq!(partial.final_y.len(), 1);
    }

    #[test]
    fn pre_cancelled_native_solve_returns_typed_snapshot_without_result_publication() {
        let config = Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_string()],
            "t".to_string(),
            0.0,
            DVector::from_vec(vec![1.0]),
            1.0,
            0.02,
            1.0e-6,
            1.0e-8,
        )
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(128, 128);
        let mut solver = Lsode2Solver::new(config).expect("solver configuration is valid");
        let previous = solver.get_result();
        let token = CancellationToken::new();
        token.cancel();

        let error = solver
            .solve_with_cancellation_token(&token)
            .expect_err("pre-cancelled solve must not begin");
        let Lsode2Error::Cancelled { snapshot } = error else {
            panic!("expected typed cancellation error");
        };
        assert_eq!(snapshot.route, Lsode2CancellationRoute::NativeIntegration);
        assert_eq!(snapshot.current_time, 0.0);
        assert_eq!(snapshot.accepted_times, vec![0.0]);
        assert_eq!(solver.get_result(), previous);
    }

    #[test]
    fn pre_cancelled_bridge_solve_reports_bridge_route_and_keeps_result() {
        let config = Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_string()],
            "t".to_string(),
            0.0,
            DVector::from_vec(vec![1.0]),
            1.0,
            0.02,
            1.0e-6,
            1.0e-8,
        )
        .with_bridge_solve();
        let mut solver = Lsode2Solver::new(config).expect("solver configuration is valid");
        solver.prepare().expect("bridge route should prepare");
        let previous = solver.get_result();
        let token = CancellationToken::new();
        token.cancel();

        let error = solver
            .solve_with_cancellation_token(&token)
            .expect_err("pre-cancelled bridge solve must not start");
        let Lsode2Error::Cancelled { snapshot } = error else {
            panic!("expected typed cancellation error");
        };
        assert_eq!(snapshot.route, Lsode2CancellationRoute::BdfBridge);
        assert_eq!(solver.get_result(), previous);
    }

    #[test]
    fn switch_telemetry_hints_accumulate_cross_family_native_signals() {
        let mut hints = Lsode2SwitchTelemetryHints::default();
        hints.absorb(
            Lsode2SwitchTelemetry::default()
                .with_adams_step_size_cap_estimate(2.5)
                .with_stiffness_ratio(0.7),
        );
        hints.absorb(Lsode2SwitchTelemetry::default().with_bdf_step_size_cap_estimate(1.1));

        let merged = hints.apply_to(
            Lsode2SwitchTelemetry::default()
                .with_accepted_steps(10)
                .with_rejected_steps(1),
        );
        assert_eq!(merged.adams_step_size_cap_estimate, Some(2.5));
        assert_eq!(merged.bdf_step_size_cap_estimate, Some(1.1));
        assert_eq!(merged.stiffness_ratio, Some(0.7));
        assert_eq!(merged.accepted_steps, 10);
        assert_eq!(merged.rejected_steps, 1);
    }

    #[test]
    fn switch_telemetry_hints_drive_dstoda_hold_reason_in_automatic_mode() {
        let mut hints = Lsode2SwitchTelemetryHints::default();
        hints.absorb(
            Lsode2SwitchTelemetry::default()
                .with_adams_step_size_cap_estimate(1.2)
                .with_stiffness_ratio(0.5),
        );
        let telemetry = hints.apply_to(
            Lsode2SwitchTelemetry::default()
                .with_accepted_steps(64)
                .with_rejected_steps(0),
        );

        let decision = Lsode2ControllerConfig::automatic_adams_bdf()
            .switch_decision_with_probe_gate_and_capabilities(
                telemetry,
                Some(true),
                Lsode2ControllerExecutionCapabilities {
                    adams_engine_available: true,
                },
            );

        assert_eq!(decision.preferred_family, Lsode2MethodFamily::Adams);
        assert_eq!(decision.reason, Lsode2SwitchReason::SwitchAdvantageNotMet);
        assert!(decision.message.contains("step-advantage"));
    }

    #[test]
    fn switch_telemetry_hints_keep_stronger_stiffness_and_cap_signals() {
        let mut hints = Lsode2SwitchTelemetryHints::default();
        hints.absorb(
            Lsode2SwitchTelemetry::default()
                .with_stiffness_ratio(0.25)
                .with_adams_step_size_cap_estimate(2.0)
                .with_bdf_step_size_cap_estimate(0.6),
        );
        hints.absorb(
            Lsode2SwitchTelemetry::default()
                .with_stiffness_ratio(0.1)
                .with_adams_step_size_cap_estimate(1.2)
                .with_bdf_step_size_cap_estimate(0.4),
        );

        let merged = hints.apply_to(Lsode2SwitchTelemetry::default());
        assert_eq!(merged.stiffness_ratio, Some(0.25));
        assert_eq!(merged.adams_step_size_cap_estimate, Some(2.0));
        assert_eq!(merged.bdf_step_size_cap_estimate, Some(0.6));
    }

    #[test]
    fn warmup_preprobe_collects_targeted_probe_evidence_without_forced_cross_family_sampling() {
        let mut solver = Lsode2Solver::new(
            Lsode2ProblemConfig::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".to_string()],
                "t".to_string(),
                0.0,
                DVector::from_vec(vec![1.0]),
                1.0,
                0.02,
                1.0e-6,
                1.0e-8,
            )
            .with_native_sparse_faer_backend()
            .with_controller(Lsode2ControllerConfig::automatic_adams_bdf())
            .with_faithful_bdf_solve(512, 256),
        )
        .expect("automatic native config should build");

        // Force current-family context to BDF to exercise the BDF->Adams
        // probe direction in warmup choreography.
        solver
            .algorithm
            .record_switch_decision(Lsode2SwitchDecision {
                preferred_family: Lsode2MethodFamily::Bdf,
                executable_family: Some(Lsode2MethodFamily::Bdf),
                uses_fallback: false,
                reason: Lsode2SwitchReason::StiffnessSuspected,
                message: "test setup",
            });

        assert_eq!(solver.native_statistics.native_adams_cost_samples, 0);
        assert_eq!(solver.native_statistics.native_bdf_cost_samples, 0);

        solver
            .run_switch_probe_before_full_native_solve(
                Lsode2SwitchDecision {
                    preferred_family: Lsode2MethodFamily::Bdf,
                    executable_family: Some(Lsode2MethodFamily::Bdf),
                    uses_fallback: false,
                    reason: Lsode2SwitchReason::SwitchProbeWarmup,
                    message: "test warmup",
                },
                None,
            )
            .expect("warmup probe should run for the active family");

        assert!(
            solver.native_statistics.native_bdf_cost_samples > 0,
            "warmup pre-probe should record BDF cost evidence"
        );
        assert_eq!(
            solver.native_statistics.native_adams_cost_samples, 0,
            "warmup pre-probe should not force cross-family Adams sampling"
        );
        assert!(
            solver.algorithm.switch_state().switch_probe_ready(),
            "warmup pre-probe should open ICOUNT-like switch gate"
        );
    }

    #[test]
    fn insufficient_cost_preprobe_targets_missing_family_without_forced_symmetric_probe() {
        let mut solver = Lsode2Solver::new(
            Lsode2ProblemConfig::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".to_string()],
                "t".to_string(),
                0.0,
                DVector::from_vec(vec![1.0]),
                1.0,
                0.02,
                1.0e-6,
                1.0e-8,
            )
            .with_native_sparse_faer_backend()
            .with_controller(
                Lsode2ControllerConfig::automatic_adams_bdf().with_min_cost_samples_for_switch(3),
            )
            .with_faithful_bdf_solve(512, 256),
        )
        .expect("automatic native config should build");

        solver.native_statistics.native_bdf_cost_samples = 3;
        solver.native_statistics.native_bdf_step_cost_accum = 3.0;
        solver.native_statistics.native_adams_cost_samples = 0;
        solver.native_statistics.native_adams_step_cost_accum = 0.0;

        solver
            .run_switch_probe_before_full_native_solve(
                Lsode2SwitchDecision {
                    preferred_family: Lsode2MethodFamily::Bdf,
                    executable_family: Some(Lsode2MethodFamily::Bdf),
                    uses_fallback: false,
                    reason: Lsode2SwitchReason::InsufficientCostEvidence,
                    message: "test insufficient cost",
                },
                None,
            )
            .expect("insufficient-cost probe should run on missing family");

        assert!(
            solver.native_statistics.native_adams_cost_samples > 0,
            "insufficient-cost probe should collect missing Adams evidence"
        );
        assert!(
            solver.native_statistics.native_bdf_cost_samples >= 3,
            "insufficient-cost probe should not drop existing BDF evidence"
        );
    }
}

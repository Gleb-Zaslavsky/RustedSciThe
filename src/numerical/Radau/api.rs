//! Stable public API for the second-generation Radau implementation.
//!
//! Preparation is explicit and separate from solving.  This makes frontend,
//! matrix layout, parameter-value rebinding, output retention, and telemetry
//! visible policy choices instead of implicit legacy behavior.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::path::PathBuf;

use nalgebra::{DMatrix, DVector};

use crate::numerical::interpolation::trajectory_sampling::SampleGrid;
use crate::numerical::ivp_constraints::{
    IvpStateBoundViolation, IvpStateBounds, IvpStateBoundsConfigError,
};
use crate::numerical::ivp_events::{
    IvpEventDefinition, IvpEventMonitor, IvpEventOccurrence, IvpEventOptions, PreparedIvpEvents,
};
use crate::numerical::logging::{SolverLogGuard, SolverLogLevel};
use crate::symbolic::codegen::codegen_aot_driver::AotCodegenBackend;
use crate::symbolic::codegen::codegen_aot_resolution::AotResolver;
use crate::symbolic::codegen::codegen_runtime_api::ResidualChunkingStrategy;
use crate::symbolic::codegen::codegen_tasks::SparseChunkingStrategy;
use crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile;
use crate::symbolic::ivp_telemetry::{IvpLambdifyExecutionPolicy, IvpTelemetry, IvpTelemetryMode};
use crate::symbolic::substitutions::{SymbolicSubstitutionError, apply_symbolic_substitutions};
use crate::symbolic::symbolic_engine::Expr;
use crate::symbolic::symbolic_ivp::{
    build_expr_legacy_banded_jacobian, build_expr_legacy_sparse_jacobian,
};
use crate::symbolic::symbolic_ivp_generated::{
    SymbolicIvpAotBuildPolicy, SymbolicIvpGeneratedBackendConfig,
};
use crate::symbolic::symexpr_graphs::{Definition, SymbolicSystem, SymbolicSystemError};

use super::new::analytic_jacobian::AnalyticJacobianCallback;
use super::new::aot::AotPlan;
use super::new::callbacks::PreparedSymbolicCallbacks;
use super::new::config::{
    RadauAssembly as InternalAssembly, RadauConfig as InternalConfig,
    RadauExecution as InternalExecution, RadauJacobianSource as InternalJacobianSource,
    RadauMatrixLayout as InternalLayout,
};
use super::new::error::{RadauCancellationState, RadauError as InternalError};
use super::new::finite_difference::FiniteDifferenceJacobianCallback;
use super::new::native_callbacks::{NativeJacobianFn, NativeResidualCallback, NativeResidualFn};
use super::new::output::{RadauOutput, RadauOutputPolicy as InternalOutputPolicy};
use super::new::solver::{
    RadauSolveResult, try_solve_dense_with_callbacks_with_output,
    try_solve_dense_with_callbacks_with_output_and_cancellation,
    try_solve_symbolic_dense_with_output_and_cancellation,
};
use super::new::telemetry::{RadauTelemetry, RadauTelemetryMode as InternalTelemetryMode};
use crate::numerical::CancellationToken;

/// Symbolic frontend used to prepare residual and Jacobian callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauFrontend {
    /// Compile the legacy expression graph into callbacks.
    ExprLegacy,
    /// Convert once to AtomView and keep symbolic work native thereafter.
    AtomViewNative,
}

/// Runtime family used by the public prepared solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauExecution {
    /// Interpret symbolic expressions through the selected Lambdify frontend.
    Lambdify,
    /// Generate and link a native callback artifact through the shared IVP AOT
    /// lifecycle. This route is explicit because it may invoke a toolchain.
    Aot,
    /// Evaluate caller-owned native residual/Jacobian closures.
    ///
    /// This execution mode is selected by [`RadauNativeSolver`] and is not a
    /// symbolic frontend. A residual-only model uses the typed finite-
    /// difference Jacobian adapter.
    NativeCallbacks,
}

/// Matrix storage selected once at preparation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauMatrixLayout {
    Dense,
    Sparse,
    /// Infer the compact band from symbolic state dependencies at preparation.
    BandedAuto,
    /// Use a caller-provided band as a validated structural hint.
    Banded {
        lower: usize,
        upper: usize,
    },
}

/// Jacobian source policy reserved by the numerical contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauJacobianSource {
    Analytic,
    Constant,
    FiniteDifference,
}

/// Collection policy for optional Radau telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauTelemetryMode {
    /// Disable counters and timing scopes.
    Off,
    /// Collect discrete operation counts without reading the clock.
    Counters,
    /// Collect wall-clock durations without discrete operation counts.
    Timings,
    /// Collect both discrete counters and wall-clock durations.
    Detailed,
}

/// Runtime policy for independent residual/Jacobian callback work.
///
/// `Sequential` is the compatibility default. `Parallel` is an explicit
/// force-parallel policy for sufficiently large callback work, while `Auto`
/// uses the shared LSODE2 calibration and falls back to sequential execution
/// when dispatch overhead is unlikely to amortize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauExecutionPolicy {
    Sequential,
    Parallel { min_work: usize },
    Auto { min_work: usize },
}

/// Retained trajectory policy.
#[derive(Debug, Clone, PartialEq)]
pub enum RadauOutputPolicy {
    /// Store no accepted-step history.
    FinalOnly,
    /// Store cubic continuous-output segments for arbitrary interpolation.
    Dense,
    /// Evaluate and retain only these requested times.
    Sampled(Vec<f64>),
}

/// Public AOT lifecycle and code-generation policy.
///
/// The generated-backend configuration is deliberately reused from the shared
/// IVP layer. Radau owns the numerical callback boundary, while that layer
/// owns artifact identity, cache provenance, compiler execution and linked
/// runtime lifetime.
#[derive(Debug, Clone)]
pub struct RadauAotConfig {
    pub generated: SymbolicIvpGeneratedBackendConfig,
}

impl Default for RadauAotConfig {
    fn default() -> Self {
        Self {
            generated: SymbolicIvpGeneratedBackendConfig::default(),
        }
    }
}

impl RadauAotConfig {
    /// Create a default AOT policy using the shared IVP defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build missing artifacts with the release compiler profile.
    pub fn build_if_missing_release(output_parent_dir: impl Into<PathBuf>) -> Self {
        Self {
            generated: SymbolicIvpGeneratedBackendConfig::build_if_missing_release(
                output_parent_dir,
            ),
        }
    }

    /// Require a previously published artifact and never invoke a compiler.
    pub fn require_prebuilt() -> Self {
        Self {
            generated: SymbolicIvpGeneratedBackendConfig::require_prebuilt(),
        }
    }

    /// Always rebuild and link into a fresh release artifact location.
    pub fn rebuild_always_release(output_parent_dir: impl Into<PathBuf>) -> Self {
        let generated = SymbolicIvpGeneratedBackendConfig::new()
            .with_output_parent_dir(Some(output_parent_dir.into()))
            .with_build_policy(SymbolicIvpAotBuildPolicy::RebuildAlways {
                profile: AotBuildProfile::Release,
            })
            .with_c_gcc();
        Self { generated }
    }

    /// Override the resolver used for artifact lookup and publication.
    pub fn with_resolver(mut self, resolver: Option<AotResolver>) -> Self {
        self.generated = self.generated.with_resolver(resolver);
        self
    }

    /// Select the generated source backend used before compilation.
    pub fn with_codegen_backend(mut self, backend: AotCodegenBackend) -> Self {
        self.generated = self.generated.with_aot_codegen_backend(backend);
        self
    }

    /// Select the C compiler command used by the generated backend.
    pub fn with_c_compiler(mut self, compiler: impl Into<String>) -> Self {
        self.generated = self.generated.with_aot_c_compiler(compiler);
        self
    }

    /// Configure residual callback chunking for the generated artifact.
    pub fn with_residual_chunking(mut self, strategy: ResidualChunkingStrategy) -> Self {
        self.generated = self.generated.with_residual_chunking_strategy(strategy);
        self
    }

    /// Configure sparse and compact-banded Jacobian chunking.
    pub fn with_jacobian_chunking(mut self, strategy: SparseChunkingStrategy) -> Self {
        self.generated = self
            .generated
            .with_sparse_jacobian_chunking_strategy(strategy);
        self
    }
}

/// Public solver configuration.
#[derive(Debug, Clone)]
pub struct RadauConfig {
    pub t0: f64,
    pub t_bound: f64,
    pub rtol: f64,
    pub atol: f64,
    pub first_step: Option<f64>,
    pub max_step: f64,
    pub max_steps: usize,
    pub max_newton_iterations: usize,
    pub max_retries: usize,
    pub execution: RadauExecution,
    pub frontend: RadauFrontend,
    pub matrix_layout: RadauMatrixLayout,
    pub jacobian_source: RadauJacobianSource,
    pub telemetry: RadauTelemetryMode,
    /// Logging threshold for solve operations; independent of telemetry.
    pub logging_level: SolverLogLevel,
    /// Callback scheduling policy shared by Lambdify and AOT routes.
    pub execution_policy: RadauExecutionPolicy,
    pub output: RadauOutputPolicy,
    /// Shared AOT lifecycle policy, required when `execution` is `Aot`.
    pub aot: Option<RadauAotConfig>,
}

impl Default for RadauConfig {
    fn default() -> Self {
        Self {
            t0: 0.0,
            t_bound: 1.0,
            rtol: 1e-3,
            atol: 1e-6,
            first_step: None,
            max_step: f64::INFINITY,
            max_steps: 1_000_000,
            max_newton_iterations: 6,
            max_retries: 12,
            execution: RadauExecution::Lambdify,
            frontend: RadauFrontend::ExprLegacy,
            matrix_layout: RadauMatrixLayout::Dense,
            jacobian_source: RadauJacobianSource::Analytic,
            telemetry: RadauTelemetryMode::Off,
            logging_level: SolverLogLevel::Off,
            execution_policy: RadauExecutionPolicy::Sequential,
            output: RadauOutputPolicy::FinalOnly,
            aot: None,
        }
    }
}

/// Symbolic IVP description consumed during preparation.
#[derive(Debug, Clone)]
pub struct RadauProblem {
    residual: Vec<Expr>,
    jacobian: Option<Vec<Expr>>,
    independent_variable: String,
    variables: Vec<String>,
    parameters: Vec<String>,
    substitutions: Vec<(String, Expr)>,
}

impl RadauProblem {
    /// Expands aliases immediately, returning a typed error before preparation.
    /// The older [`Self::with_substitutions`] builder remains available for
    /// deferred validation at `RadauSolver::prepare`.
    pub fn try_with_substitutions<I, N>(
        mut self,
        definitions: I,
    ) -> Result<Self, SymbolicSubstitutionError>
    where
        I: IntoIterator<Item = (N, Expr)>,
        N: Into<String>,
    {
        let definitions = definitions
            .into_iter()
            .map(|(name, expression)| (name.into(), expression))
            .collect::<Vec<_>>();
        let mut reserved = self.variables.clone();
        reserved.push(self.independent_variable.clone());
        reserved.extend(self.parameters.iter().cloned());
        apply_symbolic_substitutions(&mut self.residual, definitions.iter().cloned(), &reserved)?;
        if let Some(jacobian) = &mut self.jacobian {
            apply_symbolic_substitutions(jacobian, definitions, &reserved)?;
        }
        self.substitutions.clear();
        Ok(self)
    }

    /// Create a problem from residual expressions and ordered variable names.
    pub fn new(
        residual: Vec<Expr>,
        variables: Vec<String>,
        independent_variable: impl Into<String>,
    ) -> Self {
        Self {
            residual,
            jacobian: None,
            independent_variable: independent_variable.into(),
            variables,
            parameters: Vec::new(),
            substitutions: Vec::new(),
        }
    }

    /// Add named symbolic expressions that are expanded into the residual and
    /// optional explicit Jacobian during preparation, before frontend
    /// callbacks, structural analysis, differentiation, or AOT compilation.
    ///
    /// Definitions may refer to one another; dependency chains are expanded
    /// recursively. Cycles, duplicate names, and collisions with declared
    /// state/time/parameter names are reported as a typed preparation error.
    /// This is symbolic input convenience, not runtime parameter binding.
    pub fn with_substitutions<I, N>(mut self, definitions: I) -> Self
    where
        I: IntoIterator<Item = (N, Expr)>,
        N: Into<String>,
    {
        self.substitutions = definitions
            .into_iter()
            .map(|(name, expression)| (name.into(), expression))
            .collect();
        self
    }

    /// Supply an explicit row-major symbolic Jacobian for Lambdify or AOT.
    ///
    /// AOT includes this payload in symbolic preparation and artifact identity;
    /// it never silently replaces an explicit Jacobian with one derived from
    /// the residual graph. ExprLegacy Lambdify derives a compact analytic state
    /// Jacobian from the residual when this method is not called and the
    /// analytic Jacobian source is selected.
    pub fn with_jacobian(mut self, jacobian: Vec<Expr>) -> Self {
        self.jacobian = Some(jacobian);
        self
    }

    /// Declare the ordered names of runtime-bound symbolic parameters.
    pub fn with_parameter_names(mut self, parameters: Vec<String>) -> Self {
        self.parameters = parameters;
        self
    }

    /// Legacy name for [`Self::with_parameter_names`].
    #[deprecated(note = "use with_parameter_names; this declares names, not values")]
    pub fn with_parameters(self, parameters: Vec<String>) -> Self {
        self.with_parameter_names(parameters)
    }

    pub fn dimension(&self) -> usize {
        self.residual.len()
    }

    /// Number of state variables declared by this problem.
    ///
    /// This is distinct from [`Self::dimension`], which reports the number of
    /// residual equations. Valid square systems normally have equal counts.
    pub fn state_dimension(&self) -> usize {
        self.variables.len()
    }

    fn apply_substitutions(&mut self) -> Result<(), RadauError> {
        if self.substitutions.is_empty() {
            return Ok(());
        }

        for (name, _) in &self.substitutions {
            if name.is_empty()
                || name == &self.independent_variable
                || self.variables.iter().any(|variable| variable == name)
                || self.parameters.iter().any(|parameter| parameter == name)
            {
                return Err(RadauError::symbolic_substitution(format!(
                    "substitution name `{name}` is empty or conflicts with a declared time, state, or parameter name"
                )));
            }
        }

        let definitions = self
            .substitutions
            .iter()
            .map(|(name, expression)| Definition::new(name.clone(), expression.clone()));
        let system = SymbolicSystem::new(definitions).map_err(symbolic_substitution_error)?;
        let expanded = system.expand_all().map_err(symbolic_substitution_error)?;

        for (name, expression) in expanded {
            for residual in &mut self.residual {
                *residual = residual.substitute_variable(&name, &expression);
            }
            if let Some(jacobian) = &mut self.jacobian {
                for entry in jacobian {
                    *entry = entry.substitute_variable(&name, &expression);
                }
            }
        }
        Ok(())
    }
}

fn symbolic_substitution_error(error: SymbolicSystemError) -> RadauError {
    let message = match error {
        SymbolicSystemError::DuplicateDefinition(name) => {
            format!("symbolic substitution `{name}` is defined more than once")
        }
        SymbolicSystemError::UnknownTarget(name) => {
            format!("symbolic substitution target `{name}` is not defined")
        }
        SymbolicSystemError::CyclicDependency(names) => format!(
            "cyclic symbolic substitutions are not allowed: {}",
            names.join(" -> ")
        ),
    };
    RadauError::symbolic_substitution(message)
}

/// Machine-readable public error category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauErrorKind {
    Cancelled,
    Configuration,
    StateBounds,
    SymbolicSubstitution,
    Callback,
    NonFiniteCallback,
    Shape,
    Newton,
    StepBudget,
    StepUnderflow,
    StepControl,
    Unsupported,
    Workspace,
    LinearSolve,
    Output,
    Event,
    Aot,
}

/// Native stage retained by a public Radau error when the internal failure
/// originated from a stage-classified solver operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauErrorStage {
    Preparation,
    Residual,
    Jacobian,
    Newton,
    LinearSolve,
    StepControl,
    Output,
}

/// Typed public error without exposing internal migration modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadauError {
    kind: RadauErrorKind,
    message: String,
    stage: Option<RadauErrorStage>,
    state_bound_violation: Option<IvpStateBoundViolation>,
}

impl RadauError {
    pub fn kind(&self) -> RadauErrorKind {
        self.kind
    }

    /// Return the native solver stage when the typed failure retained one.
    pub fn stage(&self) -> Option<RadauErrorStage> {
        self.stage
    }

    /// Return the exact component violation for a hard-bounds failure.
    pub fn state_bound_violation(&self) -> Option<IvpStateBoundViolation> {
        self.state_bound_violation
    }

    fn state_bounds_configuration(error: IvpStateBoundsConfigError) -> Self {
        Self {
            kind: RadauErrorKind::Configuration,
            message: error.to_string(),
            stage: Some(RadauErrorStage::Preparation),
            state_bound_violation: None,
        }
    }

    fn symbolic_substitution(message: String) -> Self {
        Self {
            kind: RadauErrorKind::SymbolicSubstitution,
            message,
            stage: None,
            state_bound_violation: None,
        }
    }
}

fn validate_initial_state_bounds(
    bounds: Option<&IvpStateBounds>,
    t0: f64,
    y0: &[f64],
) -> Result<(), RadauError> {
    if let Some(violation) = bounds.and_then(|bounds| bounds.violation(t0, y0)) {
        return Err(InternalError::StateBoundViolation(violation).into());
    }
    Ok(())
}

fn event_setup_error(message: String) -> RadauError {
    RadauError {
        kind: RadauErrorKind::Event,
        message,
        stage: Some(RadauErrorStage::Preparation),
        state_bound_violation: None,
    }
}

impl fmt::Display for RadauError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(formatter)
    }
}

impl Error for RadauError {}

impl From<InternalError> for RadauError {
    fn from(error: InternalError) -> Self {
        let kind = match &error {
            InternalError::InvalidConfiguration(_) => RadauErrorKind::Configuration,
            InternalError::StateBoundViolation(_) => RadauErrorKind::StateBounds,
            InternalError::Callback { .. } => RadauErrorKind::Callback,
            InternalError::NonFiniteCallback { .. } => RadauErrorKind::NonFiniteCallback,
            InternalError::ShapeMismatch { .. } => RadauErrorKind::Shape,
            InternalError::NewtonFailure { .. } => RadauErrorKind::Newton,
            InternalError::StepBudgetExceeded { .. } => RadauErrorKind::StepBudget,
            InternalError::StepUnderflow { .. } => RadauErrorKind::StepUnderflow,
            InternalError::StepControlFailure { .. } => RadauErrorKind::StepControl,
            InternalError::UnsupportedRoute(_) => RadauErrorKind::Unsupported,
            InternalError::AotLifecycle { .. } => RadauErrorKind::Aot,
            InternalError::Cancelled { .. } => RadauErrorKind::Cancelled,
            InternalError::WorkspaceSizeOverflow { .. } => RadauErrorKind::Workspace,
            InternalError::LinearSolveFailure { .. } => RadauErrorKind::LinearSolve,
            InternalError::OutputNotAvailable
            | InternalError::OutputTimeOutsideInterval { .. }
            | InternalError::InvalidDenseOutput => RadauErrorKind::Output,
            InternalError::EventProcessing(_) => RadauErrorKind::Event,
        };
        let stage = match &error {
            InternalError::Callback { stage, .. }
            | InternalError::NonFiniteCallback { stage }
            | InternalError::ShapeMismatch { stage, .. } => Some(match stage {
                super::new::error::RadauStage::Preparation => RadauErrorStage::Preparation,
                super::new::error::RadauStage::Residual => RadauErrorStage::Residual,
                super::new::error::RadauStage::Jacobian => RadauErrorStage::Jacobian,
                super::new::error::RadauStage::Newton => RadauErrorStage::Newton,
                super::new::error::RadauStage::LinearSolve => RadauErrorStage::LinearSolve,
                super::new::error::RadauStage::StepControl => RadauErrorStage::StepControl,
                super::new::error::RadauStage::Output => RadauErrorStage::Output,
            }),
            _ => None,
        };
        Self {
            kind,
            message: error.to_string(),
            stage,
            state_bound_violation: match error {
                InternalError::StateBoundViolation(violation) => Some(violation),
                _ => None,
            },
        }
    }
}

/// Last committed Radau state captured when cooperative cancellation is observed.
#[derive(Debug, Clone, PartialEq)]
pub struct RadauCancellationSnapshot {
    pub t: f64,
    pub y: Vec<f64>,
    pub attempts: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub telemetry: RadauTelemetryReport,
}

/// Last committed Radau state retained for an ordinary native failure.
///
/// This is diagnostic data only and is never returned as a successful
/// `RadauSolution`.
#[derive(Debug, Clone, PartialEq)]
pub struct RadauFailureSnapshot {
    pub t: f64,
    pub y: Vec<f64>,
    pub attempts: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub telemetry: RadauTelemetryReport,
}

/// Failure from a cancellation-aware Radau solve.
#[derive(Debug, Clone, PartialEq)]
pub enum RadauCancellationError {
    Cancelled { snapshot: RadauCancellationSnapshot },
    Solver(RadauError),
}

impl fmt::Display for RadauCancellationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled { snapshot } => write!(
                formatter,
                "Radau solve cancelled after {} accepted steps and {} attempts",
                snapshot.accepted_steps, snapshot.attempts
            ),
            Self::Solver(error) => error.fmt(formatter),
        }
    }
}

impl Error for RadauCancellationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Cancelled { .. } => None,
            Self::Solver(error) => Some(error),
        }
    }
}

fn cancellation_error(
    error: InternalError,
    telemetry: RadauTelemetryReport,
) -> RadauCancellationError {
    match error {
        InternalError::Cancelled { state } => RadauCancellationError::Cancelled {
            snapshot: cancellation_snapshot(state, telemetry),
        },
        error => RadauCancellationError::Solver(error.into()),
    }
}

fn cancellation_snapshot(
    state: RadauCancellationState,
    telemetry: RadauTelemetryReport,
) -> RadauCancellationSnapshot {
    RadauCancellationSnapshot {
        t: state.t,
        y: state.y,
        attempts: state.attempts,
        accepted_steps: state.accepted_steps,
        rejected_steps: state.rejected_steps,
        telemetry,
    }
}

/// Public telemetry report. Keys are stable names suitable for text/JSON
/// export; timing scopes are diagnostic and parent/child scopes are not
/// additive. `allocations` counts explicit workspace/materialization events
/// observed by Radau, not every heap allocation in the process. `worker_count`
/// is the effective Rayon pool size; `configured_worker_count` is the positive
/// `RAYON_NUM_THREADS` request when present, or zero when the process did not
/// provide one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauTelemetryScopeKind {
    /// An inclusive top-level diagnostic scope.
    Inclusive,
    /// A diagnostic scope measured inside the named parent scope.
    Child,
    /// A scope with no declared parent in this report.
    Standalone,
}

/// Machine-readable relationship for one timing key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadauTelemetryScopeMetadata {
    pub kind: RadauTelemetryScopeKind,
    pub parent: Option<&'static str>,
}

/// One adaptive-controller attempt captured when timing telemetry is enabled.
///
/// The trace is intentionally diagnostic rather than a solver control API. It
/// makes frontend/backend trajectory differences explainable without treating
/// callback or linear timings as if they determined the accepted-step path.
#[derive(Debug, Clone, PartialEq)]
pub struct RadauAdaptiveStepTelemetry {
    pub h_abs: f64,
    pub error_norm: f64,
    pub newton_iterations: usize,
    pub accepted: bool,
    pub was_retry: bool,
    pub next_h_abs: f64,
    pub factor_invalidated: bool,
    pub jacobian_refreshed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RadauTelemetryReport {
    pub mode: RadauTelemetryMode,
    pub counters: BTreeMap<&'static str, u64>,
    pub timings_ms: BTreeMap<&'static str, f64>,
    pub timing_scopes: BTreeMap<&'static str, RadauTelemetryScopeMetadata>,
    pub aot_artifact_keys: Vec<String>,
    /// Actual initial absolute step used by the adaptive controller.
    pub initial_h_abs: Option<f64>,
    /// Per-attempt adaptive trace; populated only in `Timings` mode.
    pub adaptive_steps: Vec<RadauAdaptiveStepTelemetry>,
}

impl RadauTelemetryReport {
    fn timing_scope_metadata() -> BTreeMap<&'static str, RadauTelemetryScopeMetadata> {
        use RadauTelemetryScopeKind::{Child, Inclusive, Standalone};

        let mut scopes = BTreeMap::from([
            ("preparation_ms", Inclusive),
            ("callback_ms", Inclusive),
            ("newton_ms", Inclusive),
            ("linear_ms", Inclusive),
            ("output_ms", Standalone),
            ("step_control_ms", Standalone),
            ("parameter_rebind_ms", Standalone),
            ("invalidate_ms", Standalone),
            ("workspace_ms", Standalone),
        ])
        .into_iter()
        .map(|(key, kind)| (key, RadauTelemetryScopeMetadata { kind, parent: None }))
        .collect::<BTreeMap<_, _>>();

        let mut add_children = |parent: &'static str, keys: &[&'static str]| {
            for key in keys {
                scopes.insert(
                    key,
                    RadauTelemetryScopeMetadata {
                        kind: Child,
                        parent: Some(parent),
                    },
                );
            }
        };
        add_children(
            "preparation_ms",
            &[
                "expr_legacy_prepare_ms",
                "atom_conversion_ms",
                "atom_pattern_ms",
                "atom_differentiation_ms",
                "atom_evaluator_compile_ms",
                "atom_residual_prepare_ms",
                "atom_jacobian_prepare_ms",
                "atom_dependency_ms",
                "symbolic_jacobian_ms",
                "simplification_ms",
                "layout_ms",
                "backend_binding_ms",
                "aot_cache_lookup_ms",
                "aot_lowering_ms",
                "aot_source_generation_ms",
                "aot_materialize_ms",
                "aot_build_ms",
                "aot_link_ms",
                "aot_publication_ms",
                "aot_input_abi_ms",
                "aot_problem_key_ms",
                "aot_atom_plan_ms",
            ],
        );
        add_children(
            "callback_ms",
            &[
                "binding_ms",
                "residual_evaluation_ms",
                "jacobian_evaluation_ms",
                "jacobian_output_assembly_ms",
            ],
        );
        add_children(
            "linear_ms",
            &[
                "jacobian_assembly_ms",
                "factorization_ms",
                "real_solve_ms",
                "complex_solve_ms",
            ],
        );
        scopes
    }

    fn from_internal(telemetry: &RadauTelemetry) -> Self {
        let mode = match telemetry.mode() {
            InternalTelemetryMode::Off => RadauTelemetryMode::Off,
            InternalTelemetryMode::Counters => RadauTelemetryMode::Counters,
            InternalTelemetryMode::Timings => RadauTelemetryMode::Timings,
            InternalTelemetryMode::Detailed => RadauTelemetryMode::Detailed,
        };
        let c = telemetry.counters;
        let t = telemetry.timings;
        let counters = BTreeMap::from([
            ("residual_calls", c.residual_calls),
            ("jacobian_calls", c.jacobian_calls),
            ("linear_solves", c.linear_solves),
            ("newton_iterations", c.newton_iterations),
            ("error_estimates", c.error_estimates),
            ("accepted_steps", c.accepted_steps),
            ("rejected_steps", c.rejected_steps),
            ("allocations", c.allocations),
            ("copies", c.copies),
            ("argument_bindings", c.argument_bindings),
            // Keep evaluator-level counts public alongside solver-stage
            // counters; callback stories must not infer one from the other.
            ("residual_evaluations", c.residual_evaluations),
            ("jacobian_evaluations", c.jacobian_evaluations),
            ("finite_difference_probes", c.finite_difference_probes),
            ("jacobian_output_assemblies", c.jacobian_output_assemblies),
            ("parameter_rebinds", c.parameter_rebinds),
            ("jacobian_assemblies", c.jacobian_assemblies),
            ("factorizations", c.factorizations),
            ("real_solves", c.real_solves),
            ("complex_solves", c.complex_solves),
            ("output_writes", c.output_writes),
            ("workspace_resizes", c.workspace_resizes),
            ("frontend_preparations", c.frontend_preparations),
            ("aot_resolution_hits", c.aot_resolution_hits),
            ("aot_resolution_misses", c.aot_resolution_misses),
            ("aot_reconnects", c.aot_reconnects),
            ("aot_build_attempts", c.aot_build_attempts),
            ("aot_build_retries", c.aot_build_retries),
            ("aot_build_successes", c.aot_build_successes),
            ("aot_build_failures", c.aot_build_failures),
            ("aot_link_attempts", c.aot_link_attempts),
            ("aot_link_successes", c.aot_link_successes),
            ("aot_link_failures", c.aot_link_failures),
            ("aot_runtime_ready", c.aot_runtime_ready),
            ("parallel_dispatches", c.parallel_dispatches),
            ("sequential_dispatches", c.sequential_dispatches),
            ("worker_count", c.worker_count),
            ("configured_worker_count", c.configured_worker_count),
            ("aot_chunk_dispatches", c.aot_chunk_dispatches),
            ("aot_parallel_dispatches", c.aot_parallel_dispatches),
            ("aot_chunks", c.aot_chunks),
            ("aot_worker_callbacks", c.aot_worker_callbacks),
            (
                "parallel_dispatch_applicable",
                c.parallel_dispatch_applicable,
            ),
            ("aot_chunking_applicable", c.aot_chunking_applicable),
        ]);
        let timings_ms = BTreeMap::from([
            ("preparation_ms", t.preparation_ms),
            ("callback_ms", t.callback_ms),
            ("newton_ms", t.newton_ms),
            ("linear_ms", t.linear_ms),
            ("output_ms", t.output_ms),
            ("step_control_ms", t.step_control_ms),
            ("expr_legacy_prepare_ms", t.expr_legacy_prepare_ms),
            ("symbolic_jacobian_ms", t.symbolic_jacobian_ms),
            ("atom_conversion_ms", t.atom_conversion_ms),
            ("atom_pattern_ms", t.atom_pattern_ms),
            ("atom_differentiation_ms", t.atom_differentiation_ms),
            ("atom_evaluator_compile_ms", t.atom_evaluator_compile_ms),
            ("binding_ms", t.binding_ms),
            ("residual_evaluation_ms", t.residual_evaluation_ms),
            ("jacobian_evaluation_ms", t.jacobian_evaluation_ms),
            ("jacobian_output_assembly_ms", t.jacobian_output_assembly_ms),
            ("parameter_rebind_ms", t.parameter_rebind_ms),
            ("jacobian_assembly_ms", t.jacobian_assembly_ms),
            ("factorization_ms", t.factorization_ms),
            ("real_solve_ms", t.real_solve_ms),
            ("complex_solve_ms", t.complex_solve_ms),
            ("workspace_ms", t.workspace_ms),
            ("aot_cache_lookup_ms", t.aot_cache_lookup_ms),
            ("aot_lowering_ms", t.aot_lowering_ms),
            ("aot_source_generation_ms", t.aot_source_generation_ms),
            ("aot_materialize_ms", t.aot_materialize_ms),
            ("aot_build_ms", t.aot_build_ms),
            ("aot_link_ms", t.aot_link_ms),
            ("aot_publication_ms", t.aot_publication_ms),
            ("aot_input_abi_ms", t.aot_input_abi_ms),
            ("aot_problem_key_ms", t.aot_problem_key_ms),
            ("aot_atom_plan_ms", t.aot_atom_plan_ms),
        ]);
        Self {
            mode,
            counters,
            timings_ms,
            timing_scopes: Self::timing_scope_metadata(),
            aot_artifact_keys: telemetry.aot_artifact_keys.clone(),
            initial_h_abs: telemetry.initial_h_abs,
            adaptive_steps: telemetry
                .adaptive_steps
                .iter()
                .map(|step| RadauAdaptiveStepTelemetry {
                    h_abs: step.h_abs,
                    error_norm: step.error_norm,
                    newton_iterations: step.newton_iterations,
                    accepted: step.accepted,
                    was_retry: step.was_retry,
                    next_h_abs: step.next_h_abs,
                    factor_invalidated: step.factor_invalidated,
                    jacobian_refreshed: step.jacobian_refreshed,
                })
                .collect(),
        }
    }

    fn from_internal_pair(preparation: &RadauTelemetry, runtime: &RadauTelemetry) -> Self {
        let mut report = Self::from_internal(preparation);
        let runtime = Self::from_internal(runtime);
        for (key, value) in runtime.counters {
            let entry = report.counters.entry(key).or_default();
            if matches!(
                key,
                "parallel_dispatch_applicable"
                    | "aot_chunking_applicable"
                    | "worker_count"
                    | "configured_worker_count"
            ) {
                *entry = (*entry).max(value);
            } else {
                *entry += value;
            }
        }
        for (key, value) in runtime.timings_ms {
            *report.timings_ms.entry(key).or_default() += value;
        }
        for key in runtime.aot_artifact_keys {
            if !report
                .aot_artifact_keys
                .iter()
                .any(|existing| existing == &key)
            {
                report.aot_artifact_keys.push(key);
            }
        }
        report.adaptive_steps.extend(runtime.adaptive_steps);
        if report.initial_h_abs.is_none() {
            report.initial_h_abs = runtime.initial_h_abs;
        }
        report
    }
}

/// A completed solve and its optional post-processing data.
#[derive(Debug, Clone, PartialEq)]
pub struct RadauSolution {
    pub t: f64,
    pub y: Vec<f64>,
    pub attempts: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    event_occurrences: Vec<IvpEventOccurrence>,
    termination_reason: RadauTerminationReason,
    output: RadauOutput,
    telemetry: RadauTelemetryReport,
}

impl RadauSolution {
    pub fn event_occurrences(&self) -> &[IvpEventOccurrence] {
        &self.event_occurrences
    }

    pub fn termination_reason(&self) -> RadauTerminationReason {
        self.termination_reason
    }

    pub fn telemetry(&self) -> &RadauTelemetryReport {
        &self.telemetry
    }

    pub fn sample(&self, t: f64) -> Result<Vec<f64>, RadauError> {
        let mut output = vec![0.0; self.y.len()];
        self.sample_into(t, &mut output)?;
        Ok(output)
    }

    pub fn sample_into(&self, t: f64, output: &mut [f64]) -> Result<(), RadauError> {
        self.output.sample_into(t, output).map_err(Into::into)
    }

    /// Evaluate several output times into row-major `[time][component]`
    /// storage. This is convenient for plotting and post-processing.
    pub fn sample_many(&self, times: &[f64]) -> Result<Vec<f64>, RadauError> {
        self.output
            .sample_many(times, self.y.len())
            .map_err(Into::into)
    }

    /// Return the output points retained by this solve as a time-by-state
    /// matrix. Dense output returns accepted-step boundaries; sampled output
    /// returns its requested times; `FinalOnly` returns the terminal sample.
    pub fn output_trajectory(&self) -> Result<(DVector<f64>, DMatrix<f64>), RadauError> {
        let times = match &self.output {
            RadauOutput::FinalOnly => vec![self.t],
            RadauOutput::Sampled { times, .. } => times.clone(),
            RadauOutput::Dense(history) => {
                let Some(first) = history.segments().first() else {
                    return Ok((
                        DVector::from_vec(vec![self.t]),
                        DMatrix::from_row_slice(1, self.y.len(), &self.y),
                    ));
                };
                let mut times = Vec::with_capacity(history.segments().len() + 1);
                times.push(first.interval().0);
                times.extend(
                    history
                        .segments()
                        .iter()
                        .map(|segment| segment.interval().1),
                );
                times
            }
        };
        let flattened = match &self.output {
            RadauOutput::FinalOnly => self.y.clone(),
            RadauOutput::Dense(_) | RadauOutput::Sampled { .. } => self.sample_many(&times)?,
        };
        let values = DMatrix::from_row_slice(times.len(), self.y.len(), &flattened);
        Ok((DVector::from_vec(times), values))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadauTerminationReason {
    IntervalCompleted,
    TerminalEvent,
}

/// Prepared, reusable symbolic Radau model.
pub struct RadauSolver {
    callbacks: PreparedSymbolicCallbacks,
    config: InternalConfig,
    aot: Option<RadauAotConfig>,
    parameter_count: usize,
    event_independent_variable: String,
    event_state_names: Vec<String>,
    event_parameter_names: Vec<String>,
    preparation_telemetry: RadauTelemetry,
    last_solve_telemetry: Option<RadauTelemetryReport>,
    last_failure_snapshot: Option<RadauFailureSnapshot>,
    logging_level: SolverLogLevel,
}

/// Prepared native-callback Radau model.
///
/// The residual callback is always required. When `jacobian` is `Some`, the
/// supplied analytic dense Jacobian is used. When it is `None`, the solver
/// owns a component-wise forward-difference adapter and evaluates the same
/// residual callback for the Jacobian probes. Both modes use the new Radau
/// numerical core and its typed errors/telemetry.
pub struct RadauNativeSolver {
    config: InternalConfig,
    residual: NativeResidualFn,
    jacobian: Option<NativeJacobianFn>,
    logging_level: SolverLogLevel,
}

impl RadauNativeSolver {
    /// Prepare a native callback model without symbolic preparation.
    pub fn prepare<F, J>(
        config: RadauConfig,
        residual: F,
        jacobian: Option<J>,
    ) -> Result<Self, RadauError>
    where
        F: Fn(f64, &DVector<f64>) -> DVector<f64> + Send + Sync + 'static,
        J: Fn(f64, &DVector<f64>) -> DMatrix<f64> + Send + Sync + 'static,
    {
        let residual: NativeResidualFn = std::sync::Arc::new(residual);
        let jacobian = jacobian.map(|callback| std::sync::Arc::new(callback) as NativeJacobianFn);
        Self::from_shared_callbacks(config, residual, jacobian)
    }

    /// Internal constructor used by `UniversalODESolver` after its existing
    /// callback builder has erased closure types into shared callbacks.
    pub(crate) fn from_shared_callbacks(
        config: RadauConfig,
        residual: NativeResidualFn,
        jacobian: Option<NativeJacobianFn>,
    ) -> Result<Self, RadauError> {
        if config.matrix_layout != RadauMatrixLayout::Dense {
            return Err(RadauError {
                kind: RadauErrorKind::Unsupported,
                message: "native Radau callbacks currently require Dense layout".to_owned(),
                stage: None,
                state_bound_violation: None,
            });
        }
        let logging_level = config.logging_level;
        let mut internal = config.to_internal();
        internal.execution = InternalExecution::Native;
        internal.assembly = None;
        internal.jacobian_source = if jacobian.is_some() {
            InternalJacobianSource::Analytic
        } else {
            InternalJacobianSource::FiniteDifference
        };
        internal.validate().map_err(RadauError::from)?;
        Ok(Self {
            config: internal,
            residual,
            jacobian,
            logging_level,
        })
    }

    /// Solve from the supplied initial state, using analytic or FD Jacobians.
    pub fn solve(&mut self, y0: &[f64]) -> Result<RadauSolution, RadauError> {
        self.solve_inner(y0, None)
    }

    /// Solve from the supplied initial state while enforcing component bounds
    /// before every native residual/Jacobian invocation and FD probe.
    pub fn solve_with_state_bounds(
        &mut self,
        y0: &[f64],
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        bounds
            .validate_dimension(y0.len())
            .map_err(RadauError::state_bounds_configuration)?;
        self.solve_inner(y0, Some(bounds))
    }

    fn solve_inner(
        &mut self,
        y0: &[f64],
        bounds: Option<&IvpStateBounds>,
    ) -> Result<RadauSolution, RadauError> {
        if let Some(bounds) = bounds {
            validate_initial_state_bounds(Some(bounds), self.config.t0, y0)?;
        }
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        crate::numerical::logging::solver_info!("Radau native solve started");
        let mut residual = match bounds {
            Some(bounds) => NativeResidualCallback::with_bounds(self.residual.clone(), bounds),
            None => NativeResidualCallback::new(self.residual.clone()),
        };
        let mut jacobian = match self.jacobian.clone() {
            Some(callback) => NativeJacobianAdapter::Analytic(match bounds {
                Some(bounds) => AnalyticJacobianCallback::with_bounds(callback, bounds),
                None => AnalyticJacobianCallback::new(callback),
            }),
            None => NativeJacobianAdapter::FiniteDifference(match bounds {
                Some(bounds) => FiniteDifferenceJacobianCallback::with_bounds(
                    self.residual.clone(),
                    self.config.atol,
                    self.config.telemetry != InternalTelemetryMode::Off,
                    bounds,
                ),
                None => FiniteDifferenceJacobianCallback::new(
                    self.residual.clone(),
                    self.config.atol,
                    self.config.telemetry != InternalTelemetryMode::Off,
                ),
            }),
        };
        let solve_result = try_solve_dense_with_callbacks_with_output(
            &self.config,
            &mut residual,
            &mut jacobian,
            y0,
        )
        .map_err(RadauError::from);
        let (result, output, mut telemetry) = match solve_result {
            Ok(solved) => solved,
            Err(error) => {
                crate::numerical::logging::solver_warn!("Radau native solve failed: {error}");
                return Err(error);
            }
        };
        if let NativeJacobianAdapter::FiniteDifference(callback) = &jacobian {
            telemetry.counters.finite_difference_probes = callback.probes();
        }
        let solution = RadauSolution {
            t: result.t,
            y: result.y,
            attempts: result.attempts,
            accepted_steps: result.accepted_steps,
            rejected_steps: result.rejected_steps,
            event_occurrences: Vec::new(),
            termination_reason: RadauTerminationReason::IntervalCompleted,
            output,
            telemetry: RadauTelemetryReport::from_internal(&telemetry),
        };
        crate::numerical::logging::solver_info!(
            "Radau native solve completed: accepted_steps={}, rejected_steps={}",
            solution.accepted_steps,
            solution.rejected_steps
        );
        Ok(solution)
    }

    /// Solve with cooperative cancellation checked between complete adaptive
    /// step attempts. The returned snapshot contains only the last committed
    /// state; an in-flight trial is never exposed as a partial solution.
    pub fn solve_with_cancellation_token(
        &mut self,
        y0: &[f64],
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.solve_with_optional_bounds_and_cancellation(y0, None, cancellation)
    }

    /// Cancellation-aware native solve with hard bounds. Initial-state
    /// validation takes precedence over a pre-start cancellation request.
    pub fn solve_with_state_bounds_and_cancellation_token(
        &mut self,
        y0: &[f64],
        bounds: &IvpStateBounds,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        bounds
            .validate_dimension(y0.len())
            .map_err(RadauError::state_bounds_configuration)
            .map_err(RadauCancellationError::Solver)?;
        self.solve_with_optional_bounds_and_cancellation(y0, Some(bounds), cancellation)
    }

    fn solve_with_optional_bounds_and_cancellation(
        &mut self,
        y0: &[f64],
        bounds: Option<&IvpStateBounds>,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        if let Some(bounds) = bounds {
            validate_initial_state_bounds(Some(bounds), self.config.t0, y0)
                .map_err(RadauCancellationError::Solver)?;
        }
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        let mut residual = match bounds {
            Some(bounds) => NativeResidualCallback::with_bounds(self.residual.clone(), bounds),
            None => NativeResidualCallback::new(self.residual.clone()),
        };
        let mut jacobian = match self.jacobian.clone() {
            Some(callback) => NativeJacobianAdapter::Analytic(match bounds {
                Some(bounds) => AnalyticJacobianCallback::with_bounds(callback, bounds),
                None => AnalyticJacobianCallback::new(callback),
            }),
            None => NativeJacobianAdapter::FiniteDifference(match bounds {
                Some(bounds) => FiniteDifferenceJacobianCallback::with_bounds(
                    self.residual.clone(),
                    self.config.atol,
                    self.config.telemetry != InternalTelemetryMode::Off,
                    bounds,
                ),
                None => FiniteDifferenceJacobianCallback::new(
                    self.residual.clone(),
                    self.config.atol,
                    self.config.telemetry != InternalTelemetryMode::Off,
                ),
            }),
        };
        let (solve_result, mut telemetry) =
            try_solve_dense_with_callbacks_with_output_and_cancellation(
                &self.config,
                &mut residual,
                &mut jacobian,
                y0,
                cancellation,
            )
            .map_err(|error| RadauCancellationError::Solver(error.into()))?;
        if let NativeJacobianAdapter::FiniteDifference(callback) = &jacobian {
            telemetry.counters.finite_difference_probes = callback.probes();
        }
        let telemetry = RadauTelemetryReport::from_internal(&telemetry);
        match solve_result {
            Ok((result, output)) => Ok(RadauSolution {
                t: result.t,
                y: result.y,
                attempts: result.attempts,
                accepted_steps: result.accepted_steps,
                rejected_steps: result.rejected_steps,
                event_occurrences: Vec::new(),
                termination_reason: RadauTerminationReason::IntervalCompleted,
                output,
                telemetry,
            }),
            Err(error) => Err(cancellation_error(error, telemetry)),
        }
    }

    /// Legacy alias for solving the same callback model from a supplied state.
    #[deprecated(note = "this is a fresh solve from y0, not continuation; use solve")]
    pub fn continue_with_initial_state(&mut self, y0: &[f64]) -> Result<RadauSolution, RadauError> {
        self.solve(y0)
    }

    /// Change the integration interval while retaining callback closures.
    pub fn restart(&mut self, t0: f64, t_bound: f64) -> Result<(), RadauError> {
        let mut candidate = self.config.clone();
        candidate.t0 = t0;
        candidate.t_bound = t_bound;
        candidate.validate().map_err(RadauError::from)?;
        self.config = candidate;
        Ok(())
    }

    /// Return the public configuration represented by this native model.
    pub fn config(&self) -> RadauConfig {
        let mut config = RadauConfig::from_internal(&self.config);
        config.execution = RadauExecution::NativeCallbacks;
        config.frontend = RadauFrontend::ExprLegacy;
        config.jacobian_source = if self.jacobian.is_some() {
            RadauJacobianSource::Analytic
        } else {
            RadauJacobianSource::FiniteDifference
        };
        config.logging_level = self.logging_level;
        config
    }

    /// Return the active telemetry mode without cloning the full configuration.
    pub fn telemetry_mode(&self) -> RadauTelemetryMode {
        self.config.telemetry.into_public()
    }

    /// Return the active solver logging threshold.
    pub fn logging_level(&self) -> SolverLogLevel {
        self.logging_level
    }

    /// Set the logging threshold independently of telemetry collection.
    pub fn set_logging_level(&mut self, level: SolverLogLevel) {
        self.logging_level = level;
    }
}

enum NativeJacobianAdapter {
    Analytic(AnalyticJacobianCallback),
    FiniteDifference(FiniteDifferenceJacobianCallback),
}

impl super::new::callbacks::DenseJacobianCallback for NativeJacobianAdapter {
    fn eval_into(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> Result<(), InternalError> {
        match self {
            Self::Analytic(callback) => callback.eval_into(t, y, out),
            Self::FiniteDifference(callback) => callback.eval_into(t, y, out),
        }
    }
}

impl RadauSolver {
    /// Prepare symbolic callbacks once. Subsequent solves with newly bound
    /// parameter values reuse the prepared frontend and do not repeat symbolic
    /// construction. Each solve starts from its explicitly supplied initial
    /// state; it is not solution-seeded continuation.
    pub fn prepare(mut problem: RadauProblem, mut config: RadauConfig) -> Result<Self, RadauError> {
        problem.apply_substitutions()?;
        let symbolic_bandwidth = if matches!(
            config.matrix_layout,
            RadauMatrixLayout::BandedAuto | RadauMatrixLayout::Banded { .. }
        ) {
            Some(
                if let Some(jacobian) = problem.jacobian.as_deref() {
                    crate::symbolic::structural::infer_jacobian_bandwidth(
                        jacobian,
                        problem.dimension(),
                        &problem.variables,
                    )
                } else {
                    crate::symbolic::structural::infer_rowwise_bandwidth(
                        &problem.residual,
                        &problem.variables,
                    )
                }
                .map_err(|message| RadauError {
                    kind: RadauErrorKind::Configuration,
                    message,
                    stage: None,
                    state_bound_violation: None,
                })?,
            )
        } else {
            None
        };
        if config.matrix_layout == RadauMatrixLayout::BandedAuto {
            let inferred = symbolic_bandwidth.expect("auto layout computed symbolic structure");
            config.matrix_layout = RadauMatrixLayout::Banded {
                lower: inferred.0,
                upper: inferred.1,
            };
        } else if let RadauMatrixLayout::Banded { lower, upper } = config.matrix_layout {
            crate::symbolic::structural::validate_bandwidth_hint(
                symbolic_bandwidth.expect("explicit band computed symbolic structure"),
                (lower, upper),
            )
            .map_err(|message| RadauError {
                kind: RadauErrorKind::Configuration,
                message,
                stage: None,
                state_bound_violation: None,
            })?;
        }
        let logging_level = config.logging_level;
        let internal = config.to_internal();
        internal.validate().map_err(RadauError::from)?;
        let assembly = internal.assembly.ok_or_else(|| RadauError {
            kind: RadauErrorKind::Configuration,
            message: "a symbolic frontend is required".to_owned(),
            stage: None,
            state_bound_violation: None,
        })?;
        let parameter_count = problem.parameters.len();
        let event_independent_variable = problem.independent_variable.clone();
        let event_state_names = problem.variables.clone();
        let event_parameter_names = problem.parameters.clone();
        let mut preparation_telemetry = RadauTelemetry::new(config.telemetry.into_internal());
        let mut stored_aot = config.aot.clone();
        let callbacks = if config.execution == RadauExecution::Aot {
            let aot = stored_aot.as_ref().ok_or_else(|| RadauError {
                kind: RadauErrorKind::Unsupported,
                message: "Radau AOT configuration is missing".to_owned(),
                stage: None,
                state_bound_violation: None,
            })?;
            let prepared_aot = AotPlan::prepare_with_policy(
                assembly,
                internal.matrix_layout,
                problem.residual,
                problem.jacobian,
                problem.independent_variable,
                problem.variables,
                problem.parameters,
                aot.generated.clone(),
                &mut preparation_telemetry,
                internal.execution_policy,
            )?;
            if let Some(resolver) = prepared_aot.updated_resolver {
                if let Some(aot) = stored_aot.as_mut() {
                    aot.generated.resolver = Some(resolver);
                }
            }
            PreparedSymbolicCallbacks::Aot(prepared_aot.plan)
        } else {
            let variables = problem
                .variables
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            let parameters = problem
                .parameters
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            let derive_expr_jacobian = config.execution == RadauExecution::Lambdify
                && config.frontend == RadauFrontend::ExprLegacy
                && config.jacobian_source == RadauJacobianSource::Analytic
                && problem.jacobian.is_none();
            if derive_expr_jacobian {
                let symbolic_telemetry = IvpTelemetry::with_mode(match config.telemetry {
                    RadauTelemetryMode::Off => IvpTelemetryMode::Off,
                    RadauTelemetryMode::Counters => IvpTelemetryMode::Counters,
                    RadauTelemetryMode::Timings => IvpTelemetryMode::Timings,
                    RadauTelemetryMode::Detailed => IvpTelemetryMode::Detailed,
                });
                let callbacks = preparation_telemetry.measure_frontend(
                    super::new::telemetry::RadauFrontendStage::ExprLegacyPrepare,
                    || {
                        let jacobian = match internal.matrix_layout {
                            super::new::config::RadauMatrixLayout::Banded { lower, upper } => {
                                build_expr_legacy_banded_jacobian(
                                    &problem.residual,
                                    &problem.variables,
                                    (lower, upper),
                                    &symbolic_telemetry,
                                )
                            }
                            _ => build_expr_legacy_sparse_jacobian(
                                &problem.residual,
                                &problem.variables,
                                &symbolic_telemetry,
                            ),
                        };
                        PreparedSymbolicCallbacks::prepare_expr_sparse(
                            problem.residual,
                            jacobian,
                            &problem.independent_variable,
                            &variables,
                            &parameters,
                            internal.execution_policy,
                        )
                    },
                );
                preparation_telemetry
                    .absorb_expr_jacobian_preparation(&symbolic_telemetry.snapshot());
                callbacks?
            } else {
                PreparedSymbolicCallbacks::prepare_with_telemetry_and_policy(
                    assembly,
                    problem.residual,
                    problem.jacobian,
                    &problem.independent_variable,
                    &variables,
                    &parameters,
                    &mut preparation_telemetry,
                    internal.execution_policy,
                )?
            }
        };
        Ok(Self {
            callbacks,
            config: internal,
            aot: stored_aot,
            parameter_count,
            event_independent_variable,
            event_state_names,
            event_parameter_names,
            preparation_telemetry,
            last_solve_telemetry: None,
            last_failure_snapshot: None,
            logging_level,
        })
    }

    pub fn config(&self) -> RadauConfig {
        let mut config = RadauConfig::from_internal(&self.config);
        config.aot = self.aot.clone();
        config.logging_level = self.logging_level;
        config
    }

    /// Return the active telemetry mode without cloning the full configuration.
    pub fn telemetry_mode(&self) -> RadauTelemetryMode {
        self.config.telemetry.into_public()
    }

    /// Return the active solver logging threshold.
    pub fn logging_level(&self) -> SolverLogLevel {
        self.logging_level
    }

    /// Set the logging threshold independently of telemetry collection.
    pub fn set_logging_level(&mut self, level: SolverLogLevel) {
        self.logging_level = level;
    }

    /// Return the native report for the most recent solve attempt, including
    /// a failed attempt when runtime telemetry was produced before the error.
    pub fn last_solve_telemetry(&self) -> Option<&RadauTelemetryReport> {
        self.last_solve_telemetry.as_ref()
    }

    /// Borrow the diagnostic data from the latest ordinary native failure.
    /// Partial state is never returned as a successful `RadauSolution`.
    pub fn last_failure_snapshot(&self) -> Option<&RadauFailureSnapshot> {
        self.last_failure_snapshot.as_ref()
    }

    /// Solve with no parameters. Parameterized problems should use the
    /// explicit value-taking method so accidental zero bindings are visible.
    pub fn solve(&mut self, y0: &[f64]) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_parameter_values(y0, &[])
    }

    /// Solve from `y0` after binding the ordered parameter values.
    ///
    /// The prepared symbolic callbacks are reused and exactly the supplied
    /// `y0` is used. For caller-managed parameter continuation, pass the
    /// previous solution's terminal state as the next `y0`; this solver does
    /// not retain or advance that state implicitly.
    pub fn try_solve_with_parameter_values(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_optional_parameter_values_and_state_bounds(y0, parameters, None, None)
    }

    /// Solve with component-wise hard state limits. Every residual/Jacobian
    /// callback input, including a finite-difference perturbation, is checked
    /// before the symbolic evaluator runs; no state is clipped or retried.
    pub fn try_solve_with_parameter_values_and_state_bounds(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_optional_parameter_values_and_state_bounds(
            y0,
            parameters,
            Some(bounds),
            None,
        )
    }

    /// Prepare event expressions against this model's declared symbolic names.
    /// Event evaluation currently uses its own prepared Expr/Lambdify route,
    /// independent of the RHS frontend or AOT callback artifact.
    pub fn prepare_events(
        &self,
        definitions: Vec<IvpEventDefinition>,
        options: IvpEventOptions,
    ) -> Result<IvpEventMonitor, RadauError> {
        let prepared = PreparedIvpEvents::prepare(
            definitions,
            &self.event_independent_variable,
            &self.event_state_names,
            &self.event_parameter_names,
        )
        .map_err(|error| event_setup_error(error.to_string()))?;
        IvpEventMonitor::new(
            prepared,
            options,
            &vec![0.0; self.parameter_count],
            self.event_state_names.len(),
        )
        .map_err(|error| event_setup_error(error.to_string()))
    }

    /// Solve with a previously prepared event monitor. Numeric event
    /// parameters are rebound for this attempt; event expressions are not
    /// rebuilt. Terminal hits stop at the localized accepted-trajectory state.
    pub fn try_solve_with_prepared_events(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        events: &mut IvpEventMonitor,
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_optional_parameter_values_and_state_bounds(
            y0,
            parameters,
            None,
            Some(events),
        )
    }

    /// Event-aware solve with hard state bounds. Bounds guard native callback
    /// inputs; event expressions are evaluated only on accepted dense output.
    pub fn try_solve_with_prepared_events_and_state_bounds(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_optional_parameter_values_and_state_bounds(
            y0,
            parameters,
            Some(bounds),
            Some(events),
        )
    }

    fn try_solve_with_optional_parameter_values_and_state_bounds(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        bounds: Option<&IvpStateBounds>,
        mut events: Option<&mut IvpEventMonitor>,
    ) -> Result<RadauSolution, RadauError> {
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        crate::numerical::logging::solver_info!("Radau solve started");
        self.last_solve_telemetry = None;
        self.last_failure_snapshot = None;
        if let Some(events) = events.as_deref_mut() {
            events.reset_attempt();
        }
        if parameters.len() != self.parameter_count {
            return Err(RadauError {
                kind: RadauErrorKind::Shape,
                message: format!(
                    "parameter length mismatch: expected {}, got {}",
                    self.parameter_count,
                    parameters.len()
                ),
                stage: None,
                state_bound_violation: None,
            });
        }
        if let Some(bounds) = bounds {
            bounds
                .validate_dimension(y0.len())
                .map_err(RadauError::state_bounds_configuration)?;
        }
        if let Some(events) = events.as_deref_mut() {
            events
                .set_parameters(parameters)
                .map_err(|error| event_setup_error(error.to_string()))?;
        }
        validate_initial_state_bounds(bounds, self.config.t0, y0)?;
        let mut session = self.callbacks.session_with_telemetry(self.config.telemetry);
        session.set_jacobian_policy(self.config.jacobian_source, self.config.atol);
        session.set_state_bounds(bounds);
        session
            .rebind_parameters(parameters)
            .map_err(RadauError::from)?;
        let mut failure_state = None;
        let solve_result = try_solve_symbolic_dense_with_output_and_cancellation(
            &self.config,
            &mut session,
            y0,
            None,
            &mut failure_state,
            events,
        )
        .map_err(RadauError::from);
        session.absorb_runtime_telemetry();
        let telemetry = RadauTelemetryReport::from_internal_pair(
            &self.preparation_telemetry,
            &session.telemetry(),
        );
        self.last_solve_telemetry = Some(telemetry.clone());
        match solve_result {
            Ok((result, output)) => {
                let solution = self.solution(result, output, telemetry);
                crate::numerical::logging::solver_info!(
                    "Radau solve completed: accepted_steps={}, rejected_steps={}",
                    solution.accepted_steps,
                    solution.rejected_steps
                );
                Ok(solution)
            }
            Err(error) => {
                self.last_failure_snapshot = failure_state.map(|state| RadauFailureSnapshot {
                    t: state.t,
                    y: state.y,
                    attempts: state.attempts,
                    accepted_steps: state.accepted_steps,
                    rejected_steps: state.rejected_steps,
                    telemetry: telemetry.clone(),
                });
                crate::numerical::logging::solver_warn!("Radau solve failed: {error}");
                Err(error)
            }
        }
    }

    /// Solve a parameter-free symbolic Radau problem with hard state bounds.
    pub fn try_solve_with_state_bounds(
        &mut self,
        y0: &[f64],
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_parameter_values_and_state_bounds(y0, &[], bounds)
    }

    /// Solve with cooperative cancellation at accepted-step boundaries.
    ///
    /// A cancelled solve returns the last committed `(t, y)` and its telemetry
    /// through [`RadauCancellationError::Cancelled`], never as a successful
    /// `RadauSolution`.
    pub fn try_solve_with_cancellation_token(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_optional_cancellation_and_state_bounds(
            y0,
            parameters,
            None,
            cancellation,
            None,
        )
    }

    /// Symbolic solve with both a cancellation token and component-wise hard
    /// bounds. Bounds are checked before the pre-start cancellation check and
    /// before every symbolic callback, including finite-difference probes.
    pub fn try_solve_with_cancellation_and_state_bounds(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        bounds: &IvpStateBounds,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_optional_cancellation_and_state_bounds(
            y0,
            parameters,
            Some(bounds),
            cancellation,
            None,
        )
    }

    /// Cancellation-aware solve using an already prepared event monitor.
    /// Events are evaluated only on accepted collocation segments.
    pub fn try_solve_with_prepared_events_and_cancellation(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_optional_cancellation_and_state_bounds(
            y0,
            parameters,
            None,
            cancellation,
            Some(events),
        )
    }

    /// Cancellation-aware event solve with hard state bounds.
    pub fn try_solve_with_prepared_events_and_state_bounds_and_cancellation(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        bounds: &IvpStateBounds,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_optional_cancellation_and_state_bounds(
            y0,
            parameters,
            Some(bounds),
            cancellation,
            Some(events),
        )
    }

    /// Run one cancellation-aware fresh segment on a candidate interval.
    /// The configured interval is committed only if the segment completes.
    pub fn try_solve_with_cancellation_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_cancellation_and_state_bounds_in_interval_inner(
            t0,
            y0,
            t_bound,
            parameters,
            None,
            None,
            cancellation,
        )
    }

    /// Cancellation-aware fresh segment on a candidate interval with hard
    /// bounds. Failed/cancelled attempts leave the prior interval configured.
    pub fn try_solve_with_cancellation_and_state_bounds_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        bounds: &IvpStateBounds,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_cancellation_and_state_bounds_in_interval_inner(
            t0,
            y0,
            t_bound,
            parameters,
            Some(bounds),
            None,
            cancellation,
        )
    }

    /// Cancellation-aware event segment on a candidate interval. The event
    /// monitor remains attempt-scoped, while the configured interval is
    /// committed only when the segment succeeds.
    pub fn try_solve_with_prepared_events_and_cancellation_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_cancellation_and_state_bounds_in_interval_inner(
            t0,
            y0,
            t_bound,
            parameters,
            None,
            Some(events),
            cancellation,
        )
    }

    /// Cancellation-aware event segment with hard state bounds. Failed or
    /// cancelled attempts leave the prior configured interval unchanged.
    pub fn try_solve_with_prepared_events_and_state_bounds_and_cancellation_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        bounds: &IvpStateBounds,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        self.try_solve_with_cancellation_and_state_bounds_in_interval_inner(
            t0,
            y0,
            t_bound,
            parameters,
            Some(bounds),
            Some(events),
            cancellation,
        )
    }

    fn try_solve_with_cancellation_and_state_bounds_in_interval_inner(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        bounds: Option<&IvpStateBounds>,
        events: Option<&mut IvpEventMonitor>,
        cancellation: &CancellationToken,
    ) -> Result<RadauSolution, RadauCancellationError> {
        let previous_config = self.config.clone();
        let mut candidate = previous_config.clone();
        candidate.t0 = t0;
        candidate.t_bound = t_bound;
        if let Err(error) = candidate.validate() {
            return Err(RadauCancellationError::Solver(error.into()));
        }
        self.config = candidate;
        let result = self.try_solve_with_optional_cancellation_and_state_bounds(
            y0,
            parameters,
            bounds,
            cancellation,
            events,
        );
        if result.is_err() {
            self.config = previous_config;
        }
        result
    }

    fn try_solve_with_optional_cancellation_and_state_bounds(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
        bounds: Option<&IvpStateBounds>,
        cancellation: &CancellationToken,
        mut events: Option<&mut IvpEventMonitor>,
    ) -> Result<RadauSolution, RadauCancellationError> {
        let _logging_scope = SolverLogGuard::enter(self.logging_level);
        self.last_solve_telemetry = None;
        self.last_failure_snapshot = None;
        if let Some(events) = events.as_deref_mut() {
            events.reset_attempt();
        }
        if parameters.len() != self.parameter_count {
            return Err(RadauCancellationError::Solver(RadauError {
                kind: RadauErrorKind::Shape,
                message: format!(
                    "parameter length mismatch: expected {}, got {}",
                    self.parameter_count,
                    parameters.len()
                ),
                stage: None,
                state_bound_violation: None,
            }));
        }
        if let Some(bounds) = bounds {
            bounds
                .validate_dimension(y0.len())
                .map_err(RadauError::state_bounds_configuration)
                .map_err(RadauCancellationError::Solver)?;
        }
        validate_initial_state_bounds(bounds, self.config.t0, y0)
            .map_err(RadauCancellationError::Solver)?;
        if let Some(events) = events.as_deref_mut() {
            events.set_parameters(parameters).map_err(|error| {
                RadauCancellationError::Solver(event_setup_error(error.to_string()))
            })?;
        }
        let mut session = self.callbacks.session_with_telemetry(self.config.telemetry);
        session.set_jacobian_policy(self.config.jacobian_source, self.config.atol);
        session.set_state_bounds(bounds);
        session
            .rebind_parameters(parameters)
            .map_err(|error| RadauCancellationError::Solver(error.into()))?;
        let mut failure_state = None;
        let solve_result = try_solve_symbolic_dense_with_output_and_cancellation(
            &self.config,
            &mut session,
            y0,
            Some(cancellation),
            &mut failure_state,
            events,
        );
        session.absorb_runtime_telemetry();
        let telemetry = RadauTelemetryReport::from_internal_pair(
            &self.preparation_telemetry,
            &session.telemetry(),
        );
        self.last_solve_telemetry = Some(telemetry.clone());
        match solve_result {
            Ok((result, output)) => Ok(self.solution(result, output, telemetry)),
            Err(error) => {
                self.last_failure_snapshot = failure_state.map(|state| RadauFailureSnapshot {
                    t: state.t,
                    y: state.y,
                    attempts: state.attempts,
                    accepted_steps: state.accepted_steps,
                    rejected_steps: state.rejected_steps,
                    telemetry: telemetry.clone(),
                });
                Err(cancellation_error(error, telemetry))
            }
        }
    }

    /// Starts a fresh solve over the configured time interval after binding
    /// new parameter values. The supplied initial state is always used.
    pub fn try_solve_with_parameter_values_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
    ) -> Result<RadauSolution, RadauError> {
        let previous_config = self.config.clone();
        self.restart(t0, t_bound)?;
        let result = self.try_solve_with_parameter_values(y0, parameters);
        if result.is_err() {
            self.config = previous_config;
        }
        result
    }

    /// Starts a fresh solve over a candidate interval while enforcing hard
    /// component-wise state bounds. The configured interval is restored if
    /// validation or integration fails.
    pub fn try_solve_with_parameter_values_and_state_bounds_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        let previous_config = self.config.clone();
        self.restart(t0, t_bound)?;
        let result = self.try_solve_with_parameter_values_and_state_bounds(y0, parameters, bounds);
        if result.is_err() {
            self.config = previous_config;
        }
        result
    }

    /// Run one fresh event-aware segment on a candidate interval. The event
    /// monitor records this attempt; the configured interval is committed only
    /// when integration reaches the interval end or a terminal event.
    pub fn try_solve_with_prepared_events_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        events: &mut IvpEventMonitor,
    ) -> Result<RadauSolution, RadauError> {
        let previous_config = self.config.clone();
        self.restart(t0, t_bound)?;
        let result = self.try_solve_with_prepared_events(y0, parameters, events);
        if result.is_err() {
            self.config = previous_config;
        }
        result
    }

    /// Event-aware segment with hard bounds and transactional interval
    /// publication. Bounds and event checks retain their native ordering.
    pub fn try_solve_with_prepared_events_and_state_bounds_in_interval(
        &mut self,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        parameters: &[f64],
        events: &mut IvpEventMonitor,
        bounds: &IvpStateBounds,
    ) -> Result<RadauSolution, RadauError> {
        let previous_config = self.config.clone();
        self.restart(t0, t_bound)?;
        let result =
            self.try_solve_with_prepared_events_and_state_bounds(y0, parameters, events, bounds);
        if result.is_err() {
            self.config = previous_config;
        }
        result
    }

    /// Compatibility alias for [`Self::try_solve_with_parameter_values`].
    #[deprecated(note = "use try_solve_with_parameter_values")]
    pub fn solve_with_parameter_values(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_parameter_values(y0, parameters)
    }

    /// Legacy alias for [`Self::solve_with_parameter_values`].
    #[deprecated(note = "use solve_with_parameter_values; this binds values and starts from y0")]
    pub fn solve_with_parameters(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_parameter_values(y0, parameters)
    }

    /// Legacy alias for [`Self::solve_with_parameter_values`].
    #[deprecated(note = "this starts from the supplied y0; use solve_with_parameter_values")]
    pub fn continue_with_parameters(
        &mut self,
        y0: &[f64],
        parameters: &[f64],
    ) -> Result<RadauSolution, RadauError> {
        self.try_solve_with_parameter_values(y0, parameters)
    }

    /// Change the integration interval while retaining prepared callbacks.
    pub fn restart(&mut self, t0: f64, t_bound: f64) -> Result<(), RadauError> {
        let mut candidate = self.config.clone();
        candidate.t0 = t0;
        candidate.t_bound = t_bound;
        candidate.validate().map_err(RadauError::from)?;
        self.config = candidate;
        Ok(())
    }

    fn solution(
        &self,
        result: RadauSolveResult,
        output: RadauOutput,
        telemetry: RadauTelemetryReport,
    ) -> RadauSolution {
        RadauSolution {
            t: result.t,
            y: result.y,
            attempts: result.attempts,
            accepted_steps: result.accepted_steps,
            rejected_steps: result.rejected_steps,
            event_occurrences: result.event_occurrences,
            termination_reason: if result.stopped_by_terminal_event {
                RadauTerminationReason::TerminalEvent
            } else {
                RadauTerminationReason::IntervalCompleted
            },
            output,
            telemetry,
        }
    }
}

impl RadauConfig {
    /// Configure native Radau dense-output sampling on a validated grid.
    ///
    /// The grid's declared interval must exactly match this configuration's
    /// integration interval. Sampling does not constrain adaptive step sizes.
    pub fn with_sample_grid(mut self, grid: &SampleGrid) -> Result<Self, RadauSampleGridError> {
        let (grid_start, grid_end) = grid.interval();
        if grid_start != self.t0 || grid_end != self.t_bound {
            return Err(RadauSampleGridError::IntervalMismatch {
                config_start: self.t0,
                config_end: self.t_bound,
                grid_start,
                grid_end,
            });
        }
        self.output = RadauOutputPolicy::Sampled(grid.times().to_vec());
        Ok(self)
    }

    /// Set solver logging independently of telemetry collection.
    pub fn with_logging_level(mut self, level: SolverLogLevel) -> Self {
        self.logging_level = level;
        self
    }

    fn to_internal(&self) -> InternalConfig {
        InternalConfig {
            t0: self.t0,
            t_bound: self.t_bound,
            rtol: self.rtol,
            atol: self.atol,
            first_step: self.first_step,
            max_step: self.max_step,
            max_steps: self.max_steps,
            max_newton_iterations: self.max_newton_iterations,
            max_retries: self.max_retries,
            execution: match self.execution {
                RadauExecution::Lambdify => InternalExecution::Lambdify,
                RadauExecution::Aot => InternalExecution::Aot,
                RadauExecution::NativeCallbacks => InternalExecution::Native,
            },
            assembly: (self.execution != RadauExecution::NativeCallbacks).then(|| {
                match self.frontend {
                    RadauFrontend::ExprLegacy => InternalAssembly::ExprLegacy,
                    RadauFrontend::AtomViewNative => InternalAssembly::AtomViewNative,
                }
            }),
            matrix_layout: self.matrix_layout.into_internal(),
            jacobian_source: self.jacobian_source.into_internal(),
            telemetry: self.telemetry.into_internal(),
            execution_policy: self.execution_policy.into_internal(),
            output: self.output.clone().into_internal(),
        }
    }

    fn from_internal(config: &InternalConfig) -> Self {
        Self {
            t0: config.t0,
            t_bound: config.t_bound,
            rtol: config.rtol,
            atol: config.atol,
            first_step: config.first_step,
            max_step: config.max_step,
            max_steps: config.max_steps,
            max_newton_iterations: config.max_newton_iterations,
            max_retries: config.max_retries,
            execution: match config.execution {
                InternalExecution::Aot => RadauExecution::Aot,
                InternalExecution::Lambdify => RadauExecution::Lambdify,
                InternalExecution::Native => RadauExecution::NativeCallbacks,
            },
            frontend: match config.assembly {
                Some(InternalAssembly::AtomViewNative) => RadauFrontend::AtomViewNative,
                _ => RadauFrontend::ExprLegacy,
            },
            matrix_layout: config.matrix_layout.into_public(),
            jacobian_source: config.jacobian_source.into_public(),
            telemetry: config.telemetry.into_public(),
            logging_level: SolverLogLevel::Off,
            execution_policy: config.execution_policy.into_public(),
            output: config.output.clone().into_public(),
            aot: None,
        }
    }
}

/// Configuration error when a shared sample grid does not match Radau's
/// configured integration interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RadauSampleGridError {
    IntervalMismatch {
        config_start: f64,
        config_end: f64,
        grid_start: f64,
        grid_end: f64,
    },
}

impl fmt::Display for RadauSampleGridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IntervalMismatch {
                config_start,
                config_end,
                grid_start,
                grid_end,
            } => write!(
                f,
                "sample grid interval [{grid_start}, {grid_end}] does not match Radau interval [{config_start}, {config_end}]"
            ),
        }
    }
}

impl Error for RadauSampleGridError {}

impl RadauExecutionPolicy {
    fn into_internal(self) -> IvpLambdifyExecutionPolicy {
        match self {
            Self::Sequential => IvpLambdifyExecutionPolicy::Sequential,
            Self::Parallel { min_work } => IvpLambdifyExecutionPolicy::Parallel { min_work },
            Self::Auto { min_work } => IvpLambdifyExecutionPolicy::Auto { min_work },
        }
    }
}

impl IvpLambdifyExecutionPolicy {
    fn into_public(self) -> RadauExecutionPolicy {
        match self {
            Self::Sequential => RadauExecutionPolicy::Sequential,
            Self::Parallel { min_work } => RadauExecutionPolicy::Parallel { min_work },
            Self::Auto { min_work } => RadauExecutionPolicy::Auto { min_work },
        }
    }
}

impl RadauMatrixLayout {
    fn into_internal(self) -> InternalLayout {
        match self {
            Self::Dense => InternalLayout::Dense,
            Self::Sparse => InternalLayout::Sparse,
            Self::BandedAuto => unreachable!("auto layout is resolved before internal config"),
            Self::Banded { lower, upper } => InternalLayout::Banded { lower, upper },
        }
    }
}

impl InternalLayout {
    fn into_public(self) -> RadauMatrixLayout {
        match self {
            Self::Dense => RadauMatrixLayout::Dense,
            Self::Sparse => RadauMatrixLayout::Sparse,
            Self::Banded { lower, upper } => RadauMatrixLayout::Banded { lower, upper },
        }
    }
}

impl RadauJacobianSource {
    fn into_internal(self) -> InternalJacobianSource {
        match self {
            Self::Analytic => InternalJacobianSource::Analytic,
            Self::Constant => InternalJacobianSource::Constant,
            Self::FiniteDifference => InternalJacobianSource::FiniteDifference,
        }
    }
}

impl InternalJacobianSource {
    fn into_public(self) -> RadauJacobianSource {
        match self {
            Self::Analytic => RadauJacobianSource::Analytic,
            Self::Constant => RadauJacobianSource::Constant,
            Self::FiniteDifference => RadauJacobianSource::FiniteDifference,
        }
    }
}

impl RadauTelemetryMode {
    fn into_internal(self) -> InternalTelemetryMode {
        match self {
            Self::Off => InternalTelemetryMode::Off,
            Self::Counters => InternalTelemetryMode::Counters,
            Self::Timings => InternalTelemetryMode::Timings,
            Self::Detailed => InternalTelemetryMode::Detailed,
        }
    }
}

impl InternalTelemetryMode {
    fn into_public(self) -> RadauTelemetryMode {
        match self {
            Self::Off => RadauTelemetryMode::Off,
            Self::Counters => RadauTelemetryMode::Counters,
            Self::Timings => RadauTelemetryMode::Timings,
            Self::Detailed => RadauTelemetryMode::Detailed,
        }
    }
}

impl RadauOutputPolicy {
    fn into_internal(self) -> InternalOutputPolicy {
        match self {
            Self::FinalOnly => InternalOutputPolicy::FinalOnly,
            Self::Dense => InternalOutputPolicy::Dense,
            Self::Sampled(times) => InternalOutputPolicy::Sampled(times),
        }
    }
}

impl InternalOutputPolicy {
    fn into_public(self) -> RadauOutputPolicy {
        match self {
            Self::FinalOnly => RadauOutputPolicy::FinalOnly,
            Self::Dense => RadauOutputPolicy::Dense,
            Self::Sampled(times) => RadauOutputPolicy::Sampled(times),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_sample_grid_configures_native_sampled_output_only_for_matching_interval() {
        let grid = SampleGrid::uniform(0.0, 2.0, 5).unwrap();
        let config = RadauConfig {
            t_bound: 2.0,
            ..RadauConfig::default()
        }
        .with_sample_grid(&grid)
        .unwrap();
        assert_eq!(
            config.output,
            RadauOutputPolicy::Sampled(vec![0.0, 0.5, 1.0, 1.5, 2.0])
        );

        let mismatched = SampleGrid::uniform(0.0, 2.0, 3).unwrap();
        assert!(matches!(
            RadauConfig::default().with_sample_grid(&mismatched),
            Err(RadauSampleGridError::IntervalMismatch { .. })
        ));
    }

    #[test]
    fn telemetry_report_exposes_non_additive_scope_relationships() {
        let telemetry = RadauTelemetry::new(InternalTelemetryMode::Timings);
        let report = RadauTelemetryReport::from_internal(&telemetry);

        assert_eq!(
            report.timing_scopes["preparation_ms"],
            RadauTelemetryScopeMetadata {
                kind: RadauTelemetryScopeKind::Inclusive,
                parent: None,
            }
        );
        assert_eq!(
            report.timing_scopes["atom_pattern_ms"],
            RadauTelemetryScopeMetadata {
                kind: RadauTelemetryScopeKind::Child,
                parent: Some("preparation_ms"),
            }
        );
        assert_eq!(
            report.timing_scopes["factorization_ms"],
            RadauTelemetryScopeMetadata {
                kind: RadauTelemetryScopeKind::Child,
                parent: Some("linear_ms"),
            }
        );
        assert_eq!(
            report.timing_scopes["workspace_ms"],
            RadauTelemetryScopeMetadata {
                kind: RadauTelemetryScopeKind::Standalone,
                parent: None,
            }
        );
    }
}

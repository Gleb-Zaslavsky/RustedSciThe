//! BVP task-shell built on top of the generic [`DocumentParser`].
//!
//! This module routes BVP task documents to BVP_Damp, BVP_sci, or BVP_CorrectionNewton.
//!
//! The parser supports two usage modes:
//! - full end-to-end task documents, where equations, boundary conditions,
//!   mesh, initial guess, solver selection, solver options, and postprocessing
//!   live in one DSL document
//! - split mode, where the document contributes only solver settings and the
//!   BVP problem itself is assembled from plain Rust data before the solver is
//!   built
//!
//! The goal is intentionally modest: provide a small, typed, text-facing entry
//! point that is easy to validate and easy to extend later.
//!
//! The shell keeps the problem description compact while exposing the generated
//! BVP backend knobs needed by production runs:
//! - symbolic RHS is accepted as text and parsed into [`Expr`]
//! - numeric parameters are substituted before solver construction
//! - boundary conditions are expressed as `<unknown>_left` / `<unknown>_right`
//! - initial guess is described as constant profiles, not arbitrary matrices
//! - optional document-level `bounds` override the Damped/Frozen per-state
//!   limits; omitted Damped states retain the existing wide default
//! - `solver_options` can select Lambdify/AOT, Sparse/Banded matrix assembly,
//!   AOT compiler/build policy, symbolic assembly backend, and native banded
//!   linear solver policy
//! - postprocessing is routed through the unified postprocessing facade, while
//!   the historical plot flag remains available for legacy plotters output

use crate::Utils::postprocessing::{PostprocessDataset, PostprocessError, PostprocessPlan};
use crate::command_interpreter::task_parser::{DocumentMap, DocumentParser, ParseError, Value};
use crate::command_interpreter::task_parser_bvp_hybrid::HybridBvpSettingsError;
use crate::command_interpreter::task_parser_common::{
    ContinuationMode, ContinuationSpec, SharedEquationParseError, parse_continuation_spec,
    parse_symbolic_equation_system,
};
use crate::numerical::BVP_CorrectionNewton::{
    CorrectionNewtonSolveReport, CorrectionNewtonSolverError,
};
use crate::numerical::BVP_Damp::NR_Damp_solver_damped::{
    DampedSolverOptions, NRBVP as DampedBvpSolver, SolverParams,
};
use crate::numerical::cancellation::CancellationToken;
#[path = "task_parser_bvp_correction_newton.rs"]
mod correction_newton;
use crate::numerical::BVP_Damp::NR_Damp_solver_frozen::{
    FrozenSolverOptions, NRBVP as FrozenBvpSolver,
};
use crate::numerical::BVP_Damp::generated_solver_handoff::{
    AotBuildPolicy, AotBuildProfile, AotExecutionPolicy, GeneratedBackendConfig,
};
use crate::numerical::BVP_sci::new::{
    BvpSciAssembly, BvpSciExecution, BvpSciExecutionPolicy, BvpSciMatrixLayout, BvpSciNewError,
    BvpSciOptions, BvpSciOutputPolicy, BvpSciSingularTerm, BvpSciSolver, BvpSciSparseFactorization,
    BvpSciTelemetryMode, BvpSciTelemetrySnapshot,
};
use crate::somelinalg::banded::{LinearSolverConfig, LinearSolverPolicy};
use crate::symbolic::codegen::codegen_aot_driver::AotCodegenBackend;
use crate::symbolic::codegen::codegen_backend_selection::BackendSelectionPolicy;
use crate::symbolic::codegen::codegen_provider_api::MatrixBackend;
use crate::symbolic::symbolic_engine::Expr;
use crate::symbolic::symbolic_functions_BVP::BvpBackendIntegrationError;
use crate::symbolic::symbolic_functions_BVP::BvpSymbolicAssemblyBackend;
use crate::symbolic::symbolic_ivp_generated::{
    SymbolicIvpAotBuildPolicy, SymbolicIvpGeneratedBackendConfig,
};
pub use correction_newton::BvpCorrectionNewtonOptionsSpec;
use nalgebra::{DMatrix, DVector};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

type GenericSectionMap = HashMap<String, Option<Vec<Value>>>;

/// High-level task kind supported by the BVP task shell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvpTaskKindSpec {
    Bvp,
}

/// Concrete BVP implementation selected by a task document.
///
/// `BVP` remains the compatibility spelling for the mature damped solver;
/// `BVP_sci` is an explicit route to the new SciPy-like collocation solver.
/// Keeping this distinction in the parsed contract prevents the runner from
/// silently routing one algorithm through another solver's legacy facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvpSolverFamilySpec {
    Damp,
    Sci,
    CorrectionNewton,
}

/// Static CLI/parser description of the choices intentionally exposed for one
/// BVP family. This is descriptive metadata, not a second solver config.
#[derive(Debug, Clone, Copy)]
pub struct BvpSolverCapabilityDescriptor {
    pub family: BvpSolverFamilySpec,
    pub name: &'static str,
    pub frontends: &'static [&'static str],
    pub executions: &'static [&'static str],
    pub layouts: &'static [&'static str],
    pub supports_continuation: bool,
    pub supports_singular_term: bool,
}

const BVP_DAMP_CAPABILITIES: BvpSolverCapabilityDescriptor = BvpSolverCapabilityDescriptor {
    family: BvpSolverFamilySpec::Damp,
    name: "BVP_Damp",
    frontends: &["ExprLegacy", "AtomViewNative"],
    executions: &["Lambdify", "AOT"],
    layouts: &["Dense", "Sparse", "Banded"],
    supports_continuation: true,
    supports_singular_term: false,
};

const BVP_SCI_CAPABILITIES: BvpSolverCapabilityDescriptor = BvpSolverCapabilityDescriptor {
    family: BvpSolverFamilySpec::Sci,
    name: "BVP_sci",
    frontends: &["ExprLegacy", "AtomViewNative"],
    executions: &["Lambdify", "AOT"],
    layouts: &["Dense", "Sparse", "Banded"],
    supports_continuation: true,
    supports_singular_term: true,
};

const BVP_CORRECTION_NEWTON_CAPABILITIES: BvpSolverCapabilityDescriptor =
    BvpSolverCapabilityDescriptor {
        family: BvpSolverFamilySpec::CorrectionNewton,
        name: "BVP_CorrectionNewton",
        frontends: &["ExprLegacy", "AtomViewNative"],
        executions: &["Lambdify", "AOT"],
        layouts: &["Dense", "Sparse", "Banded"],
        supports_continuation: false,
        supports_singular_term: false,
    };

pub fn bvp_solver_capabilities(
    family: BvpSolverFamilySpec,
) -> &'static BvpSolverCapabilityDescriptor {
    match family {
        BvpSolverFamilySpec::Damp => &BVP_DAMP_CAPABILITIES,
        BvpSolverFamilySpec::Sci => &BVP_SCI_CAPABILITIES,
        BvpSolverFamilySpec::CorrectionNewton => &BVP_CORRECTION_NEWTON_CAPABILITIES,
    }
}

/// Symbolic representation used to build residual/Jacobian callbacks.
///
/// This is independent from [`BvpExecutionSpec`]: both representations can
/// be lowered to Lambdify or AOT when that execution route is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvpFrontendSpec {
    ExprLegacy,
    AtomViewNative,
}

impl BvpFrontendSpec {
    fn from_str(raw: &str) -> Result<Self, BvpTaskError> {
        match normalize_token(raw).as_str() {
            "exprlegacy" | "expr_legacy" | "expr" | "legacy" => Ok(Self::ExprLegacy),
            "atomview" | "atomviewnative" | "atom_view" | "atomnative" | "atom_native" | "atom" => {
                Ok(Self::AtomViewNative)
            }
            other => Err(BvpTaskError::UnsupportedRoute(format!(
                "unsupported BVP frontend `{other}`"
            ))),
        }
    }
}

/// Runtime lowering/execution route for symbolic BVP callbacks.
///
/// This is deliberately separate from [`BvpFrontendSpec`]. `ExprLegacy` and
/// `AtomViewNative` describe the symbolic graph representation; `Lambdify` and
/// `Aot` describe how the prepared callbacks execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvpExecutionSpec {
    Lambdify,
    Aot,
}

impl BvpExecutionSpec {
    fn from_str(raw: &str) -> Result<Self, BvpTaskError> {
        match normalize_token(raw).as_str() {
            "lambdify" | "lambdify_expr" | "lambdifyexpr" => Ok(Self::Lambdify),
            "aot" | "generated" => Ok(Self::Aot),
            "numerical" | "callbacks" => Err(BvpTaskError::UnsupportedRoute(
                "BVP task documents contain symbolic equations; numerical callback execution belongs to the native Rust API".to_string(),
            )),
            other => Err(BvpTaskError::UnsupportedRoute(format!(
                "unsupported BVP execution route `{other}` (use Lambdify or AOT)"
            ))),
        }
    }
}

/// Damped/frozen/naive solver family chosen by the task document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvpStrategySpec {
    Damped,
    Frozen,
    Naive,
}

impl BvpStrategySpec {
    fn from_str(raw: &str) -> Result<Self, BvpTaskError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "damped" => Ok(Self::Damped),
            "frozen" => Ok(Self::Frozen),
            "naive" => Ok(Self::Naive),
            other => Err(BvpTaskError::UnknownStrategy(other.to_string())),
        }
    }

    fn as_solver_string(&self) -> String {
        match self {
            Self::Damped => "Damped",
            Self::Frozen => "Frozen",
            Self::Naive => "Naive",
        }
        .to_string()
    }
}

/// Linear matrix structure requested by the task document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvpLinearBackendSpec {
    Dense,
    Sparse,
    Banded,
}

impl BvpLinearBackendSpec {
    fn from_str(raw: &str) -> Result<Self, BvpTaskError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dense" => Ok(Self::Dense),
            "sparse" => Ok(Self::Sparse),
            "banded" => Ok(Self::Banded),
            other => Err(BvpTaskError::UnknownBackend(other.to_string())),
        }
    }

    fn as_solver_string(&self) -> String {
        match self {
            Self::Dense => "Dense",
            Self::Sparse => "Sparse",
            Self::Banded => "Banded",
        }
        .to_string()
    }
}

/// Top-level solver selection extracted from the DSL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BvpSolverSelectionSpec {
    pub task_kind: BvpTaskKindSpec,
    pub family: BvpSolverFamilySpec,
    /// Explicit symbolic representation. `None` preserves the selected
    /// solver/backend preset's frontend default.
    pub frontend: Option<BvpFrontendSpec>,
    /// Explicit execution route, if the task overrides generated-backend
    /// policy. `None` preserves the selected backend preset's policy.
    pub execution: Option<BvpExecutionSpec>,
    pub strategy: BvpStrategySpec,
    pub scheme: String,
    pub backend: BvpLinearBackendSpec,
}

/// Symbolic equation system and parameter declarations parsed from the DSL.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpEquationSpec {
    pub arg: String,
    pub unknowns: Vec<String>,
    pub rhs: Vec<Expr>,
    pub parameter_names: Vec<String>,
    pub parameter_values: HashMap<String, f64>,
}

/// Boundary condition map keyed by unknown name.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryConditionSpec {
    pub conditions: HashMap<String, Vec<(usize, f64)>>,
}

/// Solver mesh description parsed from the task document.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpMeshSpec {
    pub t0: f64,
    pub t_end: f64,
    pub n_steps: usize,
}

/// Constant initial guess values for each unknown.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpInitialGuessSpec {
    pub values: Vec<f64>,
}

/// Scalar solver options and generated-backend knobs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BvpSolverOptionsSpec {
    /// Native CorrectionNewton settings, validated through the settings-only parser.
    pub correction_newton: Option<BvpCorrectionNewtonOptionsSpec>,
    pub tolerance: Option<f64>,
    pub boundary_tolerance: Option<f64>,
    /// Compatibility alias for BVP_sci `max_newton_iterations` and the
    /// existing BVP_Damp iteration budget.
    pub max_iterations: Option<usize>,
    pub max_nodes: Option<usize>,
    pub max_newton_iterations: Option<usize>,
    pub max_jacobian_refreshes: Option<usize>,
    pub max_mesh_refinements: Option<usize>,
    pub max_backtracking_steps: Option<usize>,
    pub banded_lower: Option<usize>,
    pub banded_upper: Option<usize>,
    pub sparse_factorization: Option<BvpSciSparseFactorization>,
    pub execution_policy: Option<BvpSciExecutionPolicy>,
    pub execution_min_work: Option<usize>,
    pub telemetry: Option<BvpSciTelemetryMode>,
    pub output_policy: Option<BvpSciOutputPolicy>,
    pub singular_term_a: Option<f64>,
    pub singular_term_matrix: Option<Vec<f64>>,
    pub linear_sys_method: Option<String>,
    pub loglevel: Option<String>,
    /// Optional per-state bounds from the document-level `bounds` section.
    /// Damped/Frozen fill unspecified states with the task parser's wide default.
    pub bounds: Option<HashMap<String, (f64, f64)>>,
    pub generated_backend: BvpGeneratedBackendSpec,
}

/// AOT / backend configuration nested inside solver options.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BvpGeneratedBackendSpec {
    pub preset: Option<String>,
    pub matrix_backend: Option<String>,
    pub backend_policy: Option<String>,
    pub symbolic_backend: Option<String>,
    pub aot_codegen_backend: Option<String>,
    pub aot_c_compiler: Option<String>,
    pub aot_build_policy: Option<String>,
    pub aot_build_profile: Option<String>,
    pub aot_compile_preset: Option<String>,
    pub aot_execution_policy: Option<String>,
    pub aot_output_dir: Option<String>,
    pub aot_handoff_path: Option<String>,
    pub banded_linear_solver: Option<String>,
    pub refinement_steps: Option<usize>,
}

/// Optional postprocessing plan collected from the task document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BvpPostprocessingSpec {
    pub save_csv: bool,
    pub csv_path: Option<String>,
    pub save_txt: bool,
    pub txt_path: Option<String>,
    pub write_report: bool,
    pub report_path: Option<String>,
    pub plotters_png: bool,
    pub plotters_dir: Option<String>,
    pub gnuplot_png: bool,
    pub gnuplot_dir: Option<String>,
    pub terminal_plot: bool,
    /// Explicit replacement for the historical `plot` boolean. The boolean
    /// remains accepted as a compatibility alias for legacy task files.
    pub output_policy: BvpOutputPolicy,
    pub plot: bool,
}

/// Typed plotting/output policy for task documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BvpOutputPolicy {
    #[default]
    None,
    Plotters,
    Gnuplot,
    Terminal,
}

impl BvpOutputPolicy {
    fn from_str(raw: &str) -> Result<Self, BvpTaskError> {
        match normalize_token(raw).as_str() {
            "none" | "off" | "disabled" => Ok(Self::None),
            "plotters" | "plotter" | "plotterspng" | "plotters_png" => Ok(Self::Plotters),
            "gnuplot" | "gnuplotpng" | "gnuplot_png" => Ok(Self::Gnuplot),
            "terminal" | "terminalplot" | "terminal_plot" => Ok(Self::Terminal),
            other => Err(BvpTaskError::UnsupportedRoute(format!(
                "unsupported BVP output policy `{other}`"
            ))),
        }
    }
}

impl BvpPostprocessingSpec {
    pub(crate) fn to_plan(&self, default_csv_path: &str) -> PostprocessPlan {
        let mut plan = PostprocessPlan::new();
        if self.save_csv {
            plan = plan.save_csv(
                self.csv_path
                    .clone()
                    .unwrap_or_else(|| default_csv_path.to_string()),
            );
        }
        if self.save_txt {
            plan = plan.save_txt(
                self.txt_path
                    .clone()
                    .unwrap_or_else(|| "bvp_result.txt".to_string()),
            );
        }
        if self.write_report {
            plan = plan.write_report(
                self.report_path
                    .clone()
                    .unwrap_or_else(|| "bvp_report.md".to_string()),
            );
        }
        if self.plotters_png {
            plan = plan.plotters_png(
                self.plotters_dir
                    .clone()
                    .unwrap_or_else(|| "bvp_plotters".to_string()),
            );
        }
        if self.gnuplot_png {
            plan = plan.gnuplot_png(
                self.gnuplot_dir
                    .clone()
                    .unwrap_or_else(|| "bvp_gnuplot".to_string()),
            );
        }
        if self.terminal_plot {
            plan = plan.terminal_plot();
        }
        match self.output_policy {
            BvpOutputPolicy::None => {}
            BvpOutputPolicy::Plotters => {
                plan = plan.plotters_png("bvp_plotters");
            }
            BvpOutputPolicy::Gnuplot => {
                plan = plan.gnuplot_png("bvp_gnuplot");
            }
            BvpOutputPolicy::Terminal => {
                plan = plan.terminal_plot();
            }
        }
        plan
    }
}

/// Fully parsed task document: solver selection, problem, options, and output plan.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpTaskSpec {
    pub solver: BvpSolverSelectionSpec,
    pub equations: BvpEquationSpec,
    pub boundary_conditions: BoundaryConditionSpec,
    pub mesh: BvpMeshSpec,
    pub initial_guess: BvpInitialGuessSpec,
    pub solver_options: BvpSolverOptionsSpec,
    pub postprocessing: BvpPostprocessingSpec,
    /// Optional repeated-parameter plan retaining symbolic RHS expressions.
    pub continuation: Option<ContinuationSpec>,
}

/// Problem-only subset of the BVP task DSL.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpProblemSpec {
    pub equations: BvpEquationSpec,
    pub boundary_conditions: BoundaryConditionSpec,
    pub mesh: BvpMeshSpec,
    pub initial_guess: BvpInitialGuessSpec,
}

/// Solver-settings-only subset of the BVP task DSL.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpSolverSettingsSpec {
    pub solver: BvpSolverSelectionSpec,
    pub solver_options: BvpSolverOptionsSpec,
}

impl BvpTaskSpec {
    /// Extract only the mathematical problem data from a full task document.
    pub fn problem_spec(&self) -> BvpProblemSpec {
        BvpProblemSpec {
            equations: self.equations.clone(),
            boundary_conditions: self.boundary_conditions.clone(),
            mesh: self.mesh.clone(),
            initial_guess: self.initial_guess.clone(),
        }
    }

    /// Extract only the solver-selection and solver-option settings from a full task document.
    pub fn solver_settings_spec(&self) -> BvpSolverSettingsSpec {
        BvpSolverSettingsSpec {
            solver: self.solver.clone(),
            solver_options: self.solver_options.clone(),
        }
    }

    /// Extract only the postprocessing subset from a full task document.
    pub fn postprocessing_spec(&self) -> BvpPostprocessingSpec {
        self.postprocessing.clone()
    }
}

/// Parsed task plus the optional solver output matrix.
#[derive(Debug)]
pub struct BvpTaskRunResult {
    pub specification: BvpTaskSpec,
    pub result: Option<DMatrix<f64>>,
    /// Final adaptive or fixed mesh corresponding to `result`.
    pub mesh: Option<Vec<f64>>,
    /// One final matrix per executed continuation segment. The last entry is
    /// also exposed through `result` for compatibility with existing callers.
    pub continuation_segments: Vec<BvpTaskSegmentResult>,
    /// Execution-level facts needed to distinguish fresh and prepared task
    /// runs without scraping solver logs.
    pub continuation_telemetry: BvpTaskContinuationTelemetry,
    /// Compact native telemetry when the selected solver exposes it. `None`
    /// means this solver route has no task-level telemetry adapter.
    pub runtime_telemetry: Option<BvpTaskRuntimeTelemetry>,
    /// Complete native fixed-mesh Newton report, including opt-in telemetry.
    pub correction_newton_report: Option<CorrectionNewtonSolveReport>,
    /// Solver-specific bounded native trace, retained only when explicitly
    /// requested through Detailed task telemetry.
    pub native_diagnostics: Option<serde_json::Value>,
}

/// Runtime facts retained for task-shell summaries without storing the full
/// potentially large solver trace.
#[derive(Debug, Clone, PartialEq)]
pub struct BvpTaskRuntimeTelemetry {
    pub mode: BvpSciTelemetryMode,
    pub requested_sparse_factorization: Option<BvpSciSparseFactorization>,
    pub sparse_backend_outcome: BvpTaskSparseBackendOutcome,
    /// `None` means counters were disabled, not that no fallback occurred.
    pub superlu_fallbacks: Option<u64>,
    pub superlu_factorizations: Option<u64>,
    pub linear_factorizations: Option<u64>,
    pub linear_solves: Option<u64>,
    pub nonlinear_iterations: Option<u64>,
    pub residual_evaluations: Option<u64>,
    pub jacobian_evaluations: Option<u64>,
    pub mesh_refinements: Option<u64>,
    pub timings: Option<BvpTaskRuntimeTimings>,
}

/// Selected inclusive/exclusive stage timings retained for Python and CLI
/// reports. `None` means the native solver did not measure that stage.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BvpTaskRuntimeTimings {
    pub preparation_ms: Option<f64>,
    pub rhs_callback_ms: Option<f64>,
    pub jacobian_callback_ms: Option<f64>,
    pub residual_evaluation_ms: Option<f64>,
    pub jacobian_evaluation_ms: Option<f64>,
    pub linear_assembly_ms: Option<f64>,
    pub factorization_ms: Option<f64>,
    pub linear_solve_ms: Option<f64>,
    pub newton_ms: Option<f64>,
    pub mesh_refinement_ms: Option<f64>,
    pub full_solve_ms: Option<f64>,
    pub full_solve_total_ms: Option<f64>,
    pub sparse_csc_assembly_ms: Option<f64>,
}

/// Effective sparse route as observed by solver telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvpTaskSparseBackendOutcome {
    NotApplicable,
    StandardFaer,
    SuperLu,
    StandardFaerFallback,
    NotObserved,
}

impl BvpTaskRuntimeTelemetry {
    fn for_spec(spec: &BvpTaskSpec) -> Self {
        let mode = spec
            .solver_options
            .telemetry
            .unwrap_or(BvpSciTelemetryMode::Off);
        let sparse = spec.solver.backend == BvpLinearBackendSpec::Sparse;
        let requested_sparse_factorization = sparse.then(|| {
            spec.solver_options
                .sparse_factorization
                .unwrap_or(BvpSciSparseFactorization::StandardFaer)
        });
        let counters_enabled = mode.collects_counters();
        Self {
            mode,
            requested_sparse_factorization,
            sparse_backend_outcome: match (requested_sparse_factorization, counters_enabled) {
                (None, _) => BvpTaskSparseBackendOutcome::NotApplicable,
                (Some(BvpSciSparseFactorization::StandardFaer), _) => {
                    BvpTaskSparseBackendOutcome::StandardFaer
                }
                (Some(BvpSciSparseFactorization::SuperLu), false) => {
                    BvpTaskSparseBackendOutcome::NotObserved
                }
                _ => BvpTaskSparseBackendOutcome::NotObserved,
            },
            superlu_fallbacks: counters_enabled.then_some(0),
            superlu_factorizations: counters_enabled.then_some(0),
            linear_factorizations: counters_enabled.then_some(0),
            linear_solves: counters_enabled.then_some(0),
            nonlinear_iterations: None,
            residual_evaluations: None,
            jacobian_evaluations: None,
            mesh_refinements: None,
            timings: None,
        }
    }

    fn record(&mut self, snapshot: &BvpSciTelemetrySnapshot) {
        if snapshot.mode == BvpSciTelemetryMode::Off {
            return;
        }
        if snapshot.mode.collects_counters() {
            let accumulate = |slot: &mut Option<u64>, value: u64| {
                *slot = Some(slot.unwrap_or_default().saturating_add(value));
            };
            accumulate(&mut self.nonlinear_iterations, snapshot.newton_iterations);
            // The common residual metric counts assembled collocation residuals,
            // not individual RHS callback invocations.
            accumulate(
                &mut self.residual_evaluations,
                snapshot.collocation_evaluations,
            );
            // The common Jacobian metric counts Newton matrix refreshes.
            accumulate(
                &mut self.jacobian_evaluations,
                snapshot.newton_jacobian_refreshes,
            );
            accumulate(&mut self.mesh_refinements, snapshot.mesh_refinements);
        }
        if let Some(total) = &mut self.superlu_fallbacks {
            *total += snapshot.superlu_fallbacks;
        }
        if let Some(total) = &mut self.superlu_factorizations {
            *total += snapshot.superlu.native_factorization_calls;
        }
        if let Some(total) = &mut self.linear_factorizations {
            *total += snapshot.factorizations;
        }
        if let Some(total) = &mut self.linear_solves {
            *total += snapshot.linear_solves;
        }
        self.timings = Some(BvpTaskRuntimeTimings {
            preparation_ms: snapshot.preparation_ms,
            rhs_callback_ms: snapshot.rhs_callback_ms,
            jacobian_callback_ms: snapshot.jacobian_callback_ms,
            residual_evaluation_ms: snapshot.residual_evaluation_ms,
            jacobian_evaluation_ms: snapshot.jacobian_evaluation_ms,
            linear_assembly_ms: snapshot.linear_assembly_ms,
            factorization_ms: snapshot.factorization_ms,
            linear_solve_ms: snapshot.linear_solve_ms,
            newton_ms: snapshot.newton_ms,
            mesh_refinement_ms: snapshot.mesh_refinement_ms,
            full_solve_ms: snapshot.full_solve_ms,
            full_solve_total_ms: snapshot.full_solve_total_ms,
            sparse_csc_assembly_ms: snapshot.sparse_csc_assembly_ms,
        });

        self.sparse_backend_outcome = match self.requested_sparse_factorization {
            None => BvpTaskSparseBackendOutcome::NotApplicable,
            Some(BvpSciSparseFactorization::StandardFaer) => {
                BvpTaskSparseBackendOutcome::StandardFaer
            }
            Some(BvpSciSparseFactorization::SuperLu) if snapshot.superlu_fallbacks > 0 => {
                BvpTaskSparseBackendOutcome::StandardFaerFallback
            }
            Some(BvpSciSparseFactorization::SuperLu)
                if snapshot.superlu.native_factorization_calls > 0 =>
            {
                BvpTaskSparseBackendOutcome::SuperLu
            }
            Some(_) => BvpTaskSparseBackendOutcome::NotObserved,
        };
    }

    fn record_damped(
        &mut self,
        snapshot: &crate::numerical::BVP_Damp::telemetry::BvpTelemetrySnapshot,
    ) {
        use crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode;

        self.mode = match snapshot.telemetry_mode {
            BvpTelemetryMode::Off => BvpSciTelemetryMode::Off,
            BvpTelemetryMode::Counters => BvpSciTelemetryMode::Counters,
            BvpTelemetryMode::Timings => BvpSciTelemetryMode::Timings,
            BvpTelemetryMode::Detailed => BvpSciTelemetryMode::Detailed,
        };
        self.requested_sparse_factorization = None;
        self.sparse_backend_outcome = BvpTaskSparseBackendOutcome::NotApplicable;
        self.superlu_fallbacks = None;
        self.superlu_factorizations = None;
        if snapshot.telemetry_mode.collects_counters() {
            let accumulate = |slot: &mut Option<u64>, value: u64| {
                *slot = Some(slot.unwrap_or_default().saturating_add(value));
            };
            accumulate(&mut self.nonlinear_iterations, snapshot.counters.iterations);
            accumulate(
                &mut self.residual_evaluations,
                snapshot.counters.residual_calls,
            );
            accumulate(
                &mut self.jacobian_evaluations,
                snapshot.counters.jacobian_recalculations,
            );
            accumulate(
                &mut self.mesh_refinements,
                snapshot.counters.grid_refinements,
            );
        }
        if let Some(total) = &mut self.linear_factorizations {
            *total += snapshot.counters.factorizations;
        }
        if let Some(total) = &mut self.linear_solves {
            *total += snapshot.counters.linear_solves;
        }
        if snapshot.telemetry_mode.collects_timings() {
            let millis = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
            self.timings = Some(BvpTaskRuntimeTimings {
                residual_evaluation_ms: Some(millis(snapshot.timings.residual)),
                jacobian_evaluation_ms: Some(millis(snapshot.timings.jacobian)),
                factorization_ms: Some(millis(snapshot.timings.factorization)),
                linear_solve_ms: Some(millis(snapshot.timings.linear_system)),
                mesh_refinement_ms: Some(millis(snapshot.timings.grid_refinement)),
                full_solve_ms: Some(millis(snapshot.timings.total)),
                full_solve_total_ms: Some(millis(snapshot.timings.total)),
                ..Default::default()
            });
        }
    }
}

/// Compact continuation lifecycle telemetry owned by the task runner.
#[derive(Debug, Clone, Default)]
pub struct BvpTaskContinuationTelemetry {
    pub segments: usize,
    pub fresh_preparations: usize,
    pub prepared_reuses: usize,
    pub mesh_restarts: usize,
    pub initial_guess_restarts: usize,
    pub peak_result_elements: usize,
}

/// Compact result of one task-document continuation segment.
#[derive(Debug)]
pub struct BvpTaskSegmentResult {
    pub index: usize,
    pub parameters: Vec<f64>,
    /// Mesh corresponding to this segment's state matrix.  BVP_sci may refine
    /// this independently for every fresh or restarted segment.
    pub mesh: Vec<f64>,
    pub result: DMatrix<f64>,
}

/// A completed BVP continuation segment retained when a later segment fails.
#[derive(Debug)]
pub struct BvpTaskPartialSegment {
    pub result: BvpTaskSegmentResult,
    /// Native snapshot immediately after this segment, when telemetry was enabled.
    pub telemetry: Option<crate::numerical::BVP_Damp::telemetry::BvpTelemetrySnapshot>,
    /// Bounded native decision trace, when Detailed telemetry was requested.
    pub detailed_trace: Option<serde_json::Value>,
}

/// Completed work plus the stopped native state for a failed BVP continuation.
#[derive(Debug)]
pub struct BvpDampContinuationFailureReport {
    pub failed_segment_index: usize,
    pub completed_segments: Vec<BvpTaskPartialSegment>,
    pub active_snapshot: Option<crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot>,
    pub active_detailed_trace: Option<serde_json::Value>,
}

/// Typed failure produced after a BVP solver returned without a usable result.
///
/// This is intentionally separate from the native solver error. A native
/// backend can complete its call successfully while still violating the task
/// runner's result contract, for example by returning no matrix or a matrix
/// whose shape cannot represent the declared state vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvpSolverResultFailure {
    NoResult {
        solver: &'static str,
    },
    InvalidShape {
        solver: &'static str,
        message: String,
    },
}

impl std::fmt::Display for BvpSolverResultFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoResult { solver } => write!(f, "{solver} produced no result"),
            Self::InvalidShape { solver, message } => {
                write!(f, "{solver} returned an invalid result: {message}")
            }
        }
    }
}

impl std::error::Error for BvpSolverResultFailure {}

/// Parser/build error for BVP task documents.
#[derive(Debug)]
pub enum BvpTaskError {
    Parser(String),
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Document(ParseError),
    MissingSection(&'static str),
    MissingField {
        section: String,
        field: String,
    },
    InvalidField {
        section: String,
        field: String,
        message: String,
    },
    InconsistentEquationCounts {
        unknowns: usize,
        rhs: usize,
    },
    UnknownStrategy(String),
    UnknownBackend(String),
    UnsupportedRoute(String),
    UnsupportedOption {
        option: String,
        solver: String,
    },
    UnsupportedContinuation(String),
    CancellationUnsupported {
        solver: &'static str,
    },
    CancelledBeforePreparation {
        solver: &'static str,
    },
    Cancelled {
        snapshot: crate::numerical::BVP_Damp::telemetry::BvpDampCancelledSnapshot,
    },
    BvpDamp(BvpBackendIntegrationError),
    BvpDampWithTelemetry {
        source: BvpBackendIntegrationError,
        snapshot: crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot,
        detailed_trace: Option<serde_json::Value>,
    },
    BvpDampResultWithTelemetry {
        source: BvpSolverResultFailure,
        snapshot: crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot,
        detailed_trace: Option<serde_json::Value>,
    },
    BvpDampContinuationFailure {
        source: BvpBackendIntegrationError,
        report: BvpDampContinuationFailureReport,
    },
    BvpDampContinuationResultFailure {
        source: BvpSolverResultFailure,
        report: BvpDampContinuationFailureReport,
    },
    // These payloads can contain full snapshots; keep them off every nested Result stack frame.
    BvpSci(Box<BvpSciNewError>),
    BvpSciWithTelemetry {
        source: Box<BvpSciNewError>,
        // Detailed snapshots are large and are only allocated on failure.
        telemetry: Option<Box<BvpSciTelemetrySnapshot>>,
    },
    CorrectionNewton(Box<CorrectionNewtonSolverError>),
    HybridSettings(HybridBvpSettingsError),
    InvalidConfiguration {
        field: String,
        message: String,
    },
    /// Semantic validation discovered after the generic document map was
    /// built, with a best-effort source location recovered from the task text.
    SymbolDiagnostic {
        message: String,
        token: String,
        line: Option<usize>,
        column: Option<usize>,
    },
    Postprocess(PostprocessError),
    Semantic(String),
    /// Typed result-contract failure. The older `Solver(String)` variant is
    /// retained for external compatibility with legacy adapters.
    SolverResult(BvpSolverResultFailure),
    /// Legacy unclassified solver message kept as a compatibility adapter.
    Solver(String),
}

impl BvpTaskError {
    /// Stable category used by batch reports and task-runner summaries.
    pub fn category(&self) -> &'static str {
        match self {
            Self::Parser(_) | Self::Document(_) => "parse",
            Self::Io { .. } => "io",
            Self::MissingSection(_)
            | Self::MissingField { .. }
            | Self::InvalidField { .. }
            | Self::InconsistentEquationCounts { .. }
            | Self::UnknownStrategy(_)
            | Self::UnknownBackend(_)
            | Self::InvalidConfiguration { .. }
            | Self::SymbolDiagnostic { .. }
            | Self::Semantic(_) => "configuration",
            Self::UnsupportedRoute(_) => "unsupported_route",
            Self::UnsupportedOption { .. } => "unsupported_option",
            Self::UnsupportedContinuation(_) => "continuation",
            Self::CancellationUnsupported { .. } => "unsupported_route",
            Self::CancelledBeforePreparation { .. } => "cancelled",
            Self::Cancelled { .. } => "cancelled",
            Self::BvpSci(error) => bvp_sci_error_category(error),
            Self::BvpSciWithTelemetry { source, .. } => bvp_sci_error_category(source),
            Self::CorrectionNewton(error)
                if matches!(
                    error.as_ref(),
                    CorrectionNewtonSolverError::Cancelled { .. }
                ) =>
            {
                "cancelled"
            }
            Self::CorrectionNewton(_) => "solver",
            Self::HybridSettings(_) => "configuration",
            Self::BvpDamp(_)
            | Self::BvpDampWithTelemetry { .. }
            | Self::BvpDampContinuationFailure { .. }
            | Self::Solver(_) => "solver",
            Self::SolverResult(_)
            | Self::BvpDampResultWithTelemetry { .. }
            | Self::BvpDampContinuationResultFailure { .. } => "solver_result",
            Self::Postprocess(_) => "postprocess",
        }
    }
}

impl std::fmt::Display for BvpTaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parser(msg) => write!(f, "parser error: {msg}"),
            Self::Io { path, source } => {
                write!(f, "failed to read BVP task `{}`: {source}", path.display())
            }
            Self::Document(error) => write!(f, "document parser error: {error}"),
            Self::MissingSection(section) => write!(f, "missing section `{section}`"),
            Self::MissingField { section, field } => {
                write!(f, "missing field `{field}` in section `{section}`")
            }
            Self::InvalidField {
                section,
                field,
                message,
            } => write!(
                f,
                "invalid field `{field}` in section `{section}`: {message}"
            ),
            Self::InconsistentEquationCounts { unknowns, rhs } => write!(
                f,
                "number of unknowns ({unknowns}) does not match number of rhs expressions ({rhs})"
            ),
            Self::UnknownStrategy(strategy) => write!(f, "unknown BVP strategy `{strategy}`"),
            Self::UnknownBackend(method) => write!(f, "unknown BVP backend `{method}`"),
            Self::UnsupportedRoute(message) => write!(f, "unsupported BVP route: {message}"),
            Self::UnsupportedOption { option, solver } => {
                write!(f, "option `{option}` is not supported by {solver}")
            }
            Self::UnsupportedContinuation(message) => {
                write!(f, "unsupported BVP continuation: {message}")
            }
            Self::CancellationUnsupported { solver } => {
                write!(f, "cooperative cancellation is unsupported for {solver}")
            }
            Self::CancelledBeforePreparation { solver } => {
                write!(f, "{solver} task was cancelled before solver preparation")
            }
            Self::Cancelled { snapshot } => write!(
                f,
                "BVP_Damp {:?} task cancelled after {} Newton iterations",
                snapshot.route, snapshot.iteration
            ),
            Self::BvpSci(error) => write!(f, "BVP_sci failed: {error}"),
            Self::BvpSciWithTelemetry { source, .. } => write!(f, "BVP_sci failed: {source}"),
            Self::CorrectionNewton(error) => write!(f, "BVP_CorrectionNewton failed: {error}"),
            Self::HybridSettings(error) => write!(f, "BVP settings: {error}"),
            Self::BvpDamp(error) => write!(f, "BVP_Damp failed: {error}"),
            Self::BvpDampWithTelemetry { source, .. } => {
                write!(f, "BVP_Damp failed: {source}")
            }
            Self::BvpDampResultWithTelemetry { source, .. } => {
                write!(f, "BVP_Damp result contract failed: {source}")
            }
            Self::BvpDampContinuationFailure { source, report } => write!(
                f,
                "BVP_Damp continuation failed at segment {} after {} completed segment(s): {source}",
                report.failed_segment_index,
                report.completed_segments.len()
            ),
            Self::BvpDampContinuationResultFailure { source, report } => write!(
                f,
                "BVP_Damp continuation produced no usable result at segment {} after {} completed segment(s): {source}",
                report.failed_segment_index,
                report.completed_segments.len()
            ),
            Self::InvalidConfiguration { field, message } => {
                write!(f, "invalid BVP configuration `{field}`: {message}")
            }
            Self::SymbolDiagnostic {
                message,
                token,
                line,
                column,
            } => {
                write!(f, "BVP diagnostic for `{token}`: {message}")?;
                if let (Some(line), Some(column)) = (line, column) {
                    write!(f, " at line {line}, column {column}")?;
                }
                Ok(())
            }
            Self::Postprocess(error) => write!(f, "postprocessing error: {error}"),
            Self::Semantic(message) => write!(f, "{message}"),
            Self::SolverResult(error) => write!(f, "solver result contract failed: {error}"),
            Self::Solver(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for BvpTaskError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Document(error) => Some(error),
            Self::BvpSci(error) => Some(error.as_ref()),
            Self::BvpSciWithTelemetry { source, .. } => Some(source.as_ref()),
            Self::CorrectionNewton(error) => Some(error.as_ref()),
            Self::HybridSettings(error) => Some(error),
            Self::BvpDamp(error) => Some(error),
            Self::BvpDampWithTelemetry { source, .. } => Some(source),
            Self::BvpDampResultWithTelemetry { source, .. } => Some(source),
            Self::BvpDampContinuationFailure { source, .. } => Some(source),
            Self::BvpDampContinuationResultFailure { source, .. } => Some(source),
            Self::Postprocess(error) => Some(error),
            Self::SolverResult(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BvpSciNewError> for BvpTaskError {
    fn from(error: BvpSciNewError) -> Self {
        Self::BvpSci(Box::new(error))
    }
}

impl From<CorrectionNewtonSolverError> for BvpTaskError {
    fn from(error: CorrectionNewtonSolverError) -> Self {
        Self::CorrectionNewton(Box::new(error))
    }
}

/// Projects the already typed BVP_sci error into a stable task-shell category.
/// The native error remains available through `source()` and its full Display
/// text; this projection is only for compact tables and process policies.
fn bvp_sci_error_category(error: &BvpSciNewError) -> &'static str {
    match error {
        BvpSciNewError::Logging(_) => "logging_setup",
        BvpSciNewError::InvalidConfiguration(_) => "configuration",
        BvpSciNewError::Callback { .. }
        | BvpSciNewError::ShapeMismatch { .. }
        | BvpSciNewError::NonFinite { .. }
        | BvpSciNewError::AotCallback { .. } => "callback",
        BvpSciNewError::NewtonFailure { .. } => "solver_exhaustion",
        BvpSciNewError::SingularJacobian => "solver_singular",
        BvpSciNewError::BoundaryToleranceNotMet { .. } => "solver_tolerance",
        BvpSciNewError::MaxNodesExceeded { .. } | BvpSciNewError::MeshRefinementLimit { .. } => {
            "solver_exhaustion"
        }
        BvpSciNewError::LinearBackend { .. }
        | BvpSciNewError::LinearFactorization { .. }
        | BvpSciNewError::LinearSolve { .. } => "solver_linear",
        BvpSciNewError::UnsupportedRoute(_) => "unsupported_route",
        BvpSciNewError::Cancelled { .. } => "cancelled",
        BvpSciNewError::SymbolicPreparation(_) => "symbolic_preparation",
        BvpSciNewError::AotPreparation { kind, .. } => match kind {
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Compiler
            | crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Build => "aot_compiler",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Link => "aot_link",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Timeout => "aot_timeout",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::MissingArtifact
            | crate::numerical::BVP_sci::new::BvpSciAotFailureKind::StaleArtifact => "aot_artifact",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Publication => "aot_publication",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Runtime => "aot_runtime",
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::SymbolicPreparation => {
                "symbolic_preparation"
            }
            crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Unknown => "aot_failure",
        },
        BvpSciNewError::AotHandoff { .. } => "aot_handoff",
        BvpSciNewError::AotRuntime { .. } => "aot_runtime",
        BvpSciNewError::ParameterBindingMismatch { .. } => "parameter_binding",
        BvpSciNewError::OutputOutOfDomain | BvpSciNewError::OutputUnavailable => "postprocess",
    }
}

/// Parse a full BVP task document from DSL text.
pub fn parse_bvp_task_from_str(input: &str) -> Result<BvpTaskSpec, BvpTaskError> {
    let mut parser = DocumentParser::new(input.to_string());
    let pseudonyms = default_bvp_pseudonyms();
    parser
        .try_with_pseudonims_typed(Some(pseudonyms.0), Some(pseudonyms.1))
        .map_err(BvpTaskError::Document)?;
    parser
        .parse_document_typed()
        .map_err(BvpTaskError::Document)?;
    parser
        .try_keys_to_lower_case_typed(Some(vec![
            "equations".to_string(),
            "parameters".to_string(),
            "boundary_conditions".to_string(),
            "initial_guess".to_string(),
            "where".to_string(),
            "substitute".to_string(),
            "bounds".to_string(),
            "rel_tolerance".to_string(),
        ]))
        .map_err(BvpTaskError::Document)?;
    let document = parser
        .get_result()
        .ok_or_else(|| BvpTaskError::Parser("document parser returned no result".to_string()))?;
    parse_bvp_task_from_document(document).map_err(|error| attach_symbol_position(error, input))
}

fn attach_symbol_position(error: BvpTaskError, input: &str) -> BvpTaskError {
    let (message, token) = match error {
        BvpTaskError::Semantic(message) => {
            let token = diagnostic_token(&message);
            (message, token)
        }
        BvpTaskError::InvalidField {
            section,
            field,
            message,
        } => {
            let token = if field == "*" {
                diagnostic_token(&message)
            } else {
                field.clone()
            };
            (
                format!("invalid field `{field}` in section `{section}`: {message}"),
                token,
            )
        }
        other => return other,
    };
    let (line, column) = source_position(input, &token)
        .map(|(line, column)| (Some(line), Some(column)))
        .unwrap_or((None, None));
    BvpTaskError::SymbolDiagnostic {
        message,
        token,
        line,
        column,
    }
}

fn diagnostic_token(message: &str) -> String {
    if let Some((_, remainder)) = message.split_once("symbol(s):") {
        return remainder
            .split(|ch: char| ch == ',' || ch.is_whitespace())
            .find(|token| !token.is_empty())
            .unwrap_or("<unknown>")
            .trim_matches('`')
            .to_string();
    }
    message.split('`').nth(1).unwrap_or("equations").to_string()
}

fn source_position(input: &str, token: &str) -> Option<(usize, usize)> {
    let offset = input.find(token)?;
    let before = &input[..offset];
    let line = before.lines().count().max(1);
    let column = before
        .rsplit('\n')
        .next()
        .map(|line| line.chars().count() + 1)
        .unwrap_or(1);
    Some((line, column))
}

/// Parse a full BVP task document from an on-disk file.
pub fn parse_bvp_task_from_file(path: Option<PathBuf>) -> Result<BvpTaskSpec, BvpTaskError> {
    let path = match path {
        Some(path) => path,
        None => find_default_bvp_task_file()?,
    };
    let input = fs::read_to_string(&path).map_err(|source| BvpTaskError::Io {
        path: path.clone(),
        source,
    })?;
    parse_bvp_task_from_str(&input)
}

fn find_default_bvp_task_file() -> Result<PathBuf, BvpTaskError> {
    let current_dir = std::env::current_dir().map_err(|source| BvpTaskError::Io {
        path: PathBuf::from("."),
        source,
    })?;
    let entries = fs::read_dir(&current_dir).map_err(|source| BvpTaskError::Io {
        path: current_dir.clone(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| BvpTaskError::Io {
            path: current_dir.clone(),
            source,
        })?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("problem") && name.to_string_lossy().ends_with(".txt")
        {
            return Ok(entry.path());
        }
    }
    Err(BvpTaskError::Io {
        path: current_dir,
        source: io::Error::new(
            io::ErrorKind::NotFound,
            "no task file starting with `problem` and ending with `.txt` was found",
        ),
    })
}

/// Fallible alias for [`parse_bvp_problem_from_document`].
pub fn try_parse_bvp_problem_from_document(
    document: &DocumentMap,
) -> Result<BvpProblemSpec, BvpTaskError> {
    parse_bvp_problem_from_document(document)
}

/// Fallible alias for [`parse_bvp_solver_settings_from_document`].
pub fn try_parse_bvp_solver_settings_from_document(
    document: &DocumentMap,
) -> Result<BvpSolverSettingsSpec, BvpTaskError> {
    parse_bvp_solver_settings_from_document(document)
}

/// Fallible alias for [`parse_bvp_task_from_document`].
pub fn try_parse_bvp_task_from_document(
    document: &DocumentMap,
) -> Result<BvpTaskSpec, BvpTaskError> {
    parse_bvp_task_from_document(document)
}

/// Fallible alias for [`parse_bvp_task_from_str`].
pub fn try_parse_bvp_task_from_str(input: &str) -> Result<BvpTaskSpec, BvpTaskError> {
    parse_bvp_task_from_str(input)
}

/// Fallible alias for [`parse_bvp_task_from_file`].
pub fn try_parse_bvp_task_from_file(path: Option<PathBuf>) -> Result<BvpTaskSpec, BvpTaskError> {
    parse_bvp_task_from_file(path)
}

/// Parse only the equation/BC/mesh/initial-guess part of the DSL.
pub fn parse_bvp_problem_from_document(
    document: &DocumentMap,
) -> Result<BvpProblemSpec, BvpTaskError> {
    let equations = parse_bvp_equations(document)?;
    let boundary_conditions = parse_boundary_conditions(document, &equations.unknowns)?;
    let mesh = parse_bvp_mesh(document)?;
    let initial_guess = parse_bvp_initial_guess(document, &equations.unknowns)?;

    Ok(BvpProblemSpec {
        equations,
        boundary_conditions,
        mesh,
        initial_guess,
    })
}

/// Parse only the solver-selection and solver-option part of the DSL.
pub fn parse_bvp_solver_settings_from_document(
    document: &DocumentMap,
) -> Result<BvpSolverSettingsSpec, BvpTaskError> {
    let solver = parse_bvp_solver_selection(document)?;
    let solver_options = if solver.family == BvpSolverFamilySpec::CorrectionNewton {
        BvpSolverOptionsSpec {
            correction_newton: Some(correction_newton::parse_options(document, &solver)?),
            ..Default::default()
        }
    } else {
        parse_bvp_solver_options(document)?
    };
    validate_bvp_solver_options(&solver_options)?;
    validate_bvp_option_compatibility(&solver, &solver_options)?;
    Ok(BvpSolverSettingsSpec {
        solver,
        solver_options,
    })
}

/// Parse a full BVP task from an already parsed document map.
pub fn parse_bvp_task_from_document(document: &DocumentMap) -> Result<BvpTaskSpec, BvpTaskError> {
    let problem = parse_bvp_problem_from_document(document)?;
    let solver_settings = parse_bvp_solver_settings_from_document(document)?;
    let postprocessing = parse_bvp_postprocessing(document)?;
    let continuation = if document.contains_key("continuation") {
        let parsed = parse_symbolic_equation_system(document, "x").map_err(map_equation_error)?;
        parse_continuation_spec(document, parsed.symbolic_rhs, &parsed.parameter_names)
            .map_err(map_equation_error)?
    } else {
        None
    };

    let spec = BvpTaskSpec {
        solver: solver_settings.solver,
        equations: problem.equations,
        boundary_conditions: problem.boundary_conditions,
        mesh: problem.mesh,
        initial_guess: problem.initial_guess,
        solver_options: solver_settings.solver_options,
        postprocessing,
        continuation,
    };
    validate_bvp_task_spec(&spec)?;
    Ok(spec)
}

/// Native BVP_Damp solver selected by a task document.
///
/// This enum belongs to the task runner: it keeps document execution separate
/// from the application-facing `BVP_api` facade while preserving each native
/// solver object and its state.
pub enum BvpDampTaskSolver {
    Damped(DampedBvpSolver),
    Frozen(FrozenBvpSolver),
}

impl BvpDampTaskSolver {
    pub fn try_solve(&mut self) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_solve().map(|_| ()),
            Self::Frozen(solver) => solver.try_solve().map(|_| ()),
        }
    }

    pub fn try_solve_with_cancellation_token(
        &mut self,
        token: &CancellationToken,
    ) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_solver_with_cancellation_token(token).map(|_| ()),
            Self::Frozen(solver) => solver.try_solver_with_cancellation_token(token).map(|_| ()),
        }
    }

    fn cancelled_snapshot(
        &self,
        iteration: usize,
    ) -> crate::numerical::BVP_Damp::telemetry::BvpDampCancelledSnapshot {
        match self {
            Self::Damped(solver) => solver.cancelled_snapshot(iteration),
            Self::Frozen(solver) => solver.cancelled_snapshot(iteration),
        }
    }

    pub fn get_result(&self) -> Option<DMatrix<f64>> {
        match self {
            Self::Damped(solver) => solver.get_result(),
            Self::Frozen(solver) => solver.get_result(),
        }
    }

    fn telemetry_snapshot(&self) -> crate::numerical::BVP_Damp::telemetry::BvpTelemetrySnapshot {
        match self {
            Self::Damped(solver) => solver.get_statistics().telemetry,
            Self::Frozen(solver) => solver.get_statistics().telemetry,
        }
    }

    fn failure_snapshot(&self) -> crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot {
        match self {
            Self::Damped(solver) => solver.failure_snapshot(),
            Self::Frozen(solver) => solver.failure_snapshot(),
        }
    }

    /// Return the solver's actual mesh, including restored endpoints/refinement.
    pub fn mesh(&self) -> Vec<f64> {
        match self {
            Self::Damped(solver) => solver.x_mesh.iter().copied().collect(),
            Self::Frozen(solver) => solver.x_mesh.iter().copied().collect(),
        }
    }

    fn detailed_trace_json(&self) -> serde_json::Value {
        match self {
            Self::Damped(solver) => serde_json::to_value(solver.damped_decision_trace_snapshot())
                .expect("typed Damped decision trace serializes"),
            Self::Frozen(solver) => serde_json::to_value(solver.frozen_iteration_trace_snapshot())
                .expect("typed Frozen iteration trace serializes"),
        }
    }

    fn execute_postprocessing(
        &self,
        plan: &PostprocessPlan,
    ) -> Result<crate::Utils::postprocessing::PostprocessReport, PostprocessError> {
        match self {
            Self::Damped(solver) => solver.execute_postprocessing(plan),
            Self::Frozen(solver) => solver.execute_postprocessing(plan),
        }
    }

    fn plot_result(&self) {
        match self {
            Self::Damped(solver) => solver.plot_result(),
            Self::Frozen(solver) => solver.plot_result(),
        }
    }

    fn damped_only_error(&self, operation: &str) -> BvpBackendIntegrationError {
        let strategy = match self {
            Self::Damped(_) => "Damped",
            Self::Frozen(solver) => solver.strategy.as_str(),
        };
        BvpBackendIntegrationError::InvalidSolverConfiguration {
            field: "strategy".to_string(),
            value: strategy.to_string(),
            message: format!("{operation} is currently supported only by the Damped route"),
        }
    }

    fn try_set_parameter_binding(
        &mut self,
        names: &[String],
        values: Vec<f64>,
    ) -> Result<(), BvpBackendIntegrationError> {
        let names = names.iter().map(String::as_str).collect::<Vec<_>>();
        match self {
            Self::Damped(solver) => {
                solver.try_set_parameter_names(Some(&names))?;
                solver.try_set_parameter_values(Some(values))
            }
            Self::Frozen(solver) => {
                solver.try_set_parameter_names(Some(&names))?;
                solver.try_set_parameter_values(Some(values))
            }
        }
    }

    fn try_set_damped_mesh(
        &mut self,
        t0: f64,
        t_end: f64,
        n_steps: usize,
    ) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_set_mesh(t0, t_end, n_steps),
            Self::Frozen(_) => Err(self.damped_only_error("mesh continuation")),
        }
    }

    fn try_set_damped_initial_guess(
        &mut self,
        guess: DMatrix<f64>,
    ) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_set_initial_guess(guess),
            Self::Frozen(_) => Err(self.damped_only_error("initial-guess reset")),
        }
    }

    fn try_set_damped_prepared_iterate(
        &mut self,
        iterate: DMatrix<f64>,
    ) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_set_prepared_iterate(iterate),
            Self::Frozen(_) => Err(self.damped_only_error("prepared-iterate reset")),
        }
    }

    fn try_solve_damped(
        &mut self,
        prepared: bool,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => {
                if prepared {
                    match cancellation {
                        Some(token) => solver.try_solver_prepared_with_cancellation_token(token)?,
                        None => solver.try_solver_prepared()?,
                    };
                } else {
                    match cancellation {
                        Some(token) => solver.try_solver_with_cancellation_token(token)?,
                        None => solver.try_solver()?,
                    };
                }
                Ok(())
            }
            Self::Frozen(_) => Err(self.damped_only_error("prepared continuation")),
        }
    }

    fn try_prepare_damped(&mut self) -> Result<(), BvpBackendIntegrationError> {
        match self {
            Self::Damped(solver) => solver.try_eq_generate(None, None),
            Self::Frozen(_) => Err(self.damped_only_error("prepared continuation")),
        }
    }
}

/// Build a native BVP_Damp solver from a full task specification.
pub fn build_bvp_solver_from_spec(spec: &BvpTaskSpec) -> Result<BvpDampTaskSolver, BvpTaskError> {
    validate_bvp_task_spec(spec)?;
    if spec.solver.family != BvpSolverFamilySpec::Damp {
        return Err(BvpTaskError::UnsupportedRoute(
            "build_bvp_solver_from_spec is only for BVP_Damp; use run_bvp_task for BVP_sci"
                .to_string(),
        ));
    }
    build_bvp_solver_from_problem_and_settings(&spec.problem_spec(), &spec.solver_settings_spec())
}

/// Build a native BVP_Damp solver from a Rust-side problem and task settings.
pub fn build_bvp_solver_from_problem_and_settings(
    problem: &BvpProblemSpec,
    settings: &BvpSolverSettingsSpec,
) -> Result<BvpDampTaskSolver, BvpTaskError> {
    validate_bvp_problem_spec(problem)?;
    validate_bvp_solver_options(&settings.solver_options)?;
    if settings.solver.family != BvpSolverFamilySpec::Damp {
        return Err(BvpTaskError::UnsupportedRoute(
            "the task builder accepts BVP_Damp settings only; use run_bvp_task for BVP_sci"
                .to_string(),
        ));
    }
    build_bvp_solver_core(
        &problem.equations,
        &problem.boundary_conditions,
        &problem.mesh,
        &problem.initial_guess,
        &settings.solver,
        &settings.solver_options,
    )
}

fn build_bvp_solver_core(
    equations: &BvpEquationSpec,
    boundary_conditions: &BoundaryConditionSpec,
    mesh: &BvpMeshSpec,
    initial_guess_spec: &BvpInitialGuessSpec,
    solver_selection: &BvpSolverSelectionSpec,
    solver_options: &BvpSolverOptionsSpec,
) -> Result<BvpDampTaskSolver, BvpTaskError> {
    let dimension = equations.unknowns.len();
    if initial_guess_spec.values.len() != dimension {
        return Err(BvpTaskError::Semantic(format!(
            "initial guess dimension {} does not match number of unknowns {}",
            initial_guess_spec.values.len(),
            dimension
        )));
    }

    let initial_guess = DMatrix::from_fn(dimension, mesh.n_steps, |row, _col| {
        initial_guess_spec.values[row]
    });

    let tolerance = solver_options.tolerance.unwrap_or(1e-5);
    let max_iterations = solver_options.max_iterations.unwrap_or(50);
    let mut generated_config = generated_backend_config_from_spec(
        &solver_options.generated_backend,
        &solver_selection.backend,
    )?;
    if let Some(mode) = solver_options.telemetry {
        generated_config.bvp_telemetry_mode = match mode {
            BvpSciTelemetryMode::Off => {
                crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Off
            }
            BvpSciTelemetryMode::Counters => {
                crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Counters
            }
            BvpSciTelemetryMode::Timings => {
                crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Timings
            }
            BvpSciTelemetryMode::Detailed => {
                crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Detailed
            }
        };
        generated_config.lambdify_telemetry_mode = match mode {
            BvpSciTelemetryMode::Off => {
                crate::symbolic::bvp::telemetry::BvpLambdifyTelemetryMode::Off
            }
            BvpSciTelemetryMode::Counters => {
                crate::symbolic::bvp::telemetry::BvpLambdifyTelemetryMode::Counters
            }
            BvpSciTelemetryMode::Timings => {
                crate::symbolic::bvp::telemetry::BvpLambdifyTelemetryMode::Timings
            }
            BvpSciTelemetryMode::Detailed => {
                crate::symbolic::bvp::telemetry::BvpLambdifyTelemetryMode::Detailed
            }
        };
        generated_config.aot_telemetry_mode = match mode {
            BvpSciTelemetryMode::Off | BvpSciTelemetryMode::Timings => {
                crate::symbolic::bvp::aot_telemetry::BvpAotTelemetryMode::Off
            }
            BvpSciTelemetryMode::Counters => {
                crate::symbolic::bvp::aot_telemetry::BvpAotTelemetryMode::Counters
            }
            BvpSciTelemetryMode::Detailed => {
                crate::symbolic::bvp::aot_telemetry::BvpAotTelemetryMode::Detailed
            }
        };
        if mode == BvpSciTelemetryMode::Detailed {
            generated_config = generated_config.with_bvp_logging_config(
                crate::numerical::BVP_Damp::telemetry::BvpLoggingConfig::new(
                    crate::numerical::BVP_Damp::telemetry::BvpLoggingMode::Detailed,
                )
                .with_max_events(512),
            );
        }
    }
    if let Some(frontend) = solver_selection.frontend {
        let symbolic_backend = match frontend {
            BvpFrontendSpec::ExprLegacy => BvpSymbolicAssemblyBackend::ExprLegacy,
            BvpFrontendSpec::AtomViewNative => BvpSymbolicAssemblyBackend::AtomView,
        };
        generated_config = generated_config.with_symbolic_assembly_backend(symbolic_backend);
    }
    if let Some(execution) = solver_selection.execution {
        let policy = match execution {
            BvpExecutionSpec::Lambdify => BackendSelectionPolicy::LambdifyOnly,
            BvpExecutionSpec::Aot => BackendSelectionPolicy::AotOnly,
        };
        generated_config = generated_config.with_backend_policy_override(Some(policy));
    }
    if matches!(
        generated_config.backend_policy_override,
        Some(
            BackendSelectionPolicy::NumericOnly
                | BackendSelectionPolicy::PreferAotThenNumeric
                | BackendSelectionPolicy::PreferLambdifyThenNumeric
        )
    ) {
        return Err(BvpTaskError::Semantic(
            "BVP task documents are symbolic inputs and cannot provide Rust numeric_rhs closures; \
             use lambdify/AOT backend policies in task docs, or the native damped NRBVP API with \
             set_numeric_rhs/with_numeric_rhs for pure numeric BVP solving"
                .to_string(),
        ));
    }

    let solver = match solver_selection.strategy {
        BvpStrategySpec::Damped => {
            let mut options = DampedSolverOptions::default();
            options.scheme = solver_selection.scheme.clone();
            options.strategy = "Damped".to_string();
            options.linear_sys_method = solver_options.linear_sys_method.clone();
            options.method = solver_selection.backend.as_solver_string();
            options.abs_tolerance = tolerance;
            options.max_iterations = max_iterations;
            options.strategy_params = Some(SolverParams {
                max_jac: None,
                max_damp_iter: None,
                damp_factor: None,
                adaptive: None,
            });
            options.rel_tolerance = Some(
                equations
                    .unknowns
                    .iter()
                    .cloned()
                    .map(|name| (name, 1e-4_f64))
                    .collect(),
            );
            let mut bounds = equations
                .unknowns
                .iter()
                .cloned()
                .map(|name| (name, (-1.0e6_f64, 1.0e6_f64)))
                .collect::<HashMap<_, _>>();
            if let Some(overrides) = &solver_options.bounds {
                bounds.extend(overrides.iter().map(|(name, pair)| (name.clone(), *pair)));
            }
            options.bounds = Some(bounds);
            options.loglevel = solver_options.loglevel.clone();
            options.generated_backend_config = generated_config;
            BvpDampTaskSolver::Damped(DampedBvpSolver::new_with_options(
                equations.rhs.clone(),
                initial_guess,
                equations.unknowns.clone(),
                equations.arg.clone(),
                boundary_conditions.conditions.clone(),
                mesh.t0,
                mesh.t_end,
                mesh.n_steps,
                options,
            ))
        }
        BvpStrategySpec::Frozen | BvpStrategySpec::Naive => {
            let strategy_params = if solver_selection.strategy == BvpStrategySpec::Frozen {
                Some(HashMap::from([("Frozen_naive".to_string(), None)]))
            } else {
                None
            };
            let mut options = FrozenSolverOptions::new(
                solver_selection.strategy.as_solver_string(),
                strategy_params,
                solver_options.linear_sys_method.clone(),
                solver_selection.backend.as_solver_string(),
                tolerance,
                max_iterations,
            )
            .with_scheme_name(solver_selection.scheme.clone())
            .with_generated_backend_config(generated_config);
            if let Some(bounds) = &solver_options.bounds {
                let mut complete_bounds = equations
                    .unknowns
                    .iter()
                    .cloned()
                    .map(|name| (name, (-1.0e6_f64, 1.0e6_f64)))
                    .collect::<HashMap<_, _>>();
                complete_bounds.extend(bounds.iter().map(|(name, pair)| (name.clone(), *pair)));
                options = options.with_bounds(complete_bounds);
            }
            options.strategy = solver_selection.strategy.as_solver_string();
            BvpDampTaskSolver::Frozen(FrozenBvpSolver::new_with_options(
                equations.rhs.clone(),
                initial_guess,
                equations.unknowns.clone(),
                equations.arg.clone(),
                boundary_conditions.conditions.clone(),
                mesh.t0,
                mesh.t_end,
                mesh.n_steps,
                options,
            ))
        }
    };

    if !equations.parameter_names.is_empty() {
        let parameter_values = equations
            .parameter_names
            .iter()
            .map(|name| {
                equations
                    .parameter_values
                    .get(name)
                    .copied()
                    .ok_or_else(|| BvpTaskError::InvalidConfiguration {
                        field: format!("parameters.{name}"),
                        message: "missing initial numeric value".to_string(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut solver = solver;
        solver
            .try_set_parameter_binding(&equations.parameter_names, parameter_values)
            .map_err(BvpTaskError::BvpDamp)?;
        Ok(solver)
    } else {
        Ok(solver)
    }
}

fn bvp_damped_diagnostics(segments: Vec<serde_json::Value>) -> Option<serde_json::Value> {
    (!segments.is_empty()).then(|| {
        serde_json::json!({
            "schema_version": 1,
            "kind": "bvp_damped_newton_diagnostics",
            "source": "native_bounded_decision_trace",
            "outcome": "complete",
            "segments": segments,
            "segments_omitted": false,
        })
    })
}

fn bvp_damp_solve_error(
    source: BvpBackendIntegrationError,
    solver: &BvpDampTaskSolver,
    spec: &BvpTaskSpec,
) -> BvpTaskError {
    let mode = spec
        .solver_options
        .telemetry
        .unwrap_or(BvpSciTelemetryMode::Off);
    if mode == BvpSciTelemetryMode::Off {
        return BvpTaskError::BvpDamp(source);
    }
    BvpTaskError::BvpDampWithTelemetry {
        source,
        snapshot: solver.failure_snapshot(),
        detailed_trace: (mode == BvpSciTelemetryMode::Detailed)
            .then(|| solver.detailed_trace_json()),
    }
}

fn bvp_damp_result_error(
    source: BvpSolverResultFailure,
    solver: &BvpDampTaskSolver,
    spec: &BvpTaskSpec,
) -> BvpTaskError {
    let mode = spec
        .solver_options
        .telemetry
        .unwrap_or(BvpSciTelemetryMode::Off);
    if mode == BvpSciTelemetryMode::Off {
        return BvpTaskError::SolverResult(source);
    }
    BvpTaskError::BvpDampResultWithTelemetry {
        source,
        snapshot: solver.failure_snapshot(),
        detailed_trace: (mode == BvpSciTelemetryMode::Detailed)
            .then(|| solver.detailed_trace_json()),
    }
}

fn bvp_damp_continuation_error(
    source: BvpBackendIntegrationError,
    solver: &BvpDampTaskSolver,
    spec: &BvpTaskSpec,
    failed_segment_index: usize,
    executed: Vec<BvpTaskSegmentResult>,
    completed_telemetry: Vec<Option<crate::numerical::BVP_Damp::telemetry::BvpTelemetrySnapshot>>,
    completed_traces: Vec<Option<serde_json::Value>>,
) -> BvpTaskError {
    let telemetry_requested = spec
        .solver_options
        .telemetry
        .is_some_and(|mode| mode != BvpSciTelemetryMode::Off);
    let detailed = spec.solver_options.telemetry == Some(BvpSciTelemetryMode::Detailed);
    let completed_segments = executed
        .into_iter()
        .enumerate()
        .map(|(index, result)| BvpTaskPartialSegment {
            result,
            telemetry: completed_telemetry.get(index).cloned().flatten(),
            detailed_trace: completed_traces.get(index).cloned().flatten(),
        })
        .collect();
    BvpTaskError::BvpDampContinuationFailure {
        source,
        report: BvpDampContinuationFailureReport {
            failed_segment_index,
            completed_segments,
            active_snapshot: telemetry_requested.then(|| solver.failure_snapshot()),
            active_detailed_trace: detailed.then(|| solver.detailed_trace_json()),
        },
    }
}

fn bvp_damp_continuation_result_error(
    source: BvpSolverResultFailure,
    solver: &BvpDampTaskSolver,
    spec: &BvpTaskSpec,
    failed_segment_index: usize,
    executed: Vec<BvpTaskSegmentResult>,
    completed_telemetry: Vec<Option<crate::numerical::BVP_Damp::telemetry::BvpTelemetrySnapshot>>,
    completed_traces: Vec<Option<serde_json::Value>>,
) -> BvpTaskError {
    let mode = spec
        .solver_options
        .telemetry
        .unwrap_or(BvpSciTelemetryMode::Off);
    let completed_segments = executed
        .into_iter()
        .enumerate()
        .map(|(index, result)| BvpTaskPartialSegment {
            result,
            telemetry: completed_telemetry.get(index).cloned().flatten(),
            detailed_trace: completed_traces.get(index).cloned().flatten(),
        })
        .collect();
    BvpTaskError::BvpDampContinuationResultFailure {
        source,
        report: BvpDampContinuationFailureReport {
            failed_segment_index,
            completed_segments,
            active_snapshot: (mode != BvpSciTelemetryMode::Off).then(|| solver.failure_snapshot()),
            active_detailed_trace: (mode == BvpSciTelemetryMode::Detailed)
                .then(|| solver.detailed_trace_json()),
        },
    }
}

/// Parse and run a full BVP task document in one step.
pub fn run_bvp_task_from_str(input: &str) -> Result<BvpTaskRunResult, BvpTaskError> {
    let spec = parse_bvp_task_from_str(input)?;
    run_bvp_task(spec)
}

/// Execute a fully parsed BVP task and apply any requested postprocessing.
pub fn run_bvp_task(spec: BvpTaskSpec) -> Result<BvpTaskRunResult, BvpTaskError> {
    run_bvp_task_internal(spec, None)
}

/// Execute a BVP task with a cooperative token on routes that support a
/// solver-defined safe checkpoint. Unsupported families reject before solve.
pub fn run_bvp_task_with_cancellation_token(
    spec: BvpTaskSpec,
    token: &CancellationToken,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    if token.is_cancelled() {
        return Err(BvpTaskError::CancelledBeforePreparation {
            solver: match spec.solver.family {
                BvpSolverFamilySpec::Sci => "BVP_sci",
                BvpSolverFamilySpec::CorrectionNewton => "BVP_CorrectionNewton",
                BvpSolverFamilySpec::Damp => "BVP_Damp",
            },
        });
    }
    run_bvp_task_internal(spec, Some(token))
}

fn run_bvp_task_internal(
    spec: BvpTaskSpec,
    cancellation: Option<&CancellationToken>,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    validate_bvp_task_spec(&spec)?;
    match spec.solver.family {
        BvpSolverFamilySpec::Damp => run_bvp_damp_task(spec, cancellation),
        BvpSolverFamilySpec::Sci => run_bvp_sci_task(spec, cancellation),
        BvpSolverFamilySpec::CorrectionNewton => correction_newton::run_task(spec, cancellation),
    }
}

fn run_bvp_damp_task(
    spec: BvpTaskSpec,
    cancellation: Option<&CancellationToken>,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    if matches!(
        spec.continuation
            .as_ref()
            .map(|continuation| continuation.mode),
        Some(ContinuationMode::Warm | ContinuationMode::Prepared)
    ) {
        return run_bvp_damp_reused_continuation(spec, cancellation);
    }
    let segments = continuation_rows(&spec)?;
    let mut executed = Vec::with_capacity(segments.len());
    let mut continuation_telemetry = BvpTaskContinuationTelemetry::default();
    let mut runtime_telemetry = BvpTaskRuntimeTelemetry::for_spec(&spec);
    let mut diagnostic_segments = Vec::new();
    let mut completed_telemetry = Vec::new();
    let mut completed_traces = Vec::new();
    for (index, values) in segments.iter().enumerate() {
        let segment_spec = bind_continuation_segment(&spec, values)?;
        let mut solver = build_bvp_solver_from_spec(&segment_spec)?;
        let solve_result = match cancellation {
            Some(token) => solver.try_solve_with_cancellation_token(token),
            None => solver.try_solve(),
        };
        if let Err(error) = solve_result {
            if let BvpBackendIntegrationError::Cancelled { iteration } = &error {
                let cancelled = solver.cancelled_snapshot(*iteration);
                if spec.continuation.is_some() {
                    return Err(BvpTaskError::BvpDampContinuationFailure {
                        source: error,
                        report: BvpDampContinuationFailureReport {
                            failed_segment_index: index,
                            completed_segments: executed
                                .into_iter()
                                .enumerate()
                                .map(|(segment_index, result)| BvpTaskPartialSegment {
                                    result,
                                    telemetry: completed_telemetry
                                        .get(segment_index)
                                        .cloned()
                                        .flatten(),
                                    detailed_trace: completed_traces
                                        .get(segment_index)
                                        .cloned()
                                        .flatten(),
                                })
                                .collect(),
                            active_snapshot: Some(
                                crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot {
                                    route: cancelled.route,
                                    iteration: cancelled.iteration,
                                    mesh: cancelled.mesh,
                                    packed_state: cancelled.packed_state,
                                    telemetry: cancelled.telemetry,
                                },
                            ),
                            active_detailed_trace: (segment_spec.solver_options.telemetry
                                == Some(BvpSciTelemetryMode::Detailed))
                            .then(|| solver.detailed_trace_json()),
                        },
                    });
                }
                return Err(BvpTaskError::Cancelled {
                    snapshot: cancelled,
                });
            }
            if spec.continuation.is_some() {
                return Err(bvp_damp_continuation_error(
                    error,
                    &solver,
                    &segment_spec,
                    index,
                    executed,
                    completed_telemetry,
                    completed_traces,
                ));
            }
            return Err(bvp_damp_solve_error(error, &solver, &segment_spec));
        }
        let segment_telemetry = solver.telemetry_snapshot();
        runtime_telemetry.record_damped(&segment_telemetry);
        completed_telemetry.push(
            (segment_telemetry.telemetry_mode
                != crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Off)
                .then(|| segment_telemetry.clone()),
        );
        if segment_spec.solver_options.telemetry == Some(BvpSciTelemetryMode::Detailed) {
            let trace = solver.detailed_trace_json();
            completed_traces.push(Some(trace.clone()));
            diagnostic_segments.push(serde_json::json!({
                "index": index,
                "parameter_values": values,
                "trace": trace,
            }));
        } else {
            completed_traces.push(None);
        }
        let Some(result) = solver.get_result() else {
            let source = BvpSolverResultFailure::NoResult { solver: "BVP_Damp" };
            if spec.continuation.is_some() {
                return Err(bvp_damp_continuation_result_error(
                    source,
                    &solver,
                    &segment_spec,
                    index,
                    executed,
                    completed_telemetry,
                    completed_traces,
                ));
            }
            return Err(bvp_damp_result_error(source, &solver, &segment_spec));
        };
        let mesh = solver.mesh();
        validate_damped_result_shape(&result, &mesh, &segment_spec.equations.unknowns)?;
        let plan = segment_spec.postprocessing.to_plan("bvp_result.csv");
        if !plan.actions.is_empty() {
            solver
                .execute_postprocessing(&plan)
                .map_err(BvpTaskError::Postprocess)?;
        }
        if segment_spec.postprocessing.plot {
            solver.plot_result();
        }
        continuation_telemetry.segments += 1;
        continuation_telemetry.fresh_preparations += 1;
        continuation_telemetry.peak_result_elements = continuation_telemetry
            .peak_result_elements
            .max(result.len());
        executed.push(BvpTaskSegmentResult {
            index,
            parameters: values.clone(),
            mesh,
            result,
        });
    }
    let result = executed.last().map(|segment| segment.result.clone());
    let mesh = executed.last().map(|segment| segment.mesh.clone());
    Ok(BvpTaskRunResult {
        specification: spec,
        result,
        mesh,
        continuation_segments: executed,
        continuation_telemetry,
        runtime_telemetry: Some(runtime_telemetry),
        correction_newton_report: None,
        native_diagnostics: bvp_damped_diagnostics(diagnostic_segments),
    })
}

/// Execute a BVP_Damp continuation while retaining its prepared symbolic and
/// generated callback bundle. Numeric parameter rebinding invalidates only
/// numeric Jacobian/factor state; a mesh change explicitly re-prepares layout.
fn run_bvp_damp_reused_continuation(
    spec: BvpTaskSpec,
    cancellation: Option<&CancellationToken>,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    let continuation =
        spec.continuation
            .as_ref()
            .ok_or_else(|| BvpTaskError::InvalidConfiguration {
                field: "continuation.mode".to_string(),
                message: "warm/prepared mode requires a continuation section".to_string(),
            })?;
    let rows = continuation.value_grid.clone();
    if rows.is_empty() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "continuation.value_grid".to_string(),
            message: "must contain at least one row".to_string(),
        });
    }

    // Keep the symbolic parameter schema intact. Unlike fresh mode this is
    // intentionally not substituted into new expressions per segment.
    let mut prepared_spec = spec.clone();
    prepared_spec.equations.rhs = continuation.symbolic_rhs.clone();
    prepared_spec.continuation = None;
    let mut solver = build_bvp_solver_from_spec(&prepared_spec)?;
    if !matches!(&solver, BvpDampTaskSolver::Damped(_)) {
        return Err(BvpTaskError::UnsupportedRoute(
            "warm/prepared BVP_Damp continuation currently requires the Damped native solver"
                .to_string(),
        ));
    }
    let mut executed = Vec::with_capacity(rows.len());
    let mut telemetry = BvpTaskContinuationTelemetry::default();
    let mut runtime_telemetry = BvpTaskRuntimeTelemetry::for_spec(&spec);
    let mut prepared = false;
    let mut previous_result: Option<DMatrix<f64>> = None;
    let mut diagnostic_segments = Vec::new();
    let mut completed_telemetry = Vec::new();
    let mut completed_traces = Vec::new();

    for (index, row) in rows.iter().enumerate() {
        let parameters = bvp_parameter_values(&spec, continuation, row)?;
        solver
            .try_set_parameter_binding(&spec.equations.parameter_names, parameters)
            .map_err(BvpTaskError::BvpDamp)?;

        let restart = continuation_needs_restart(continuation, index);
        let mut mesh_changed = false;
        if restart {
            let t0 = continuation
                .t0_values
                .as_ref()
                .and_then(|values| values.get(if values.len() == 1 { 0 } else { index }))
                .copied()
                .unwrap_or(spec.mesh.t0);
            let t_end = continuation
                .t_end_values
                .as_ref()
                .and_then(|values| values.get(if values.len() == 1 { 0 } else { index }))
                .copied()
                .unwrap_or(spec.mesh.t_end);
            mesh_changed = t0 != spec.mesh.t0
                || t_end != spec.mesh.t_end
                || continuation.t0_values.is_some()
                || continuation.t_end_values.is_some();
            if mesh_changed {
                solver
                    .try_set_damped_mesh(t0, t_end, spec.mesh.n_steps)
                    .map_err(BvpTaskError::BvpDamp)?;
                telemetry.mesh_restarts += 1;
            }

            let initial_guess = if let Some(values) = continuation
                .y0_values
                .as_ref()
                .and_then(|values| values.get(if values.len() == 1 { 0 } else { index }))
            {
                DMatrix::from_fn(
                    spec.equations.unknowns.len(),
                    spec.mesh.n_steps,
                    |row, _| values[row],
                )
            } else if let Some(previous) = previous_result.as_ref() {
                damped_initial_guess_from_result(
                    previous,
                    spec.equations.unknowns.len(),
                    spec.mesh.n_steps,
                )
            } else {
                DMatrix::from_fn(
                    spec.equations.unknowns.len(),
                    spec.mesh.n_steps,
                    |row, _| spec.initial_guess.values[row],
                )
            };
            if mesh_changed {
                solver
                    .try_set_damped_initial_guess(initial_guess)
                    .map_err(BvpTaskError::BvpDamp)?;
            } else {
                solver
                    .try_set_damped_prepared_iterate(initial_guess)
                    .map_err(BvpTaskError::BvpDamp)?;
            }
            // The first segment consumes the document's initial guess; it is
            // preparation, not a continuation restart. Count only later
            // segment-level resets here.
            if index > 0 {
                telemetry.initial_guess_restarts += 1;
            }
        } else if let Some(previous) = previous_result.as_ref() {
            solver
                .try_set_damped_prepared_iterate(damped_initial_guess_from_result(
                    previous,
                    spec.equations.unknowns.len(),
                    spec.mesh.n_steps,
                ))
                .map_err(BvpTaskError::BvpDamp)?;
            telemetry.initial_guess_restarts += 1;
        }

        if mesh_changed {
            solver.try_prepare_damped().map_err(BvpTaskError::BvpDamp)?;
            prepared = true;
        }
        if let Err(error) = solver.try_solve_damped(prepared, cancellation) {
            if let BvpBackendIntegrationError::Cancelled { iteration } = &error {
                let cancelled = solver.cancelled_snapshot(*iteration);
                return Err(BvpTaskError::BvpDampContinuationFailure {
                    source: error,
                    report: BvpDampContinuationFailureReport {
                        failed_segment_index: index,
                        completed_segments: executed
                            .into_iter()
                            .enumerate()
                            .map(|(segment_index, result)| BvpTaskPartialSegment {
                                result,
                                telemetry: completed_telemetry
                                    .get(segment_index)
                                    .cloned()
                                    .flatten(),
                                detailed_trace: completed_traces
                                    .get(segment_index)
                                    .cloned()
                                    .flatten(),
                            })
                            .collect(),
                        active_snapshot: Some(
                            crate::numerical::BVP_Damp::telemetry::BvpDampFailureSnapshot {
                                route: cancelled.route,
                                iteration: cancelled.iteration,
                                mesh: cancelled.mesh,
                                packed_state: cancelled.packed_state,
                                telemetry: cancelled.telemetry,
                            },
                        ),
                        active_detailed_trace: (spec.solver_options.telemetry
                            == Some(BvpSciTelemetryMode::Detailed))
                        .then(|| solver.detailed_trace_json()),
                    },
                });
            }
            return Err(bvp_damp_continuation_error(
                error,
                &solver,
                &spec,
                index,
                executed,
                completed_telemetry,
                completed_traces,
            ));
        }
        let segment_telemetry = solver.telemetry_snapshot();
        completed_telemetry.push(
            (segment_telemetry.telemetry_mode
                != crate::numerical::BVP_Damp::telemetry::BvpTelemetryMode::Off)
                .then(|| segment_telemetry.clone()),
        );
        if spec.solver_options.telemetry == Some(BvpSciTelemetryMode::Detailed) {
            let trace = solver.detailed_trace_json();
            completed_traces.push(Some(trace.clone()));
            diagnostic_segments.push(serde_json::json!({
                "index": index,
                "parameter_values": row,
                "trace": trace,
            }));
        } else {
            completed_traces.push(None);
        }
        prepared = true;
        telemetry.segments += 1;
        if index > 0 {
            telemetry.prepared_reuses += 1;
        } else {
            telemetry.fresh_preparations += 1;
        }

        let Some(result) = solver.get_result() else {
            return Err(bvp_damp_continuation_result_error(
                BvpSolverResultFailure::NoResult { solver: "BVP_Damp" },
                &solver,
                &spec,
                index,
                executed,
                completed_telemetry,
                completed_traces,
            ));
        };
        let mesh = solver.mesh();
        validate_damped_result_shape(&result, &mesh, &spec.equations.unknowns)?;
        telemetry.peak_result_elements = telemetry.peak_result_elements.max(result.len());
        let plan = spec.postprocessing.to_plan("bvp_result.csv");
        if !plan.actions.is_empty() {
            solver
                .execute_postprocessing(&plan)
                .map_err(BvpTaskError::Postprocess)?;
        }
        if spec.postprocessing.plot {
            solver.plot_result();
        }
        previous_result = Some(result.clone());
        executed.push(BvpTaskSegmentResult {
            index,
            parameters: row.clone(),
            mesh,
            result,
        });
    }

    runtime_telemetry.record_damped(&solver.telemetry_snapshot());
    let result = executed.last().map(|segment| segment.result.clone());
    let mesh = executed.last().map(|segment| segment.mesh.clone());
    Ok(BvpTaskRunResult {
        specification: spec,
        result,
        mesh,
        continuation_segments: executed,
        continuation_telemetry: telemetry,
        runtime_telemetry: Some(runtime_telemetry),
        correction_newton_report: None,
        native_diagnostics: bvp_damped_diagnostics(diagnostic_segments),
    })
}

fn validate_bvp_task_spec(spec: &BvpTaskSpec) -> Result<(), BvpTaskError> {
    validate_bvp_problem_spec(&spec.problem_spec())?;
    validate_bvp_solver_options(&spec.solver_options)?;
    validate_bvp_option_compatibility(&spec.solver, &spec.solver_options)?;
    if let Some(bounds) = &spec.solver_options.bounds {
        for name in bounds.keys() {
            if !spec
                .equations
                .unknowns
                .iter()
                .any(|unknown| unknown == name)
            {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("bounds.{name}"),
                    message: "state is not declared in equations.unknowns".to_string(),
                });
            }
        }
    }
    if spec.solver.family == BvpSolverFamilySpec::CorrectionNewton {
        correction_newton::validate_task(spec)?;
    }
    if spec.solver.family == BvpSolverFamilySpec::Sci
        && spec
            .solver_options
            .max_nodes
            .is_some_and(|max_nodes| max_nodes < spec.mesh.n_steps)
    {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "solver_options.max_nodes".to_string(),
            message: "must be greater than or equal to the initial mesh node count".to_string(),
        });
    }
    if let Some(endpoint) = spec.solver_options.singular_term_a {
        if !endpoint.is_finite() || endpoint != spec.mesh.t0 {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.singular_term_a".to_string(),
                message: "must equal mesh.t0, the left endpoint used by the BVP_sci singular-term formulation".to_string(),
            });
        }
    }
    if let Some(matrix) = &spec.solver_options.singular_term_matrix {
        let expected = spec
            .equations
            .unknowns
            .len()
            .saturating_mul(spec.equations.unknowns.len());
        if matrix.len() != expected {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.singular_term_matrix".to_string(),
                message: format!(
                    "expected {expected} row-major entries for an {}x{} matrix, got {}",
                    spec.equations.unknowns.len(),
                    spec.equations.unknowns.len(),
                    matrix.len()
                ),
            });
        }
    }

    for (name, value) in &spec.equations.parameter_values {
        if !value.is_finite() {
            return Err(BvpTaskError::InvalidConfiguration {
                field: format!("parameters.{name}"),
                message: "must be finite".to_string(),
            });
        }
    }
    for name in &spec.equations.parameter_names {
        if !spec.equations.parameter_values.contains_key(name) {
            return Err(BvpTaskError::InvalidConfiguration {
                field: format!("parameters.{name}"),
                message: "declared BVP parameter requires an initial numeric value".to_string(),
            });
        }
    }

    if let Some(continuation) = &spec.continuation {
        if continuation.parameters.is_empty() || continuation.value_grid.is_empty() {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "continuation.value_grid".to_string(),
                message: "must contain at least one parameter row".to_string(),
            });
        }
        for parameter in &continuation.parameters {
            if !spec
                .equations
                .parameter_names
                .iter()
                .any(|declared| declared == parameter)
            {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("continuation.parameters.{parameter}"),
                    message: "parameter is not declared in equations".to_string(),
                });
            }
        }
        for (row, values) in continuation.value_grid.iter().enumerate() {
            if values.len() != continuation.parameters.len() {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("continuation.value_grid[{row}]"),
                    message: format!(
                        "expected {} values, got {}",
                        continuation.parameters.len(),
                        values.len()
                    ),
                });
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("continuation.value_grid[{row}]"),
                    message: "all values must be finite".to_string(),
                });
            }
        }
        if let Some(y0_values) = &continuation.y0_values {
            for (row, values) in y0_values.iter().enumerate() {
                if values.len() != spec.equations.unknowns.len() {
                    return Err(BvpTaskError::InvalidConfiguration {
                        field: format!("continuation.y0_values[{row}]"),
                        message: format!(
                            "expected {} values, got {}",
                            spec.equations.unknowns.len(),
                            values.len()
                        ),
                    });
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(BvpTaskError::InvalidConfiguration {
                        field: format!("continuation.y0_values[{row}]"),
                        message: "all values must be finite".to_string(),
                    });
                }
            }
        }
        for (field, values) in [
            ("continuation.t0_values", continuation.t0_values.as_ref()),
            (
                "continuation.t_end_values",
                continuation.t_end_values.as_ref(),
            ),
        ] {
            if let Some(values) = values {
                if values.len() != continuation.value_grid.len() {
                    return Err(BvpTaskError::InvalidConfiguration {
                        field: field.to_string(),
                        message: format!(
                            "expected {} values, got {}",
                            continuation.value_grid.len(),
                            values.len()
                        ),
                    });
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(BvpTaskError::InvalidConfiguration {
                        field: field.to_string(),
                        message: "all values must be finite".to_string(),
                    });
                }
            }
        }
    }
    Ok(())
}

fn validate_bvp_problem_spec(problem: &BvpProblemSpec) -> Result<(), BvpTaskError> {
    let mesh = &problem.mesh;
    if !mesh.t0.is_finite() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "mesh.t0".to_string(),
            message: "must be finite".to_string(),
        });
    }
    if !mesh.t_end.is_finite() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "mesh.t_end".to_string(),
            message: "must be finite".to_string(),
        });
    }
    if mesh.t_end <= mesh.t0 {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "mesh.t_end".to_string(),
            message: "must be greater than mesh.t0".to_string(),
        });
    }
    if mesh.n_steps < 2 {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "mesh.n_steps".to_string(),
            message: "must be at least 2".to_string(),
        });
    }
    if problem.initial_guess.values.len() != problem.equations.unknowns.len() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "initial_guess".to_string(),
            message: format!(
                "expected {} values, got {}",
                problem.equations.unknowns.len(),
                problem.initial_guess.values.len()
            ),
        });
    }
    if problem
        .initial_guess
        .values
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "initial_guess".to_string(),
            message: "all values must be finite".to_string(),
        });
    }
    for (unknown, conditions) in &problem.boundary_conditions.conditions {
        for (_, value) in conditions {
            if !value.is_finite() {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("boundary_conditions.{unknown}"),
                    message: "all values must be finite".to_string(),
                });
            }
        }
    }
    Ok(())
}

fn validate_bvp_solver_options(options: &BvpSolverOptionsSpec) -> Result<(), BvpTaskError> {
    if let Some(tolerance) = options.tolerance {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.tolerance".to_string(),
                message: "must be finite and greater than zero".to_string(),
            });
        }
    }
    if matches!(options.max_iterations, Some(0)) {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "solver_options.max_iterations".to_string(),
            message: "must be greater than zero".to_string(),
        });
    }
    if let (Some(legacy), Some(native)) = (options.max_iterations, options.max_newton_iterations) {
        if legacy != native {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.max_iterations/max_newton_iterations".to_string(),
                message:
                    "the compatibility alias and native BVP_sci limit must agree when both are set"
                        .to_string(),
            });
        }
    }
    for (field, value) in [("boundary_tolerance", options.boundary_tolerance)] {
        if value.is_some_and(|value| !value.is_finite() || value <= 0.0) {
            return Err(BvpTaskError::InvalidConfiguration {
                field: format!("solver_options.{field}"),
                message: "must be finite and greater than zero".to_string(),
            });
        }
    }
    if let Some(bounds) = &options.bounds {
        if bounds.is_empty() {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "bounds".to_string(),
                message: "must contain at least one state bound".to_string(),
            });
        }
        for (name, &(lower, upper)) in bounds {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(BvpTaskError::InvalidConfiguration {
                    field: format!("bounds.{name}"),
                    message: "expected finite lower <= upper bounds".to_string(),
                });
            }
        }
    }
    for (field, value) in [
        ("max_nodes", options.max_nodes),
        ("max_newton_iterations", options.max_newton_iterations),
        ("max_jacobian_refreshes", options.max_jacobian_refreshes),
        ("max_mesh_refinements", options.max_mesh_refinements),
        ("max_backtracking_steps", options.max_backtracking_steps),
    ] {
        if value == Some(0) {
            return Err(BvpTaskError::InvalidConfiguration {
                field: format!("solver_options.{field}"),
                message: "must be greater than zero".to_string(),
            });
        }
    }
    if options.banded_lower == Some(0) || options.banded_upper == Some(0) {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "solver_options.banded_lower/banded_upper".to_string(),
            message: "band widths must be greater than zero".to_string(),
        });
    }
    if options.singular_term_a.is_some() != options.singular_term_matrix.is_some() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "solver_options.singular_term_a/singular_term_matrix".to_string(),
            message: "both singular-term endpoint and matrix must be provided".to_string(),
        });
    }
    if let Some(policy) = options.execution_policy {
        let min_work = options.execution_min_work.unwrap_or(0);
        if matches!(policy, BvpSciExecutionPolicy::Sequential)
            && options.execution_min_work.is_some()
        {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.execution_min_work".to_string(),
                message: "is only valid for parallel or auto execution".to_string(),
            });
        }
        let _ = min_work;
    } else if options.execution_min_work.is_some() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "solver_options.execution_min_work".to_string(),
            message: "requires an explicit execution_policy".to_string(),
        });
    }
    if let Some(matrix) = &options.singular_term_matrix {
        if matrix.iter().any(|value| !value.is_finite()) {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.singular_term_matrix".to_string(),
                message: "all matrix entries must be finite".to_string(),
            });
        }
    }
    Ok(())
}

fn validate_bvp_option_compatibility(
    solver: &BvpSolverSelectionSpec,
    options: &BvpSolverOptionsSpec,
) -> Result<(), BvpTaskError> {
    if solver.family == BvpSolverFamilySpec::CorrectionNewton {
        return correction_newton::validate_options(solver, options);
    }
    if options.correction_newton.is_some() {
        return Err(BvpTaskError::UnsupportedOption {
            option: "solver_options.correction_newton".into(),
            solver: bvp_solver_capabilities(solver.family).name.into(),
        });
    }
    let unsupported: Vec<(&str, bool)> = match solver.family {
        BvpSolverFamilySpec::CorrectionNewton => unreachable!("validated above"),
        BvpSolverFamilySpec::Damp => vec![
            ("boundary_tolerance", options.boundary_tolerance.is_some()),
            ("max_nodes", options.max_nodes.is_some()),
            (
                "max_newton_iterations",
                options.max_newton_iterations.is_some(),
            ),
            (
                "max_jacobian_refreshes",
                options.max_jacobian_refreshes.is_some(),
            ),
            (
                "max_mesh_refinements",
                options.max_mesh_refinements.is_some(),
            ),
            (
                "max_backtracking_steps",
                options.max_backtracking_steps.is_some(),
            ),
            ("banded_lower", options.banded_lower.is_some()),
            ("banded_upper", options.banded_upper.is_some()),
            (
                "sparse_factorization",
                options.sparse_factorization.is_some(),
            ),
            ("execution_policy", options.execution_policy.is_some()),
            ("execution_min_work", options.execution_min_work.is_some()),
            ("output_policy", options.output_policy.is_some()),
            ("singular_term_a", options.singular_term_a.is_some()),
            (
                "singular_term_matrix",
                options.singular_term_matrix.is_some(),
            ),
        ],
        BvpSolverFamilySpec::Sci => vec![
            ("bounds", options.bounds.is_some()),
            ("linear_sys_method", options.linear_sys_method.is_some()),
            ("loglevel", options.loglevel.is_some()),
            (
                "generated_backend",
                options.generated_backend.preset.is_some(),
            ),
            (
                "matrix_backend",
                options.generated_backend.matrix_backend.is_some(),
            ),
            (
                "backend_policy",
                options.generated_backend.backend_policy.is_some(),
            ),
            (
                "symbolic_backend",
                options.generated_backend.symbolic_backend.is_some(),
            ),
            (
                "aot_compile_preset",
                options.generated_backend.aot_compile_preset.is_some(),
            ),
            (
                "aot_execution_policy",
                options.generated_backend.aot_execution_policy.is_some(),
            ),
            (
                "banded_linear_solver",
                options.generated_backend.banded_linear_solver.is_some(),
            ),
            (
                "refinement_steps",
                options.generated_backend.refinement_steps.is_some(),
            ),
        ],
    };
    if let Some((option, _)) = unsupported.into_iter().find(|(_, present)| *present) {
        return Err(BvpTaskError::UnsupportedOption {
            option: if option == "bounds" {
                "bounds".to_string()
            } else {
                format!("solver_options.{option}")
            },
            solver: match solver.family {
                BvpSolverFamilySpec::Damp => "BVP_Damp".to_string(),
                BvpSolverFamilySpec::Sci => "BVP_sci".to_string(),
                BvpSolverFamilySpec::CorrectionNewton => "BVP_CorrectionNewton".to_string(),
            },
        });
    }
    if solver.family == BvpSolverFamilySpec::Sci {
        if matches!(solver.execution, Some(BvpExecutionSpec::Aot))
            && options.generated_backend.aot_output_dir.is_none()
        {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.aot_output_dir".to_string(),
                message: "is required for BVP_sci AOT execution".to_string(),
            });
        }
        if !matches!(solver.execution, Some(BvpExecutionSpec::Aot)) {
            let aot_settings_present = options.generated_backend.aot_codegen_backend.is_some()
                || options.generated_backend.aot_c_compiler.is_some()
                || options.generated_backend.aot_build_policy.is_some()
                || options.generated_backend.aot_build_profile.is_some()
                || options.generated_backend.aot_output_dir.is_some()
                || options.generated_backend.aot_handoff_path.is_some();
            if aot_settings_present {
                return Err(BvpTaskError::UnsupportedOption {
                    option: "solver_options.aot_* (task execution is not AOT)".to_string(),
                    solver: "BVP_sci Lambdify route".to_string(),
                });
            }
        }
        if options.sparse_factorization.is_some() && solver.backend != BvpLinearBackendSpec::Sparse
        {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.sparse_factorization".to_string(),
                message: "is only applicable when method is Sparse".to_string(),
            });
        }
        if (options.banded_lower.is_some() || options.banded_upper.is_some())
            && solver.backend != BvpLinearBackendSpec::Banded
        {
            return Err(BvpTaskError::InvalidConfiguration {
                field: "solver_options.banded_lower/banded_upper".to_string(),
                message: "band widths are only applicable when method is Banded".to_string(),
            });
        }
    }
    Ok(())
}

fn run_bvp_sci_task(
    spec: BvpTaskSpec,
    cancellation: Option<&CancellationToken>,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    if spec.postprocessing.plot {
        return Err(BvpTaskError::UnsupportedRoute(
            "BVP_sci legacy `plot` is not connected; use the typed postprocessing actions"
                .to_string(),
        ));
    }
    if matches!(
        spec.continuation
            .as_ref()
            .map(|continuation| continuation.mode),
        Some(ContinuationMode::Warm | ContinuationMode::Prepared)
    ) {
        return run_bvp_sci_reused_continuation(spec, cancellation);
    }
    let segments = continuation_rows(&spec)?;
    let mut executed = Vec::with_capacity(segments.len());
    let mut runtime_telemetry = BvpTaskRuntimeTelemetry::for_spec(&spec);
    for (index, values) in segments.iter().enumerate() {
        let segment_spec = bind_continuation_segment(&spec, values)?;
        let mut solver = build_bvp_sci_solver_from_spec(&segment_spec)?;
        let solution = match cancellation {
            Some(token) => solver.solve_with_cancellation_token(token),
            None => solver.solve(),
        }
        .map_err(|source| BvpTaskError::BvpSciWithTelemetry {
            source: Box::new(source),
            telemetry: (segment_spec
                .solver_options
                .telemetry
                .unwrap_or(BvpSciTelemetryMode::Off)
                != BvpSciTelemetryMode::Off)
                .then(|| Box::new(solver.plan().telemetry_snapshot())),
        })?;
        runtime_telemetry.record(&solver.plan().telemetry_snapshot());
        let plan = segment_spec.postprocessing.to_plan("bvp_result.csv");
        if !plan.actions.is_empty() {
            let dataset = sci_solution_dataset(&solution, &segment_spec.equations.unknowns)?;
            plan.execute(&dataset).map_err(BvpTaskError::Postprocess)?;
        }
        let result = sci_solution_matrix(&solution)?;
        let mesh = solution.x.clone();
        executed.push(BvpTaskSegmentResult {
            index,
            parameters: values.clone(),
            mesh,
            result,
        });
    }
    let result = executed.last().map(|segment| segment.result.clone());
    let mesh = executed.last().map(|segment| segment.mesh.clone());
    let continuation_telemetry = BvpTaskContinuationTelemetry {
        segments: executed.len(),
        fresh_preparations: executed.len(),
        peak_result_elements: result.as_ref().map(DMatrix::len).unwrap_or(0),
        ..Default::default()
    };
    Ok(BvpTaskRunResult {
        specification: spec,
        result,
        mesh,
        continuation_segments: executed,
        continuation_telemetry,
        runtime_telemetry: Some(runtime_telemetry),
        correction_newton_report: None,
        native_diagnostics: None,
    })
}

fn run_bvp_sci_reused_continuation(
    spec: BvpTaskSpec,
    cancellation: Option<&CancellationToken>,
) -> Result<BvpTaskRunResult, BvpTaskError> {
    let continuation =
        spec.continuation
            .as_ref()
            .ok_or_else(|| BvpTaskError::InvalidConfiguration {
                field: "continuation.mode".to_string(),
                message: "warm/prepared mode requires a continuation section".to_string(),
            })?;
    if spec.equations.parameter_names.is_empty() {
        return Err(BvpTaskError::UnsupportedContinuation(
            "BVP_sci warm/prepared continuation requires declared symbolic parameters".to_string(),
        ));
    }
    let rows = continuation.value_grid.clone();
    if rows.is_empty() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "continuation.value_grid".to_string(),
            message: "must contain at least one row".to_string(),
        });
    }

    // Retain the symbolic model for the complete series. Only the numeric
    // parameter vector is rebound between solves; no expression parsing or
    // frontend preparation is repeated.
    let mut prepared_spec = spec.clone();
    prepared_spec.equations.rhs = continuation.symbolic_rhs.clone();
    prepared_spec.continuation = None;
    let initial_parameters = bvp_parameter_values(&spec, continuation, &rows[0])?;
    let parameter_targets = Arc::new(Mutex::new(initial_parameters.clone()));
    let mut solver = build_bvp_sci_solver_with_parameter_targets(
        &prepared_spec,
        initial_parameters,
        Arc::clone(&parameter_targets),
    )?;

    let mut executed = Vec::with_capacity(rows.len());
    for (index, values) in rows.iter().enumerate() {
        let parameters = bvp_parameter_values(&spec, continuation, values)?;
        if index > 0 {
            parameter_targets
                .lock()
                .map_err(|_| {
                    BvpTaskError::UnsupportedContinuation(
                        "BVP_sci continuation parameter target lock was poisoned".to_string(),
                    )
                })?
                .clone_from(&parameters);
            solver
                .set_parameter_guess(parameters)
                .map_err(BvpTaskError::from)?;
        }

        if continuation_needs_restart(continuation, index) {
            let mesh = bvp_segment_mesh(&spec, continuation, index)?;
            let initial_state = bvp_segment_initial_state(&spec, continuation, index, mesh.len());
            solver
                .restart(mesh, initial_state)
                .map_err(BvpTaskError::from)?;
        }

        let solution = match cancellation {
            Some(token) => solver.solve_with_cancellation_token(token),
            None => solver.solve(),
        }
        .map_err(|source| BvpTaskError::BvpSciWithTelemetry {
            source: Box::new(source),
            telemetry: (spec
                .solver_options
                .telemetry
                .unwrap_or(BvpSciTelemetryMode::Off)
                != BvpSciTelemetryMode::Off)
                .then(|| Box::new(solver.plan().telemetry_snapshot())),
        })?;
        let plan = spec.postprocessing.to_plan("bvp_result.csv");
        if !plan.actions.is_empty() {
            let dataset = sci_solution_dataset(&solution, &spec.equations.unknowns)?;
            plan.execute(&dataset).map_err(BvpTaskError::Postprocess)?;
        }
        let mesh = solution.x.clone();
        executed.push(BvpTaskSegmentResult {
            index,
            parameters: values.clone(),
            mesh,
            result: sci_solution_matrix(&solution)?,
        });
    }

    let result = executed.last().map(|segment| segment.result.clone());
    let mesh = executed.last().map(|segment| segment.mesh.clone());
    let continuation_telemetry = BvpTaskContinuationTelemetry {
        segments: executed.len(),
        fresh_preparations: 1,
        prepared_reuses: executed.len().saturating_sub(1),
        peak_result_elements: result.as_ref().map(DMatrix::len).unwrap_or(0),
        ..Default::default()
    };
    let mut runtime_telemetry = BvpTaskRuntimeTelemetry::for_spec(&spec);
    runtime_telemetry.record(&solver.plan().telemetry_snapshot());
    Ok(BvpTaskRunResult {
        specification: spec,
        result,
        mesh,
        continuation_segments: executed,
        continuation_telemetry,
        runtime_telemetry: Some(runtime_telemetry),
        correction_newton_report: None,
        native_diagnostics: None,
    })
}

fn bvp_parameter_values(
    spec: &BvpTaskSpec,
    continuation: &ContinuationSpec,
    row: &[f64],
) -> Result<Vec<f64>, BvpTaskError> {
    let mut values = spec
        .equations
        .parameter_names
        .iter()
        .map(|name| {
            spec.equations
                .parameter_values
                .get(name)
                .copied()
                .ok_or_else(|| BvpTaskError::InvalidConfiguration {
                    field: format!("parameters.{name}"),
                    message: "missing initial value".to_string(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (name, value) in continuation.parameters.iter().zip(row.iter().copied()) {
        let index = spec
            .equations
            .parameter_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(|| BvpTaskError::InvalidConfiguration {
                field: format!("continuation.parameters.{name}"),
                message: "parameter is not declared in equations".to_string(),
            })?;
        values[index] = value;
    }
    Ok(values)
}

fn validate_damped_result_shape(
    result: &DMatrix<f64>,
    mesh: &[f64],
    unknowns: &[String],
) -> Result<(), BvpTaskError> {
    if result.nrows() != mesh.len() || result.ncols() != unknowns.len() {
        return Err(BvpTaskError::SolverResult(
            BvpSolverResultFailure::InvalidShape {
                solver: "BVP_Damp",
                message: format!(
                    "returned {} node rows x {} state columns for mesh length {} and {} declared states",
                    result.nrows(),
                    result.ncols(),
                    mesh.len(),
                    unknowns.len(),
                ),
            },
        ));
    }
    Ok(())
}

fn uniform_bvp_mesh(t0: f64, t_end: f64, n_steps: usize) -> Vec<f64> {
    let count = n_steps.max(2);
    (0..count)
        .map(|index| t0 + (t_end - t0) * index as f64 / (count - 1) as f64)
        .collect()
}

/// Convert BVP_Damp's node-major full result (`nodes x states`) into the
/// state-major Newton initial-guess layout (`states x n_steps`). The full
/// result includes one reconstructed boundary node, while the internal guess
/// intentionally stores only the solver's `n_steps` columns.
fn damped_initial_guess_from_result(
    result: &DMatrix<f64>,
    state_count: usize,
    n_steps: usize,
) -> DMatrix<f64> {
    DMatrix::from_fn(state_count, n_steps, |state, node| {
        result
            .get((node.min(result.nrows().saturating_sub(1)), state))
            .copied()
            .unwrap_or(0.0)
    })
}

fn continuation_needs_restart(continuation: &ContinuationSpec, index: usize) -> bool {
    index == 0
        || !matches!(
            continuation.restart_policy,
            crate::command_interpreter::task_parser_common::ContinuationRestartPolicy::Continue
        )
        || continuation.y0_values.is_some()
        || continuation.t0_values.is_some()
        || continuation.t_end_values.is_some()
}

fn bvp_segment_mesh(
    spec: &BvpTaskSpec,
    continuation: &ContinuationSpec,
    index: usize,
) -> Result<Vec<f64>, BvpTaskError> {
    let t0 = continuation
        .t0_values
        .as_ref()
        .and_then(|values| values.get(if values.len() == 1 { 0 } else { index }))
        .copied()
        .unwrap_or(spec.mesh.t0);
    let t_end = continuation
        .t_end_values
        .as_ref()
        .and_then(|values| values.get(if values.len() == 1 { 0 } else { index }))
        .copied()
        .unwrap_or(spec.mesh.t_end);
    if !t0.is_finite() || !t_end.is_finite() || t_end <= t0 {
        return Err(BvpTaskError::InvalidConfiguration {
            field: format!("continuation.segment[{index}].interval"),
            message: "t_end must be finite and greater than t0".to_string(),
        });
    }
    Ok((0..spec.mesh.n_steps)
        .map(|node| t0 + (t_end - t0) * node as f64 / (spec.mesh.n_steps - 1) as f64)
        .collect())
}

fn bvp_segment_initial_state(
    spec: &BvpTaskSpec,
    continuation: &ContinuationSpec,
    index: usize,
    node_count: usize,
) -> Vec<f64> {
    let values = continuation
        .y0_values
        .as_ref()
        .and_then(|rows| rows.get(if rows.len() == 1 { 0 } else { index }))
        .cloned()
        .unwrap_or_else(|| spec.initial_guess.values.clone());
    (0..node_count)
        .flat_map(|_| values.iter().copied())
        .collect()
}

fn continuation_rows(spec: &BvpTaskSpec) -> Result<Vec<Vec<f64>>, BvpTaskError> {
    let Some(continuation) = &spec.continuation else {
        return Ok(vec![Vec::new()]);
    };
    if !matches!(continuation.mode, ContinuationMode::Fresh) {
        return Err(BvpTaskError::UnsupportedContinuation(
            "BVP task execution currently supports only `mode: fresh`; warm/prepared reuse will be added after native rebind contracts are exposed".to_string(),
        ));
    }
    if continuation.value_grid.is_empty() {
        return Err(BvpTaskError::UnsupportedContinuation(
            "continuation contains no value rows".to_string(),
        ));
    }
    Ok(continuation.value_grid.clone())
}

fn bind_continuation_segment(
    spec: &BvpTaskSpec,
    values: &[f64],
) -> Result<BvpTaskSpec, BvpTaskError> {
    let Some(continuation) = &spec.continuation else {
        return Ok(spec.clone());
    };
    let mut bound = spec.clone();
    bound.equations.rhs = continuation.rhs_for_values(values);
    bound.equations.parameter_names.clear();
    bound.equations.parameter_values.clear();
    bound.continuation = None;
    Ok(bound)
}

fn build_bvp_sci_solver_from_spec(spec: &BvpTaskSpec) -> Result<BvpSciSolver, BvpTaskError> {
    if !spec.equations.parameter_names.is_empty() {
        return Err(BvpTaskError::UnsupportedRoute(
            "BVP_sci task parameters must be expressed through fresh continuation rows; free BVP parameters need explicit parameter boundary equations".to_string(),
        ));
    }
    build_bvp_sci_solver_with_parameter_targets(spec, Vec::new(), Arc::new(Mutex::new(Vec::new())))
}

fn build_bvp_sci_solver_with_parameter_targets(
    spec: &BvpTaskSpec,
    initial_parameters: Vec<f64>,
    parameter_targets: Arc<Mutex<Vec<f64>>>,
) -> Result<BvpSciSolver, BvpTaskError> {
    let dimension = spec.equations.unknowns.len();
    let initial_state = (0..spec.mesh.n_steps)
        .flat_map(|_| spec.initial_guess.values.iter().copied())
        .collect::<Vec<_>>();
    let boundary_conditions =
        sci_boundary_conditions(&spec.boundary_conditions, &spec.equations.unknowns)?;
    let parameter_names = spec.equations.parameter_names.clone();
    if initial_parameters.len() != parameter_names.len() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "parameters".to_string(),
            message: format!(
                "expected {} initial values, got {}",
                parameter_names.len(),
                initial_parameters.len()
            ),
        });
    }
    let boundary_dimension = dimension + parameter_names.len();
    let execution = match spec.solver.execution.unwrap_or(BvpExecutionSpec::Lambdify) {
        BvpExecutionSpec::Lambdify => BvpSciExecution::Lambdify,
        BvpExecutionSpec::Aot => BvpSciExecution::Aot,
    };
    let max_newton_iterations = spec
        .solver_options
        .max_newton_iterations
        .or(spec.solver_options.max_iterations)
        .unwrap_or(8);
    let max_nodes = spec
        .solver_options
        .max_nodes
        .unwrap_or_else(|| spec.mesh.n_steps.saturating_mul(16).max(128));
    let max_mesh_refinements = spec.solver_options.max_mesh_refinements.unwrap_or(10);
    let max_jacobian_refreshes = spec.solver_options.max_jacobian_refreshes.unwrap_or(4);
    let max_backtracking_steps = spec.solver_options.max_backtracking_steps.unwrap_or(4);
    let banded_lower = spec.solver_options.banded_lower.unwrap_or(1);
    let banded_upper = spec.solver_options.banded_upper.unwrap_or(1);
    let execution_min_work = spec.solver_options.execution_min_work.unwrap_or(0);
    let execution_policy = match spec.solver_options.execution_policy {
        Some(BvpSciExecutionPolicy::Sequential) => BvpSciExecutionPolicy::Sequential,
        Some(BvpSciExecutionPolicy::Parallel { .. }) => BvpSciExecutionPolicy::Parallel {
            min_work: execution_min_work,
        },
        Some(BvpSciExecutionPolicy::Auto { .. }) => BvpSciExecutionPolicy::Auto {
            min_work: execution_min_work,
        },
        None => BvpSciExecutionPolicy::Sequential,
    };
    let options = BvpSciOptions::default()
        .with_execution(execution)
        .with_assembly(
            match spec.solver.frontend.unwrap_or(BvpFrontendSpec::ExprLegacy) {
                BvpFrontendSpec::ExprLegacy => BvpSciAssembly::ExprLegacy,
                BvpFrontendSpec::AtomViewNative => BvpSciAssembly::AtomViewNative,
            },
        )
        .with_matrix_layout(match spec.solver.backend {
            BvpLinearBackendSpec::Dense => BvpSciMatrixLayout::Dense,
            BvpLinearBackendSpec::Sparse => BvpSciMatrixLayout::Sparse,
            BvpLinearBackendSpec::Banded => BvpSciMatrixLayout::Banded {
                lower: banded_lower,
                upper: banded_upper,
            },
        })
        .with_tolerance(spec.solver_options.tolerance.unwrap_or(1e-3))
        .with_boundary_tolerance(
            spec.solver_options
                .boundary_tolerance
                .unwrap_or(spec.solver_options.tolerance.unwrap_or(1e-3)),
        )
        .with_limits(max_nodes, max_newton_iterations, max_mesh_refinements)
        .with_execution_policy(execution_policy)
        .with_telemetry(
            spec.solver_options
                .telemetry
                .unwrap_or(BvpSciTelemetryMode::Off),
        )
        .with_output_policy(
            spec.solver_options
                .output_policy
                .unwrap_or(BvpSciOutputPolicy::MeshAndValues),
        )
        .with_backtracking_limit(max_backtracking_steps);
    let mut builder =
        BvpSciSolver::builder(spec.equations.rhs.clone(), spec.equations.unknowns.clone())
            .with_independent_variable(spec.equations.arg.clone())
            .with_mesh_and_initial_state(
                (0..spec.mesh.n_steps)
                    .map(|index| {
                        spec.mesh.t0
                            + (spec.mesh.t_end - spec.mesh.t0) * index as f64
                                / (spec.mesh.n_steps - 1) as f64
                    })
                    .collect(),
                initial_state,
            )
            .with_matrix_layout(options.matrix_layout)
            .with_tolerance(options.tolerance)
            .with_boundary_tolerance(options.boundary_tolerance.unwrap_or(options.tolerance))
            .with_limits(
                options.max_nodes,
                options.max_newton_iterations,
                options.max_mesh_refinements,
            )
            .with_backtracking_limit(options.max_backtracking_steps)
            .with_execution_policy(options.execution_policy)
            .with_telemetry(options.telemetry)
            .with_output_policy(options.output_policy)
            .with_parameter_names(parameter_names.clone())
            .with_parameter_guess(initial_parameters);
    builder = match spec.solver.frontend.unwrap_or(BvpFrontendSpec::ExprLegacy) {
        BvpFrontendSpec::ExprLegacy => builder.with_expr_legacy(),
        BvpFrontendSpec::AtomViewNative => builder.with_atom_native(),
    };
    let builder = if execution == BvpSciExecution::Aot {
        builder.with_aot_generated_backend(symbolic_aot_config_from_spec(
            &spec.solver_options.generated_backend,
        )?)
    } else {
        builder
    };
    let mut builder = builder
        .with_jacobian_refresh_limit(max_jacobian_refreshes)
        .with_sparse_factorization(
            spec.solver_options
                .sparse_factorization
                .unwrap_or(BvpSciSparseFactorization::StandardFaer),
        );
    if let Some(matrix) = &spec.solver_options.singular_term_matrix {
        let singular =
            BvpSciSingularTerm::new(dimension, matrix.clone()).map_err(BvpTaskError::from)?;
        builder = builder.with_singular_term(singular);
    }
    builder
        .with_boundary_callback(move |ya, yb, parameters, output| {
            if output.len() != boundary_dimension {
                return Err("BVP boundary output has unexpected dimension".to_string());
            }
            for (row, side, value) in &boundary_conditions {
                output[*row] = if *side == 0 {
                    ya[*row] - *value
                } else {
                    yb[*row] - *value
                };
            }
            if !parameter_names.is_empty() {
                let targets = parameter_targets
                    .lock()
                    .map_err(|_| "BVP parameter target lock was poisoned".to_string())?;
                if targets.len() != parameter_names.len()
                    || parameters.len() != parameter_names.len()
                {
                    return Err("BVP parameter target dimension mismatch".to_string());
                }
                for (index, target) in targets.iter().copied().enumerate() {
                    output[dimension + index] = parameters[index] - target;
                }
            }
            Ok(())
        })
        .build()
        .map_err(BvpTaskError::from)
}

fn sci_boundary_conditions(
    conditions: &BoundaryConditionSpec,
    unknowns: &[String],
) -> Result<Vec<(usize, usize, f64)>, BvpTaskError> {
    unknowns
        .iter()
        .enumerate()
        .map(|(row, name)| {
            let entries = conditions.conditions.get(name).ok_or_else(|| {
                BvpTaskError::Semantic(format!("missing boundary condition for `{name}`"))
            })?;
            if entries.len() != 1 {
                return Err(BvpTaskError::UnsupportedRoute(format!(
                    "BVP_sci task route requires exactly one scalar boundary condition per state; `{name}` has {}",
                    entries.len()
                )));
            }
            let (side, value) = entries[0];
            Ok((row, side, value))
        })
        .collect()
}

fn sci_solution_matrix(
    solution: &crate::numerical::BVP_sci::new::BvpSciSolution,
) -> Result<DMatrix<f64>, BvpTaskError> {
    if solution.x.is_empty() || solution.y.len() % solution.x.len() != 0 {
        return Err(BvpTaskError::SolverResult(
            BvpSolverResultFailure::InvalidShape {
                solver: "BVP_sci",
                message: "invalid node-major solution".to_string(),
            },
        ));
    }
    let dimension = solution.y.len() / solution.x.len();
    Ok(DMatrix::from_fn(
        dimension,
        solution.x.len(),
        |row, node| solution.y[node * dimension + row],
    ))
}

fn sci_solution_dataset(
    solution: &crate::numerical::BVP_sci::new::BvpSciSolution,
    variable_names: &[String],
) -> Result<PostprocessDataset, BvpTaskError> {
    let matrix = sci_solution_matrix(solution)?;
    let dimension = matrix.nrows();
    if variable_names.len() != dimension {
        return Err(BvpTaskError::SolverResult(
            BvpSolverResultFailure::InvalidShape {
                solver: "BVP_sci",
                message: format!(
                    "returned {dimension} state components but the task declares {}",
                    variable_names.len()
                ),
            },
        ));
    }
    let values = DMatrix::from_fn(solution.x.len(), dimension, |node, component| {
        matrix[(component, node)]
    });
    PostprocessDataset::new(
        "x",
        variable_names.to_vec(),
        DVector::from_vec(solution.x.clone()),
        values,
    )
    .map_err(BvpTaskError::Postprocess)
}

/// Write a starter BVP task document template to disk or to the current folder.
pub fn create_bvp_template_file(path: Option<PathBuf>) {
    use std::env;
    use std::fs::File;
    use std::io::Write;

    let template = r#"
task
solver: BVP
strategy: Damped
scheme: forward
method: Sparse

equations
arg: x
unknowns: z, y
rhs: y-z, -z^3

boundary_conditions
z_left: 1.0
y_right: 1.0

bounds
z: -50.0, 50.0
y: -35.0, 35.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 20

initial_guess
z: 0.0
y: 0.0

solver_options
tolerance: 1e-5
max_iterations: 20
loglevel: warn

postprocessing
save_csv: false
csv_path: bvp_result.csv
save_txt: false
txt_path: bvp_result.txt
write_report: false
report_path: bvp_report.md
plotters_png: false
plotters_dir: bvp_plotters
gnuplot_png: false
gnuplot_dir: bvp_gnuplot
terminal_plot: false
plot: false
"#;

    let file_path = path.unwrap_or_else(|| {
        let mut default_path = env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
        default_path.push("bvp_task_template.txt");
        default_path
    });

    match File::create(&file_path) {
        Ok(mut file) => {
            if let Err(err) = file.write_all(template.as_bytes()) {
                eprintln!("Failed to write BVP template file: {err}");
            }
        }
        Err(err) => eprintln!("Failed to create BVP template file: {err}"),
    }
}

fn parse_bvp_solver_selection(
    document: &DocumentMap,
) -> Result<BvpSolverSelectionSpec, BvpTaskError> {
    let task_section = get_required_section(document, "task")?;
    let solver_name = get_required_string(task_section, "task", "solver")?;
    let family = match normalize_token(&solver_name).as_str() {
        "bvp" | "bvp_damp" | "bvp_damped" => BvpSolverFamilySpec::Damp,
        "bvp_sci" | "bvpsci" | "bvp_scipy" | "scipy_bvp" => BvpSolverFamilySpec::Sci,
        "bvp_correction_newton"
        | "correction_newton"
        | "bvp_correctionnewton"
        | "correctionnewton" => BvpSolverFamilySpec::CorrectionNewton,
        _ => {
            return Err(BvpTaskError::InvalidField {
                section: "task".to_string(),
                field: "solver".to_string(),
                message: format!(
                    "expected `BVP`, `BVP_sci`, or `BVP_CorrectionNewton`, got `{solver_name}`"
                ),
            });
        }
    };

    if family != BvpSolverFamilySpec::Damp {
        for field in ["strategy", "scheme"] {
            if task_section.contains_key(field) {
                return Err(BvpTaskError::UnsupportedOption {
                    option: format!("task.{field}"),
                    solver: bvp_solver_capabilities(family).name.to_string(),
                });
            }
        }
    }

    let strategy = BvpStrategySpec::from_str(
        &get_optional_string(task_section, "strategy", "task")?.unwrap_or_else(|| "Damped".into()),
    )?;
    let scheme = get_optional_string(task_section, "scheme", "task")?.unwrap_or_else(|| {
        if family == BvpSolverFamilySpec::CorrectionNewton {
            "trapezoid"
        } else {
            "forward"
        }
        .to_string()
    });
    let method = get_optional_string(task_section, "method", "task")?;
    let backend_alias = get_optional_string(task_section, "backend", "task")?;
    if method.is_some() && backend_alias.is_some() {
        return Err(BvpTaskError::InvalidField {
            section: "task".to_string(),
            field: "method/backend".to_string(),
            message: "specify only one of `method` or its compatibility alias `backend`"
                .to_string(),
        });
    }
    let backend = BvpLinearBackendSpec::from_str(method.or(backend_alias).as_deref().unwrap_or(
        if family == BvpSolverFamilySpec::CorrectionNewton {
            "Dense"
        } else {
            "Sparse"
        },
    ))?;
    let frontend = get_optional_string(task_section, "frontend", "task")?
        .map(|raw| BvpFrontendSpec::from_str(&raw))
        .transpose()?;
    let execution = get_optional_string(task_section, "execution", "task")?
        .map(|raw| BvpExecutionSpec::from_str(&raw))
        .transpose()?;

    const ALLOWED_TASK_FIELDS: &[&str] = &[
        "solver",
        "strategy",
        "scheme",
        "method",
        "backend",
        "frontend",
        "execution",
    ];
    if let Some(field) = task_section
        .keys()
        .find(|field| !ALLOWED_TASK_FIELDS.contains(&field.as_str()))
    {
        return Err(BvpTaskError::UnsupportedOption {
            option: format!("task.{field}"),
            solver: "BVP task documents".to_string(),
        });
    }

    Ok(BvpSolverSelectionSpec {
        task_kind: BvpTaskKindSpec::Bvp,
        family,
        frontend,
        execution,
        strategy,
        scheme,
        backend,
    })
}

fn parse_bvp_equations(document: &DocumentMap) -> Result<BvpEquationSpec, BvpTaskError> {
    let parsed = parse_symbolic_equation_system(document, "x").map_err(map_equation_error)?;
    Ok(BvpEquationSpec {
        arg: parsed.arg,
        unknowns: parsed.unknowns,
        rhs: parsed.rhs,
        parameter_names: parsed.parameter_names,
        parameter_values: parsed.parameter_values,
    })
}

fn map_equation_error(error: SharedEquationParseError) -> BvpTaskError {
    match error {
        SharedEquationParseError::MissingSection(section) => BvpTaskError::MissingSection(section),
        SharedEquationParseError::MissingField { section, field } => {
            BvpTaskError::MissingField { section, field }
        }
        SharedEquationParseError::InvalidField {
            section,
            field,
            message,
        } => BvpTaskError::InvalidField {
            section,
            field,
            message,
        },
        SharedEquationParseError::InconsistentEquationCounts { unknowns, rhs } => {
            BvpTaskError::InconsistentEquationCounts { unknowns, rhs }
        }
        SharedEquationParseError::Semantic(message) => BvpTaskError::Semantic(message),
    }
}

fn parse_boundary_conditions(
    document: &DocumentMap,
    unknowns: &[String],
) -> Result<BoundaryConditionSpec, BvpTaskError> {
    let section = get_required_section(document, "boundary_conditions")?;
    let unknown_set: HashSet<&str> = unknowns.iter().map(String::as_str).collect();
    let mut conditions: HashMap<String, Vec<(usize, f64)>> = HashMap::new();

    for key in section.keys() {
        let (name, side_index) = if let Some(name) = key.strip_suffix("_left") {
            (name.to_string(), 0usize)
        } else if let Some(name) = key.strip_suffix("_right") {
            (name.to_string(), 1usize)
        } else {
            continue;
        };

        if !unknown_set.contains(name.as_str()) {
            return Err(BvpTaskError::InvalidField {
                section: "boundary_conditions".to_string(),
                field: key.clone(),
                message: format!("`{name}` is not listed in `unknowns`"),
            });
        }

        let value = get_required_float(section, "boundary_conditions", key)?;
        conditions
            .entry(name)
            .or_default()
            .push((side_index, value));
    }

    if conditions.is_empty() {
        return Err(BvpTaskError::Semantic(
            "boundary_conditions must contain keys like `y_left` or `y_right`".to_string(),
        ));
    }

    Ok(BoundaryConditionSpec { conditions })
}

fn parse_bvp_mesh(document: &DocumentMap) -> Result<BvpMeshSpec, BvpTaskError> {
    let section = get_required_section(document, "mesh")?;
    Ok(BvpMeshSpec {
        t0: get_required_float(section, "mesh", "t0")?,
        t_end: get_required_float(section, "mesh", "t_end")?,
        n_steps: get_required_usize(section, "mesh", "n_steps")?,
    })
}

fn parse_bvp_initial_guess(
    document: &DocumentMap,
    unknowns: &[String],
) -> Result<BvpInitialGuessSpec, BvpTaskError> {
    let section = get_required_section(document, "initial_guess")?;
    if section.contains_key("guess") {
        let values = get_required_float_list(section, "initial_guess", "guess")?;
        if values.len() != unknowns.len() {
            return Err(BvpTaskError::InvalidField {
                section: "initial_guess".to_string(),
                field: "guess".to_string(),
                message: format!("expected {} values, got {}", unknowns.len(), values.len()),
            });
        }
        return Ok(BvpInitialGuessSpec { values });
    }

    let mut values = Vec::with_capacity(unknowns.len());
    for unknown in unknowns {
        values.push(get_required_float(section, "initial_guess", unknown)?);
    }
    Ok(BvpInitialGuessSpec { values })
}

fn parse_bvp_solver_options(document: &DocumentMap) -> Result<BvpSolverOptionsSpec, BvpTaskError> {
    let bounds = parse_bvp_bounds(document)?;
    let Some(section) = document.get("solver_options") else {
        return Ok(BvpSolverOptionsSpec {
            bounds,
            ..BvpSolverOptionsSpec::default()
        });
    };

    const ALLOWED_OPTIONS: &[&str] = &[
        "tolerance",
        "boundary_tolerance",
        "max_iterations",
        "max_nodes",
        "max_newton_iterations",
        "max_jacobian_refreshes",
        "max_mesh_refinements",
        "max_backtracking_steps",
        "banded_lower",
        "banded_upper",
        "sparse_factorization",
        "execution_policy",
        "execution_min_work",
        "telemetry",
        "output_policy",
        "singular_term_a",
        "singular_term_matrix",
        "linear_sys_method",
        "loglevel",
        "generated_backend",
        "matrix_backend",
        "backend_policy",
        "symbolic_backend",
        "aot_codegen_backend",
        "aot_c_compiler",
        "aot_build_policy",
        "aot_build_profile",
        "aot_compile_preset",
        "aot_execution_policy",
        "aot_output_dir",
        "aot_handoff_path",
        "banded_linear_solver",
        "refinement_steps",
    ];
    if let Some(key) = section
        .keys()
        .find(|key| !ALLOWED_OPTIONS.contains(&key.as_str()))
    {
        return Err(BvpTaskError::UnsupportedOption {
            option: format!("solver_options.{key}"),
            solver: "BVP task documents".to_string(),
        });
    }

    Ok(BvpSolverOptionsSpec {
        correction_newton: None,
        tolerance: get_optional_float(section, "tolerance", "solver_options")?,
        boundary_tolerance: get_optional_float(section, "boundary_tolerance", "solver_options")?,
        max_iterations: get_optional_usize(section, "max_iterations", "solver_options")?,
        max_nodes: get_optional_usize(section, "max_nodes", "solver_options")?,
        max_newton_iterations: get_optional_usize(
            section,
            "max_newton_iterations",
            "solver_options",
        )?,
        max_jacobian_refreshes: get_optional_usize(
            section,
            "max_jacobian_refreshes",
            "solver_options",
        )?,
        max_mesh_refinements: get_optional_usize(
            section,
            "max_mesh_refinements",
            "solver_options",
        )?,
        max_backtracking_steps: get_optional_usize(
            section,
            "max_backtracking_steps",
            "solver_options",
        )?,
        banded_lower: get_optional_usize(section, "banded_lower", "solver_options")?,
        banded_upper: get_optional_usize(section, "banded_upper", "solver_options")?,
        sparse_factorization: get_optional_string(
            section,
            "sparse_factorization",
            "solver_options",
        )?
        .map(|value| parse_sparse_factorization(&value))
        .transpose()?,
        execution_policy: get_optional_string(section, "execution_policy", "solver_options")?
            .map(|value| parse_bvp_execution_policy(&value))
            .transpose()?,
        execution_min_work: get_optional_usize(section, "execution_min_work", "solver_options")?,
        telemetry: get_optional_string(section, "telemetry", "solver_options")?
            .map(|value| parse_bvp_telemetry(&value))
            .transpose()?,
        output_policy: get_optional_string(section, "output_policy", "solver_options")?
            .map(|value| parse_bvp_sci_output_policy(&value))
            .transpose()?,
        singular_term_a: get_optional_float(section, "singular_term_a", "solver_options")?,
        singular_term_matrix: get_optional_float_list(
            section,
            "singular_term_matrix",
            "solver_options",
        )?,
        linear_sys_method: get_optional_string(section, "linear_sys_method", "solver_options")?,
        loglevel: get_optional_string(section, "loglevel", "solver_options")?,
        bounds,
        generated_backend: parse_generated_backend_options(section)?,
    })
}

fn parse_bvp_bounds(
    document: &DocumentMap,
) -> Result<Option<HashMap<String, (f64, f64)>>, BvpTaskError> {
    let Some(section) = document.get("bounds") else {
        return Ok(None);
    };
    if section.is_empty() {
        return Err(BvpTaskError::InvalidConfiguration {
            field: "bounds".to_string(),
            message: "must contain at least one state bound".to_string(),
        });
    }

    let mut bounds = HashMap::with_capacity(section.len());
    for (name, values) in section {
        let values = values.as_ref().ok_or_else(|| BvpTaskError::InvalidField {
            section: "bounds".to_string(),
            field: name.clone(),
            message: "expected two finite numeric values".to_string(),
        })?;
        let pair = match values.as_slice() {
            [Value::Vector(values)] => values.clone(),
            values => values
                .iter()
                .map(|value| {
                    bvp_bound_value(value).ok_or_else(|| BvpTaskError::InvalidField {
                        section: "bounds".to_string(),
                        field: name.clone(),
                        message: "expected finite numeric bound".to_string(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if pair.len() != 2 || pair.iter().any(|value| !value.is_finite()) || pair[0] > pair[1] {
            return Err(BvpTaskError::InvalidField {
                section: "bounds".to_string(),
                field: name.clone(),
                message: "expected finite lower <= upper bounds".to_string(),
            });
        }
        bounds.insert(name.clone(), (pair[0], pair[1]));
    }
    Ok(Some(bounds))
}

fn bvp_bound_value(value: &Value) -> Option<f64> {
    let value = match value {
        Value::Float(value) => *value,
        Value::Integer(value) => *value as f64,
        Value::Usize(value) => *value as f64,
        _ => return None,
    };
    value.is_finite().then_some(value)
}

fn parse_sparse_factorization(raw: &str) -> Result<BvpSciSparseFactorization, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "standardfaer" | "standard_faer" | "faer" => Ok(BvpSciSparseFactorization::StandardFaer),
        "superlu" => Ok(BvpSciSparseFactorization::SuperLu),
        "reusablefaer" | "reusablefaerexperimental" | "simplicial" => {
            Err(BvpTaskError::UnsupportedOption {
                option: "solver_options.sparse_factorization experimental policy".to_string(),
                solver: "BVP_sci task documents (experimental Rust API only)".to_string(),
            })
        }
        other => Err(BvpTaskError::InvalidField {
            section: "solver_options".to_string(),
            field: "sparse_factorization".to_string(),
            message: format!(
                "unknown sparse factorization `{other}`; use standard_faer or superlu"
            ),
        }),
    }
}

fn parse_bvp_execution_policy(raw: &str) -> Result<BvpSciExecutionPolicy, BvpTaskError> {
    let min_work = 0;
    match normalize_token(raw).as_str() {
        "sequential" | "seq" => Ok(BvpSciExecutionPolicy::Sequential),
        "parallel" | "par" => Ok(BvpSciExecutionPolicy::Parallel { min_work }),
        "auto" => Ok(BvpSciExecutionPolicy::Auto { min_work }),
        other => Err(BvpTaskError::InvalidField {
            section: "solver_options".to_string(),
            field: "execution_policy".to_string(),
            message: format!(
                "unknown execution policy `{other}`; use sequential, parallel or auto"
            ),
        }),
    }
}

fn parse_bvp_telemetry(raw: &str) -> Result<BvpSciTelemetryMode, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "off" | "disabled" => Ok(BvpSciTelemetryMode::Off),
        "counters" | "counter" => Ok(BvpSciTelemetryMode::Counters),
        "timings" | "timing" => Ok(BvpSciTelemetryMode::Timings),
        "detailed" | "full" => Ok(BvpSciTelemetryMode::Detailed),
        other => Err(BvpTaskError::InvalidField {
            section: "solver_options".to_string(),
            field: "telemetry".to_string(),
            message: format!(
                "unknown telemetry mode `{other}`; use off, counters, timings or detailed"
            ),
        }),
    }
}

fn parse_bvp_sci_output_policy(raw: &str) -> Result<BvpSciOutputPolicy, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "finalonly" | "final_only" | "final" => Ok(BvpSciOutputPolicy::FinalOnly),
        "meshandvalues" | "mesh_and_values" | "mesh" | "values" => {
            Ok(BvpSciOutputPolicy::MeshAndValues)
        }
        "denseoutput" | "dense_output" | "dense" => Ok(BvpSciOutputPolicy::DenseOutput),
        other => Err(BvpTaskError::InvalidField {
            section: "solver_options".to_string(),
            field: "output_policy".to_string(),
            message: format!("unknown BVP_sci output policy `{other}`"),
        }),
    }
}

fn parse_generated_backend_options(
    section: &GenericSectionMap,
) -> Result<BvpGeneratedBackendSpec, BvpTaskError> {
    Ok(BvpGeneratedBackendSpec {
        preset: get_optional_string(section, "generated_backend", "solver_options")?,
        matrix_backend: get_optional_string(section, "matrix_backend", "solver_options")?,
        backend_policy: get_optional_string(section, "backend_policy", "solver_options")?,
        symbolic_backend: get_optional_string(section, "symbolic_backend", "solver_options")?,
        aot_codegen_backend: get_optional_string(section, "aot_codegen_backend", "solver_options")?,
        aot_c_compiler: get_optional_string(section, "aot_c_compiler", "solver_options")?,
        aot_build_policy: get_optional_string(section, "aot_build_policy", "solver_options")?,
        aot_build_profile: get_optional_string(section, "aot_build_profile", "solver_options")?,
        aot_compile_preset: get_optional_string(section, "aot_compile_preset", "solver_options")?,
        aot_execution_policy: get_optional_string(
            section,
            "aot_execution_policy",
            "solver_options",
        )?,
        aot_output_dir: get_optional_string(section, "aot_output_dir", "solver_options")?,
        aot_handoff_path: get_optional_string(section, "aot_handoff_path", "solver_options")?,
        banded_linear_solver: get_optional_string(
            section,
            "banded_linear_solver",
            "solver_options",
        )?,
        refinement_steps: get_optional_usize(section, "refinement_steps", "solver_options")?,
    })
}

pub(crate) fn generated_backend_config_from_spec(
    spec: &BvpGeneratedBackendSpec,
    task_backend: &BvpLinearBackendSpec,
) -> Result<GeneratedBackendConfig, BvpTaskError> {
    let mut config = match normalized_option(spec.preset.as_deref()).as_deref() {
        None | Some("default") | Some("defaults") => match task_backend {
            BvpLinearBackendSpec::Banded => GeneratedBackendConfig::banded_defaults(),
            BvpLinearBackendSpec::Dense | BvpLinearBackendSpec::Sparse => {
                GeneratedBackendConfig::sparse_defaults()
            }
        },
        Some("sparse") | Some("sparse_default") | Some("sparse_defaults") => {
            GeneratedBackendConfig::sparse_defaults()
        }
        Some("sparse_lambdify") | Some("lambdify_sparse") => {
            GeneratedBackendConfig::sparse_defaults()
                .with_backend_policy_override(Some(BackendSelectionPolicy::LambdifyOnly))
        }
        Some("sparse_aot") | Some("sparse_build_if_missing") => {
            GeneratedBackendConfig::sparse_build_if_missing_release()
        }
        Some("sparse_aot_gcc") | Some("sparse_atomview_gcc") => {
            GeneratedBackendConfig::sparse_atomview_build_if_missing_release_gcc()
        }
        Some("sparse_aot_tcc") | Some("sparse_atomview_tcc") | Some("sparse_repeated") => {
            GeneratedBackendConfig::sparse_atomview_build_if_missing_release_tcc()
        }
        Some("sparse_aot_zig") | Some("sparse_atomview_zig") => {
            GeneratedBackendConfig::sparse_atomview_build_if_missing_release_zig()
        }
        Some("banded") | Some("banded_default") | Some("banded_defaults") => {
            GeneratedBackendConfig::banded_defaults()
        }
        Some("banded_lambdify") | Some("lambdify_banded") => {
            GeneratedBackendConfig::banded_lambdify_defaults()
        }
        Some("banded_aot") | Some("banded_build_if_missing") => {
            GeneratedBackendConfig::banded_build_if_missing_release()
        }
        Some("banded_aot_gcc") | Some("banded_atomview_gcc") => {
            GeneratedBackendConfig::banded_atomview_build_if_missing_release_gcc()
        }
        Some("banded_aot_tcc") | Some("banded_atomview_tcc") | Some("banded_repeated") => {
            GeneratedBackendConfig::banded_atomview_build_if_missing_release_tcc()
        }
        Some("banded_aot_zig") | Some("banded_atomview_zig") => {
            GeneratedBackendConfig::banded_atomview_build_if_missing_release_zig()
        }
        Some(other) => {
            return Err(invalid_solver_option(
                "generated_backend",
                format!("unknown generated backend preset `{other}`"),
            ));
        }
    };

    if let Some(matrix_backend) = spec.matrix_backend.as_deref() {
        config = apply_matrix_backend_override(config, matrix_backend)?;
    }
    if let Some(policy) = spec.backend_policy.as_deref() {
        config = config.with_backend_policy_override(Some(parse_backend_policy(policy)?));
    }
    if let Some(symbolic_backend) = spec.symbolic_backend.as_deref() {
        config = config.with_symbolic_assembly_backend(parse_symbolic_backend(symbolic_backend)?);
    }
    if let Some(codegen_backend) = spec.aot_codegen_backend.as_deref() {
        config = config.with_aot_codegen_backend(parse_aot_codegen_backend(codegen_backend)?);
    }
    if let Some(compiler) = spec.aot_c_compiler.as_deref() {
        config = config.with_aot_c_compiler(compiler);
    }
    if spec.aot_build_policy.is_some() || spec.aot_build_profile.is_some() {
        config = config.with_aot_build_policy(parse_aot_build_policy(
            spec.aot_build_policy.as_deref(),
            spec.aot_build_profile.as_deref(),
        )?);
    }
    if let Some(compile_preset) = spec.aot_compile_preset.as_deref() {
        config = apply_aot_compile_preset(config, compile_preset)?;
    }
    if let Some(execution_policy) = spec.aot_execution_policy.as_deref() {
        config = config.with_aot_execution_policy(parse_aot_execution_policy(execution_policy)?);
    }
    if spec.banded_linear_solver.is_some() || spec.refinement_steps.is_some() {
        config = config.with_banded_linear_solver_config(parse_banded_linear_solver_config(
            spec.banded_linear_solver.as_deref(),
            spec.refinement_steps,
        )?);
    }

    Ok(config)
}

/// Map task-document AOT knobs to the shared generated-IVP lifecycle config.
///
/// BVP_Damp has a richer compatibility facade, so it keeps its own handoff
/// config. BVP_sci consumes the shared symbolic lifecycle directly; keeping
/// this adapter here avoids making either solver know about the other's config
/// type while preserving one compiler/cache implementation.
fn symbolic_aot_config_from_spec(
    spec: &BvpGeneratedBackendSpec,
) -> Result<SymbolicIvpGeneratedBackendConfig, BvpTaskError> {
    let mut config = SymbolicIvpGeneratedBackendConfig::new();
    if let Some(output_dir) = spec.aot_output_dir.as_deref() {
        config = config.with_output_parent_dir(Some(PathBuf::from(output_dir)));
    }
    if let Some(handoff_path) = spec.aot_handoff_path.as_deref() {
        config = config.with_handoff_path(Some(PathBuf::from(handoff_path)));
    }
    if let Some(codegen_backend) = spec.aot_codegen_backend.as_deref() {
        config = config.with_aot_codegen_backend(parse_aot_codegen_backend(codegen_backend)?);
    }
    if let Some(compiler) = spec.aot_c_compiler.as_deref() {
        config = config.with_aot_c_compiler(compiler);
    }

    let profile =
        parse_symbolic_aot_build_profile(spec.aot_build_profile.as_deref().unwrap_or("release"))?;
    let policy = match normalized_option(spec.aot_build_policy.as_deref()).as_deref() {
        None | Some("build_if_missing") | Some("build_if_missing_release") => {
            SymbolicIvpAotBuildPolicy::BuildIfMissing { profile }
        }
        Some("require_prebuilt") | Some("require") => SymbolicIvpAotBuildPolicy::RequirePrebuilt,
        Some("rebuild_always") | Some("rebuild") => {
            SymbolicIvpAotBuildPolicy::RebuildAlways { profile }
        }
        Some(other) => {
            return Err(invalid_solver_option(
                "aot_build_policy",
                format!("unknown BVP_sci AOT build policy `{other}`"),
            ));
        }
    };
    Ok(config.with_build_policy(policy))
}

fn parse_symbolic_aot_build_profile(
    raw: &str,
) -> Result<crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile, BvpTaskError>
{
    match normalize_token(raw).as_str() {
        "debug" => {
            Ok(crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile::Debug)
        }
        "release" => {
            Ok(crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile::Release)
        }
        other => Err(invalid_solver_option(
            "aot_build_profile",
            format!("unknown AOT build profile `{other}`"),
        )),
    }
}

fn normalized_option(raw: Option<&str>) -> Option<String> {
    raw.map(normalize_token).filter(|value| !value.is_empty())
}

fn normalize_token(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace(['-', ' '], "_")
}

fn invalid_solver_option(field: &str, message: String) -> BvpTaskError {
    BvpTaskError::InvalidField {
        section: "solver_options".to_string(),
        field: field.to_string(),
        message,
    }
}

fn apply_matrix_backend_override(
    config: GeneratedBackendConfig,
    raw: &str,
) -> Result<GeneratedBackendConfig, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "default" | "none" => Ok(config),
        "sparse" | "sparse_col" | "sparsecol" => {
            Ok(config.with_matrix_backend_override(MatrixBackend::SparseCol))
        }
        "banded" => Ok(config.with_matrix_backend_override(MatrixBackend::Banded)),
        "dense" => Ok(config.with_matrix_backend_override(MatrixBackend::Dense)),
        other => Err(invalid_solver_option(
            "matrix_backend",
            format!("unknown matrix backend `{other}`"),
        )),
    }
}

fn parse_backend_policy(raw: &str) -> Result<BackendSelectionPolicy, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "numeric" | "numeric_only" => Ok(BackendSelectionPolicy::NumericOnly),
        "lambdify" | "lambdify_only" => Ok(BackendSelectionPolicy::LambdifyOnly),
        "aot" | "aot_only" => Ok(BackendSelectionPolicy::AotOnly),
        "prefer_aot" | "prefer_aot_then_lambdify" | "aot_then_lambdify" => {
            Ok(BackendSelectionPolicy::PreferAotThenLambdify)
        }
        "prefer_aot_then_numeric" | "aot_then_numeric" => {
            Ok(BackendSelectionPolicy::PreferAotThenNumeric)
        }
        "prefer_lambdify_then_numeric" | "lambdify_then_numeric" => {
            Ok(BackendSelectionPolicy::PreferLambdifyThenNumeric)
        }
        other => Err(invalid_solver_option(
            "backend_policy",
            format!("unknown backend policy `{other}`"),
        )),
    }
}

fn parse_symbolic_backend(raw: &str) -> Result<BvpSymbolicAssemblyBackend, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "exprlegacy" | "expr_legacy" | "legacy" => Ok(BvpSymbolicAssemblyBackend::ExprLegacy),
        "atomview" | "atomviewnative" | "atom_view" | "atomnative" | "atom_native" | "atom" => {
            Ok(BvpSymbolicAssemblyBackend::AtomView)
        }
        other => Err(invalid_solver_option(
            "symbolic_backend",
            format!("unknown symbolic backend `{other}`"),
        )),
    }
}

fn parse_aot_codegen_backend(raw: &str) -> Result<AotCodegenBackend, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "rust" | "rs" => Ok(AotCodegenBackend::Rust),
        "c" => Ok(AotCodegenBackend::C),
        "zig" => Ok(AotCodegenBackend::Zig),
        other => Err(invalid_solver_option(
            "aot_codegen_backend",
            format!("unknown AOT codegen backend `{other}`"),
        )),
    }
}

fn parse_aot_build_policy(
    raw_policy: Option<&str>,
    raw_profile: Option<&str>,
) -> Result<AotBuildPolicy, BvpTaskError> {
    let profile = parse_aot_build_profile(raw_profile.unwrap_or("release"))?;
    match normalized_option(raw_policy).as_deref() {
        None | Some("use_if_available") | Some("use") | Some("auto") => {
            Ok(AotBuildPolicy::UseIfAvailable)
        }
        Some("build_if_missing") | Some("build") => Ok(AotBuildPolicy::BuildIfMissing { profile }),
        Some("require_prebuilt") | Some("require") | Some("prebuilt") => {
            Ok(AotBuildPolicy::RequirePrebuilt)
        }
        Some("rebuild_always") | Some("rebuild") => Ok(AotBuildPolicy::RebuildAlways { profile }),
        Some(other) => Err(invalid_solver_option(
            "aot_build_policy",
            format!("unknown AOT build policy `{other}`"),
        )),
    }
}

fn parse_aot_build_profile(raw: &str) -> Result<AotBuildProfile, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "release" => Ok(AotBuildProfile::Release),
        "debug" => Ok(AotBuildProfile::Debug),
        other => Err(invalid_solver_option(
            "aot_build_profile",
            format!("unknown AOT build profile `{other}`"),
        )),
    }
}

fn apply_aot_compile_preset(
    config: GeneratedBackendConfig,
    raw: &str,
) -> Result<GeneratedBackendConfig, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "production" | "prod" | "release" => Ok(config.with_aot_compile_production()),
        "fast_build" | "fastbuild" => Ok(config.with_aot_compile_fast_build()),
        "dev_fastest" | "devfastest" | "debug_fast" => Ok(config.with_aot_compile_dev_fastest()),
        other => Err(invalid_solver_option(
            "aot_compile_preset",
            format!("unknown AOT compile preset `{other}`"),
        )),
    }
}

fn parse_aot_execution_policy(raw: &str) -> Result<AotExecutionPolicy, BvpTaskError> {
    match normalize_token(raw).as_str() {
        "auto" => Ok(AotExecutionPolicy::Auto),
        "sequential" | "sequential_only" | "seq" => Ok(AotExecutionPolicy::SequentialOnly),
        "parallel" => Err(invalid_solver_option(
            "aot_execution_policy",
            "`parallel` requires a ParallelExecutorConfig and is not yet exposed in task files"
                .to_string(),
        )),
        other => Err(invalid_solver_option(
            "aot_execution_policy",
            format!("unknown AOT execution policy `{other}`"),
        )),
    }
}

fn parse_banded_linear_solver_config(
    raw_solver: Option<&str>,
    refinement_steps: Option<usize>,
) -> Result<LinearSolverConfig, BvpTaskError> {
    let refinement_steps = refinement_steps.unwrap_or(0);
    let config = match normalized_option(raw_solver).as_deref() {
        None | Some("default") | Some("auto") => {
            LinearSolverConfig::auto().with_iterative_refinement_steps(refinement_steps)
        }
        Some("faithful") | Some("lapack") | Some("lapack_style_banded_lu") => {
            LinearSolverConfig::faithful_banded_with_refinement(refinement_steps)
        }
        Some("block_tridiagonal") | Some("block_tridiagonal_lu") => LinearSolverConfig {
            policy: LinearSolverPolicy::ForceBlockTridiagonal,
            iterative_refinement_steps: refinement_steps,
            ..LinearSolverConfig::default()
        },
        Some("block_tridiagonal_consistent")
        | Some("block_tridiagonal_lu_consistent")
        | Some("consistent") => LinearSolverConfig {
            policy: LinearSolverPolicy::ForceBlockTridiagonalConsistent,
            iterative_refinement_steps: refinement_steps,
            ..LinearSolverConfig::default()
        },
        Some("faer_sparse") | Some("faer_sparse_lu") => LinearSolverConfig {
            policy: LinearSolverPolicy::ForceFaerSparse,
            iterative_refinement_steps: refinement_steps,
            ..LinearSolverConfig::default()
        },
        Some("general_partial_pivot") | Some("dense_general_pivot") => LinearSolverConfig {
            policy: LinearSolverPolicy::ForceGeneralBandedPartialPivot,
            iterative_refinement_steps: refinement_steps,
            ..LinearSolverConfig::default()
        },
        Some(other) => {
            return Err(invalid_solver_option(
                "banded_linear_solver",
                format!("unknown banded linear solver `{other}`"),
            ));
        }
    };
    Ok(config)
}

fn parse_bvp_postprocessing(document: &DocumentMap) -> Result<BvpPostprocessingSpec, BvpTaskError> {
    let section = match document.get("postprocessing") {
        Some(section) => section,
        None => return Ok(BvpPostprocessingSpec::default()),
    };

    Ok(BvpPostprocessingSpec {
        save_csv: get_optional_bool(section, "save_csv", "postprocessing")?.unwrap_or(false),
        csv_path: get_optional_string(section, "csv_path", "postprocessing")?,
        save_txt: get_optional_bool(section, "save_txt", "postprocessing")?.unwrap_or(false),
        txt_path: get_optional_string(section, "txt_path", "postprocessing")?,
        write_report: get_optional_bool(section, "write_report", "postprocessing")?
            .unwrap_or(false),
        report_path: get_optional_string(section, "report_path", "postprocessing")?,
        plotters_png: get_optional_bool(section, "plotters_png", "postprocessing")?
            .unwrap_or(false),
        plotters_dir: get_optional_string(section, "plotters_dir", "postprocessing")?,
        gnuplot_png: get_optional_bool(section, "gnuplot_png", "postprocessing")?.unwrap_or(false),
        gnuplot_dir: get_optional_string(section, "gnuplot_dir", "postprocessing")?,
        terminal_plot: get_optional_bool(section, "terminal_plot", "postprocessing")?
            .unwrap_or(false),
        output_policy: get_optional_string(section, "output_policy", "postprocessing")?
            .map(|value| BvpOutputPolicy::from_str(&value))
            .transpose()?
            .unwrap_or_default(),
        plot: get_optional_bool(section, "plot", "postprocessing")?.unwrap_or(false),
    })
}

fn default_bvp_pseudonyms() -> (HashMap<String, Vec<String>>, HashMap<String, Vec<String>>) {
    let headers = HashMap::from([
        (
            "task".to_string(),
            vec!["problem".to_string(), "solver_selection".to_string()],
        ),
        (
            "equations".to_string(),
            vec!["system".to_string(), "bvp_system".to_string()],
        ),
        (
            "where".to_string(),
            vec!["substitute".to_string(), "aliases".to_string()],
        ),
        (
            "boundary_conditions".to_string(),
            vec!["boundary".to_string(), "bc".to_string()],
        ),
        (
            "mesh".to_string(),
            vec!["grid".to_string(), "domain".to_string()],
        ),
        (
            "initial_guess".to_string(),
            vec!["guess".to_string(), "initial".to_string()],
        ),
        (
            "solver_options".to_string(),
            vec!["solver_settings".to_string(), "options".to_string()],
        ),
        (
            "postprocessing".to_string(),
            vec!["output".to_string(), "postprocess".to_string()],
        ),
    ]);
    let fields = HashMap::from([
        (
            "parameters".to_string(),
            vec!["params".to_string(), "parameter_names".to_string()],
        ),
        (
            "parameter_values".to_string(),
            vec!["params_values".to_string(), "param_values".to_string()],
        ),
        (
            "t_end".to_string(),
            vec!["x_end".to_string(), "tbound".to_string()],
        ),
    ]);
    (headers, fields)
}

fn get_required_section<'a>(
    document: &'a DocumentMap,
    section: &'static str,
) -> Result<&'a GenericSectionMap, BvpTaskError> {
    document
        .get(section)
        .ok_or(BvpTaskError::MissingSection(section))
}

fn get_required_values<'a>(
    section: &'a GenericSectionMap,
    section_name: &str,
    field: &str,
) -> Result<&'a Vec<Value>, BvpTaskError> {
    section
        .get(field)
        .ok_or_else(|| BvpTaskError::MissingField {
            section: section_name.to_string(),
            field: field.to_string(),
        })?
        .as_ref()
        .ok_or_else(|| BvpTaskError::MissingField {
            section: section_name.to_string(),
            field: field.to_string(),
        })
}

fn get_required_string(
    section: &GenericSectionMap,
    section_name: &str,
    field: &str,
) -> Result<String, BvpTaskError> {
    let values = get_required_values(section, section_name, field)?;
    if values.len() != 1 {
        return Err(BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected a single string value".to_string(),
        });
    }
    value_to_string(&values[0], section_name, field)
}

fn get_optional_string(
    section: &GenericSectionMap,
    field: &str,
    section_name: &str,
) -> Result<Option<String>, BvpTaskError> {
    match section.get(field) {
        Some(Some(values)) if !values.is_empty() => {
            if values.len() != 1 {
                return Err(BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected a single string value".to_string(),
                });
            }
            Ok(Some(value_to_string(&values[0], section_name, field)?))
        }
        _ => Ok(None),
    }
}

fn get_required_float(
    section: &GenericSectionMap,
    section_name: &str,
    field: &str,
) -> Result<f64, BvpTaskError> {
    let values = get_required_values(section, section_name, field)?;
    if values.len() != 1 {
        return Err(BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected a single numeric value".to_string(),
        });
    }
    value_to_float(&values[0], section_name, field)
}

fn get_optional_float(
    section: &GenericSectionMap,
    field: &str,
    section_name: &str,
) -> Result<Option<f64>, BvpTaskError> {
    match section.get(field) {
        Some(Some(values)) if !values.is_empty() => {
            if values.len() != 1 {
                return Err(BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected a single numeric value".to_string(),
                });
            }
            Ok(Some(value_to_float(&values[0], section_name, field)?))
        }
        _ => Ok(None),
    }
}

fn get_required_usize(
    section: &GenericSectionMap,
    section_name: &str,
    field: &str,
) -> Result<usize, BvpTaskError> {
    let values = get_required_values(section, section_name, field)?;
    if values.len() != 1 {
        return Err(BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected a single integer value".to_string(),
        });
    }
    values[0]
        .as_usize()
        .ok_or_else(|| BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected usize".to_string(),
        })
}

fn get_optional_usize(
    section: &GenericSectionMap,
    field: &str,
    section_name: &str,
) -> Result<Option<usize>, BvpTaskError> {
    match section.get(field) {
        Some(Some(values)) if !values.is_empty() => {
            if values.len() != 1 {
                return Err(BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected a single integer value".to_string(),
                });
            }
            values[0]
                .as_usize()
                .ok_or_else(|| BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected usize".to_string(),
                })
                .map(Some)
        }
        _ => Ok(None),
    }
}

fn get_optional_bool(
    section: &GenericSectionMap,
    field: &str,
    section_name: &str,
) -> Result<Option<bool>, BvpTaskError> {
    match section.get(field) {
        Some(Some(values)) if !values.is_empty() => {
            if values.len() != 1 {
                return Err(BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected a single boolean value".to_string(),
                });
            }
            values[0]
                .as_boolean()
                .ok_or_else(|| BvpTaskError::InvalidField {
                    section: section_name.to_string(),
                    field: field.to_string(),
                    message: "expected bool".to_string(),
                })
                .map(Some)
        }
        _ => Ok(None),
    }
}

fn get_required_float_list(
    section: &GenericSectionMap,
    section_name: &str,
    field: &str,
) -> Result<Vec<f64>, BvpTaskError> {
    let values = get_required_values(section, section_name, field)?;
    values_to_float_list(values, section_name, field)
}

fn get_optional_float_list(
    section: &GenericSectionMap,
    field: &str,
    section_name: &str,
) -> Result<Option<Vec<f64>>, BvpTaskError> {
    match section.get(field) {
        Some(Some(values)) if !values.is_empty() => {
            values_to_float_list(values, section_name, field).map(Some)
        }
        _ => Ok(None),
    }
}

fn values_to_float_list(
    values: &[Value],
    section_name: &str,
    field: &str,
) -> Result<Vec<f64>, BvpTaskError> {
    if values.len() == 1 {
        if let Some(vector) = values[0].as_vector() {
            return Ok(vector.clone());
        }
    }
    values
        .iter()
        .map(|value| value_to_float(value, section_name, field))
        .collect()
}

fn value_to_string(value: &Value, section_name: &str, field: &str) -> Result<String, BvpTaskError> {
    if let Some(text) = value.as_string() {
        Ok(text.clone())
    } else {
        Err(BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected string".to_string(),
        })
    }
}

fn value_to_float(value: &Value, section_name: &str, field: &str) -> Result<f64, BvpTaskError> {
    if let Some(number) = value.as_float() {
        Ok(number)
    } else if let Some(integer) = value.as_usize() {
        Ok(integer as f64)
    } else {
        Err(BvpTaskError::InvalidField {
            section: section_name.to_string(),
            field: field.to_string(),
            message: "expected numeric value".to_string(),
        })
    }
}

#[cfg(test)]
#[path = "task_parser_bvp_tests.rs"]
mod task_parser_bvp_tests;

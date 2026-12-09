use super::*;
use crate::command_interpreter::task_parser::ParseErrorKind;
use std::error::Error;
use std::fs;
use tempfile::tempdir;

const CORRECTION_NEWTON_TASK: &str = include_str!("../../examples/tasks/bvp_correction_newton.txt");

#[test]
fn bvp_task_error_keeps_large_diagnostic_payloads_off_inline_result_storage() {
    assert!(
        std::mem::size_of::<BvpTaskError>() <= 2048,
        "large snapshots/reports in typed BVP errors should be boxed to keep nested parser Results small"
    );
}

#[test]
fn correction_newton_full_document_forwards_native_options() {
    use crate::numerical::BVP_CorrectionNewton::{
        CorrectionNewtonMatrixLayout, CorrectionNewtonTelemetryMode,
    };
    let spec = parse_bvp_task_from_str(CORRECTION_NEWTON_TASK).unwrap();
    assert_eq!(spec.solver.family, BvpSolverFamilySpec::CorrectionNewton);
    let options = spec
        .solver_options
        .correction_newton
        .as_ref()
        .unwrap()
        .build_options(&spec.solver)
        .unwrap();
    assert_eq!(options.matrix_layout, CorrectionNewtonMatrixLayout::Dense);
    assert_eq!(options.absolute_tolerance, 1e-9);
    assert_eq!(options.default_relative_tolerance, 1e-7);
    assert_eq!(options.max_iterations, 60);
    assert_eq!(options.max_jacobian_age, 3);
    assert_eq!(options.max_damping_trials, 8);
    assert_eq!(options.bounds["Y"], (0.0, 2.0));
    assert_eq!(options.relative_tolerances["Y"], 2e-7);
    assert_eq!(
        options.telemetry_mode,
        CorrectionNewtonTelemetryMode::Timings
    );
    let settings_only = parse_document_for_bvp(
        "task\nsolver: BVP_CorrectionNewton\n\nsolver_options\nmax_jacobian_age: 0\n",
    );
    let settings = parse_bvp_solver_settings_from_document(&settings_only).unwrap();
    let options = settings
        .solver_options
        .correction_newton
        .unwrap()
        .build_options(&settings.solver)
        .unwrap();
    assert_eq!(options.max_jacobian_age, 0);
}

#[test]
fn correction_newton_full_document_runs_all_lambdify_routes_and_exports_results() {
    for frontend in ["ExprLegacy", "AtomViewNative"] {
        for layout in ["Dense", "Sparse", "Banded"] {
            let dir = tempdir().unwrap();
            let output = dir.path().join("correction_newton.csv");
            let input = format!(
                "{}\npostprocessing\nsave_csv: true\ncsv_path: {}\n",
                CORRECTION_NEWTON_TASK
                    .replace("frontend: ExprLegacy", &format!("frontend: {frontend}"))
                    .replace("method: Dense", &format!("method: {layout}")),
                output.display()
            );
            let run = run_bvp_task_from_str(&input).unwrap();
            let result = run.result.unwrap();
            assert_eq!(result.shape(), (1, 17));
            let mesh = run.mesh.unwrap();
            assert_eq!(mesh.len(), 17);
            assert_eq!((mesh[0], mesh[16]), (0.0, 1.0));
            assert_eq!(result[(0, 0)], 1.0);
            assert!((result[(0, 16)] - (-1.0_f64).exp()).abs() < 2e-4);
            assert!(run.correction_newton_report.is_some());
            assert!(output.is_file());
        }
    }
}

#[test]
fn correction_newton_full_document_rejects_unsupported_capabilities_with_typed_errors() {
    for field in [
        "max_nodes: 100",
        "max_mesh_refinements: 2",
        "singular_term_a: 0.0",
        "banded_lower: 1",
        "sparse_factorization: superlu",
        "strategy: damped",
        "execution_policy: parallel",
        "aot_output_dir: generated/unused",
    ] {
        let input = CORRECTION_NEWTON_TASK
            .replace("solver_options\n", &format!("solver_options\n{field}\n"));
        assert!(
            matches!(
                parse_bvp_task_from_str(&input),
                Err(BvpTaskError::UnsupportedOption { .. })
            ),
            "{field}"
        );
    }
    for field in ["strategy: damped", "scheme: forward"] {
        let input = CORRECTION_NEWTON_TASK.replace("task\n", &format!("task\n{field}\n"));
        assert!(matches!(
            parse_bvp_task_from_str(&input),
            Err(BvpTaskError::UnsupportedOption { .. })
        ));
    }
    let input =
        format!("{CORRECTION_NEWTON_TASK}\ncontinuation\nparameters: rate\nvalue_grid: 1.0, 2.0\n");
    assert!(matches!(
        parse_bvp_task_from_str(&input),
        Err(BvpTaskError::UnsupportedContinuation(_))
    ));
    let input = format!("{CORRECTION_NEWTON_TASK}\ngrid_refinement\nmax_refinements: 2\n");
    assert!(matches!(
        parse_bvp_task_from_str(&input),
        Err(BvpTaskError::UnsupportedOption { .. })
    ));
    let input = CORRECTION_NEWTON_TASK.replace("telemetry: detailed", "telemetry: timings");
    assert!(matches!(
        parse_bvp_task_from_str(&input),
        Err(BvpTaskError::HybridSettings(
            HybridBvpSettingsError::Telemetry(_)
        ))
    ));
}

#[test]
fn correction_newton_full_document_aot_is_validated_without_compilation() {
    use crate::numerical::BVP_CorrectionNewton::{
        CorrectionNewtonSymbolicExecution, CorrectionNewtonSymbolicFrontend,
    };
    let input = CORRECTION_NEWTON_TASK.replace("execution: Lambdify", "execution: AOT")
        .replace("frontend: ExprLegacy", "frontend: AtomViewNative")
        .replace("solver_options\n", "solver_options\naot_build_policy: require_prebuilt\naot_codegen_backend: c\naot_output_dir: generated/correction_newton\naot_residual_chunking: target_chunks\naot_residual_chunk_size: 32\n");
    let spec = parse_bvp_task_from_str(&input).unwrap();
    let options = spec
        .solver_options
        .correction_newton
        .unwrap()
        .build_options(&spec.solver)
        .unwrap();
    assert_eq!(
        options.symbolic_execution,
        CorrectionNewtonSymbolicExecution::Aot
    );
    assert_eq!(
        options.symbolic_frontend,
        CorrectionNewtonSymbolicFrontend::AtomView
    );
    let config = options.aot_config.unwrap();
    assert!(matches!(
        config.build_policy,
        SymbolicIvpAotBuildPolicy::RequirePrebuilt
    ));
    assert_eq!(
        config.output_parent_dir,
        Some(PathBuf::from("generated/correction_newton"))
    );
    assert_eq!(
        config.residual_chunking_strategy,
        crate::symbolic::codegen::codegen_runtime_api::ResidualChunkingStrategy::ByTargetChunkCount {
            target_chunks: 32,
        }
    );
}

#[test]
fn correction_newton_full_document_rejects_bad_native_values_and_state_names() {
    for (old, new) in [
        ("max_iterations: 60", "max_iterations: 0"),
        ("max_jacobian_age: 3", "max_jacobian_age: -1"),
        ("absolute_tolerance: 1e-9", "absolute_tolerance: -1.0"),
        ("Y: 0.0, 2.0", "Y: 2.0, 0.0"),
        ("Y: 2e-7", "Z: 2e-7"),
    ] {
        let input = CORRECTION_NEWTON_TASK.replace(old, new);
        assert!(
            parse_bvp_task_from_str(&input).is_err(),
            "invalid CorrectionNewton field was accepted: {new}"
        );
    }
}

#[test]
fn bvp_adapter_keeps_typed_document_errors() {
    let error =
        parse_bvp_task_from_str("task\nsolver BVP").expect_err("malformed task header must fail");
    match error {
        BvpTaskError::Document(error) => assert_eq!(error.kind, ParseErrorKind::InvalidSection),
        other => panic!("expected typed document error, got {other:?}"),
    }
}

#[test]
fn bvp_sci_task_categories_preserve_runtime_failure_taxonomy() {
    assert_eq!(
        bvp_sci_error_category(&BvpSciNewError::Logging(
            crate::numerical::logging::SolverLoggingError::LoggerAlreadyInstalled,
        )),
        "logging_setup"
    );
    assert_eq!(
        bvp_sci_error_category(&BvpSciNewError::MaxNodesExceeded { max_nodes: 16 }),
        "solver_exhaustion"
    );
    assert_eq!(
        bvp_sci_error_category(&BvpSciNewError::LinearSolve {
            message: "singular".to_string()
        }),
        "solver_linear"
    );
    assert_eq!(
        bvp_sci_error_category(&BvpSciNewError::AotPreparation {
            stage: crate::numerical::BVP_sci::new::BvpSciStage::AotBuild,
            kind: crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Compiler,
            message: "compiler failed".to_string(),
        }),
        "aot_compiler"
    );
    assert_eq!(
        bvp_sci_error_category(&BvpSciNewError::AotPreparation {
            stage: crate::numerical::BVP_sci::new::BvpSciStage::AotBuild,
            kind: crate::numerical::BVP_sci::new::BvpSciAotFailureKind::Link,
            message: "link failed".to_string(),
        }),
        "aot_link"
    );
}

#[test]
fn bvp_document_semantic_errors_keep_source_location() {
    let input = r#"
task
solver: BVP
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
z_left: 0.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 4

initial_guess
y: 0.0
"#;
    let error =
        parse_bvp_task_from_str(input).expect_err("an undeclared boundary state must be rejected");
    match error {
        BvpTaskError::SymbolDiagnostic {
            message,
            token,
            line,
            column,
        } => {
            assert!(message.contains("z_left"));
            assert_eq!(token, "z_left");
            assert!(line.is_some());
            assert!(column.is_some());
        }
        other => panic!("expected a located BVP diagnostic, got {other:?}"),
    }
}

fn parse_document_for_bvp(input: &str) -> DocumentMap {
    let mut parser = DocumentParser::new(input.to_string());

    let pseudonyms = default_bvp_pseudonyms();

    parser.with_pseudonims(Some(pseudonyms.0), Some(pseudonyms.1));

    parser.parse_document().expect("BVP document should parse");

    parser.keys_to_lower_case(Some(vec![
        "equations".to_string(),
        "parameters".to_string(),
        "boundary_conditions".to_string(),
        "initial_guess".to_string(),
        "where".to_string(),
        "substitute".to_string(),
    ]));

    parser
        .get_result()
        .expect("BVP document map should exist")
        .clone()
}

#[test]
fn bvp_task_parser_supports_file_roundtrip() {
    let dir = tempdir().expect("temp dir should be created");
    let path = dir.path().join("bvp_task.txt");
    fs::write(
        &path,
        r#"
task
solver: BVP
strategy: Damped
scheme: forward
method: Sparse

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 20

initial_guess
y: 0.0
        "#,
    )
    .expect("test task file should be written");

    let spec = parse_bvp_task_from_file(Some(path)).expect("BVP file task should parse");
    assert_eq!(spec.solver.strategy, BvpStrategySpec::Damped);
    assert_eq!(spec.equations.unknowns, vec!["y".to_string()]);
    assert_eq!(spec.mesh.n_steps, 20);
}

#[test]
fn bvp_task_parser_rejects_invalid_mesh_before_solver_construction() {
    let input = r#"
task
solver: BVP
strategy: Damped

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 1.0
t_end: 1.0
n_steps: 1

initial_guess
y: 0.0
"#;

    let error = parse_bvp_task_from_str(input).expect_err("invalid mesh must be rejected");
    match error {
        BvpTaskError::InvalidConfiguration { field, message } => {
            assert_eq!(field, "mesh.t_end");
            assert!(message.contains("greater than"));
        }
        other => panic!("expected typed mesh configuration error, got {other:?}"),
    }
}

#[test]
fn bvp_task_parser_rejects_invalid_tolerance_before_solver_construction() {
    let input = r#"
task
solver: BVP
strategy: Damped

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

solver_options
tolerance: 0.0
"#;

    let error = parse_bvp_task_from_str(input).expect_err("invalid tolerance must be rejected");
    match error {
        BvpTaskError::InvalidConfiguration { field, .. } => {
            assert_eq!(field, "solver_options.tolerance");
        }
        other => panic!("expected typed tolerance configuration error, got {other:?}"),
    }
}

#[test]
fn bvp_task_file_errors_keep_io_source_and_category() {
    let path = tempdir()
        .expect("temp dir should be created")
        .path()
        .join("missing-bvp-task.txt");
    let error = parse_bvp_task_from_file(Some(path)).expect_err("missing task must fail");
    assert_eq!(error.category(), "io");
    assert!(error.source().is_some());
    assert!(matches!(error, BvpTaskError::Io { .. }));
}

#[test]
fn bvp_sci_task_route_executes_through_the_new_lambdify_api() {
    let input = r#"
task
solver: BVP_sci
frontend: ExprLegacy
execution: Lambdify
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

solver_options
tolerance: 1e-2
max_iterations: 20
"#;

    let run = run_bvp_task_from_str(input).expect("BVP_sci task should execute");
    assert_eq!(run.specification.solver.family, BvpSolverFamilySpec::Sci);
    assert_eq!(
        run.specification.solver.frontend,
        Some(BvpFrontendSpec::ExprLegacy)
    );
    assert_eq!(
        run.specification.solver.execution,
        Some(BvpExecutionSpec::Lambdify)
    );
    assert_eq!(run.continuation_segments.len(), 1);
    let result = run.result.expect("BVP_sci should publish a matrix result");
    assert_eq!(result.nrows(), 1);
    assert_eq!(result.ncols(), 8);
    assert!(result.iter().all(|value| value.is_finite()));

    let aot_input = input.replace("execution: Lambdify", "execution: AOT");
    let error = run_bvp_task_from_str(&aot_input).expect_err("AOT without output dir must fail");
    match error {
        BvpTaskError::InvalidConfiguration { field, message } => {
            assert_eq!(field, "solver_options.aot_output_dir");
            assert!(message.contains("required"));
        }
        other => panic!("expected early typed BVP AOT configuration error, got {other:?}"),
    }

    let invalid_frontend = input.replace("frontend: ExprLegacy", "frontend: Lambdify");
    let error = parse_bvp_task_from_str(&invalid_frontend)
        .expect_err("execution route must not be accepted as a frontend");
    match error {
        BvpTaskError::UnsupportedRoute(message) => {
            assert!(message.contains("unsupported BVP frontend"));
        }
        other => panic!("expected typed frontend error, got {other:?}"),
    }
}

#[test]
fn bvp_sci_parser_maps_native_controller_and_backend_options() {
    let input = r#"
task
solver: BVP_sci
method: Banded
frontend: AtomViewNative
execution: Lambdify

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

solver_options
tolerance: 1e-5
boundary_tolerance: 2e-5
max_nodes: 256
max_newton_iterations: 7
max_jacobian_refreshes: 3
max_mesh_refinements: 6
max_backtracking_steps: 2
banded_lower: 2
banded_upper: 3
execution_policy: auto
execution_min_work: 64
telemetry: counters
output_policy: final_only
singular_term_a: 0.0
singular_term_matrix: [0.25]
"#;

    let spec = parse_bvp_task_from_str(input).expect("all native BVP_sci options should parse");
    let solver = build_bvp_sci_solver_from_spec(&spec)
        .expect("parsed options should reach the native BVP_sci builder");
    let applied = solver.options();
    assert_eq!(applied.tolerance, 1e-5);
    assert_eq!(applied.boundary_tolerance, Some(2e-5));
    assert_eq!(applied.max_nodes, 256);
    assert_eq!(applied.max_newton_iterations, 7);
    assert_eq!(applied.max_jacobian_refreshes, 3);
    assert_eq!(applied.max_mesh_refinements, 6);
    assert_eq!(applied.max_backtracking_steps, 2);
    assert_eq!(
        applied.matrix_layout,
        BvpSciMatrixLayout::Banded { lower: 2, upper: 3 }
    );
    assert_eq!(
        applied.execution_policy,
        BvpSciExecutionPolicy::Auto { min_work: 64 }
    );
    assert_eq!(applied.telemetry, BvpSciTelemetryMode::Counters);
    assert_eq!(applied.output_policy, BvpSciOutputPolicy::FinalOnly);
    assert!(applied.singular_term.is_some());
    assert_eq!(
        solver.sparse_factorization(),
        BvpSciSparseFactorization::StandardFaer
    );

    let options = &spec.solver_options;
    assert_eq!(options.boundary_tolerance, Some(2e-5));
    assert_eq!(options.max_nodes, Some(256));
    assert_eq!(options.max_newton_iterations, Some(7));
    assert_eq!(options.max_jacobian_refreshes, Some(3));
    assert_eq!(options.max_mesh_refinements, Some(6));
    assert_eq!(options.max_backtracking_steps, Some(2));
    assert_eq!(options.banded_lower, Some(2));
    assert_eq!(options.banded_upper, Some(3));
    assert_eq!(options.execution_min_work, Some(64));
    assert_eq!(options.telemetry, Some(BvpSciTelemetryMode::Counters));
    assert_eq!(options.output_policy, Some(BvpSciOutputPolicy::FinalOnly));
    assert_eq!(options.singular_term_a, Some(0.0));
    assert_eq!(options.singular_term_matrix.as_deref(), Some(&[0.25][..]));
}

#[test]
fn bvp_sci_parser_keeps_all_four_telemetry_modes_distinct() {
    let template = r#"
task
solver: BVP_sci
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 4

initial_guess
y: 1.0

solver_options
telemetry: MODE
"#;
    for (mode, expected) in [
        ("off", BvpSciTelemetryMode::Off),
        ("counters", BvpSciTelemetryMode::Counters),
        ("timings", BvpSciTelemetryMode::Timings),
        ("detailed", BvpSciTelemetryMode::Detailed),
    ] {
        let input = template.replace("MODE", mode);
        let spec = parse_bvp_task_from_str(&input).expect("telemetry mode should parse");
        assert_eq!(spec.solver_options.telemetry, Some(expected));
    }
}

#[test]
fn bvp_task_parser_rejects_options_for_the_wrong_solver_family_or_layout() {
    let base = r#"
task
solver: BVP
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 4

initial_guess
y: 0.0

solver_options
max_nodes: 64
"#;
    assert!(matches!(
        parse_bvp_task_from_str(base),
        Err(BvpTaskError::UnsupportedOption { option, .. }) if option == "solver_options.max_nodes"
    ));

    let sparse_on_dense = base
        .replace("solver: BVP", "solver: BVP_sci")
        .replace("max_nodes: 64", "sparse_factorization: superlu");
    assert!(matches!(
        parse_bvp_task_from_str(&sparse_on_dense),
        Err(BvpTaskError::InvalidConfiguration { field, .. }) if field == "solver_options.sparse_factorization"
    ));

    let ignored_key = base.replace("max_nodes: 64", "mystery_limit: 64");
    assert!(matches!(
        parse_bvp_task_from_str(&ignored_key),
        Err(BvpTaskError::UnsupportedOption { option, .. }) if option == "solver_options.mystery_limit"
    ));
}

#[test]
fn bvp_sci_rejects_bvp_damp_strategy_fields_instead_of_ignoring_them() {
    let input = r#"
task
solver: BVP_sci
strategy: Damped

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 4

initial_guess
y: 0.0
"#;
    assert!(matches!(
        parse_bvp_task_from_str(input),
        Err(BvpTaskError::UnsupportedOption { option, .. }) if option == "task.strategy"
    ));
}

#[test]
fn bvp_sci_task_route_executes_through_atom_native_frontend() {
    let input = r#"
task
solver: BVP_sci
frontend: AtomViewNative
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

solver_options
tolerance: 1e-2
max_iterations: 20
"#;

    let run = run_bvp_task_from_str(input).expect("BVP_sci AtomView task should execute");
    assert_eq!(run.specification.solver.family, BvpSolverFamilySpec::Sci);
    assert_eq!(
        run.specification.solver.frontend,
        Some(BvpFrontendSpec::AtomViewNative)
    );
    assert_eq!(run.specification.solver.execution, None);
    assert_eq!(run.continuation_segments.len(), 1);
    let result = run.result.expect("BVP_sci should publish a matrix result");
    assert_eq!(result.nrows(), 1);
    assert_eq!(result.ncols(), 8);
    assert!(result.iter().all(|value| value.is_finite()));
}

#[test]
fn bvp_sci_task_runner_uses_typed_postprocessing_dataset() {
    let dir = tempdir().expect("temp dir should be created");
    let report_path = dir.path().join("bvp_sci_report.md");
    let report_path = report_path.to_string_lossy().replace('\\', "/");
    let input = format!(
        r#"
task
solver: BVP_sci
frontend: ExprLegacy
execution: Lambdify
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

solver_options
tolerance: 1e-2
max_iterations: 20

postprocessing
write_report: true
report_path: {report_path}
"#
    );

    let run = run_bvp_task_from_str(&input).expect("BVP_sci postprocessing should execute");
    assert!(run.result.is_some());
    let report = fs::read_to_string(&report_path).expect("BVP_sci report should be written");
    assert!(report.contains("axis: x"));
    assert!(report.contains("variables: y"));
}

#[test]
fn bvp_sci_task_runner_reuses_prepared_model_for_warm_continuation() {
    let input = r#"
task
solver: BVP_sci
frontend: AtomViewNative
execution: Lambdify
method: Dense

equations
arg: x
unknowns: y
rhs: -p*y
parameters: p
parameter_values: 0.5

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 1.0

solver_options
tolerance: 1e-2
max_iterations: 20
telemetry: counters

continuation
parameter: p
values: 0.5, 1.0
mode: warm
"#;

    let run = run_bvp_task_from_str(input).expect("warm BVP_sci continuation should execute");
    assert_eq!(run.continuation_segments.len(), 2);
    assert!(
        run.continuation_segments
            .iter()
            .all(|segment| segment.result.iter().all(|value| value.is_finite()))
    );
    let runtime = run
        .runtime_telemetry
        .as_ref()
        .expect("BVP_sci continuation should retain compact telemetry");
    assert!(runtime.nonlinear_iterations.unwrap_or_default() > 0);
    assert!(runtime.residual_evaluations.unwrap_or_default() > 0);
    assert!(runtime.jacobian_evaluations.unwrap_or_default() > 0);
    assert!(runtime.mesh_refinements.is_some());
}

#[test]
fn bvp_damp_fresh_continuation_executes_every_segment() {
    let input = r#"
task
solver: BVP
strategy: Damped
method: Dense

equations
arg: x
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

continuation
parameter: rate
values: 0.5, 1.0
mode: fresh
"#;

    let run = run_bvp_task_from_str(input).expect("BVP_Damp continuation should execute");
    assert_eq!(run.continuation_segments.len(), 2);
    assert!(
        run.continuation_segments
            .iter()
            .all(|segment| segment.result.iter().all(|value| value.is_finite()))
    );
}

#[test]
fn bvp_damp_warm_continuation_reuses_prepared_callbacks() {
    let input = r#"
task
solver: BVP
strategy: Damped
method: Dense
scheme: trapezoid

equations
arg: x
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

continuation
parameter: rate
values: 0.5, 2.0
mode: warm
"#;

    let run = run_bvp_task_from_str(input).expect("BVP_Damp warm continuation should execute");
    assert_eq!(run.continuation_segments.len(), 2);
    assert_eq!(run.continuation_telemetry.fresh_preparations, 1);
    assert_eq!(run.continuation_telemetry.prepared_reuses, 1);
    assert!(
        run.continuation_segments
            .iter()
            .all(|segment| segment.result.iter().all(|value| value.is_finite()))
    );
    let final_segment = run
        .continuation_segments
        .last()
        .expect("the last prepared continuation segment should be retained");
    let endpoint = final_segment
        .result
        .get((final_segment.result.nrows() - 1, 0))
        .copied()
        .expect("the final segment profile should include its right endpoint");
    assert!(
        (endpoint - (-2.0_f64).exp()).abs() <= 2e-3,
        "prepared parameter rebind should solve rate=2, endpoint={endpoint}, profile={:?}",
        final_segment.result
    );
}

#[test]
fn bvp_damp_long_prepared_series_keeps_logical_workspace_bounded() {
    let values = (0..16)
        .map(|index| format!("{:.3}", 0.5 + index as f64 * 0.1))
        .collect::<Vec<_>>()
        .join(", ");
    let input = format!(
        r#"
task
solver: BVP
strategy: Damped
method: Dense

equations
arg: x
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 0.5

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

continuation
parameter: rate
values: {values}
mode: prepared
restart_each: false
"#
    );

    let run = run_bvp_task_from_str(&input).expect("long BVP_Damp continuation should execute");
    let telemetry = &run.continuation_telemetry;
    assert_eq!(telemetry.segments, 16);
    assert_eq!(telemetry.fresh_preparations, 1);
    assert_eq!(telemetry.prepared_reuses, 15);
    assert_eq!(telemetry.mesh_restarts, 0);
    assert_eq!(telemetry.initial_guess_restarts, 15);

    let result = run
        .result
        .expect("long continuation should publish a result");
    assert!(result.iter().all(|value| value.is_finite()));
    assert_eq!(telemetry.peak_result_elements, result.len());
    assert!(
        run.continuation_segments
            .iter()
            .all(|segment| segment.result.len() == telemetry.peak_result_elements)
    );
}

#[test]
fn bvp_task_parser_accepts_typed_output_policy() {
    let input = r#"
task
solver: BVP_sci
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 4

initial_guess
y: 1.0

postprocessing
output_policy: terminal
"#;

    let spec = parse_bvp_task_from_str(input).expect("typed output policy should parse");
    assert_eq!(spec.postprocessing.output_policy, BvpOutputPolicy::Terminal);
}

#[test]
fn bvp_task_parser_preserves_continuation_template() {
    let input = r#"
task
solver: BVP
strategy: Damped
method: Dense

equations
arg: x
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

boundary_conditions
y_left: 1.0
y_right: 0.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0

continuation
parameter: rate
values: 0.5, 1.0
mode: warm
restart_each: true
"#;

    let spec = parse_bvp_task_from_str(input).expect("BVP continuation task should parse");
    let continuation = spec
        .continuation
        .expect("BVP continuation should be present");
    assert_eq!(continuation.parameter, "rate");
    assert_eq!(continuation.values, vec![0.5, 1.0]);
    assert_eq!(continuation.mode, ContinuationMode::Warm);
    assert!(continuation.restart_each);
    assert!(continuation.symbolic_rhs[0].to_string().contains("rate"));
}

#[test]
fn bvp_task_parser_supports_pair_style_equations() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

y: -2.0*y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 20



initial_guess

y: 0.0

"#;

    let spec = parse_bvp_task_from_str(input).expect("pair-style BVP task should parse");

    assert_eq!(spec.equations.unknowns, vec!["y".to_string()]);

    assert_eq!(spec.mesh.n_steps, 20);

    assert_eq!(
        spec.boundary_conditions.conditions["y"],
        vec![(0usize, 1.0f64)]
    );
}

#[test]
fn bvp_task_parser_preserves_readable_parameter_section_symbol_case() {
    let input = r#"
task
solver: BVP
strategy: Damped
scheme: forward
method: Sparse

equations
arg: x
unknowns: T
rhs: -R*T

parameters
R: 2.0

boundary_conditions
T_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 20

initial_guess
T: 1.0
"#;

    let spec = parse_bvp_task_from_str(input)
        .expect("BVP task with a readable parameter section should parse");

    assert_eq!(spec.equations.parameter_names, vec!["R"]);
    assert_eq!(spec.equations.parameter_values["R"], 2.0);
    let rhs = spec.equations.rhs[0].lambdify_borrowed_thread_safe(&["x", "T"]);
    assert!((rhs(&[0.0, 3.0]) + 6.0).abs() < 1e-12);
}

#[test]

fn bvp_task_parser_can_split_problem_and_solver_settings() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Banded



equations

arg: x

unknowns: y

rhs: -y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 12



initial_guess

y: 0.0



solver_options

tolerance: 1e-6

max_iterations: 24

generated_backend: banded_aot_tcc

aot_build_policy: build_if_missing

aot_build_profile: debug

aot_execution_policy: sequential

banded_linear_solver: faithful

refinement_steps: 2

"#;

    let document = parse_document_for_bvp(input);

    let problem = parse_bvp_problem_from_document(&document)
        .expect("problem section should be parsed independently");

    let settings = parse_bvp_solver_settings_from_document(&document)
        .expect("solver settings should be parsed independently");

    assert_eq!(problem.equations.unknowns, vec!["y".to_string()]);

    assert_eq!(problem.mesh.n_steps, 12);

    assert_eq!(settings.solver.strategy, BvpStrategySpec::Damped);

    assert_eq!(settings.solver.backend, BvpLinearBackendSpec::Banded);

    assert_eq!(settings.solver_options.tolerance, Some(1e-6));

    assert_eq!(settings.solver_options.max_iterations, Some(24));

    assert_eq!(
        settings.solver_options.generated_backend.preset.as_deref(),
        Some("banded_aot_tcc")
    );

    let solver = build_bvp_solver_from_problem_and_settings(&problem, &settings)
        .expect("split problem/settings should build a solver");

    drop(solver);
}

#[test]

fn bvp_task_parser_reads_solver_settings_without_problem_sections() {
    let input = r#"

task

solver: BVP

strategy: Frozen

scheme: forward

method: Sparse



solver_options

generated_backend: sparse_lambdify

tolerance: 1e-4

max_iterations: 10

"#;

    let document = parse_document_for_bvp(input);

    let settings = parse_bvp_solver_settings_from_document(&document)
        .expect("solver-only settings should parse without equations");

    assert_eq!(settings.solver.strategy, BvpStrategySpec::Frozen);

    assert_eq!(settings.solver.backend, BvpLinearBackendSpec::Sparse);

    assert_eq!(
        settings.solver_options.generated_backend.preset.as_deref(),
        Some("sparse_lambdify")
    );

    assert_eq!(settings.solver_options.tolerance, Some(1e-4));

    assert_eq!(settings.solver_options.max_iterations, Some(10));
}

#[test]

fn bvp_task_parser_supports_full_end_to_end_document_with_aot_settings() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Banded



equations

arg: x

unknowns: z, y

rhs: y-z, -z^3



boundary_conditions

z_left: 1.0

y_right: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 20



initial_guess

guess: 0.0, 0.0



solver_options

tolerance: 1e-5

max_iterations: 20

generated_backend: banded_aot_tcc

aot_build_policy: build_if_missing

aot_build_profile: debug

aot_execution_policy: sequential

banded_linear_solver: faithful

refinement_steps: 1



postprocessing

save_csv: false

save_txt: false

write_report: false

plot: false

"#;

    let spec = parse_bvp_task_from_str(input)
        .expect("full end-to-end BVP document with AOT settings should parse");

    assert_eq!(spec.solver.backend, BvpLinearBackendSpec::Banded);

    assert_eq!(
        spec.equations.unknowns,
        vec!["z".to_string(), "y".to_string()]
    );

    assert_eq!(spec.mesh.n_steps, 20);

    assert_eq!(
        spec.solver_options.generated_backend.preset.as_deref(),
        Some("banded_aot_tcc")
    );

    let solver = build_bvp_solver_from_spec(&spec)
        .expect("full end-to-end BVP document with AOT settings should build");

    drop(solver);
}

#[test]

fn bvp_task_parser_can_build_solver_from_rust_problem_and_task_doc_settings() {
    let problem = BvpProblemSpec {
        equations: BvpEquationSpec {
            arg: "x".to_string(),

            unknowns: vec!["y".to_string()],

            rhs: vec![Expr::parse_expression("-y")],

            parameter_names: vec![],

            parameter_values: HashMap::new(),
        },

        boundary_conditions: BoundaryConditionSpec {
            conditions: HashMap::from([("y".to_string(), vec![(0usize, 1.0f64)])]),
        },

        mesh: BvpMeshSpec {
            t0: 0.0,

            t_end: 1.0,

            n_steps: 16,
        },

        initial_guess: BvpInitialGuessSpec { values: vec![0.0] },
    };

    let settings_doc = r#"

task

solver: BVP

strategy: Frozen

scheme: forward

method: Sparse



solver_options

generated_backend: sparse_aot_tcc

aot_build_policy: require_prebuilt

aot_build_profile: release

aot_execution_policy: sequential

tolerance: 1e-4

max_iterations: 12

"#;

    let document = parse_document_for_bvp(settings_doc);

    let settings = parse_bvp_solver_settings_from_document(&document)
        .expect("solver settings should parse independently of problem sections");

    assert_eq!(settings.solver.strategy, BvpStrategySpec::Frozen);

    assert_eq!(settings.solver.backend, BvpLinearBackendSpec::Sparse);

    assert_eq!(
        settings.solver_options.generated_backend.preset.as_deref(),
        Some("sparse_aot_tcc")
    );

    let solver = build_bvp_solver_from_problem_and_settings(&problem, &settings)
        .expect("Rust problem plus task-doc settings should build");

    drop(solver);
}

#[test]

fn bvp_task_parser_supports_where_symbolic_substitutions() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

y: flux - y



where

flux: 3.0*x



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.0

"#;

    let spec = parse_bvp_task_from_str(input).expect("BVP with where substitutions should parse");

    let expr = spec.equations.rhs[0].clone();

    let f = expr.lambdify_borrowed_thread_safe(&["x", "y"]);

    let value = f(&[2.0, 1.0]);

    assert!((value - 5.0).abs() < 1e-12);
}

#[test]
fn bvp_task_parser_resolves_multilevel_where_with_numeric_parameters() {
    let input = r#"
task
solver: BVP
strategy: Damped
scheme: forward
method: Sparse

equations
arg: x
parameters: gain
parameter_values: 2.0
y: source - y

where
base: gain * x
shifted: base + 1.0
source: 2.0 * shifted

boundary_conditions
y_left: 1.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 8

initial_guess
y: 0.0
"#;

    let spec = parse_bvp_task_from_str(input)
        .expect("BVP parser should resolve a multilevel symbolic definition chain");
    let rhs = spec.equations.rhs[0].lambdify_borrowed_thread_safe(&["x", "y"]);

    // source = 2 * (gain * x + 1), so source - y = 13 at x=3, y=1.
    assert!((rhs(&[3.0, 1.0]) - 13.0).abs() < 1e-12);
}

#[test]

fn bvp_task_parser_accepts_params_alias_and_where_substitution() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

params: a

parameter_values: 2.0

y: heat - a*y



where

heat: 1.0 + x



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.0

"#;

    let spec = parse_bvp_task_from_str(input).expect("BVP should accept IVP-style params alias");

    assert_eq!(spec.equations.parameter_names, vec!["a".to_string()]);

    assert_eq!(spec.equations.parameter_values["a"], 2.0);

    let expr = spec.equations.rhs[0].clone();

    let f = expr.lambdify_borrowed_thread_safe(&["x", "y"]);

    let value = f(&[0.5, 1.0]);

    assert!((value + 0.5).abs() < 1e-12);
}

#[test]

fn bvp_task_parser_reports_bad_where_expression() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

y: heat - y



where

heat: sin(



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.0

"#;

    let err = parse_bvp_task_from_str(input)
        .expect_err("bad where expression should be reported as a BVP parser error");

    let message = err.to_string();

    assert!(message.contains("where/substitute"));

    assert!(message.contains("failed to parse symbolic expression"));
}

#[test]

fn bvp_task_parser_maps_banded_lambdify_generated_backend_config() {
    let input = r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Banded



equations

arg: x

unknowns: y

rhs: -y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.0



solver_options

generated_backend: banded_lambdify

banded_linear_solver: lapack

refinement_steps: 0

"#;

    let spec = parse_bvp_task_from_str(input).expect("banded BVP task should parse");

    assert_eq!(spec.solver.backend, BvpLinearBackendSpec::Banded);

    assert_eq!(
        spec.solver_options.generated_backend.preset.as_deref(),
        Some("banded_lambdify")
    );

    let config = generated_backend_config_from_spec(
        &spec.solver_options.generated_backend,
        &spec.solver.backend,
    )
    .expect("banded lambdify generated backend config should be valid");

    assert_eq!(config.matrix_backend_override, Some(MatrixBackend::Banded));

    assert_eq!(
        config.backend_policy_override,
        Some(BackendSelectionPolicy::LambdifyOnly)
    );

    assert_eq!(
        config.symbolic_assembly_backend,
        BvpSymbolicAssemblyBackend::AtomView
    );

    assert_eq!(
        config.banded_linear_solver_config.policy,
        LinearSolverPolicy::ForceBanded
    );

    assert_eq!(
        config
            .banded_linear_solver_config
            .iterative_refinement_steps,
        0
    );
}

#[test]

fn bvp_task_parser_maps_banded_aot_tcc_generated_backend_config() {
    let input = r#"

task

solver: BVP

strategy: Frozen

scheme: forward

method: Banded



equations

arg: x

unknowns: y

rhs: -y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.0



solver_options

generated_backend: banded_aot_tcc

aot_build_policy: rebuild

aot_build_profile: release

aot_compile_preset: dev_fastest

aot_execution_policy: sequential

symbolic_backend: atomview

banded_linear_solver: faithful

refinement_steps: 1

"#;

    let spec = parse_bvp_task_from_str(input).expect("banded AOT BVP task should parse");

    let config = generated_backend_config_from_spec(
        &spec.solver_options.generated_backend,
        &spec.solver.backend,
    )
    .expect("banded AOT/tcc generated backend config should be valid");

    assert_eq!(config.matrix_backend_override, Some(MatrixBackend::Banded));

    assert_eq!(
        config.backend_policy_override,
        Some(BackendSelectionPolicy::PreferAotThenLambdify)
    );

    assert_eq!(
        config.symbolic_assembly_backend,
        BvpSymbolicAssemblyBackend::AtomView
    );

    assert_eq!(config.aot_codegen_backend, AotCodegenBackend::C);

    assert_eq!(config.aot_c_compiler.as_deref(), Some("tcc"));

    assert_eq!(
        config.aot_execution_policy,
        AotExecutionPolicy::SequentialOnly
    );

    assert!(matches!(
        config.aot_build_policy,
        AotBuildPolicy::RebuildAlways {
            profile: AotBuildProfile::Release
        }
    ));

    assert_eq!(
        config.banded_linear_solver_config.policy,
        LinearSolverPolicy::ForceBanded
    );

    assert_eq!(
        config
            .banded_linear_solver_config
            .iterative_refinement_steps,
        1
    );
}

#[test]

fn bvp_task_docs_reject_numeric_backend_policies_because_they_cannot_carry_closures() {
    for policy in [
        "numeric_only",
        "prefer_aot_then_numeric",
        "prefer_lambdify_then_numeric",
    ] {
        let input = format!(
            r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

unknowns: y

rhs: -y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.5



solver_options

backend_policy: {policy}

"#
        );

        let spec = parse_bvp_task_from_str(&input).expect("syntax is valid");

        let err = match build_bvp_solver_from_spec(&spec) {
            Ok(_) => panic!("task docs cannot request pure numeric closure route: {policy}"),

            Err(err) => err,
        };

        match err {
            BvpTaskError::Semantic(message) => {
                assert!(
                    message.contains("cannot provide Rust numeric_rhs closures"),
                    "unexpected semantic error for {policy}: {message}"
                );
            }

            other => panic!("expected semantic error for {policy}, got {other:?}"),
        }
    }
}

#[test]

fn bvp_task_docs_accept_symbolic_backend_policies_after_numeric_guard() {
    for policy in ["lambdify_only", "prefer_aot_then_lambdify", "aot_only"] {
        let input = format!(
            r#"

task

solver: BVP

strategy: Damped

scheme: forward

method: Sparse



equations

arg: x

unknowns: y

rhs: -y



boundary_conditions

y_left: 1.0



mesh

t0: 0.0

t_end: 1.0

n_steps: 8



initial_guess

y: 0.5



solver_options

backend_policy: {policy}

"#
        );

        let spec = parse_bvp_task_from_str(&input).expect("syntax is valid");

        build_bvp_solver_from_spec(&spec)
            .unwrap_or_else(|err| panic!("symbolic policy {policy} should be accepted: {err}"));
    }
}

#[test]

fn bvp_task_runner_solves_reference_problem() {
    let input = r#"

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

guess: 0.0, 0.0



solver_options

tolerance: 1e-5

max_iterations: 20

loglevel: off

"#;

    let result = run_bvp_task_from_str(input).expect("BVP task should solve");

    let matrix = result
        .result
        .expect("solver should produce a result matrix");

    assert!(matrix.nrows() > 0);

    assert!(matrix.ncols() > 0);
}

#[test]
fn bvp_task_bounds_are_typed_and_override_damped_wide_defaults() {
    let bounded = r#"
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
guess: 0.0, 0.0

solver_options
tolerance: 1e-5
max_iterations: 20
loglevel: off
"#;
    let spec = parse_bvp_task_from_str(bounded).expect("bounds should parse into task settings");
    assert_eq!(
        spec.solver_options.bounds.as_ref().unwrap(),
        &HashMap::from([
            ("z".to_string(), (-50.0, 50.0)),
            ("y".to_string(), (-35.0, 35.0)),
        ])
    );
    let native = build_bvp_solver_from_spec(&spec).expect("bounded Damped solver should build");
    let BvpDampTaskSolver::Damped(native) = native else {
        panic!("expected Damped native solver");
    };
    assert_eq!(
        native.Bounds.as_ref().unwrap(),
        &HashMap::from([
            ("z".to_string(), (-50.0, 50.0)),
            ("y".to_string(), (-35.0, 35.0)),
        ])
    );
    let result = run_bvp_task_from_str(bounded).expect("bounded reference task should converge");
    assert!(result.result.is_some());

    for invalid_bounds in ["z: 50.0, -50.0", "z: 1.0", "z: NaN, 10.0"] {
        let invalid = bounded.replace("z: -50.0, 50.0", invalid_bounds);
        assert!(
            parse_bvp_task_from_str(&invalid).is_err(),
            "invalid bounds `{invalid_bounds}` must be rejected"
        );
    }
    let unknown = bounded.replace("z: -50.0, 50.0", "unknown: -1.0, 1.0");
    assert!(
        parse_bvp_task_from_str(&unknown).is_err(),
        "bounds for undeclared states must be rejected"
    );

    let without_bounds = bounded.replace("bounds\nz: -50.0, 50.0\ny: -35.0, 35.0\n", "");
    let default_spec = parse_bvp_task_from_str(&without_bounds).unwrap();
    assert!(default_spec.solver_options.bounds.is_none());
    let default_solver = build_bvp_solver_from_spec(&default_spec).unwrap();
    let BvpDampTaskSolver::Damped(default_solver) = default_solver else {
        panic!("expected default Damped solver");
    };
    assert_eq!(
        default_solver.Bounds.as_ref().unwrap(),
        &HashMap::from([
            ("z".to_string(), (-1.0e6, 1.0e6)),
            ("y".to_string(), (-1.0e6, 1.0e6)),
        ])
    );

    let frozen_partial_bounds = bounded
        .replace("strategy: Damped", "strategy: Frozen")
        .replace(
            "bounds\nz: -50.0, 50.0\ny: -35.0, 35.0",
            "bounds\nz: -50.0, 50.0",
        );
    let frozen_spec = parse_bvp_task_from_str(&frozen_partial_bounds)
        .expect("Frozen task should accept per-state bound overrides");
    let frozen_solver = build_bvp_solver_from_spec(&frozen_spec).unwrap();
    let BvpDampTaskSolver::Frozen(frozen_solver) = frozen_solver else {
        panic!("expected Frozen native solver");
    };
    assert_eq!(
        frozen_solver.Bounds.as_ref().unwrap(),
        &HashMap::from([
            ("z".to_string(), (-50.0, 50.0)),
            ("y".to_string(), (-1.0e6, 1.0e6)),
        ])
    );
}

#[test]
fn bvp_sci_task_rejects_unsupported_state_bounds() {
    let input = r#"
task
solver: BVP_sci
execution: Lambdify
method: Dense

equations
arg: x
unknowns: y
rhs: -y

boundary_conditions
y_left: 1.0

bounds
y: 0.0, 2.0

mesh
t0: 0.0
t_end: 1.0
n_steps: 12

initial_guess
y: 0.5
"#;
    let error = parse_bvp_task_from_str(input)
        .expect_err("BVP_sci bounds must fail explicitly rather than be ignored");
    assert!(matches!(
        error,
        BvpTaskError::UnsupportedOption { option, .. } if option == "bounds"
    ));
}

#[test]

fn bvp_task_runner_can_save_csv() {
    let dir = tempdir().expect("tempdir should be created");

    let csv_path = dir.path().join("bvp_task_output.csv");

    let input = format!(
        r#"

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

loglevel: off



postprocessing

save_csv: true

csv_path: {}

plot: false

"#,
        csv_path.display()
    );

    let result = run_bvp_task_from_str(&input).expect("BVP task should solve and save CSV");

    assert!(result.result.is_some());

    assert!(csv_path.exists());
}

#[test]

fn bvp_task_runner_can_execute_modern_postprocessing_plan() {
    let dir = tempdir().expect("tempdir should be created");

    let txt_path = dir.path().join("bvp_task_output.txt");

    let report_path = dir.path().join("bvp_task_report.md");

    let input = format!(
        r#"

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

loglevel: off



postprocessing

save_txt: true

txt_path: {}

write_report: true

report_path: {}

plot: false

"#,
        txt_path.display(),
        report_path.display()
    );

    let result = run_bvp_task_from_str(&input).expect("BVP task should solve and postprocess");

    assert!(result.result.is_some());

    assert!(txt_path.exists());

    let report = std::fs::read_to_string(&report_path)
        .expect("report should be readable after postprocessing");

    assert!(report.contains("Solver Result Report"));

    assert!(report.contains("axis: x"));
}

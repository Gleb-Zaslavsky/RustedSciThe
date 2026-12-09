use super::*;
use crate::command_interpreter::task_parser::ParseErrorKind;
use crate::command_interpreter::task_runner::{
    ParsedTaskSpec, TaskRunnerError, parse_task_spec_from_file,
};
use crate::symbolic::ivp_telemetry::{IvpLambdifyExecutionPolicy, IvpTelemetryMode};
use std::fs;
use tempfile::tempdir;

fn parse_document_for_ivp(input: &str) -> DocumentMap {
    let mut parser = DocumentParser::new(input.to_string());
    let pseudonyms = default_ivp_pseudonyms();
    parser.with_pseudonims(Some(pseudonyms.0), Some(pseudonyms.1));
    parser.parse_document().expect("IVP document should parse");
    parser.keys_to_lower_case(Some(vec![
        "equations".to_string(),
        "parameters".to_string(),
        "where".to_string(),
        "substitute".to_string(),
    ]));
    parser
        .get_result()
        .expect("IVP document map should exist")
        .clone()
}

#[test]
fn lsode2_is_advertised_as_cooperatively_cancellable_for_single_solve_tasks() {
    assert!(IvpMethodSpec::Lsode2.cancellation_supported());
    assert!(!IvpMethodSpec::Lsoda.cancellation_supported());
}

#[test]
fn ivp_task_document_applies_state_bounds_and_localized_terminal_event() {
    let input = r#"
task
solver: IVP
method: Radau5

equations
arg: t
unknowns: a, b, c
rhs: -100*a, 100*a-4*b, 4*b

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0, 0.0, 0.0

solver_options
rtol: 1e-8
atol: 1e-10
max_step: 0.05
state_lower_bounds: 0.0, 0.0, 0.0
state_upper_bounds: 1.0, 1.0, 1.0
event_id: converted_mass
event_expression: b+c-0.5
event_direction: rising
event_terminal: true
event_time_tolerance: 1e-9
event_max_localization_iterations: 80
event_max_occurrences: 8
"#;

    let spec = parse_ivp_task_from_str(input).expect("bounded event IVP should parse");
    assert!(spec.solver_options.event.is_some());
    let result = run_ivp_task(spec).expect("native Radau event route should complete");
    assert_eq!(result.status.as_deref(), Some("stopped_by_event"));
    assert_eq!(result.status_code, Some(IvpRunStatus::StoppedByEvent));
    let events = result
        .event_occurrences
        .expect("task result should carry requested event output");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].id, "converted_mass");
    assert!(events[0].terminal);
    assert!((events[0].state[1] + events[0].state[2] - 0.5).abs() < 1e-7);
    assert!((result.t_result.unwrap()[0] - events[0].time).abs() < 1e-12);
}

#[test]
fn ivp_task_parser_rejects_unsupported_or_ambiguous_constraint_combinations() {
    let template = |method: &str, extra: &str| {
        format!(
            "task\nsolver: IVP\nmethod: {method}\n\nequations\narg: t\nunknowns: y\nrhs: -y\n\ninitial_conditions\nt0: 0\nt_end: 1\ny0: 1\n\nsolver_options\n{extra}"
        )
    };
    let bdf_event = template(
        "BDF",
        "rtol: 1e-9\natol: 1e-12\nmax_step: 0.01\nevent_id: half_level\nevent_expression: y-0.5\nevent_direction: falling\nevent_terminal: true\nevent_time_tolerance: 1e-9\n",
    );
    let bdf_result = run_ivp_task(
        parse_ivp_task_from_str(&bdf_event).expect("BDF event configuration should parse"),
    )
    .expect("BDF terminal event should finish the task successfully");
    assert_eq!(bdf_result.status.as_deref(), Some("stopped_by_event"));
    assert_eq!(bdf_result.status_code, Some(IvpRunStatus::StoppedByEvent));
    let occurrences = bdf_result
        .event_occurrences
        .expect("BDF task should publish its event occurrence");
    assert_eq!(occurrences.len(), 1);
    assert!(occurrences[0].terminal);
    assert!((occurrences[0].time - std::f64::consts::LN_2).abs() < 2e-7);

    let nonstiff_bounds = template("RK45", "state_lower_bounds: 0\n");
    assert!(matches!(
        parse_ivp_task_from_str(&nonstiff_bounds),
        Err(IvpTaskError::UnsupportedOption { .. })
    ));

    let missing_expression = template("Radau5", "event_direction: rising\n");
    let missing_expression_error = parse_ivp_task_from_str(&missing_expression).unwrap_err();
    match missing_expression_error {
        IvpTaskError::MissingField { field, .. } => assert_eq!(field, "event_expression"),
        other => panic!("expected missing event expression, got {other}"),
    }

    let wrong_bounds = template("Radau5", "state_lower_bounds: 0, 0\n");
    assert!(matches!(
        parse_ivp_task_from_str(&wrong_bounds),
        Err(IvpTaskError::InvalidConfiguration { .. })
    ));

    let excessive_event_budget = template(
        "Radau5",
        "event_expression: y-0.5\nevent_max_occurrences: 4097\n",
    );
    let excessive_budget_result = parse_ivp_task_from_str(&excessive_event_budget);
    assert!(
        matches!(
            &excessive_budget_result,
            Err(IvpTaskError::SymbolDiagnostic { message, .. })
                if message.contains("event_max_occurrences") && message.contains("4096")
        ),
        "unexpected excessive event budget result: {excessive_budget_result:?}"
    );
}

#[test]
fn ivp_task_parser_preserves_symbolic_model_for_continuation() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

continuation
parameter: rate
values: 0.5, 1.0, 2.0
mode: prepared
restart_each: false
"#;

    let spec = parse_ivp_task_from_str(input).expect("continuation task should parse");
    let continuation = spec
        .continuation
        .expect("continuation plan should be present");
    assert_eq!(spec.schema_version, 1);
    assert_eq!(continuation.parameter, "rate");
    assert_eq!(continuation.values, vec![0.5, 1.0, 2.0]);
    assert_eq!(continuation.mode, ContinuationMode::Prepared);
    assert!(!continuation.restart_each);
    assert!(continuation.symbolic_rhs[0].to_string().contains("rate"));
    assert!(!spec.equations.rhs[0].to_string().contains("rate"));
}

#[test]
fn ivp_continuation_supports_parameter_grids_and_segment_overrides() {
    let input = r#"
task
schema_version: 1
solver: IVP
method: BDF

equations
arg: t
unknowns: y
rhs: -(rate + source)*y
parameters: rate, source
parameter_values: 1.0, 0.0

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

continuation
parameters: rate, source
rate_values: 1.0, 2.0
source_values: 0.0, 3.0
mode: fresh
restart_policy: restart_with_state
monotonic: allow
y0_values: [1.0], [2.0], [3.0], [4.0]
t0_values: 0.0, 0.1, 0.2, 0.3
t_end_values: 1.0, 1.1, 1.2, 1.3
"#;

    let spec = parse_ivp_task_from_str(input).expect("parameter grid should parse");
    let continuation = spec
        .continuation
        .clone()
        .expect("continuation should be present");
    assert_eq!(continuation.parameters, vec!["rate", "source"]);
    assert_eq!(continuation.value_grid.len(), 4);
    assert_eq!(continuation.value_grid[0], vec![1.0, 0.0]);
    assert_eq!(continuation.value_grid[3], vec![2.0, 3.0]);
    assert_eq!(continuation.y0_values.as_ref().unwrap().len(), 4);
    assert_eq!(continuation.t_end_values.as_ref().unwrap()[2], 1.2);
    assert_eq!(
        continuation.restart_policy,
        ContinuationRestartPolicy::RestartWithState
    );
    let run = run_ivp_continuation(spec).expect("fresh grid continuation should execute");
    assert_eq!(run.segments.len(), 4);
    assert!(
        run.segments
            .iter()
            .all(|segment| segment.status_code.is_some())
    );
}

#[test]
fn ivp_task_schema_rejects_unknown_version() {
    let input = r#"
task
schema_version: 2
solver: IVP
method: RK45

equations
arg: t
unknowns: y
rhs: -y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0
"#;
    let error = parse_ivp_task_from_str(input).expect_err("unknown schema must be rejected");
    assert!(matches!(error, IvpTaskError::InvalidConfiguration { .. }));
    assert!(error.to_string().contains("schema version"));
}

#[test]
fn ivp_continuation_rejects_non_monotone_values_when_requested() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

continuation
parameter: rate
values: 1.0, 0.5, 2.0
monotonic: increasing
"#;
    let error = parse_ivp_task_from_str(input).expect_err("non-monotone values must be rejected");
    assert!(error.to_string().contains("not monotonic"));
}

#[test]
fn ivp_symbol_diagnostics_retain_source_position() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
unknowns: y
rhs: -y + misspelled_gain

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0
"#;
    let error = parse_ivp_task_from_str(input).expect_err("undeclared symbol must fail");
    match error {
        IvpTaskError::SymbolDiagnostic {
            token,
            line: Some(line),
            column: Some(column),
            ..
        } => {
            assert_eq!(token, "misspelled_gain");
            assert!(line > 1);
            assert!(column > 1);
        }
        other => panic!("expected positioned symbol diagnostic, got {other:?}"),
    }
}

#[test]
fn document_parser_rejects_alias_collisions() {
    let mut parser = DocumentParser::new("task\nsolver: IVP".to_string());
    let headers = HashMap::from([
        ("task".to_string(), vec!["task".to_string()]),
        ("settings".to_string(), vec!["task".to_string()]),
    ]);
    let error = parser
        .try_with_pseudonims(Some(headers), None)
        .expect_err("one alias cannot denote two sections");
    assert!(error.contains("pseudonym collision"));
}

#[test]
fn typed_parser_errors_preserve_collision_categories() {
    let mut parser = DocumentParser::new("task\nsolver: IVP".to_string());
    let headers = HashMap::from([
        ("task".to_string(), vec!["task".to_string()]),
        ("settings".to_string(), vec!["task".to_string()]),
    ]);
    let error = parser
        .try_with_pseudonims_typed(Some(headers), None)
        .expect_err("alias collision must be typed");
    assert_eq!(error.kind, ParseErrorKind::AliasCollision);
    assert!(error.to_string().contains("pseudonym collision"));

    let mut parser = DocumentParser::new("Task\nsolver: IVP\ntask\nmethod: BDF".to_string());
    parser
        .parse_document_typed()
        .expect("mixed-case sections parse first");
    let error = parser
        .try_keys_to_lower_case_typed(None)
        .expect_err("normalization collision must be typed");
    assert_eq!(error.kind, ParseErrorKind::CaseNormalizationCollision);
    assert!(error.line.is_some());
    assert!(error.column.is_some());
}

#[test]
fn ivp_adapter_keeps_syntax_error_category() {
    let error = parse_ivp_task_from_str("task\nsolver IVP")
        .expect_err("missing key/value separator must fail");
    match error {
        IvpTaskError::Document(error) => assert_eq!(error.kind, ParseErrorKind::InvalidSection),
        other => panic!("expected typed document error, got {other:?}"),
    }
}

#[test]
fn ivp_adapter_preserves_native_error_category_and_source() {
    let error = IvpTaskError::Native(IvpNativeSolverError::Universal(
        UniversalOdeError::UnsupportedGeneratedBackendForMethod {
            method: "BDF".to_string(),
        },
    ));

    assert!(
        error
            .to_string()
            .contains("generated/AOT backend selection")
    );
    assert!(std::error::Error::source(&error).is_some());
    assert!(matches!(
        error,
        IvpTaskError::Native(IvpNativeSolverError::Universal(
            UniversalOdeError::UnsupportedGeneratedBackendForMethod { .. }
        ))
    ));
}

#[test]
fn document_parser_rejects_field_alias_collisions() {
    let mut parser = DocumentParser::new("task\nsolver: IVP".to_string());
    let fields = HashMap::from([(
        "method".to_string(),
        vec!["solver".to_string(), "method".to_string()],
    )]);
    parser
        .try_with_pseudonims(None, Some(fields))
        .expect("aliases themselves are valid");
    let document = HashMap::from([(
        "task".to_string(),
        HashMap::from([
            (
                "solver".to_string(),
                Some(vec![Value::String("IVP".into())]),
            ),
            (
                "method".to_string(),
                Some(vec![Value::String("BDF".into())]),
            ),
        ]),
    )]);
    let error = parser
        .try_to_real_names(Some(document))
        .expect_err("two fields must not collapse into one");
    assert!(error.contains("field alias collision"));
}

#[test]
fn document_parser_rejects_case_normalization_collisions() {
    let mut parser = DocumentParser::new("Task\nsolver: IVP\ntask\nmethod: BDF".to_string());
    parser
        .parse_document()
        .expect("mixed-case sections parse first");
    let error = parser
        .try_keys_to_lower_case(None)
        .expect_err("normalization must not discard a section");
    assert!(error.contains("case-normalization collision"));
}

#[test]
fn ivp_duplicate_semantic_declarations_are_rejected_with_source_location() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
parameters: rate, rate
parameter_values: 1.0, 2.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0
"#;

    let error = parse_ivp_task_from_str(input)
        .expect_err("duplicate parameter declarations must be rejected");
    match error {
        IvpTaskError::SymbolDiagnostic {
            message,
            token,
            line,
            column,
        } => {
            assert!(message.contains("duplicate parameter name"));
            assert_eq!(token, "rate");
            assert!(line.is_some());
            assert!(column.is_some());
        }
        other => panic!("expected a located semantic diagnostic, got {other:?}"),
    }
}

#[test]
fn ivp_control_keys_are_case_insensitive_but_symbol_names_keep_case() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: T
parameters: K
parameter_values: 2.0
Y: -K*Y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
RTOL: 1e-5
ATOL: 1e-7
MAX_STEP: 0.01
"#;
    let spec = parse_ivp_task_from_str(input).expect("mixed control and symbol case is valid");
    assert_eq!(spec.equations.arg, "T");
    assert_eq!(spec.equations.unknowns, vec!["Y"]);
    assert_eq!(spec.equations.parameter_names, vec!["K"]);
    assert_eq!(spec.solver_options.rtol, Some(1e-5));
    assert_eq!(spec.solver_options.atol, Some(1e-7));
}

#[test]
fn ivp_task_parser_supports_file_roundtrip() {
    let dir = tempdir().expect("temp dir should be created");
    let path = dir.path().join("ivp_task.txt");
    fs::write(
        &path,
        r#"
task
solver: IVP
method: RK45

equations
arg: t
unknowns: y
rhs: -y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
step_size: 1e-3
        "#,
    )
    .expect("test task file should be written");

    let spec = parse_ivp_task_from_file(Some(path)).expect("IVP file task should parse");
    assert_eq!(
        spec.solver.method,
        IvpMethodSpec::NonStiff("RK45".to_string())
    );
    assert_eq!(spec.equations.unknowns, vec!["y".to_string()]);
    assert_eq!(spec.initial_conditions.y0, vec![1.0]);
}

#[test]
fn ivp_task_parser_supports_pair_style_equations() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
parameters: a
parameter_values: 2.0
y: -a*y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
step_size: 1e-3
"#;

    let spec = parse_ivp_task_from_str(input).expect("pair-style IVP task should parse");
    assert_eq!(spec.equations.unknowns, vec!["y".to_string()]);
    assert_eq!(spec.equations.parameter_values["a"], 2.0);
    assert_eq!(spec.initial_conditions.y0, vec![1.0]);
    assert_eq!(
        spec.solver.method,
        IvpMethodSpec::NonStiff("RK45".to_string())
    );
}

#[test]
fn ivp_task_parser_preserves_readable_parameter_section_symbol_case() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
unknowns: T
rhs: -R*T

parameters
R: 2.0

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0
"#;

    let spec = parse_ivp_task_from_str(input)
        .expect("IVP task with a readable parameter section should parse");

    assert_eq!(spec.equations.parameter_names, vec!["R"]);
    assert_eq!(spec.equations.parameter_values["R"], 2.0);
    let rhs = spec.equations.rhs[0].lambdify_borrowed_thread_safe(&["t", "T"]);
    assert!((rhs(&[0.0, 3.0]) + 6.0).abs() < 1e-12);
}

#[test]
fn ivp_task_parser_supports_where_symbolic_substitutions() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
y: heat - y

where
arr: 2.0*t
heat: arr + 1.0

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
step_size: 1e-3
"#;

    let spec = parse_ivp_task_from_str(input).expect("IVP with where substitutions should parse");
    let expr = spec.equations.rhs[0].clone();
    let f = expr.lambdify_borrowed_thread_safe(&["t", "y"]);
    let value = f(&[0.5, 1.0]);
    assert!((value - 1.0).abs() < 1e-12);
}

#[test]
fn ivp_task_parser_resolves_multilevel_where_with_numeric_parameters() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
parameters: gain
parameter_values: 3.0
y: source - y

where
base: gain * t
shifted: base + 1.0
source: 2.0 * shifted

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
step_size: 1e-3
"#;

    let spec = parse_ivp_task_from_str(input)
        .expect("IVP parser should resolve a multilevel symbolic definition chain");
    let rhs = spec.equations.rhs[0].lambdify_borrowed_thread_safe(&["t", "y"]);

    // source = 2 * (gain * t + 1), so source - y = 4 at t=0.5, y=1.
    assert!((rhs(&[0.5, 1.0]) - 4.0).abs() < 1e-12);
}

#[test]
fn ivp_task_parser_reports_bad_where_expression() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
y: heat - y

where
heat: sin(

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
step_size: 1e-3
"#;

    let err = parse_ivp_task_from_str(input)
        .expect_err("bad where expression should be reported as an IVP parser error");
    let message = err.to_string();
    assert!(message.contains("where/substitute"));
    assert!(message.contains("failed to parse symbolic expression"));
}

#[test]
fn ivp_task_runner_solves_simple_decay() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
unknowns: y
rhs: -y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
step_size: 1e-3
"#;

    let result = run_ivp_task_from_str(input).expect("simple IVP task should solve");
    assert_eq!(result.status.as_deref(), Some("finished"));
    let y = result.y_result.expect("solver should produce y_result");
    let final_y = y[(y.nrows() - 1, 0)];
    let expected = (-0.2_f64).exp();
    assert!((final_y - expected).abs() < 1e-2);
}

#[test]
fn ivp_task_runner_can_save_csv() {
    let dir = tempdir().expect("tempdir should be created");
    let csv_path = dir.path().join("ivp_task_output.csv");
    let input = format!(
        r#"
task
solver: IVP
method: RK45

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.05
y0: 1.0

solver_options
step_size: 1e-3

postprocessing
save_csv: true
csv_path: {}
"#,
        csv_path.display()
    );

    let result = run_ivp_task_from_str(&input).expect("IVP task should solve and save CSV");
    assert_eq!(result.status.as_deref(), Some("finished"));
    let contents =
        std::fs::read_to_string(&csv_path).expect("CSV file should be readable after solve");
    assert!(contents.contains("t,y"));
}

#[test]
fn ivp_task_runner_can_execute_modern_postprocessing_plan() {
    let dir = tempdir().expect("tempdir should be created");
    let txt_path = dir.path().join("ivp_task_output.txt");
    let report_path = dir.path().join("ivp_task_report.md");
    let input = format!(
        r#"
task
solver: IVP
method: RK45

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.05
y0: 1.0

solver_options
step_size: 1e-3

postprocessing
save_txt: true
txt_path: {}
write_report: true
report_path: {}
"#,
        txt_path.display(),
        report_path.display()
    );

    let result = run_ivp_task_from_str(&input).expect("IVP task should solve and postprocess");
    assert_eq!(result.status.as_deref(), Some("finished"));
    assert!(txt_path.exists());
    let report = std::fs::read_to_string(&report_path)
        .expect("report should be readable after postprocessing");
    assert!(report.contains("Solver Result Report"));
    assert!(report.contains("axis: t"));
}

#[test]
fn ivp_task_runner_supports_backward_euler() {
    let input = r#"
task
solver: IVP
method: BackwardEuler

equations
arg: t
y: -10.0*y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
step_size: 1e-3
tolerance: 1e-8
max_iterations: 100
"#;

    let result = run_ivp_task_from_str(input).expect("Backward Euler IVP task should solve");
    assert_eq!(result.status.as_deref(), Some("finished"));
    assert!(result.y_result.is_some());
}

#[test]
fn ivp_task_runner_supports_bdf() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
y: -20.0*y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
first_step: Some(1e-3)
rtol: 1e-6
atol: 1e-8
max_step: 0.05
"#;

    let result = run_ivp_task_from_str(input).expect("BDF IVP task should solve");
    assert_eq!(result.status.as_deref(), Some("finished"));
    assert!(result.y_result.is_some());
}

#[test]
fn ivp_task_runner_supports_radau5() {
    let input = r#"
task
solver: IVP
method: Radau5

equations
arg: t
y: -15.0*y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
first_step: Some(1e-3)
rtol: 1e-6
atol: 1e-8
max_step: 0.05
"#;

    let result = run_ivp_task_from_str(input).expect("Radau5 IVP task should solve");
    assert_eq!(result.status.as_deref(), Some("finished"));
    assert!(result.y_result.is_some());
}

#[test]
fn ivp_task_parser_rejects_unsupported_radau3_route() {
    let input = r#"
task
solver: IVP
method: Radau3

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0
"#;

    match parse_ivp_task_from_str(input) {
        Err(IvpTaskError::UnknownMethod(method)) => assert_eq!(method, "radau3"),
        other => panic!("Radau3 must be rejected as an unknown method: {other:?}"),
    }
}

#[test]
fn ivp_task_parser_exposes_only_implemented_nonstiff_methods() {
    for method in ["RK45", "DOPRI", "Dormand-Prince", "AB4"] {
        let input = format!(
            "task\nsolver: IVP\nmethod: {method}\n\nequations\narg: t\ny: -y\n\ninitial_conditions\nt0: 0\nt_end: 1\ny0: 1\n"
        );
        assert!(
            parse_ivp_task_from_str(&input).is_ok(),
            "implemented non-stiff method {method} should parse"
        );
    }

    for method in ["RK4", "Euler"] {
        let input = format!(
            "task\nsolver: IVP\nmethod: {method}\n\nequations\narg: t\ny: -y\n\ninitial_conditions\nt0: 0\nt_end: 1\ny0: 1\n"
        );
        assert!(
            matches!(
                parse_ivp_task_from_str(&input),
                Err(IvpTaskError::UnknownMethod(_))
            ),
            "unimplemented method {method} must fail as an unknown method"
        );
    }
}

#[test]
fn ivp_task_parser_keeps_lsode_and_lsoda_aliases_distinct() {
    for (method, expected) in [
        ("LSODE", IvpMethodSpec::Lsode),
        ("LSODA", IvpMethodSpec::Lsoda),
        ("LSODE2", IvpMethodSpec::Lsode2),
    ] {
        let input = format!("task\nsolver: IVP\nmethod: {method}\n");
        let document = parse_document_for_ivp(&input);
        let settings = parse_ivp_solver_settings_from_document(&document)
            .expect("LSODE family method should parse");
        assert_eq!(settings.solver.method, expected);
    }
}

#[test]
fn ivp_task_parser_rejects_an_option_that_native_bdf_cannot_honor() {
    let input = "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\nstep_size: 1e-3\n";
    let document = parse_document_for_ivp(input);
    let error = parse_ivp_solver_settings_from_document(&document)
        .expect_err("BDF must not silently ignore step_size");
    assert!(matches!(
        error,
        IvpTaskError::UnsupportedOption { method, option }
            if method == "BDF" && option == "step_size"
    ));
}

#[test]
fn ivp_task_parser_exposes_detailed_bdf_telemetry_mode() {
    let input = "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\ntelemetry: detailed\n";
    let document = parse_document_for_ivp(input);
    let settings = parse_ivp_solver_settings_from_document(&document)
        .expect("detailed telemetry mode should parse");
    assert_eq!(
        settings.solver_options.telemetry,
        Some(IvpTelemetryModeSpec::Detailed)
    );
}

#[test]
fn ivp_task_runner_executes_prepared_bdf_continuation() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
parameters: rate
parameter_values: 1.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
rtol: 1e-5
atol: 1e-7
max_step: 0.02

continuation
parameter: rate
values: 0.5, 1.0, 2.0
mode: prepared
restart_each: false
"#;

    let result = run_ivp_task_from_str(input).expect("prepared continuation should solve");
    let continuation = result
        .continuation
        .expect("run result should retain continuation segments");
    assert_eq!(continuation.segments.len(), 3);
    assert_eq!(continuation.fresh_preparations, 1);
    assert_eq!(continuation.prepared_reuses, 2);
    assert_eq!(continuation.parameter, "rate");
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status.as_deref() == Some("finished"))
    );
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| matches!(segment.trajectory, Some(IvpTrajectory::Grid { .. })))
    );
}

#[test]
fn ivp_prepared_continuation_long_series_has_explicit_bounded_result_storage() {
    let values = (0..64)
        .map(|index| format!("{:.3}", 0.5 + index as f64 * 0.025))
        .collect::<Vec<_>>()
        .join(", ");
    let input = format!(
        r#"
task
solver: IVP
method: BDF

equations
arg: t
parameters: rate
parameter_values: 1.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.02
y0: 1.0

solver_options
rtol: 1e-5
atol: 1e-7
max_step: 0.01

continuation
parameter: rate
values: {values}
mode: prepared
restart_each: false
"#
    );

    let first = run_ivp_task_from_str(&input).expect("long prepared series should solve");
    let first_series = first
        .continuation
        .expect("continuation result should be present");
    assert_eq!(first_series.segments.len(), 64);
    assert_eq!(first_series.segments.capacity(), 64);
    assert!(
        first_series
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );

    let second = run_ivp_task_from_str(&input).expect("repeat long series should solve");
    let second_series = second
        .continuation
        .expect("repeat result should be present");
    assert_eq!(second_series.segments.len(), first_series.segments.len());
    assert_eq!(
        second_series.segments.capacity(),
        first_series.segments.capacity()
    );
}

#[test]
fn ivp_prepared_continuation_reports_typed_mid_series_failure() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
parameters: dummy
parameter_values: 1.0
y: -y

initial_conditions
t0: 0.0
t_end: 0.01
y0: 1.0

solver_options
max_step: 0.005

continuation
parameter: dummy
values: 1.0, 2.0, 3.0
mode: prepared
restart_policy: restart_with_state
y0_values: [1.0], [1.0, 2.0], [1.0]
t0_values: 0.0, 0.0, 0.0
t_end_values: 0.01, 0.01, 0.01
"#;

    let error = run_ivp_task_from_str(input)
        .expect_err("a malformed middle segment must stop with a typed error");
    assert!(matches!(error.category(), "configuration" | "solver"));
    assert!(!error.to_string().is_empty());
}

#[test]
fn ivp_be_and_lsode_restart_contract_is_explicit_for_new_state() {
    let input = r#"
task
solver: IVP
method: BackwardEuler

equations
arg: t
parameters: rate
parameter_values: 1.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.02
y0: 1.0

solver_options
step_size: 0.01
tolerance: 1e-6
max_iterations: 20

continuation
parameter: rate
values: 1.0, 2.0
mode: prepared
restart_policy: restart_with_state
y0_values: [1.0], [2.0]
t0_values: 0.0, 0.0
t_end_values: 0.02, 0.02
"#;
    let result = run_ivp_task_from_str(input).expect("BE prepared restart should execute");
    let continuation = result
        .continuation
        .expect("BE restart should return continuation segments");
    assert_eq!(continuation.segments.len(), 2);
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );

    let lsode = input
        .replace("BackwardEuler", "LSODE2")
        .replace("step_size: 0.01\n", "max_step: 0.01\n")
        .replace("tolerance: 1e-6\n", "rtol: 1e-6\n")
        .replace("max_iterations: 20\n", "");
    let result = run_ivp_task_from_str(&lsode).expect("LSODE2 prepared restart should execute");
    let continuation = result
        .continuation
        .expect("LSODE2 restart should return continuation segments");
    assert_eq!(continuation.segments.len(), 2);
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );
}

#[test]
fn ivp_task_runner_executes_backward_euler_continuation() {
    let input = r#"
task
solver: IVP
method: BackwardEuler

equations
arg: t
parameters: rate
parameter_values: 2.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.05
y0: 1.0

solver_options
step_size: 1e-3
tolerance: 1e-8
max_iterations: 100

continuation
parameter: rate
values: 1.0, 2.0, 3.0
mode: warm
restart_each: false
"#;

    let result = run_ivp_task_from_str(input).expect("BE continuation should solve");
    let continuation = result
        .continuation
        .expect("continuation result should be typed");
    assert_eq!(continuation.segments.len(), 3);
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );
}

#[test]
fn ivp_task_runner_executes_radau5_continuation() {
    let input = r#"
task
solver: IVP
method: Radau5

equations
arg: t
parameters: rate
parameter_values: 2.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.05
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.02

continuation
parameter: rate
values: 1.0, 2.0, 3.0
mode: prepared
restart_each: false
"#;

    let result = run_ivp_task_from_str(input).expect("Radau continuation should solve");
    let continuation = result
        .continuation
        .expect("continuation result should be typed");
    assert_eq!(continuation.segments.len(), 3);
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| matches!(segment.trajectory, Some(IvpTrajectory::Radau(_))))
    );
}

#[test]
fn ivp_task_runner_executes_lsode2_restart_continuation() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
parameters: rate
parameter_values: 2.0
y: -rate*y

initial_conditions
t0: 0.0
t_end: 0.05
y0: 1.0

solver_options
max_step: 0.02

continuation
parameter: rate
values: 1.0, 2.0, 3.0
mode: prepared
restart_each: true
"#;

    let result = run_ivp_task_from_str(input).expect("LSODE2 continuation should solve");
    let continuation = result
        .continuation
        .expect("continuation result should be typed");
    assert_eq!(continuation.segments.len(), 3);
    assert!(
        continuation
            .segments
            .iter()
            .all(|segment| segment.status_code == Some(IvpRunStatus::Finished))
    );
}

#[test]
fn ivp_task_parser_rejects_non_finite_configuration_before_build() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
y: -y

initial_conditions
t0: NaN
t_end: 1.0
y0: 1.0
"#;

    let error = parse_ivp_task_from_str(input).expect_err("NaN t0 must be rejected early");
    assert!(matches!(
        error,
        IvpTaskError::InvalidConfiguration { field, .. }
            if field == "initial_conditions.t0"
    ));
}

#[test]
fn ivp_task_parser_rejects_zero_iteration_limit_before_build() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
max_iterations: 0
"#;

    let error = parse_ivp_task_from_str(input).expect_err("zero max_iterations must fail");
    assert!(matches!(
        error,
        IvpTaskError::InvalidConfiguration { field, .. }
            if field == "solver_options.max_iterations"
    ));
}

#[test]
fn ivp_task_runner_preserves_bdf_exhaustion_error() {
    let input = r#"
task
solver: IVP
method: BDF

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
max_iterations: 1
max_step: 1e-3
"#;

    let error = run_ivp_task_from_str(input).expect_err("one BDF step budget must be exhausted");
    assert!(matches!(
        error,
        IvpTaskError::Native(IvpNativeSolverError::Bdf(
            BdfSolveError::MaxStepsExceeded { .. }
        ))
    ));
}

#[test]
fn ivp_task_file_errors_preserve_io_source() {
    let path = tempdir()
        .expect("tempdir should be created")
        .path()
        .join("missing_ivp_task.txt");
    let error = parse_ivp_task_from_file(Some(path)).expect_err("missing task must fail");
    assert!(matches!(error, IvpTaskError::Io { .. }));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn reference_task_documents_parse_as_a_complete_matrix() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("task_docs")
        .join("reference");
    fn collect_reference_documents(
        directory: &std::path::Path,
        paths: &mut Vec<std::path::PathBuf>,
    ) {
        for entry in fs::read_dir(directory).expect("reference task directory should exist") {
            let path = entry
                .expect("reference directory entry should be readable")
                .path();
            if path.is_dir() {
                collect_reference_documents(&path, paths);
            } else if path.extension().is_some_and(|extension| extension == "txt") {
                paths.push(path);
            }
        }
    }

    let mut paths = Vec::new();
    collect_reference_documents(&root, &mut paths);
    paths.sort();
    assert!(!paths.is_empty(), "reference task matrix must not be empty");
    for path in paths {
        let source = fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!("reference document {} unreadable: {error}", path.display())
        });
        let declared_solver = source
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.trim().eq_ignore_ascii_case("solver"))
            .map(|(_, value)| value.trim().to_ascii_lowercase())
            .unwrap_or_default();
        match parse_task_spec_from_file(path.clone()) {
            Ok(spec) => assert!(matches!(
                spec,
                ParsedTaskSpec::Ivp(_) | ParsedTaskSpec::Bvp(_)
            )),
            Err(TaskRunnerError::UnsupportedSolver { value })
                if declared_solver == "bvp_sci" && value == declared_solver => {}
            Err(error) => panic!("reference document {} failed: {error}", path.display()),
        }
    }
}

#[test]
fn ivp_task_parser_supports_lsode2_method_and_options() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -2.0*y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_assembly: AtomView
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: sparse
lsode2_linear_solver_policy: faer_sparse_lu
lsode2_native_execution: faithful_bdf_solve
lsode2_stop_variable: y
lsode2_stop_comparator: le
lsode2_stop_target: 0.5
"#;

    let spec = parse_ivp_task_from_str(input).expect("LSODE2 document should parse");
    assert_eq!(spec.solver.method, IvpMethodSpec::Lsode2);
    let lsode2 = spec
        .solver_options
        .lsode2
        .as_ref()
        .expect("LSODE2 options should be present");
    assert_eq!(
        lsode2.symbolic_assembly,
        Some(Lsode2SymbolicAssemblyBackend::AtomView)
    );
    assert_eq!(
        lsode2.linear_system_structure,
        Some(Lsode2LinearSystemStructure::Sparse)
    );
    assert_eq!(lsode2.stop_conditions.len(), 1);
    assert_eq!(lsode2.stop_conditions[0].variable, "y");
    assert_eq!(
        lsode2.stop_conditions[0].comparator,
        crate::numerical::LSODE2::Lsode2StopComparator::LessEqual
    );

    let config = build_lsode2_problem_config_from_spec(&spec)
        .expect("parsed LSODE2 stop condition should reach the native config");
    assert_eq!(config.stop_conditions.len(), 1);
    assert_eq!(config.stop_conditions[0].variable, "y");
    assert_eq!(config.stop_conditions[0].target, 0.5);

    let invalid_assembly = input.replace(
        "lsode2_symbolic_assembly: AtomView",
        "lsode2_symbolic_assembly: Lambdify",
    );
    let error = parse_ivp_task_from_str(&invalid_assembly)
        .expect_err("execution route must not be accepted as symbolic assembly");
    assert!(matches!(
        error,
        IvpTaskError::InvalidField { .. } | IvpTaskError::SymbolDiagnostic { .. }
    ));
    assert!(error.to_string().contains("symbolic assembly"));

    let invalid_execution = input.replace(
        "lsode2_symbolic_execution: LambdifyExpr",
        "lsode2_symbolic_execution: ExprLegacy",
    );
    let error = parse_ivp_task_from_str(&invalid_execution)
        .expect_err("symbolic assembly must not be accepted as execution route");
    assert!(matches!(
        error,
        IvpTaskError::InvalidField { .. } | IvpTaskError::SymbolDiagnostic { .. }
    ));
    assert!(error.to_string().contains("symbolic execution"));
}

#[test]
fn ivp_task_parser_rejects_partial_lsode2_stop_condition() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
lsode2_stop_target: 0.1
"#;

    let error = parse_ivp_task_from_str(input)
        .expect_err("a stop target without its state variable must be rejected");
    assert!(matches!(error, IvpTaskError::MissingField { .. }));
    assert!(error.to_string().contains("lsode2_stop_variable"));
}

#[test]
fn ivp_task_parser_maps_lsode2_method_family_to_controller_config() {
    use crate::numerical::LSODE2::Lsode2ControllerMode;

    let cases = [
        ("LSODA", "auto", Lsode2ControllerMode::AutomaticAdamsBdf),
        ("LSODE", "adams", Lsode2ControllerMode::AdamsOnly),
        ("LSODE", "bdf", Lsode2ControllerMode::BdfOnly),
    ];

    for (method, family, expected_mode) in cases {
        let input = format!(
            r#"
task
solver: IVP
method: {method}

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_method_family: {family}
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: sparse
lsode2_linear_solver_policy: auto
"#
        );
        let spec =
            parse_ivp_task_from_str(&input).expect("LSODE2 controller document should parse");
        let config = build_lsode2_problem_config_from_spec(&spec)
            .expect("LSODE2 controller document should build problem config");
        assert_eq!(
            config.controller.mode, expected_mode,
            "{method}/{family} should map to the expected controller mode"
        );
    }
}

#[test]
fn ivp_task_parser_builds_lsode2_banded_auto_resolved_plan() {
    use crate::numerical::LSODE2::{
        Lsode2ControllerMode, Lsode2LinearSolverBackend, Lsode2LinearSolverChoice,
    };

    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -2.0*y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_method_family: bdf
lsode2_symbolic_assembly: AtomView
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: banded
lsode2_linear_solver_policy: auto
lsode2_native_execution: faithful_bdf_solve
"#;

    let spec = parse_ivp_task_from_str(input).expect("LSODE2 banded document should parse");
    let config = build_lsode2_problem_config_from_spec(&spec)
        .expect("LSODE2 banded document should build problem config");
    let resolved = config.resolve_plan();

    assert_eq!(config.controller.mode, Lsode2ControllerMode::BdfOnly);
    assert_eq!(
        config.residual_jacobian_source,
        Lsode2ResidualJacobianSource::Symbolic {
            assembly: Lsode2SymbolicAssemblyBackend::AtomView,
            execution: Lsode2SymbolicExecutionMode::LambdifyExpr,
        }
    );
    assert_eq!(resolved.structure, Lsode2LinearSystemStructure::BandedAuto);
    assert_eq!(
        resolved.linear_solver,
        Lsode2LinearSolverChoice::LapackFaithfulBandedLu
    );
    assert_eq!(
        resolved.linear_solver_reason,
        "auto_from_linear_structure_banded"
    );
    assert_eq!(
        config.backend.linear_solver_backend,
        Lsode2LinearSolverBackend::BandedFaithful
    );
    assert_eq!(
        config.backend.jacobian_backend,
        Lsode2JacobianBackend::SymbolicGenerated
    );
}

#[test]
fn ivp_task_parser_keeps_lsode2_forced_policy_visible_in_resolved_plan() {
    use crate::numerical::LSODE2::{Lsode2LinearSolverBackend, Lsode2LinearSolverChoice};

    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -2.0*y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: sparse
lsode2_linear_solver_policy: lapack_faithful_banded_lu
"#;

    let spec = parse_ivp_task_from_str(input).expect("LSODE2 forced-policy document should parse");
    let config = build_lsode2_problem_config_from_spec(&spec)
        .expect("LSODE2 forced-policy document should build problem config");
    let resolved = config.resolve_plan();

    assert_eq!(resolved.structure, Lsode2LinearSystemStructure::Sparse);
    assert_eq!(
        resolved.linear_solver,
        Lsode2LinearSolverChoice::LapackFaithfulBandedLu
    );
    assert_eq!(
        resolved.linear_solver_reason,
        "forced_by_linear_solver_policy"
    );
    assert_eq!(
        config.backend.linear_solver_backend,
        Lsode2LinearSolverBackend::BandedFaithful
    );
}

#[test]
fn ivp_task_parser_builds_lsode2_aot_toolchain_backend_contract() {
    use crate::symbolic::codegen::codegen_aot_driver::AotCodegenBackend;
    use crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile;
    use crate::symbolic::symbolic_ivp_generated::SymbolicIvpAotBuildPolicy;

    let output_dir = PathBuf::from("target/lsode2-task-parser-aot-contract");
    let input = format!(
        r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -2.0*y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_assembly: AtomView
lsode2_symbolic_execution: AOT
lsode2_aot_toolchain: zig
lsode2_aot_profile: debug
lsode2_aot_output_dir: {}
lsode2_linear_structure: sparse
lsode2_linear_solver_policy: auto
"#,
        output_dir.display()
    );

    let spec = parse_ivp_task_from_str(&input).expect("LSODE2 AOT document should parse");
    let config = build_lsode2_problem_config_from_spec(&spec)
        .expect("LSODE2 AOT document should build problem config");
    let resolved = config.resolve_plan();

    assert_eq!(
        resolved.source,
        Lsode2ResidualJacobianSource::Symbolic {
            assembly: Lsode2SymbolicAssemblyBackend::AtomView,
            execution: Lsode2SymbolicExecutionMode::Aot {
                toolchain: Lsode2AotToolchain::Zig,
                profile: Lsode2AotProfile::Debug,
            },
        }
    );
    assert_eq!(
        resolved.linear_solver,
        Lsode2LinearSolverChoice::FaerSparseLu
    );
    assert_eq!(
        config.backend.generated_backend.aot_codegen_backend,
        AotCodegenBackend::Zig
    );
    assert_eq!(config.backend.generated_backend.aot_c_compiler, None);
    assert_eq!(
        config.backend.generated_backend.output_parent_dir,
        Some(output_dir)
    );
    assert_eq!(
        config.backend.generated_backend.build_policy,
        SymbolicIvpAotBuildPolicy::BuildIfMissing {
            profile: AotBuildProfile::Debug,
        }
    );
}

#[test]
fn ivp_task_runner_supports_lsode2_lambdify_path() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: dense
lsode2_linear_solver_policy: auto
"#;

    let result = run_ivp_task_from_str(input).expect("LSODE2 task should solve");
    assert!(result.status.is_some());
    assert!(result.y_result.is_some());
}

#[test]
fn ivp_task_runner_executes_lsode2_modern_postprocessing_plan() {
    let dir = tempfile::tempdir().expect("tempdir should be created");
    let csv_path = dir.path().join("lsode2_task_solution.csv");
    let report_path = dir.path().join("lsode2_task_report.md");
    let input = format!(
        r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: dense
lsode2_linear_solver_policy: auto

postprocessing
save_csv: true
csv_path: {}
write_report: true
report_path: {}
"#,
        csv_path.display(),
        report_path.display()
    );

    let result = run_ivp_task_from_str(&input).expect("LSODE2 task should solve");
    let t = result
        .t_result
        .as_ref()
        .expect("LSODE2 task should return a time mesh");
    let y = result
        .y_result
        .as_ref()
        .expect("LSODE2 task should return a solution matrix");
    assert_eq!(t.len(), y.nrows());
    assert_eq!(y.ncols(), 1);
    assert!(csv_path.exists());
    assert!(report_path.exists());

    let csv = std::fs::read_to_string(&csv_path).expect("CSV should be readable");
    assert!(csv.contains("t,y"));
    let report = std::fs::read_to_string(&report_path).expect("report should be readable");
    assert!(report.contains("Solver Result Report"));
    assert!(report.contains("axis: t"));
}

#[test]
fn ivp_task_parser_can_split_problem_and_solver_settings() {
    let input = r#"
task
solver: IVP
method: RK45

equations
arg: t
parameters: a
parameter_values: 2.0
y: -a*y

initial_conditions
t0: 0.0
t_end: 1.0
y0: 1.0

solver_options
step_size: 1e-3
parallel: false
"#;

    let document = parse_document_for_ivp(input);
    let problem = parse_ivp_problem_from_document(&document)
        .expect("problem subset should parse independently");
    let settings = parse_ivp_solver_settings_from_document(&document)
        .expect("solver settings subset should parse independently");

    assert_eq!(problem.equations.unknowns, vec!["y".to_string()]);
    assert_eq!(problem.equations.parameter_values["a"], 2.0);
    assert_eq!(
        settings.solver.method,
        IvpMethodSpec::NonStiff("RK45".to_string())
    );

    let solver = build_ivp_solver_from_problem_and_settings(&problem, &settings)
        .expect("split IVP mode should build a solver");
    let _ = solver;
}

#[test]
fn ivp_task_parser_reads_solver_settings_without_problem_sections() {
    let input = r#"
task
solver: IVP
method: LSODE2

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: dense
lsode2_linear_solver_policy: auto
"#;

    let document = parse_document_for_ivp(input);
    let settings = parse_ivp_solver_settings_from_document(&document)
        .expect("settings-only document should parse");

    assert_eq!(settings.solver.method, IvpMethodSpec::Lsode2);
    assert!(settings.solver_options.lsode2.is_some());
}

#[test]
fn hybrid_stiff_settings_prepare_external_problem_and_serialize_only_solver_fragment() {
    use crate::command_interpreter::task_parser_ivp_hybrid::{
        parse_hybrid_stiff_settings_from_document, serialize_hybrid_solver_fragment,
    };
    use crate::numerical::StiffAPI::{PreparedStiffSolver, StiffSolverKind, StiffSolverRequest};

    let input = r#"
task
solver: IVP
method: BDF

chemistry
mechanism: external-to-RST
species_count: 7

solver_options
symbolic_frontend: AtomView
symbolic_execution: Lambdify
matrix_layout: dense
telemetry: timings
logging: info
"#;
    let document = parse_document_for_ivp(input);
    let settings = parse_hybrid_stiff_settings_from_document(&document)
        .expect("hybrid parser should need no equations or initial conditions");
    assert_eq!(settings.solver_kind(), StiffSolverKind::Bdf);

    let options = crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
        vec![crate::symbolic::symbolic_engine::Expr::parse_expression(
            "-y",
        )],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-6,
        1e-8,
        None,
        false,
        None,
    );
    let prepared = settings
        .prepare(StiffSolverRequest::Bdf { options })
        .expect("hybrid settings should configure the caller-built request");
    match prepared {
        PreparedStiffSolver::Bdf(solver) => {
            assert_eq!(
                solver.symbolic_assembly_backend(),
                IvpSymbolicAssemblyBackend::AtomView
            );
            assert_eq!(solver.telemetry_mode(), BdfTelemetryMode::Timings);
            assert_eq!(
                solver.logging_level(),
                crate::numerical::logging::SolverLogLevel::Info
            );
        }
        _ => panic!("hybrid settings must retain the selected BDF route"),
    }

    let fragment = serialize_hybrid_solver_fragment(&document)
        .expect("solver fragment should serialize independently");
    assert!(fragment.contains("method: BDF"));
    assert!(fragment.contains("symbolic_frontend: AtomView"));
    assert!(fragment.contains("telemetry: timings"));
    assert!(fragment.contains("logging: info"));
    assert!(!fragment.contains("chemistry"));
    assert!(
        document.contains_key("chemistry"),
        "input map must remain untouched"
    );
    let reparsed = parse_document_for_ivp(&fragment);
    let roundtrip = parse_hybrid_stiff_settings_from_document(&reparsed)
        .expect("serialized solver fragment should parse again");
    assert_eq!(roundtrip.solver_kind(), StiffSolverKind::Bdf);
}

#[test]
fn hybrid_stiff_settings_json_ignores_nested_client_domain_data() {
    use crate::command_interpreter::task_parser_ivp_hybrid::{
        HybridStiffSettingsJsonError, parse_hybrid_stiff_settings_from_json,
    };
    use crate::numerical::StiffAPI::StiffSolverKind;

    let json = r#"{
        "format_version": 1,
        "task": {"solver": "IVP", "method": "BDF"},
        "solver_options": {
            "symbolic_frontend": "AtomView",
            "matrix_layout": "sparse",
            "telemetry": "counters"
        },
        "combustion_model": {
            "species": [{"name": "A", "enthalpy": [1.0, 2.0]}],
            "kinetics": {"reaction": "client-owned expression"}
        }
    }"#;
    let settings = parse_hybrid_stiff_settings_from_json(json)
        .expect("hybrid parser should inspect settings without parsing model data");
    assert_eq!(settings.solver_kind(), StiffSolverKind::Bdf);

    let missing_version = r#"{"task":{"solver":"IVP","method":"BDF"}}"#;
    assert!(matches!(
        parse_hybrid_stiff_settings_from_json(missing_version),
        Err(HybridStiffSettingsJsonError::Json(
            crate::command_interpreter::task_json::TaskJsonError::MissingFormatVersion
        ))
    ));
}

#[test]
fn hybrid_stiff_settings_reject_non_stiff_family_and_keep_native_overrides_typed() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;

    let nonstiff = parse_document_for_ivp("task\nsolver: IVP\nmethod: RK45\n");
    assert!(matches!(
        parse_hybrid_stiff_settings_from_document(&nonstiff),
        Err(IvpTaskError::UnsupportedOption { .. })
    ));

    let family_specific = parse_document_for_ivp(
        "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\nrtol: 1e-6\natol: 1e-9\nmax_step: 0.02\n",
    );
    let settings = parse_hybrid_stiff_settings_from_document(&family_specific)
        .expect("family-specific values should remain typed native overrides");
    assert!(matches!(
        settings.family,
        crate::command_interpreter::task_parser_ivp_hybrid::HybridStiffFamilySettings::Bdf {
            rtol: Some(1e-6),
            atol: Some(1e-9),
            max_step: Some(0.02),
            ..
        }
    ));
}

#[test]
fn hybrid_stiff_settings_preserve_typed_capability_errors() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;
    use crate::numerical::StiffAPI::{StiffApiError, StiffSolverKind, StiffSolverRequest};
    use crate::symbolic::symbolic_engine::Expr;

    let document = parse_document_for_ivp(
        "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\nmatrix_layout: banded\n",
    );
    let settings = parse_hybrid_stiff_settings_from_document(&document)
        .expect("the adapter should parse a syntactically valid policy");
    let request = StiffSolverRequest::Bdf {
        options: crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1.0),
            0.1,
            0.02,
            1e-7,
            1e-9,
            None,
            false,
            Some(0.01),
        ),
    };
    assert!(matches!(
        settings.prepare(request),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Bdf,
            ..
        })
    ));
}

#[test]
fn hybrid_bdf_forwards_every_telemetry_mode_and_logging_level() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;
    use crate::numerical::SolverTelemetryMode;
    use crate::numerical::StiffAPI::{
        PreparedStiffSolver, StiffFrontend, StiffMatrixLayout, StiffPreset,
    };
    use crate::numerical::logging::SolverLogLevel;
    use crate::symbolic::symbolic_engine::Expr;

    let telemetry_modes = [
        ("off", SolverTelemetryMode::Off),
        ("counters", SolverTelemetryMode::Counters),
        ("timings", SolverTelemetryMode::Timings),
        ("detailed", SolverTelemetryMode::Detailed),
    ];
    let logging_levels = [
        ("off", SolverLogLevel::Off),
        ("error", SolverLogLevel::Error),
        ("warn", SolverLogLevel::Warn),
        ("info", SolverLogLevel::Info),
        ("debug", SolverLogLevel::Debug),
    ];
    for (telemetry_text, telemetry_mode) in telemetry_modes {
        for (logging_text, logging_level) in logging_levels {
            let document = parse_document_for_ivp(&format!(
                "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\nsymbolic_frontend: ExprLegacy\nmatrix_layout: dense\ntelemetry: {telemetry_text}\nlogging: {logging_text}\n"
            ));
            let hybrid = parse_hybrid_stiff_settings_from_document(&document)
                .expect("hybrid telemetry/logging policy should parse")
                .prepare(crate::numerical::StiffAPI::StiffSolverRequest::Bdf {
                    options: crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
                        vec![Expr::parse_expression("-y")],
                        vec!["y".into()],
                        "t".into(),
                        0.0,
                        DVector::from_element(1, 1.0),
                        0.1,
                        0.02,
                        1e-7,
                        1e-9,
                        None,
                        false,
                        Some(0.01),
                    ),
                })
                .expect("hybrid BDF policy should prepare");
            let programmatic = crate::numerical::StiffAPI::StiffSolverRequest::Bdf {
                options: crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
                    vec![Expr::parse_expression("-y")],
                    vec!["y".into()],
                    "t".into(),
                    0.0,
                    DVector::from_element(1, 1.0),
                    0.1,
                    0.02,
                    1e-7,
                    1e-9,
                    None,
                    false,
                    Some(0.01),
                ),
            }
            .prepare(Some(
                &StiffPreset::default()
                    .with_frontend(StiffFrontend::ExprLegacy)
                    .with_matrix_layout(StiffMatrixLayout::Dense)
                    .with_telemetry(telemetry_mode)
                    .with_logging(logging_level),
            ))
            .expect("programmatic BDF policy should prepare");

            assert_eq!(hybrid.telemetry_mode(), telemetry_mode);
            assert_eq!(programmatic.telemetry_mode(), telemetry_mode);
            match (hybrid, programmatic) {
                (PreparedStiffSolver::Bdf(hybrid), PreparedStiffSolver::Bdf(programmatic)) => {
                    assert_eq!(hybrid.logging_level(), logging_level);
                    assert_eq!(programmatic.logging_level(), logging_level);
                }
                _ => panic!("BDF selection must retain the BDF native solver"),
            }
        }
    }
}

#[test]
fn hybrid_all_stiff_families_forward_telemetry_and_logging_matrix() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;
    use crate::numerical::SolverTelemetryMode;
    use crate::numerical::StiffAPI::{
        PreparedStiffSolver, StiffFrontend, StiffMatrixLayout, StiffPreset, StiffSolverKind,
        StiffSolverRequest,
    };
    use crate::numerical::logging::SolverLogLevel;
    use crate::symbolic::symbolic_engine::Expr;

    fn request_for(kind: StiffSolverKind) -> StiffSolverRequest {
        let rhs = vec![Expr::parse_expression("-y")];
        let variables = vec!["y".to_string()];
        let y0 = DVector::from_element(1, 1.0);
        match kind {
            StiffSolverKind::Bdf => StiffSolverRequest::Bdf {
                options: crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
                    rhs,
                    variables,
                    "t".into(),
                    0.0,
                    y0,
                    0.1,
                    0.02,
                    1e-7,
                    1e-9,
                    None,
                    false,
                    Some(0.01),
                ),
            },
            StiffSolverKind::Radau => StiffSolverRequest::Radau {
                problem: crate::numerical::StiffAPI::radau::RadauProblem::new(rhs, variables, "t"),
                config: Default::default(),
                initial_state: vec![1.0],
                parameters: Vec::new(),
            },
            StiffSolverKind::BackwardEuler => StiffSolverRequest::BackwardEuler {
                options: crate::numerical::StiffAPI::backward_euler::BeSolverOptions::new(
                    rhs,
                    variables,
                    "t".into(),
                    1e-8,
                    20,
                    Some(0.01),
                    0.0,
                    0.1,
                    y0,
                ),
                equation_parameters: Vec::new(),
                parameter_values: Vec::new(),
            },
            StiffSolverKind::Lsode2 => StiffSolverRequest::Lsode2 {
                config: crate::numerical::StiffAPI::lsode2::Lsode2ProblemConfig::new(
                    rhs,
                    variables,
                    "t".into(),
                    0.0,
                    y0,
                    0.1,
                    0.02,
                    1e-7,
                    1e-9,
                ),
                logging_level: None,
            },
        }
    }

    fn actual_logging(solver: &PreparedStiffSolver) -> SolverLogLevel {
        match solver {
            PreparedStiffSolver::Bdf(solver) => solver.logging_level(),
            PreparedStiffSolver::Radau(solver) => solver.solver().logging_level(),
            PreparedStiffSolver::BackwardEuler(solver) => solver.logging_level(),
            PreparedStiffSolver::Lsode2(solver) => solver.logging_level(),
        }
    }

    let families = [
        ("BDF", StiffSolverKind::Bdf),
        ("Radau5", StiffSolverKind::Radau),
        ("BackwardEuler", StiffSolverKind::BackwardEuler),
        ("LSODE2", StiffSolverKind::Lsode2),
    ];
    let telemetry_modes = [
        ("off", SolverTelemetryMode::Off),
        ("counters", SolverTelemetryMode::Counters),
        ("timings", SolverTelemetryMode::Timings),
        ("detailed", SolverTelemetryMode::Detailed),
    ];
    let logging_levels = [
        ("off", SolverLogLevel::Off),
        ("error", SolverLogLevel::Error),
        ("warn", SolverLogLevel::Warn),
        ("info", SolverLogLevel::Info),
        ("debug", SolverLogLevel::Debug),
    ];
    for (method, kind) in families {
        for (telemetry_text, telemetry_mode) in telemetry_modes {
            for (logging_text, logging_level) in logging_levels {
                let document = parse_document_for_ivp(&format!(
                    "task\nsolver: IVP\nmethod: {method}\n\nsolver_options\nsymbolic_frontend: ExprLegacy\nmatrix_layout: dense\ntelemetry: {telemetry_text}\nlogging: {logging_text}\n"
                ));
                let hybrid = parse_hybrid_stiff_settings_from_document(&document)
                    .expect("hybrid common policy should parse")
                    .prepare(request_for(kind))
                    .expect("hybrid common policy should prepare");
                let programmatic = request_for(kind)
                    .prepare(Some(
                        &StiffPreset::default()
                            .with_frontend(StiffFrontend::ExprLegacy)
                            .with_matrix_layout(StiffMatrixLayout::Dense)
                            .with_telemetry(telemetry_mode)
                            .with_logging(logging_level),
                    ))
                    .expect("programmatic common policy should prepare");

                assert_eq!(hybrid.kind(), kind, "hybrid route for {method}");
                assert_eq!(hybrid.telemetry_mode(), telemetry_mode, "{method}");
                assert_eq!(programmatic.telemetry_mode(), telemetry_mode, "{method}");
                assert_eq!(actual_logging(&hybrid), logging_level, "hybrid {method}");
                assert_eq!(
                    actual_logging(&programmatic),
                    logging_level,
                    "programmatic {method}"
                );
            }
        }
    }
}

#[test]
fn hybrid_family_overrides_are_retained_as_typed_settings() {
    use crate::command_interpreter::task_parser_ivp_hybrid::{
        HybridStiffFamilySettings, parse_hybrid_stiff_settings_from_document,
    };
    use crate::numerical::LSODE2::{
        Lsode2ControllerMode, Lsode2LinearSolverChoice, Lsode2LinearSolverPolicy,
        Lsode2StopComparator,
    };

    let parse = |method: &str, options: &str| {
        let document = parse_document_for_ivp(&format!(
            "task\nsolver: IVP\nmethod: {method}\n\nsolver_options\n{options}\n"
        ));
        parse_hybrid_stiff_settings_from_document(&document)
            .expect("family-specific settings should parse")
    };

    let bdf = parse(
        "BDF",
        "max_step: 0.03\nrtol: 1e-6\natol: 1e-9\nfirst_step: 0.002\nmax_iterations: 321\nvectorized: false",
    );
    assert_eq!(
        bdf.solver_kind(),
        crate::numerical::StiffAPI::StiffSolverKind::Bdf
    );
    assert!(matches!(
        bdf.family,
        HybridStiffFamilySettings::Bdf {
            max_step: Some(0.03),
            rtol: Some(1e-6),
            atol: Some(1e-9),
            first_step: Some(0.002),
            max_steps: Some(321),
            vectorized: Some(false),
        }
    ));

    let radau = parse(
        "Radau5",
        "max_step: 0.04\nrtol: 2e-6\natol: 2e-9\nfirst_step: 0.003\nmax_iterations: 17",
    );
    assert!(matches!(
        radau.family,
        HybridStiffFamilySettings::Radau {
            max_step: Some(0.04),
            rtol: Some(2e-6),
            atol: Some(2e-9),
            first_step: Some(0.003),
            max_newton_iterations: Some(17),
        }
    ));

    let be = parse(
        "BackwardEuler",
        "step_size: 0.005\ntolerance: 2e-8\nmax_iterations: 19",
    );
    assert!(matches!(
        be.family,
        HybridStiffFamilySettings::BackwardEuler {
            step_size: Some(0.005),
            tolerance: Some(2e-8),
            max_iterations: Some(19),
        }
    ));

    let lsode = parse(
        "LSODE2",
        "max_step: 0.05\nrtol: 3e-6\natol: 3e-9\nfirst_step: 0.004\nvectorized: false\nlsode2_method_family: bdf\nlsode2_linear_structure: dense\nlsode2_linear_solver_policy: dense_lu\nlsode2_native_execution: bridge_solve\nlsode2_stop_variable: y\nlsode2_stop_comparator: le\nlsode2_stop_target: 0.5",
    );
    assert_eq!(
        lsode.solver_kind(),
        crate::numerical::StiffAPI::StiffSolverKind::Lsode2
    );
    assert!(matches!(
        &lsode.family,
        HybridStiffFamilySettings::Lsode2 {
            max_step: Some(0.05),
            rtol: Some(3e-6),
            atol: Some(3e-9),
            first_step: Some(0.004),
            vectorized: Some(false),
            controller: Some(controller),
            linear_solver_policy: Some(Lsode2LinearSolverPolicy::Force(
                Lsode2LinearSolverChoice::DenseLu
            )),
            native_execution: Some(_),
            stop_conditions,
        } if controller.mode == Lsode2ControllerMode::BdfOnly
            && stop_conditions.len() == 1
            && stop_conditions[0].variable == "y"
            && stop_conditions[0].target == 0.5
            && stop_conditions[0].comparator == Lsode2StopComparator::LessEqual
    ));

    let mut native_config = crate::numerical::StiffAPI::lsode2::Lsode2ProblemConfig::new(
        vec![crate::symbolic::symbolic_engine::Expr::parse_expression(
            "-y",
        )],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.02,
        1e-7,
        1e-9,
    );
    native_config.linear_system_structure =
        crate::numerical::LSODE2::Lsode2LinearSystemStructure::Dense;
    let prepared = lsode
        .prepare(crate::numerical::StiffAPI::StiffSolverRequest::Lsode2 {
            config: native_config,
            logging_level: None,
        })
        .expect("LSODE2 family overrides should prepare without selecting standalone BDF");
    let crate::numerical::StiffAPI::PreparedStiffSolver::Lsode2(solver) = prepared else {
        panic!("LSODE2 method selector must retain the LSODE2 facade variant")
    };
    assert_eq!(
        solver.config().controller.mode,
        Lsode2ControllerMode::BdfOnly
    );
    assert_eq!(solver.config().max_step, 0.05);
    assert_eq!(solver.config().rtol, 3e-6);
    assert_eq!(solver.config().atol, 3e-9);
    assert_eq!(solver.config().first_step, Some(0.004));
    assert!(!solver.config().vectorized);
    assert_eq!(
        solver.config().linear_system_structure,
        crate::numerical::LSODE2::Lsode2LinearSystemStructure::Dense
    );
    assert_eq!(
        solver.config().linear_solver_policy,
        Lsode2LinearSolverPolicy::Force(Lsode2LinearSolverChoice::DenseLu)
    );
    assert_eq!(
        solver.config().native_execution,
        crate::numerical::LSODE2::Lsode2NativeExecutionConfig::bridge_solve()
    );
    assert_eq!(solver.config().stop_conditions.len(), 1);
    assert_eq!(
        solver.config().stop_conditions[0].comparator,
        Lsode2StopComparator::LessEqual
    );
}

#[test]
fn hybrid_prepare_preserves_typed_parse_native_and_solver_mismatch_errors() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;
    use crate::numerical::StiffAPI::{StiffApiError, StiffSolverKind, StiffSolverRequest};
    use crate::symbolic::symbolic_engine::Expr;

    let malformed = parse_document_for_ivp(
        "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\ntelemetry: clockish\n",
    );
    assert!(matches!(
        parse_hybrid_stiff_settings_from_document(&malformed),
        Err(IvpTaskError::InvalidField { .. })
    ));
    let duplicate_policy = parse_document_for_ivp(
        "task\nsolver: IVP\nmethod: LSODE2\n\nsolver_options\nsymbolic_frontend: ExprLegacy\nlsode2_symbolic_assembly: AtomView\n",
    );
    assert!(matches!(
        parse_hybrid_stiff_settings_from_document(&duplicate_policy),
        Err(IvpTaskError::InvalidConfiguration { .. })
    ));

    let settings_document = parse_document_for_ivp("task\nsolver: IVP\nmethod: BDF\n");
    let settings = parse_hybrid_stiff_settings_from_document(&settings_document)
        .expect("BDF settings should parse without a model");
    let mut request = crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-k*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.02,
        1e-7,
        1e-9,
        None,
        false,
        Some(0.01),
    );
    request.equation_parameters = Some(vec!["k".into()]);
    assert!(matches!(
        settings
            .clone()
            .prepare(StiffSolverRequest::Bdf { options: request }),
        Err(StiffApiError::Bdf(_))
    ));

    let mismatch = settings.prepare(StiffSolverRequest::Radau {
        problem: crate::numerical::StiffAPI::radau::RadauProblem::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t",
        ),
        config: Default::default(),
        initial_state: vec![1.0],
        parameters: Vec::new(),
    });
    assert!(matches!(
        mismatch,
        Err(StiffApiError::SolverKindMismatch {
            selected: StiffSolverKind::Bdf,
            request: StiffSolverKind::Radau,
        })
    ));
}

#[test]
fn hybrid_settings_match_programmatic_stiff_routes_for_all_families() {
    use crate::command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document;
    use crate::numerical::SolverTelemetryMode;
    use crate::numerical::StiffAPI::{
        StiffExecution, StiffFrontend, StiffMatrixLayout, StiffPreset, StiffSolverRequest,
        StiffTelemetrySnapshot,
    };
    use crate::symbolic::symbolic_engine::Expr;

    let parse_settings = |method: &str, options: &str| {
        let document = parse_document_for_ivp(&format!(
            "task\nsolver: IVP\nmethod: {method}\n\nsolver_options\n{options}\n"
        ));
        parse_hybrid_stiff_settings_from_document(&document)
            .expect("settings-only hybrid document should parse")
    };
    let common = StiffPreset::default()
        .with_frontend(StiffFrontend::ExprLegacy)
        .with_matrix_layout(StiffMatrixLayout::Dense)
        .with_telemetry(SolverTelemetryMode::Counters)
        .with_logging(crate::numerical::logging::SolverLogLevel::Off);
    let common_options =
        "symbolic_frontend: ExprLegacy\nmatrix_layout: dense\ntelemetry: counters\nlogging: off";
    let y0 = || DVector::from_element(1, 1.0);
    let rhs = || vec![Expr::parse_expression("-y")];
    let variables = || vec!["y".to_string()];

    let bdf_options = || {
        let mut options = crate::numerical::StiffAPI::bdf::BdfSolverOptions::for_bdf(
            rhs(),
            variables(),
            "t".into(),
            0.0,
            y0(),
            0.1,
            0.02,
            1e-7,
            1e-9,
            None,
            false,
            Some(0.01),
        );
        options.max_steps = 321;
        options
    };
    let bdf_options_text = format!(
        "{common_options}\nmax_step: 0.02\nrtol: 1e-7\natol: 1e-9\nfirst_step: 0.01\nmax_iterations: 321\nvectorized: false"
    );
    let mut hybrid = parse_settings("BDF", &bdf_options_text)
        .prepare(StiffSolverRequest::Bdf {
            options: bdf_options(),
        })
        .expect("hybrid BDF settings should prepare");
    let mut programmatic = StiffSolverRequest::Bdf {
        options: bdf_options(),
    }
    .prepare(Some(&common))
    .expect("programmatic BDF request should prepare");
    assert_eq!(hybrid.telemetry_mode(), SolverTelemetryMode::Counters);
    assert_eq!(programmatic.telemetry_mode(), SolverTelemetryMode::Counters);
    assert!(matches!(
        hybrid.try_solve(),
        Ok(crate::numerical::StiffAPI::StiffSolveOutcome::Bdf)
    ));
    assert!(matches!(
        programmatic.try_solve(),
        Ok(crate::numerical::StiffAPI::StiffSolveOutcome::Bdf)
    ));
    let hybrid_view = hybrid.trajectory_view().unwrap();
    let programmatic_view = programmatic.trajectory_view().unwrap();
    assert_eq!(hybrid_view.axis, programmatic_view.axis);
    assert_eq!(hybrid_view.values, programmatic_view.values);
    let (
        StiffTelemetrySnapshot::Bdf {
            statistics: hybrid_stats,
            ..
        },
        StiffTelemetrySnapshot::Bdf {
            statistics: programmatic_stats,
            ..
        },
    ) = (
        hybrid.telemetry_snapshot().unwrap(),
        programmatic.telemetry_snapshot().unwrap(),
    )
    else {
        panic!("BDF telemetry route should remain typed")
    };
    assert_eq!(
        hybrid_stats.accepted_steps_total,
        programmatic_stats.accepted_steps_total
    );
    assert_eq!(
        hybrid_stats.residual_calls,
        programmatic_stats.residual_calls
    );
    assert_eq!(
        hybrid_stats.jacobian_calls,
        programmatic_stats.jacobian_calls
    );

    let radau_problem =
        || crate::numerical::StiffAPI::radau::RadauProblem::new(rhs(), variables(), "t");
    let radau_config = || crate::numerical::StiffAPI::radau::RadauConfig {
        t_bound: 0.1,
        max_step: 0.02,
        rtol: 1e-7,
        atol: 1e-9,
        first_step: Some(0.01),
        max_newton_iterations: 17,
        ..Default::default()
    };
    let radau_common = common.clone().with_execution(StiffExecution::Lambdify);
    // Radau consumes its initial state from the request, not from its config.
    let mut hybrid = parse_settings(
        "Radau5",
        &format!("{common_options}\nsymbolic_execution: Lambdify\nmax_step: 0.02\nrtol: 1e-7\natol: 1e-9\nfirst_step: 0.01\nmax_iterations: 17"),
    )
    .prepare(StiffSolverRequest::Radau {
        problem: radau_problem(),
        config: radau_config(),
        initial_state: vec![1.0],
        parameters: Vec::new(),
    })
    .expect("hybrid Radau settings should prepare");
    let mut programmatic = StiffSolverRequest::Radau {
        problem: radau_problem(),
        config: radau_config(),
        initial_state: vec![1.0],
        parameters: Vec::new(),
    }
    .prepare(Some(&radau_common))
    .expect("programmatic Radau request should prepare");
    let hybrid_solution = match hybrid.try_solve().unwrap() {
        crate::numerical::StiffAPI::StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("unexpected hybrid Radau outcome: {other:?}"),
    };
    let programmatic_solution = match programmatic.try_solve().unwrap() {
        crate::numerical::StiffAPI::StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("unexpected programmatic Radau outcome: {other:?}"),
    };
    assert_eq!(hybrid.telemetry_mode(), SolverTelemetryMode::Counters);
    assert_eq!(hybrid_solution.y, programmatic_solution.y);
    assert_eq!(
        hybrid_solution.telemetry().counters,
        programmatic_solution.telemetry().counters
    );
    assert_eq!(
        hybrid_solution.telemetry().counters["accepted_steps"],
        programmatic_solution.telemetry().counters["accepted_steps"]
    );
    let be_options = || {
        crate::numerical::StiffAPI::backward_euler::BeSolverOptions::new(
            rhs(),
            variables(),
            "t".into(),
            1e-9,
            30,
            Some(0.01),
            0.0,
            0.1,
            y0(),
        )
    };
    let be_options_text =
        format!("{common_options}\nstep_size: 0.01\ntolerance: 1e-9\nmax_iterations: 30");
    let be_request = || StiffSolverRequest::BackwardEuler {
        options: be_options(),
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    };
    let mut hybrid = parse_settings("BackwardEuler", &be_options_text)
        .prepare(be_request())
        .expect("hybrid BE settings should prepare");
    let mut programmatic = be_request()
        .prepare(Some(&common))
        .expect("programmatic BE request should prepare");
    hybrid.try_solve().unwrap();
    programmatic.try_solve().unwrap();
    let hybrid_view = hybrid.trajectory_view().unwrap();
    let programmatic_view = programmatic.trajectory_view().unwrap();
    assert_eq!(hybrid_view.axis, programmatic_view.axis);
    assert_eq!(hybrid_view.values, programmatic_view.values);
    let (
        StiffTelemetrySnapshot::BackwardEuler {
            statistics: hybrid_stats,
            details: hybrid_details,
            ..
        },
        StiffTelemetrySnapshot::BackwardEuler {
            statistics: programmatic_stats,
            details: programmatic_details,
            ..
        },
    ) = (
        hybrid.telemetry_snapshot().unwrap(),
        programmatic.telemetry_snapshot().unwrap(),
    )
    else {
        panic!("BE telemetry route should remain typed")
    };
    assert_eq!(
        hybrid_stats.accepted_steps_total,
        programmatic_stats.accepted_steps_total
    );
    assert_eq!(
        hybrid_stats.residual_calls,
        programmatic_stats.residual_calls
    );
    assert_eq!(
        hybrid_details.accepted_steps,
        programmatic_details.accepted_steps
    );
    assert_eq!(
        hybrid_details.factorization_calls,
        programmatic_details.factorization_calls
    );

    let lsode_config = || {
        let mut config = crate::numerical::StiffAPI::lsode2::Lsode2ProblemConfig::new(
            rhs(),
            variables(),
            "t".into(),
            0.0,
            y0(),
            0.1,
            0.02,
            1e-7,
            1e-9,
        );
        config.controller = crate::numerical::LSODE2::Lsode2ControllerConfig::adams_only();
        config
    };
    let lsode_options_text = format!(
        "{common_options}\nsymbolic_execution: Lambdify\nmax_step: 0.02\nrtol: 1e-7\natol: 1e-9\nlsode2_method_family: adams"
    );
    let lsode_request = || StiffSolverRequest::Lsode2 {
        config: lsode_config(),
        logging_level: None,
    };
    let mut hybrid = parse_settings("LSODE2", &lsode_options_text)
        .prepare(lsode_request())
        .expect("hybrid LSODE2 settings should prepare");
    let lsode_preset = common.clone().with_execution(StiffExecution::Lambdify);
    let mut programmatic = lsode_request()
        .prepare(Some(&lsode_preset))
        .expect("programmatic LSODE2 request should prepare");
    for solver in [&hybrid, &programmatic] {
        let crate::numerical::StiffAPI::PreparedStiffSolver::Lsode2(solver) = solver else {
            panic!("LSODE2 selector must not become standalone BDF")
        };
        assert_eq!(
            solver.config().controller.mode,
            crate::numerical::LSODE2::Lsode2ControllerMode::AdamsOnly
        );
    }
    hybrid.try_solve().unwrap();
    programmatic.try_solve().unwrap();
    let hybrid_view = hybrid.trajectory_view().unwrap();
    let programmatic_view = programmatic.trajectory_view().unwrap();
    assert_eq!(hybrid_view.axis, programmatic_view.axis);
    assert_eq!(hybrid_view.values, programmatic_view.values);
    let (
        StiffTelemetrySnapshot::Lsode2 {
            statistics: hybrid_stats,
            native: hybrid_native,
            ..
        },
        StiffTelemetrySnapshot::Lsode2 {
            statistics: programmatic_stats,
            native: programmatic_native,
            ..
        },
    ) = (
        hybrid.telemetry_snapshot().unwrap(),
        programmatic.telemetry_snapshot().unwrap(),
    )
    else {
        panic!("LSODE2 telemetry route should remain typed")
    };
    assert_eq!(
        hybrid_stats.accepted_steps_total,
        programmatic_stats.accepted_steps_total
    );
    assert_eq!(
        hybrid_stats.residual_calls,
        programmatic_stats.residual_calls
    );
    assert_eq!(
        hybrid_native.native_step_attempts,
        programmatic_native.native_step_attempts
    );
    assert_eq!(
        hybrid_native.native_step_accepts,
        programmatic_native.native_step_accepts
    );
}

#[test]
fn full_text_lsode2_parser_preserves_timings_instead_of_enabling_detailed_mode() {
    let spec = parse_ivp_task_from_str(
        "task\nsolver: IVP\nmethod: LSODE2\n\nequations\narg: t\nunknowns: y\nrhs: -y\n\ninitial_conditions\nt0: 0.0\nt_end: 0.1\ny0: 1.0\n\nsolver_options\ntelemetry: timings\n",
    )
    .expect("valid full-text LSODE2 task should parse");
    let solver = build_ivp_solver_from_spec(&spec).expect("LSODE2 task should build");
    match solver {
        IvpTaskSolver::Lsode2(solver) => assert_eq!(
            solver.config().telemetry.mode(),
            crate::symbolic::ivp_telemetry::IvpTelemetryMode::Timings
        ),
        _ => panic!("expected LSODE2 solver"),
    }
}

#[test]
fn ivp_logging_alias_conflict_is_a_typed_configuration_error() {
    let document = parse_document_for_ivp(
        "task\nsolver: IVP\nmethod: BDF\n\nsolver_options\nlogging: info\nlog_level: debug\n",
    );
    let error = parse_ivp_solver_settings_from_document(&document)
        .expect_err("conflicting logging aliases must not silently select one");
    assert!(matches!(error, IvpTaskError::InvalidConfiguration { .. }));
}

#[test]
fn ivp_task_parser_forwards_logging_to_radau() {
    let spec = parse_ivp_task_from_str(
        "task\nsolver: IVP\nmethod: Radau5\n\nequations\narg: t\nunknowns: y\nrhs: -y\n\ninitial_conditions\nt0: 0.0\nt_end: 0.1\ny0: 1.0\n\nsolver_options\nlogging: debug\n",
    )
    .expect("Radau logging option should parse");
    let solver = build_ivp_solver_from_spec(&spec).expect("Radau task should prepare");
    match solver {
        IvpTaskSolver::Radau { solver, .. } => assert_eq!(
            solver.config().logging_level,
            crate::numerical::logging::SolverLogLevel::Debug
        ),
        _ => panic!("expected Radau solver"),
    }
}

#[test]
fn ivp_task_parser_supports_full_end_to_end_document_with_lsode2_settings() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
y: -y

initial_conditions
t0: 0.0
t_end: 0.2
y0: 1.0

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_method_family: bdf
lsode2_symbolic_assembly: AtomView
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: banded
lsode2_linear_solver_policy: auto
lsode2_native_execution: faithful_bdf_solve
"#;

    let spec = parse_ivp_task_from_str(input).expect("full IVP task doc should parse");
    assert_eq!(spec.solver.method, IvpMethodSpec::Lsode2);
    assert_eq!(
        spec.solver_options
            .lsode2
            .as_ref()
            .and_then(|opts| opts.symbolic_assembly.clone()),
        Some(Lsode2SymbolicAssemblyBackend::AtomView)
    );
    assert_eq!(spec.problem_spec().initial_conditions.t0, 0.0);
}

#[test]
fn ivp_native_stiff_routes_preserve_frontend_execution_layout_and_telemetry() {
    let base = |method: &str, options: &str| {
        format!(
            r#"
task
solver: IVP
method: {method}

equations
arg: t
unknowns: y
rhs: -rate*y
parameters: rate
parameter_values: 1.0

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
{options}
"#
        )
    };

    let bdf = parse_ivp_task_from_str(&base(
        "BDF",
        "symbolic_frontend: AtomView\nsymbolic_execution: Lambdify\nmatrix_layout: sparse\nexecution_policy: auto\nparallel_min_work: 8\ntelemetry: timings",
    ))
    .expect("BDF native options should parse");
    assert_eq!(
        bdf.solver_options.symbolic_assembly,
        Some(Lsode2SymbolicAssemblyBackend::AtomView)
    );
    assert_eq!(
        bdf.solver_options.matrix_layout,
        Some(Lsode2LinearSystemStructure::Sparse)
    );
    let bdf_solver = build_ivp_solver_from_spec(&bdf).expect("BDF route should build");
    match bdf_solver {
        IvpTaskSolver::Bdf(solver) => {
            assert_eq!(
                solver.symbolic_assembly_backend(),
                IvpSymbolicAssemblyBackend::AtomView
            );
            assert_eq!(solver.telemetry_mode(), BdfTelemetryMode::Timings);
        }
        _ => panic!("expected BDF solver"),
    }

    let radau = parse_ivp_task_from_str(&base(
        "Radau5",
        "symbolic_frontend: ExprLegacy\nsymbolic_execution: Lambdify\nmatrix_layout: banded\nbanded_lower: 1\nbanded_upper: 2\nexecution_policy: parallel\nparallel_min_work: 4\ntelemetry: counters",
    ))
    .expect("Radau native options should parse");
    let radau_solver = build_ivp_solver_from_spec(&radau).expect("Radau route should build");
    match radau_solver {
        IvpTaskSolver::Radau { solver, .. } => {
            let config = solver.config();
            assert_eq!(
                config.frontend,
                crate::numerical::Radau::RadauFrontend::ExprLegacy
            );
            assert_eq!(
                config.matrix_layout,
                crate::numerical::Radau::RadauMatrixLayout::Banded { lower: 1, upper: 2 }
            );
            assert_eq!(
                config.execution_policy,
                crate::numerical::Radau::RadauExecutionPolicy::Parallel { min_work: 4 }
            );
            assert_eq!(
                config.telemetry,
                crate::numerical::Radau::RadauTelemetryMode::Counters
            );
        }
        _ => panic!("expected Radau solver"),
    }

    let auto_banded_radau = parse_ivp_task_from_str(&base(
        "Radau5",
        "symbolic_frontend: ExprLegacy\nsymbolic_execution: Lambdify\nmatrix_layout: banded",
    ))
    .expect("omitted symbolic band widths should request automatic inference");
    assert_eq!(
        auto_banded_radau.solver_options.matrix_layout,
        Some(Lsode2LinearSystemStructure::BandedAuto)
    );

    let partial_band = parse_ivp_task_from_str(&base(
        "Radau5",
        "symbolic_frontend: ExprLegacy\nsymbolic_execution: Lambdify\nmatrix_layout: banded\nbanded_lower: 1",
    ));
    assert!(
        partial_band.is_err(),
        "band hints must be supplied as a pair"
    );

    let be = parse_ivp_task_from_str(&base(
        "BackwardEuler",
        "symbolic_frontend: AtomView\nsymbolic_execution: Lambdify\nmatrix_layout: dense\ntelemetry: off",
    ))
    .expect("Backward Euler native options should parse");
    let be_solver = build_ivp_solver_from_spec(&be).expect("Backward Euler route should build");
    match be_solver {
        IvpTaskSolver::BackwardEuler(solver) => {
            assert_eq!(
                solver.symbolic_assembly_backend(),
                crate::numerical::BE::BeSymbolicAssemblyBackend::AtomViewNative
            );
            assert_eq!(
                solver.telemetry_mode(),
                crate::numerical::BE::BeTelemetryMode::Off
            );
        }
        _ => panic!("expected Backward Euler solver"),
    }
}

#[test]
fn ivp_task_parser_maps_detailed_telemetry_to_backward_euler_detailed_mode() {
    let input = "task\nsolver: IVP\nmethod: BackwardEuler\n\nequations\narg: t\nunknowns: y\nrhs: -y\n\ninitial_conditions\nt0: 0.0\nt_end: 0.1\ny0: 1.0\n\nsolver_options\nsymbolic_frontend: ExprLegacy\nsymbolic_execution: Lambdify\nmatrix_layout: dense\ntelemetry: detailed\n";
    let spec = parse_ivp_task_from_str(input).expect("BE task should parse");
    let solver = build_ivp_solver_from_spec(&spec).expect("BE solver should build");
    match solver {
        IvpTaskSolver::BackwardEuler(solver) => assert_eq!(
            solver.telemetry_mode(),
            crate::numerical::BE::BeTelemetryMode::Detailed
        ),
        _ => panic!("expected Backward Euler solver"),
    }
}

#[test]
fn ivp_task_parser_maps_detailed_telemetry_to_radau_detailed_mode() {
    let input = "task\nsolver: IVP\nmethod: Radau5\n\nequations\narg: t\nunknowns: y\nrhs: -y\n\ninitial_conditions\nt0: 0.0\nt_end: 0.1\ny0: 1.0\n\nsolver_options\nsymbolic_frontend: ExprLegacy\nsymbolic_execution: Lambdify\nmatrix_layout: dense\ntelemetry: detailed\n";
    let spec = parse_ivp_task_from_str(input).expect("Radau task should parse");
    let solver = build_ivp_solver_from_spec(&spec).expect("Radau solver should build");
    match solver {
        IvpTaskSolver::Radau { solver, .. } => assert_eq!(
            solver.config().telemetry,
            crate::numerical::Radau::RadauTelemetryMode::Detailed
        ),
        _ => panic!("expected Radau solver"),
    }
}

#[test]
fn ivp_lsode2_consumes_common_frontend_layout_policy_and_telemetry_fields() {
    let input = r#"
task
solver: IVP
method: LSODE2

equations
arg: t
unknowns: y
rhs: -y

initial_conditions
t0: 0.0
t_end: 0.1
y0: 1.0

solver_options
symbolic_frontend: AtomView
symbolic_execution: Lambdify
matrix_layout: sparse
execution_policy: auto
telemetry: timings
"#;

    let spec = parse_ivp_task_from_str(input).expect("common LSODE2 options should parse");
    let solver = build_ivp_solver_from_spec(&spec).expect("LSODE2 route should build");
    match solver {
        IvpTaskSolver::Lsode2(solver) => {
            assert_eq!(
                solver.config().linear_system_structure,
                Lsode2LinearSystemStructure::Sparse
            );
            assert_eq!(
                solver.config().backend.jacobian_backend,
                Lsode2JacobianBackend::SymbolicGenerated
            );
            assert_eq!(
                solver.config().lambdify_execution_policy,
                IvpLambdifyExecutionPolicy::Auto { min_work: 32 }
            );
            assert_eq!(solver.config().telemetry.mode(), IvpTelemetryMode::Timings);
            assert!(matches!(
                solver.config().residual_jacobian_source,
                Lsode2ResidualJacobianSource::Symbolic {
                    assembly: Lsode2SymbolicAssemblyBackend::AtomView,
                    execution: Lsode2SymbolicExecutionMode::LambdifyExpr,
                }
            ));
        }
        _ => panic!("expected LSODE2 solver"),
    }
}

#[test]
fn ivp_task_parser_can_build_solver_from_rust_problem_and_task_doc_settings() {
    let problem = IvpProblemSpec {
        equations: EquationSpec {
            arg: "t".to_string(),
            unknowns: vec!["y".to_string()],
            rhs: vec![Expr::parse_expression("-y")],
            symbolic_rhs: vec![Expr::parse_expression("-y")],
            parameter_names: vec![],
            parameter_values: HashMap::new(),
        },
        initial_conditions: InitialConditionSpec {
            t0: 0.0,
            t_end: 1.0,
            y0: vec![1.0],
        },
    };

    let settings_doc = r#"
task
solver: IVP
method: RK45

solver_options
step_size: 1e-3
parallel: false
"#;
    let document = parse_document_for_ivp(settings_doc);
    let settings =
        parse_ivp_solver_settings_from_document(&document).expect("solver settings should parse");
    let solver = build_ivp_solver_from_problem_and_settings(&problem, &settings)
        .expect("Rust problem + DSL settings should build");
    let _ = solver;
}

#[test]
fn ivp_task_parser_reports_missing_parameter_values_during_lsode2_build() {
    let problem = IvpProblemSpec {
        equations: EquationSpec {
            arg: "t".to_string(),
            unknowns: vec!["y".to_string()],
            rhs: vec![Expr::parse_expression("-a*y")],
            symbolic_rhs: vec![Expr::parse_expression("-a*y")],
            parameter_names: vec!["a".to_string()],
            parameter_values: HashMap::new(),
        },
        initial_conditions: InitialConditionSpec {
            t0: 0.0,
            t_end: 1.0,
            y0: vec![1.0],
        },
    };

    let settings_doc = r#"
task
solver: IVP
method: LSODE2

solver_options
rtol: 1e-6
atol: 1e-8
max_step: 0.05
lsode2_symbolic_execution: LambdifyExpr
lsode2_linear_structure: sparse
lsode2_linear_solver_policy: auto
"#;
    let document = parse_document_for_ivp(settings_doc);
    let settings =
        parse_ivp_solver_settings_from_document(&document).expect("solver settings should parse");

    match build_ivp_solver_from_problem_and_settings(&problem, &settings) {
        Ok(_) => panic!("missing parameter values should be reported"),
        Err(err) => {
            let message = err.to_string();
            assert!(message.contains("parameter_values[a]"));
        }
    }
}

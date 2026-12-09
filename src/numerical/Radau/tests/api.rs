//! Public-facade stories: frontend/layout selection, continuation, output,
//! telemetry, and typed errors.

use super::super::api::{
    RadauConfig, RadauErrorKind, RadauFrontend, RadauJacobianSource, RadauMatrixLayout,
    RadauNativeSolver, RadauOutputPolicy, RadauProblem, RadauSolver, RadauTelemetryMode,
    RadauTerminationReason,
};
use crate::numerical::CancellationToken;
use crate::numerical::ivp_constraints::IvpStateBounds;
use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};
use crate::numerical::ivp_workloads::{WorkloadKind, build_workload};
use crate::symbolic::symbolic_engine::Expr;

#[test]
fn banded_auto_infers_structural_widths_and_resolves_public_config() {
    let problem = RadauProblem::new(
        vec![
            Expr::parse_expression("-2*y0 + y1"),
            Expr::parse_expression("y0 - 2*y1 + y2"),
            Expr::parse_expression("y1 - 2*y2"),
        ],
        vec!["y0".into(), "y1".into(), "y2".into()],
        "t",
    );
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            matrix_layout: RadauMatrixLayout::BandedAuto,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        solver.config().matrix_layout,
        RadauMatrixLayout::Banded { lower: 1, upper: 1 }
    );
    let solution = solver.solve(&[1.0, 0.5, 0.25]).unwrap();
    assert!(solution.y.iter().all(|value| value.is_finite()));
}

#[test]
fn public_solver_exposes_frontend_continuation_output_and_telemetry() {
    for frontend in [RadauFrontend::ExprLegacy, RadauFrontend::AtomViewNative] {
        let problem = RadauProblem::new(
            vec![Expr::parse_expression("-a*y")],
            vec!["y".to_owned()],
            "t",
        )
        .with_parameter_names(vec!["a".to_owned()]);
        let problem = if frontend == RadauFrontend::ExprLegacy {
            problem.with_jacobian(vec![Expr::parse_expression("-a")])
        } else {
            problem
        };
        let config = RadauConfig {
            frontend,
            matrix_layout: RadauMatrixLayout::Dense,
            first_step: Some(0.1),
            max_step: 0.25,
            t_bound: 1.0,
            telemetry: RadauTelemetryMode::Counters,
            output: RadauOutputPolicy::Dense,
            ..RadauConfig::default()
        };
        let mut solver = RadauSolver::prepare(problem, config).unwrap();
        let solution = solver
            .try_solve_with_parameter_values(&[1.0], &[1.0])
            .unwrap();
        assert!((solution.y[0] - (-1.0f64).exp()).abs() < 2.0e-4);
        let midpoint = solution.sample(0.5).unwrap();
        assert!((midpoint[0] - (-0.5f64).exp()).abs() < 2.0e-4);
        assert_eq!(solution.telemetry().mode, RadauTelemetryMode::Counters);
        assert!(solution.telemetry().counters["accepted_steps"] > 0);
        assert_eq!(
            solution.telemetry().counters["frontend_preparations"],
            1,
            "public telemetry must retain the cold preparation event"
        );

        let continued = solver
            .try_solve_with_parameter_values(&[1.0], &[2.0])
            .unwrap();
        assert!((continued.y[0] - (-2.0f64).exp()).abs() < 3.0e-4);
    }
}

#[test]
fn symbolic_terminal_event_stops_at_localized_state_and_truncates_output() {
    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".to_owned()], "t");
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            t_bound: 1.0,
            first_step: Some(1.0),
            max_step: 1.0,
            output: RadauOutputPolicy::Dense,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    let mut events = solver
        .prepare_events(
            vec![
                IvpEventDefinition::new(
                    "slightly_later",
                    Expr::parse_expression("y - 0.40000000005"),
                    IvpEventDirection::Rising,
                    true,
                ),
                IvpEventDefinition::new(
                    "earliest",
                    Expr::parse_expression("2*y - 0.8"),
                    IvpEventDirection::Rising,
                    true,
                ),
            ],
            IvpEventOptions::try_new(1e-10, 64, 8).unwrap(),
        )
        .unwrap();

    let solution = solver
        .try_solve_with_prepared_events(&[0.0], &[], &mut events)
        .unwrap();
    assert_eq!(
        solution.termination_reason(),
        RadauTerminationReason::TerminalEvent
    );
    assert_eq!(solution.event_occurrences().len(), 2);
    assert_eq!(solution.event_occurrences()[0].id, "earliest");
    assert_eq!(solution.event_occurrences()[1].id, "slightly_later");
    assert!((solution.t - 0.4).abs() <= 1e-10);
    assert!((solution.y[0] - 0.4).abs() <= 1e-10);
    let (times, _) = solution.output_trajectory().unwrap();
    assert!((times[times.len() - 1] - solution.t).abs() <= 1e-14);
    assert!(solution.sample(0.8).is_err());
}

#[test]
fn prepared_event_expression_reuses_numeric_parameter_bindings() {
    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".to_owned()], "t")
        .with_parameter_names(vec!["threshold".to_owned()]);
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            t_bound: 1.0,
            first_step: Some(1.0),
            max_step: 1.0,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    let mut events = solver
        .prepare_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y - threshold"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
        )
        .unwrap();

    for threshold in [0.3, 0.6] {
        let solution = solver
            .try_solve_with_prepared_events(&[0.0], &[threshold], &mut events)
            .unwrap();
        assert!((solution.t - threshold).abs() <= 1e-10);
        assert_eq!(solution.event_occurrences().len(), 1);
        assert_eq!(solution.event_occurrences()[0].id, "threshold");
    }
}

#[test]
fn event_interval_segment_commits_configuration_only_after_success() {
    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".into()], "t");
    let mut solver = RadauSolver::prepare(problem, RadauConfig::default()).unwrap();
    let mut events = solver
        .prepare_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-0.4"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
        )
        .unwrap();

    let solution = solver
        .try_solve_with_prepared_events_in_interval(0.1, &[0.0], 0.9, &[], &mut events)
        .unwrap();
    assert!((solution.t - 0.5).abs() <= 1e-10);
    assert_eq!(solver.config().t0, 0.1);
    assert_eq!(solver.config().t_bound, 0.9);

    let error = solver
        .try_solve_with_prepared_events_in_interval(2.0, &[0.0], 3.0, &[1.0], &mut events)
        .expect_err("invalid event parameter shape must reject the candidate segment");
    assert_eq!(error.kind(), RadauErrorKind::Shape);
    assert_eq!(solver.config().t0, 0.1);
    assert_eq!(solver.config().t_bound, 0.9);
}

#[test]
fn cancelled_event_interval_segment_restores_interval_and_keeps_attempt_events_empty() {
    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".into()], "t");
    let mut solver = RadauSolver::prepare(problem, RadauConfig::default()).unwrap();
    let mut events = solver
        .prepare_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-0.4"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
        )
        .unwrap();
    let bounds = IvpStateBounds::try_new(vec![None], vec![None]).unwrap();
    let token = CancellationToken::new();
    token.cancel();

    let error = solver
        .try_solve_with_prepared_events_and_state_bounds_and_cancellation_in_interval(
            2.0,
            &[0.0],
            3.0,
            &[],
            &mut events,
            &bounds,
            &token,
        )
        .expect_err("pre-cancelled event segment must not publish");
    assert!(matches!(
        error,
        super::super::api::RadauCancellationError::Cancelled { .. }
    ));
    assert_eq!(solver.config().t0, 0.0);
    assert_eq!(solver.config().t_bound, 1.0);
    assert!(events.occurrences().is_empty());
}

#[test]
fn empty_event_monitor_preserves_radau_trajectory_and_solver_counts() {
    let config = RadauConfig {
        t_bound: 0.5,
        first_step: Some(0.1),
        max_step: 0.1,
        telemetry: RadauTelemetryMode::Counters,
        ..RadauConfig::default()
    };
    let build_solver = || {
        RadauSolver::prepare(
            RadauProblem::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".to_owned()],
                "t",
            ),
            config.clone(),
        )
        .unwrap()
    };
    let mut baseline_solver = build_solver();
    let baseline = baseline_solver.solve(&[1.0]).unwrap();

    let mut monitored_solver = build_solver();
    let mut events = monitored_solver
        .prepare_events(Vec::new(), IvpEventOptions::try_new(1e-8, 32, 4).unwrap())
        .unwrap();
    let monitored = monitored_solver
        .try_solve_with_prepared_events(&[1.0], &[], &mut events)
        .unwrap();

    assert_eq!(baseline.y, monitored.y);
    assert_eq!(baseline.accepted_steps, monitored.accepted_steps);
    assert_eq!(
        baseline.telemetry().counters,
        monitored.telemetry().counters
    );
    assert!(monitored.event_occurrences().is_empty());
    assert_eq!(
        monitored.termination_reason(),
        RadauTerminationReason::IntervalCompleted
    );
}

#[test]
fn symbolic_finite_difference_bound_rejects_probe_before_evaluator() {
    let problem = RadauProblem::new(vec![Expr::parse_expression("0")], vec!["y".to_owned()], "t");
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.01),
            max_step: 0.01,
            jacobian_source: RadauJacobianSource::FiniteDifference,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    let bounds = IvpStateBounds::try_new(vec![None], vec![Some(1.0)]).unwrap();

    let error = solver
        .try_solve_with_state_bounds(&[1.0], &bounds)
        .expect_err("finite-difference probe must obey the same hard bound");
    assert_eq!(error.kind(), RadauErrorKind::StateBounds);
    let violation = error.state_bound_violation().unwrap();
    assert_eq!(violation.component(), 0);
    assert!(violation.value() > 1.0);
    assert_eq!(violation.upper(), Some(1.0));
}

#[test]
fn public_solver_restart_validation_preserves_previous_interval() {
    let mut symbolic = RadauSolver::prepare(
        RadauProblem::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_owned()],
            "t",
        ),
        RadauConfig::default(),
    )
    .unwrap();
    let original = symbolic.config();
    assert!(symbolic.restart(2.0, 2.0).is_err());
    assert_eq!(symbolic.config().t0, original.t0);
    assert_eq!(symbolic.config().t_bound, original.t_bound);

    let mut native = RadauNativeSolver::prepare(
        RadauConfig::default(),
        |_t, y: &nalgebra::DVector<f64>| nalgebra::DVector::from_vec(vec![-y[0]]),
        Option::<fn(f64, &nalgebra::DVector<f64>) -> nalgebra::DMatrix<f64>>::None,
    )
    .unwrap();
    let original = native.config();
    assert!(native.restart(2.0, 2.0).is_err());
    assert_eq!(native.config().t0, original.t0);
    assert_eq!(native.config().t_bound, original.t_bound);
}

#[test]
fn interval_solve_validation_failure_preserves_previous_interval() {
    let problem = RadauProblem::new(
        vec![Expr::parse_expression("-a*y")],
        vec!["y".to_owned()],
        "t",
    )
    .with_parameter_names(vec!["a".to_owned()]);
    let mut solver = RadauSolver::prepare(problem, RadauConfig::default()).unwrap();
    let original = solver.config();

    let error = solver
        .try_solve_with_parameter_values_in_interval(2.0, &[1.0], 3.0, &[])
        .expect_err("invalid parameter binding must reject the candidate segment");

    assert_eq!(error.kind(), RadauErrorKind::Shape);
    assert_eq!(solver.config().t0, original.t0);
    assert_eq!(solver.config().t_bound, original.t_bound);
}

#[test]
fn cancelled_interval_solve_preserves_previous_interval_and_reports_cancelled_attempt() {
    let problem = RadauProblem::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".to_owned()],
        "t",
    );
    let mut solver = RadauSolver::prepare(problem, RadauConfig::default()).unwrap();
    let original = solver.config();
    let token = CancellationToken::new();
    token.cancel();

    let error = solver
        .try_solve_with_cancellation_in_interval(2.0, &[1.0], 3.0, &[], &token)
        .expect_err("pre-cancelled candidate segment must not publish");

    assert!(matches!(
        error,
        super::super::api::RadauCancellationError::Cancelled { .. }
    ));
    assert_eq!(solver.config().t0, original.t0);
    assert_eq!(solver.config().t_bound, original.t_bound);
}

#[test]
fn symbolic_substitutions_expand_before_prepare_and_keep_parameters_runtime_bound() {
    for frontend in [RadauFrontend::ExprLegacy, RadauFrontend::AtomViewNative] {
        let problem = RadauProblem::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".to_owned()],
            "t",
        )
        .with_parameter_names(vec!["a".to_owned()])
        .with_substitutions([
            ("rate", Expr::parse_expression("2*decay")),
            ("decay", Expr::parse_expression("a")),
        ])
        .with_jacobian(vec![Expr::parse_expression("-rate")]);
        let mut solver = RadauSolver::prepare(
            problem,
            RadauConfig {
                frontend,
                t_bound: 0.5,
                first_step: Some(0.05),
                max_step: 0.1,
                ..RadauConfig::default()
            },
        )
        .unwrap();

        for a in [0.5, 1.25] {
            let solution = solver
                .try_solve_with_parameter_values(&[1.0], &[a])
                .unwrap();
            let expected = (-2.0 * a * 0.5_f64).exp();
            assert!(
                (solution.y[0] - expected).abs() < 2.0e-5,
                "{frontend:?}, a={a}: got {}, expected {expected}",
                solution.y[0]
            );
        }
    }

    let problem = RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".to_owned()],
        "t",
    )
    .with_parameter_names(vec!["a".to_owned()])
    .with_substitutions([("rate", Expr::parse_expression("2*a"))]);
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            frontend: RadauFrontend::ExprLegacy,
            t_bound: 0.5,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    let solution = solver
        .try_solve_with_parameter_values(&[1.0], &[0.75])
        .unwrap();
    assert!((solution.y[0] - (-0.75_f64).exp()).abs() < 2.0e-5);
}

#[test]
fn symbolic_substitution_cycles_and_name_conflicts_are_typed_prepare_errors() {
    let cyclic = RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".to_owned()],
        "t",
    )
    .with_substitutions([
        ("rate", Expr::parse_expression("decay")),
        ("decay", Expr::parse_expression("rate")),
    ]);
    let error = match RadauSolver::prepare(cyclic, RadauConfig::default()) {
        Ok(_) => panic!("cyclic substitutions must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), RadauErrorKind::SymbolicSubstitution);
    assert!(error.to_string().contains("cyclic symbolic substitutions"));

    let conflicting = RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".to_owned()],
        "t",
    )
    .with_substitutions([("y", Expr::parse_expression("1"))]);
    let error = match RadauSolver::prepare(conflicting, RadauConfig::default()) {
        Ok(_) => panic!("state-name collisions must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), RadauErrorKind::SymbolicSubstitution);
    assert!(error.to_string().contains("conflicts with a declared"));
}

#[test]
fn expr_legacy_derives_compact_analytic_jacobian_when_omitted() {
    let workload = build_workload(WorkloadKind::DiffusionChain, 12);
    let variables: Vec<&str> = workload.variables.iter().map(String::as_str).collect();
    let explicit_jacobian = workload
        .equations
        .iter()
        .flat_map(|equation| {
            variables
                .iter()
                .map(move |variable| equation.diff(variable))
        })
        .collect::<Vec<_>>();
    let parameters = workload.parameter_values.as_slice().to_vec();
    let initial = workload.initial_state.as_slice().to_vec();

    for layout in [
        RadauMatrixLayout::Dense,
        RadauMatrixLayout::Sparse,
        RadauMatrixLayout::Banded { lower: 1, upper: 1 },
    ] {
        let make_problem = || {
            RadauProblem::new(
                workload.equations.clone(),
                workload.variables.clone(),
                workload.time_variable.clone(),
            )
            .with_parameter_names(workload.parameter_names.clone())
        };
        let config = RadauConfig {
            t_bound: 0.002,
            first_step: Some(0.0002),
            max_step: 0.0005,
            matrix_layout: layout,
            telemetry: RadauTelemetryMode::Detailed,
            ..RadauConfig::default()
        };
        let mut derived = RadauSolver::prepare(make_problem(), config.clone()).unwrap();
        let mut explicit = RadauSolver::prepare(
            make_problem().with_jacobian(explicit_jacobian.clone()),
            config,
        )
        .unwrap();

        let derived_solution = derived
            .try_solve_with_parameter_values(&initial, &parameters)
            .unwrap();
        let explicit_solution = explicit
            .try_solve_with_parameter_values(&initial, &parameters)
            .unwrap();
        let max_state_diff = derived_solution
            .y
            .iter()
            .zip(&explicit_solution.y)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);

        assert!(
            max_state_diff <= 1.0e-12,
            "{layout:?}: {max_state_diff:.3e}"
        );
        assert_eq!(
            derived_solution.telemetry().counters["finite_difference_probes"],
            0,
            "omitted Expr Jacobian must use analytic symbolic differentiation"
        );
        assert_eq!(
            derived_solution.telemetry().counters["jacobian_calls"],
            explicit_solution.telemetry().counters["jacobian_calls"]
        );
        assert!(
            derived_solution.telemetry().timings_ms["symbolic_jacobian_ms"] > 0.0,
            "{layout:?}: derived Jacobian stage must be attributed"
        );
    }
}

#[test]
fn expr_finite_difference_remains_explicit_when_selected() {
    let problem = RadauProblem::new(
        vec![Expr::parse_expression("-a*y")],
        vec!["y".to_owned()],
        "t",
    )
    .with_parameter_names(vec!["a".to_owned()]);
    let mut solver = RadauSolver::prepare(
        problem,
        RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.025),
            max_step: 0.05,
            jacobian_source: RadauJacobianSource::FiniteDifference,
            telemetry: RadauTelemetryMode::Counters,
            ..RadauConfig::default()
        },
    )
    .unwrap();
    let solution = solver
        .try_solve_with_parameter_values(&[1.0], &[1.0])
        .unwrap();

    assert!((solution.y[0] - (-0.1_f64).exp()).abs() < 3.0e-5);
    assert!(solution.telemetry().counters["finite_difference_probes"] > 0);
}

#[test]
fn public_solver_telemetry_modes_obey_four_mode_contract() {
    for mode in [
        RadauTelemetryMode::Off,
        RadauTelemetryMode::Counters,
        RadauTelemetryMode::Timings,
        RadauTelemetryMode::Detailed,
    ] {
        let problem = RadauProblem::new(
            vec![Expr::parse_expression("-a*y")],
            vec!["y".to_owned()],
            "t",
        )
        .with_parameter_names(vec!["a".to_owned()])
        .with_jacobian(vec![Expr::parse_expression("-a")]);
        let config = RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.025),
            max_step: 0.05,
            telemetry: mode,
            ..RadauConfig::default()
        };
        let mut solver = RadauSolver::prepare(problem, config).unwrap();
        let solution = solver
            .try_solve_with_parameter_values(&[1.0], &[1.0])
            .unwrap();
        let report = solution.telemetry();

        assert_eq!(report.mode, mode);
        assert!((solution.y[0] - (-0.1_f64).exp()).abs() < 3.0e-5);
        assert!(
            report.counters.values().all(|value| *value == 0)
                == matches!(mode, RadauTelemetryMode::Off | RadauTelemetryMode::Timings)
        );
        assert!(
            report.timings_ms.values().all(|value| *value == 0.0)
                == matches!(mode, RadauTelemetryMode::Off | RadauTelemetryMode::Counters)
        );
        assert!(report.timings_ms.values().all(|value| value.is_finite()));

        if matches!(
            mode,
            RadauTelemetryMode::Counters | RadauTelemetryMode::Detailed
        ) {
            assert_eq!(report.counters["frontend_preparations"], 1);
            assert!(report.counters["residual_calls"] > 0);
            assert!(report.counters["jacobian_calls"] > 0);
            if mode == RadauTelemetryMode::Counters {
                assert_eq!(report.timings_ms["preparation_ms"], 0.0);
            }
        }
        if matches!(
            mode,
            RadauTelemetryMode::Timings | RadauTelemetryMode::Detailed
        ) {
            assert!(report.timings_ms["preparation_ms"] > 0.0);
            assert!(report.timings_ms["newton_ms"] > 0.0);
            if mode == RadauTelemetryMode::Timings {
                assert_eq!(report.counters["residual_calls"], 0);
                assert_eq!(report.counters["jacobian_calls"], 0);
            }
        }
    }
}

#[test]
fn public_aot_route_is_typed_and_does_not_fallback() {
    let problem = RadauProblem::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".to_owned()],
        "t",
    );
    let error = match RadauSolver::prepare(
        problem,
        RadauConfig {
            execution: super::super::api::RadauExecution::Aot,
            ..RadauConfig::default()
        },
    ) {
        Err(error) => error,
        Ok(_) => panic!("AOT preparation unexpectedly fell back to Lambdify"),
    };
    assert_eq!(error.kind(), RadauErrorKind::Unsupported);
}

#[test]
fn public_layout_selection_reaches_native_structured_backends() {
    for layout in [
        RadauMatrixLayout::Sparse,
        RadauMatrixLayout::Banded { lower: 1, upper: 1 },
    ] {
        let problem = RadauProblem::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_owned()],
            "t",
        );
        let config = RadauConfig {
            frontend: RadauFrontend::AtomViewNative,
            matrix_layout: layout,
            first_step: Some(0.05),
            t_bound: 0.1,
            ..RadauConfig::default()
        };
        let mut solver = RadauSolver::prepare(problem, config).unwrap();
        let solution = solver.solve(&[1.0]).unwrap();
        assert!((solution.y[0] - (-0.1f64).exp()).abs() < 2.0e-4);
    }
}

#[test]
fn public_sparse_solve_matches_dense_when_jacobian_lacks_two_diagonals() {
    let equations = ["-2*y1 + y2", "y0 - 2*y2", "-2*y2 + y3", "y2 - 2*y3"]
        .into_iter()
        .map(Expr::parse_expression)
        .collect::<Vec<_>>();
    let variables = ["y0", "y1", "y2", "y3"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let initial = [1.0, 0.5, -0.25, 0.75];
    let mut reference: Option<Vec<f64>> = None;

    for frontend in [RadauFrontend::ExprLegacy, RadauFrontend::AtomViewNative] {
        for layout in [RadauMatrixLayout::Dense, RadauMatrixLayout::Sparse] {
            let mut problem = RadauProblem::new(equations.clone(), variables.clone(), "t");
            if frontend == RadauFrontend::ExprLegacy {
                let jacobian = equations
                    .iter()
                    .flat_map(|equation| {
                        variables
                            .iter()
                            .map(move |variable| equation.diff(variable))
                    })
                    .collect();
                problem = problem.with_jacobian(jacobian);
            }
            let config = RadauConfig {
                frontend,
                matrix_layout: layout,
                first_step: Some(0.002),
                max_step: 0.01,
                t_bound: 0.05,
                ..RadauConfig::default()
            };
            let mut solver = RadauSolver::prepare(problem, config).unwrap();
            let solution = solver.solve(&initial).unwrap();
            assert!(solution.y.iter().all(|value| value.is_finite()));

            if let Some(expected) = reference.as_ref() {
                for (actual, expected) in solution.y.iter().zip(expected.iter()) {
                    assert!((actual - expected).abs() < 2.0e-8);
                }
            } else {
                reference = Some(solution.y);
            }
        }
    }
}

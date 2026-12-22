use super::*;
use crate::symbolic::codegen::codegen_aot_driver::AotCodegenBackend;
use crate::symbolic::symbolic_engine::Expr;
use nalgebra::{DMatrix, DVector};

fn lsode2_config() -> Lsode2ProblemConfig {
    Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.025,
        1e-7,
        1e-9,
    )
}

#[test]
fn family_types_are_available_from_the_stiff_api_boundary() {
    let _: Option<crate::numerical::StiffAPI::bdf::BdfSolverOptions> = None;
    let _: Option<crate::numerical::StiffAPI::radau::RadauConfig> = None;
    let _: Option<crate::numerical::StiffAPI::backward_euler::BeSolverOptions> = None;
    let _: Option<crate::numerical::StiffAPI::lsode2::Lsode2ProblemConfig> = None;
}

#[test]
fn lifecycle_snapshot_keeps_off_distinct_from_measured_zero() {
    let prepared = StiffSolverRequest::Lsode2 {
        config: lsode2_config(),
        logging_level: None,
    }
    .prepare(None)
    .unwrap();
    let snapshot = prepared.lifecycle_snapshot();
    assert_eq!(snapshot.solver, StiffSolverKind::Lsode2);
    assert_eq!(
        snapshot.stiff_context_preparations,
        StiffLifecycleMetric::Measured(1)
    );
    assert_eq!(
        snapshot.reprepare_reasons,
        StiffLifecycleMetric::Unsupported
    );
    let StiffLifecycleBackendSnapshot::Lsode2 {
        callback_backend_preparations,
        callback_backend_prepare_ms,
        bridge_backend_preparations,
        bridge_backend_prepare_ms,
    } = snapshot.backend
    else {
        panic!("expected LSODE2 route-native lifecycle data");
    };
    assert_eq!(
        callback_backend_preparations,
        StiffLifecycleMetric::NotRequested
    );
    assert_eq!(
        callback_backend_prepare_ms,
        StiffLifecycleMetric::NotRequested
    );
    assert_eq!(
        bridge_backend_preparations,
        StiffLifecycleMetric::NotRequested
    );
    assert_eq!(
        bridge_backend_prepare_ms,
        StiffLifecycleMetric::NotRequested
    );
}

#[test]
fn stiff_api_radau_events_survive_parameter_rebind_and_localize_terminal_root() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let problem = RadauProblem::new(vec![Expr::parse_expression("rate")], vec!["y".into()], "t")
        .with_parameter_names(vec!["rate".into(), "threshold".into()]);
    let mut solver = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig {
            t_bound: 1.0,
            first_step: Some(0.7),
            max_step: 1.0,
            ..RadauConfig::default()
        },
        initial_state: vec![0.0],
        parameters: vec![1.0, 0.4],
    }
    .prepare(None)
    .unwrap();
    solver
        .try_set_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-threshold"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
        )
        .unwrap();

    let attempt = solver.try_solve_with_parameter_values_in_interval_and_events_report(
        0.1,
        DVector::from_element(1, 0.0),
        0.8,
        DVector::from_vec(vec![1.0, 0.3]),
    );
    let solve_id = attempt.report.solve_id;
    let occurrences = attempt.event_occurrences.unwrap();
    assert_eq!(occurrences.len(), 1);
    assert_eq!(occurrences[0].id, "threshold");
    let outcome = attempt.report.result.unwrap();
    let StiffSolveOutcome::Radau(solution) = outcome else {
        panic!("expected Radau outcome")
    };
    let (times, states) = solution.output_trajectory().unwrap();
    assert!((times[times.len() - 1] - 0.4).abs() <= 1e-9);
    assert!((states[(0, states.ncols() - 1)] - 0.3).abs() <= 1e-9);
    let PreparedStiffSolver::Radau(prepared) = &mut solver else {
        panic!("expected prepared Radau route")
    };
    assert_eq!(prepared.parameters, vec![1.0, 0.3]);
    assert_eq!(prepared.solver().config().t0, 0.1);
    assert_eq!(prepared.solver().config().t_bound, 0.8);

    let failed_attempt = solver.try_solve_with_parameter_values_in_interval_and_events_report(
        2.0,
        DVector::from_element(1, 0.0),
        3.0,
        DVector::from_vec(vec![1.0]),
    );
    assert_ne!(failed_attempt.report.solve_id, solve_id);
    assert_eq!(failed_attempt.event_occurrences.unwrap(), Vec::new());
    assert!(matches!(
        failed_attempt.report.result,
        Err(StiffAttemptError::Solve(StiffSolveError::Radau(_)))
    ));
    let PreparedStiffSolver::Radau(prepared) = &solver else {
        panic!("expected prepared Radau route")
    };
    assert_eq!(prepared.parameters, vec![1.0, 0.3]);
    assert_eq!(prepared.initial_state, vec![0.0]);
    assert_eq!(prepared.solver().config().t0, 0.1);
    assert_eq!(prepared.solver().config().t_bound, 0.8);

    let invalid_interval_attempt = solver
        .try_solve_with_parameter_values_in_interval_and_events_report(
            2.0,
            DVector::from_element(1, 0.0),
            2.0,
            DVector::from_vec(vec![1.0, 0.3]),
        );
    assert_ne!(
        invalid_interval_attempt.report.solve_id,
        failed_attempt.report.solve_id
    );
    assert_eq!(
        invalid_interval_attempt.event_occurrences.unwrap(),
        Vec::new()
    );
    assert!(invalid_interval_attempt.report.result.is_err());
    let PreparedStiffSolver::Radau(prepared) = &solver else {
        panic!("expected prepared Radau route")
    };
    assert_eq!(prepared.solver().config().t0, 0.1);
    assert_eq!(prepared.solver().config().t_bound, 0.8);
}

#[test]
fn terminal_event_segments_reuse_prepared_callbacks_across_all_stiff_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![Expr::parse_expression("rate")];
    let state_names = vec!["y".to_string()];
    let parameter_names = vec!["rate".to_string(), "threshold".to_string()];
    let initial_state = DVector::from_element(1, 0.0);
    let initial_parameters = DVector::from_vec(vec![1.0, 0.4]);

    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        0.0,
        initial_state.clone(),
        1.2,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.1),
    )
    .with_equation_parameters(parameter_names.clone())
    .with_equation_parameter_values(initial_parameters.clone());
    let be = BeSolverOptions::new(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.05),
        0.0,
        1.2,
        initial_state.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), state_names.clone(), "t")
        .with_parameter_names(parameter_names.clone());
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        state_names,
        "t".into(),
        0.0,
        initial_state.clone(),
        1.2,
        0.1,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(parameter_names)
    .with_equation_parameter_values(initial_parameters.clone());
    lsode2.first_step = Some(0.1);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: vec!["rate".into(), "threshold".into()],
            parameter_values: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 1.2,
                first_step: Some(0.1),
                max_step: 0.1,
                ..RadauConfig::default()
            },
            initial_state: vec![0.0],
            parameters: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let events = || {
        vec![IvpEventDefinition::new(
            "threshold",
            Expr::parse_expression("y-threshold"),
            IvpEventDirection::Rising,
            true,
        )]
    };
    let event_options = IvpEventOptions::try_new(1e-9, 64, 4).unwrap();

    for request in requests {
        let mut prepared = request.prepare(None).unwrap();
        prepared
            .try_set_events(events(), event_options)
            .unwrap_or_else(|error| panic!("{:?} event setup failed: {error}", prepared.kind()));

        let first = prepared.try_solve_with_events_report(None);
        let first_id = first.report.solve_id;
        assert!(first.report.result.is_ok(), "{:?}", prepared.kind());
        assert_eq!(
            first.termination,
            Some(StiffAttemptTermination::TerminalEvent),
            "{:?}",
            prepared.kind()
        );
        let first_events = first.event_occurrences.unwrap();
        assert_eq!(first_events.len(), 1, "{:?}", prepared.kind());
        assert_eq!(first_events[0].id, "threshold");
        assert!(
            (first_events[0].time - 0.4).abs() <= 2e-7,
            "{:?}",
            prepared.kind()
        );
        assert!(
            (first_events[0].state[0] - 0.4).abs() <= 2e-7,
            "{:?}",
            prepared.kind()
        );

        let second = prepared.try_solve_with_parameter_values_in_interval_and_events_report(
            first_events[0].time,
            DVector::from_vec(first_events[0].state.clone()),
            1.2,
            DVector::from_vec(vec![0.5, 0.7]),
        );
        assert_ne!(second.report.solve_id, first_id, "{:?}", prepared.kind());
        assert!(second.report.result.is_ok(), "{:?}", prepared.kind());
        assert_eq!(
            second.termination,
            Some(StiffAttemptTermination::TerminalEvent),
            "{:?}",
            prepared.kind()
        );
        let second_events = second.event_occurrences.unwrap();
        assert_eq!(second_events.len(), 1, "{:?}", prepared.kind());
        assert_eq!(second_events[0].id, "threshold");
        assert!(
            (second_events[0].time - 1.0).abs() <= 2e-7,
            "{:?}",
            prepared.kind()
        );
        assert!(
            (second_events[0].state[0] - 0.7).abs() <= 2e-7,
            "{:?}",
            prepared.kind()
        );
    }
}

#[test]
fn terminal_event_on_hard_upper_bound_localizes_before_rhs_crosses_bound() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![Expr::parse_expression("2")];
    let states = vec!["y".to_string()];
    let seed = DVector::from_element(1, 0.9);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        states.clone(),
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.1),
    );
    let be = BeSolverOptions::new(
        rhs.clone(),
        states.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.1),
        0.0,
        1.0,
        seed.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), states.clone(), "t");
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        states,
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.1,
        1e-8,
        1e-10,
    );
    lsode2.first_step = Some(0.1);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 1.0,
                first_step: Some(0.1),
                max_step: 0.1,
                ..RadauConfig::default()
            },
            initial_state: seed.as_slice().to_vec(),
            parameters: Vec::new(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let event = || {
        vec![IvpEventDefinition::new(
            "upper",
            Expr::parse_expression("y-1"),
            IvpEventDirection::Rising,
            true,
        )]
    };
    let event_options = IvpEventOptions::try_new(1e-10, 100, 4).unwrap();

    for request in requests {
        let mut prepared = request
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
        let kind = prepared.kind();
        prepared
            .try_set_events(event(), event_options)
            .unwrap_or_else(|error| panic!("{kind:?} event setup failed: {error}"));

        let attempt = prepared.try_solve_with_events_report(None);
        assert!(
            attempt.report.result.is_ok(),
            "{kind:?} should stop at the bound event, got {:?}",
            attempt.report.result
        );
        assert_eq!(
            attempt.termination,
            Some(StiffAttemptTermination::TerminalEvent),
            "{kind:?}"
        );
        let occurrences = attempt.event_occurrences.unwrap();
        assert_eq!(occurrences.len(), 1, "{kind:?}");
        assert_eq!(occurrences[0].id, "upper");
        assert!((occurrences[0].time - 0.05).abs() <= 1e-9, "{kind:?}");
        assert!((occurrences[0].state[0] - 1.0).abs() <= 1e-10, "{kind:?}");

        if kind == StiffSolverKind::Radau {
            let outcome = attempt.report.result.unwrap();
            let StiffSolveOutcome::Radau(solution) = outcome else {
                panic!("expected Radau solution")
            };
            let (times, states) = solution.output_trajectory().unwrap();
            assert!((times[times.len() - 1] - 0.05).abs() <= 1e-9);
            assert!((states[(0, states.ncols() - 1)] - 1.0).abs() <= 1e-10);
        } else {
            attempt.report.result.unwrap();
            let trajectory = prepared.trajectory_view().unwrap();
            let last = trajectory.axis.len() - 1;
            assert!((trajectory.axis[last] - 0.05).abs() <= 1e-9, "{kind:?}");
            assert!(
                (trajectory.values[(last, 0)] - 1.0).abs() <= 1e-10,
                "{kind:?}"
            );
            assert!(
                trajectory
                    .values
                    .column(0)
                    .iter()
                    .all(|value| *value <= 1.0)
            );
        }
    }
}

#[test]
fn bdf_terminal_event_localizes_before_bound_at_shifted_time_origin() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let request = StiffSolverRequest::Bdf {
        options: BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("0.25")],
            vec!["y".into()],
            "t".into(),
            1000.0,
            DVector::from_element(1, 0.1),
            1004.2,
            0.1,
            1e-8,
            1e-10,
            None,
            false,
            None,
        ),
    };
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let mut prepared = request.prepare_with_state_bounds(None, bounds).unwrap();
    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-0.9"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 100, 1).unwrap(),
        )
        .unwrap();

    let attempt = prepared.try_solve_with_events_report(None);
    assert!(attempt.report.result.is_ok(), "{:?}", attempt.report.result);
    assert_eq!(
        attempt.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let occurrence = attempt.event_occurrences.unwrap().remove(0);
    assert!((occurrence.time - 1003.2).abs() <= 2e-8, "{occurrence:?}");
    assert!((occurrence.state[0] - 0.9).abs() <= 1e-10, "{occurrence:?}");
    let trajectory = prepared.trajectory_view().unwrap();
    assert!((trajectory.axis[trajectory.axis.len() - 1] - occurrence.time).abs() <= 1e-12);
    assert!((trajectory.values[(trajectory.values.nrows() - 1, 0)] - 0.9).abs() <= 1e-10);
}

#[test]
fn bdf_terminal_event_on_upper_bound_never_publishes_outside_state() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    for max_step in [0.005, 0.001] {
        let request = StiffSolverRequest::Bdf {
            options: BdfSolverOptions::for_bdf(
                vec![Expr::Const(2.0) / Expr::Var("alpha".into())],
                vec!["alpha".into()],
                "t".into(),
                0.0,
                DVector::from_element(1, 0.9),
                0.5,
                max_step,
                1e-8,
                1e-10,
                None,
                false,
                None,
            ),
        };
        let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
        let mut prepared = request
            .prepare_with_state_bounds(Some(&StiffPreset::default()), bounds)
            .unwrap();
        prepared
            .try_set_events(
                vec![IvpEventDefinition::new(
                    "alpha_completion",
                    Expr::Var("alpha".into()) - Expr::Const(1.0),
                    IvpEventDirection::Rising,
                    true,
                )],
                IvpEventOptions::try_new(1e-10, 64, 1).unwrap(),
            )
            .unwrap();

        let attempt = prepared.try_solve_with_events_report(None);
        assert!(attempt.report.result.is_ok(), "max_step={max_step}");
        assert_eq!(
            attempt.termination,
            Some(StiffAttemptTermination::TerminalEvent),
            "max_step={max_step}"
        );
        let event = attempt.event_occurrences.unwrap().remove(0);
        let trajectory = prepared.trajectory_view().unwrap();
        let endpoint_time = trajectory.axis[trajectory.axis.len() - 1];
        let endpoint = trajectory.values[(trajectory.values.nrows() - 1, 0)];
        assert!(
            event.state[0] <= 1.0,
            "event crossed hard upper bound: max_step={max_step}, event={event:?}"
        );
        assert!(
            endpoint <= 1.0,
            "published endpoint crossed hard upper bound: max_step={max_step}, endpoint={endpoint:.17e}"
        );
        assert!((event.state[0] - 1.0).abs() <= 2e-8, "{event:?}");
        assert!((endpoint - 1.0).abs() <= 2e-8, "{endpoint:.17e}");
        assert!((event.time - 0.0475).abs() <= 2e-8, "{event:?}");
        assert_eq!(endpoint_time, event.time, "max_step={max_step}");
        assert_eq!(endpoint, event.state[0], "max_step={max_step}");
    }
}

#[test]
fn bdf_pte_ramp_large_step_reaches_terminal_event_without_bound_failure() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = Expr::parse_expression(
        "8.62326986869796734e22*exp(-2.66053664205180132e5/(8.314*(298.15+(1.0/60.0)*t)))*alpha^1.1732470964151315*(1-alpha)^0.3868530962757617",
    );
    let options = BdfSolverOptions::for_bdf(
        vec![rhs.clone()],
        vec!["alpha".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.001),
        34500.0,
        34500.0,
        1e-8,
        1e-10,
        None,
        false,
        None,
    )
    .with_telemetry_mode(BdfTelemetryMode::Detailed);
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let event_options = IvpEventOptions::try_new(1e-10, 100, 1).unwrap();

    let mut detailed = StiffSolverRequest::Bdf { options }
        .prepare_with_state_bounds(None, bounds.clone())
        .unwrap();
    detailed
        .try_set_events(
            vec![IvpEventDefinition::new(
                "target",
                Expr::parse_expression("alpha-0.9999"),
                IvpEventDirection::Rising,
                true,
            )],
            event_options,
        )
        .unwrap();
    let detailed_attempt = detailed.try_solve_with_events_report(None);
    assert!(
        detailed_attempt.report.result.is_ok(),
        "{:?}",
        detailed_attempt.report.result
    );
    assert_eq!(
        detailed_attempt.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let occurrence = detailed_attempt.event_occurrences.unwrap().remove(0);
    assert!(
        (occurrence.state[0] - 0.9999).abs() <= 2e-8,
        "{occurrence:?}"
    );
    assert!(detailed.bdf_bound_failure_diagnostic().is_none());
}

#[test]
fn bdf_bound_failure_stage_snapshot_is_detailed_only() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;

    let build = |telemetry_mode| {
        BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-1")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1e-12),
            1.0,
            1.0,
            1e-8,
            1e-10,
            None,
            false,
            None,
        )
        .with_telemetry_mode(telemetry_mode)
    };
    let bounds = || IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();

    let mut counters = StiffSolverRequest::Bdf {
        options: build(BdfTelemetryMode::Counters),
    }
    .prepare_with_state_bounds(None, bounds())
    .unwrap();
    let counters_attempt = counters.try_solve_with_report(None);
    assert!(counters_attempt.result.is_err());
    assert!(counters.bdf_bound_failure_diagnostic().is_none());

    let mut detailed = StiffSolverRequest::Bdf {
        options: build(BdfTelemetryMode::Detailed),
    }
    .prepare_with_state_bounds(None, bounds())
    .unwrap();
    let detailed_attempt = detailed.try_solve_with_report(None);
    assert!(detailed_attempt.result.is_err());
    let diagnostic = detailed.bdf_bound_failure_diagnostic().unwrap_or_else(|| {
        panic!(
            "missing BDF bound diagnostic for {:?}",
            detailed_attempt.result
        )
    });
    assert_eq!(
        diagnostic.stage,
        crate::numerical::BDF::BDF_solver::BdfBoundFailureStage::Predictor
    );
    assert!(diagnostic.accepted_state[0] >= 0.0 && diagnostic.accepted_state[0] <= 1.0);
    assert!(diagnostic.predictor_state[0] < 0.0);
}

#[test]
fn bdf_pte_material_30_retries_out_of_bounds_newton_candidate() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = Expr::parse_expression(
        "8.62326986869796734e22*exp(-2.66053664205180132e5/(8.31446261815324*(298.15+(1.0/60.0)*t)))*alpha^0.3868530962757617*(1-alpha)^1.1732479864151315",
    );
    let options = BdfSolverOptions::for_bdf(
        vec![rhs],
        vec!["alpha".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.001),
        34_500.0,
        f64::INFINITY,
        1e-10,
        1e-8,
        None,
        false,
        None,
    )
    .with_telemetry_mode(BdfTelemetryMode::Detailed);
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare_with_state_bounds(None, bounds)
        .unwrap();
    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "target",
                Expr::parse_expression("alpha-0.9999"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 100, 1).unwrap(),
        )
        .unwrap();

    let attempt = prepared.try_solve_with_events_report(None);
    assert!(attempt.report.result.is_ok(), "{:?}", attempt.report.result);
    assert_eq!(
        attempt.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let occurrence = attempt.event_occurrences.unwrap().remove(0);
    assert!(
        (occurrence.state[0] - 0.9999).abs() <= 2e-8,
        "{occurrence:?}"
    );
}

#[test]
fn lsode2_pte_zero_order_full_formula_reaches_terminal_event() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};
    use crate::symbolic::ivp_telemetry::IvpTelemetry;

    let rhs = Expr::parse_expression(
        "3.07123012979371884e27*exp(-87320.0339991302753/(8.31446261815324*(298.15+(1.0/60.0)*t)))*alpha^n*(1-alpha)^m",
    );
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let config = Lsode2ProblemConfig::new(
        vec![rhs.clone()],
        vec!["alpha".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.001),
        34500.0,
        f64::INFINITY,
        1e-10,
        1e-8,
    )
    .with_equation_parameters(vec!["n".into(), "m".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![0.0, 0.0]))
    .with_telemetry(IvpTelemetry::detailed());
    let mut prepared = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare_with_state_bounds(None, bounds.clone())
    .unwrap();
    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "target",
                Expr::parse_expression("alpha-0.9999"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-20, 100, 1).unwrap(),
        )
        .unwrap();

    let attempt = prepared.try_solve_with_events_report(None);
    assert!(attempt.report.result.is_ok(), "{:?}", attempt.report.result);
    assert_eq!(
        attempt.termination,
        Some(StiffAttemptTermination::TerminalEvent),
        "full m=n=0 expression should reach the target without a native error-weight failure"
    );
    let occurrence = attempt.event_occurrences.unwrap().remove(0);
    assert!(
        (occurrence.state[0] - 0.9999).abs() <= 2e-9,
        "{occurrence:?}"
    );

    // Exercise the same zero-order expression with the reported tiny fixed
    // step without asking event localization to span more than one native
    // dense segment. The full-interval case above covers terminal events.
    let mut tiny_step_config = Lsode2ProblemConfig::new(
        vec![rhs],
        vec!["alpha".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.001),
        6e-13,
        1e-13,
        1e-10,
        1e-8,
    )
    .with_equation_parameters(vec!["n".into(), "m".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![0.0, 0.0]))
    .with_telemetry(IvpTelemetry::detailed());
    tiny_step_config.first_step = Some(1e-13);
    let mut tiny_step_solver = StiffSolverRequest::Lsode2 {
        config: tiny_step_config,
        logging_level: None,
    }
    .prepare_with_state_bounds(None, bounds)
    .unwrap();
    let tiny_step_attempt = tiny_step_solver.try_solve_with_events_report(None);
    assert!(
        tiny_step_attempt.report.result.is_ok(),
        "tiny fixed-step zero-order formula should not produce NaN error weights: {:?}",
        tiny_step_attempt.report.result
    );
    assert_eq!(
        tiny_step_attempt.termination,
        Some(StiffAttemptTermination::TimeBoundReached)
    );

    let mut tiny_step_event_config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression(
            "3.07123012979371884e27*exp(-87320.0339991302753/(8.31446261815324*(298.15+(1.0/60.0)*t)))*alpha^n*(1-alpha)^m",
        )],
        vec!["alpha".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.001),
        34500.0,
        1e-13,
        1e-10,
        1e-8,
    )
    .with_equation_parameters(vec!["n".into(), "m".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![0.0, 0.0]));
    tiny_step_event_config.first_step = Some(1e-13);
    let mut tiny_step_event_solver = StiffSolverRequest::Lsode2 {
        config: tiny_step_event_config,
        logging_level: None,
    }
    .prepare_with_state_bounds(
        None,
        IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap(),
    )
    .unwrap();
    tiny_step_event_solver
        .try_set_events(
            vec![IvpEventDefinition::new(
                "target",
                Expr::parse_expression("alpha-0.9999"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-20, 100, 1).unwrap(),
        )
        .unwrap();
    let tiny_step_event_attempt = tiny_step_event_solver.try_solve_with_events_report(None);
    assert!(
        tiny_step_event_attempt.report.result.is_ok(),
        "tiny fixed-step full-interval event localization should keep event scanning aligned with accepted dense output: {:?}",
        tiny_step_event_attempt.report.result
    );
    assert_eq!(
        tiny_step_event_attempt.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let tiny_step_occurrence = tiny_step_event_attempt
        .event_occurrences
        .as_ref()
        .and_then(|occurrences| occurrences.first())
        .expect("tiny-step terminal event should publish its occurrence");
    assert!(
        (tiny_step_occurrence.state[0] - 0.9999).abs() <= 2e-8,
        "tiny-step event state should be localized before the hard bound: {tiny_step_occurrence:?}"
    );
}

#[test]
fn lsode2_auto_localizes_terminal_bound_event_after_default_probe_cadence() {
    use crate::numerical::LSODE2::{
        Lsode2ControllerConfig, Lsode2NativeExecutionConfig, Lsode2ResidualJacobianSource,
        Lsode2SymbolicAssemblyBackend, Lsode2SymbolicExecutionMode,
    };
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    for assembly in [
        Lsode2SymbolicAssemblyBackend::ExprLegacy,
        Lsode2SymbolicAssemblyBackend::AtomView,
    ] {
        for probe_steps in [1, 5, 10, 19, 20, 1_000] {
            let mut config = Lsode2ProblemConfig::new(
                vec![Expr::parse_expression("2/y")],
                vec!["y".into()],
                "t".into(),
                0.0,
                DVector::from_element(1, 0.9),
                0.5,
                0.002,
                1e-8,
                1e-10,
            )
            .with_automatic_adams_bdf_controller()
            .with_native_execution(Lsode2NativeExecutionConfig::native_solve(2_000, 2_000))
            .with_residual_jacobian_source(Lsode2ResidualJacobianSource::Symbolic {
                assembly,
                execution: Lsode2SymbolicExecutionMode::LambdifyExpr,
            });
            config.first_step = Some(0.002);
            config.telemetry = crate::symbolic::ivp_telemetry::IvpTelemetry::detailed();
            config.controller = Lsode2ControllerConfig::automatic_adams_bdf()
                .with_method_switch_probe_steps(probe_steps);

            let mut prepared = StiffSolverRequest::Lsode2 {
                config,
                logging_level: None,
            }
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
            prepared
                .try_set_events(
                    vec![IvpEventDefinition::new(
                        "upper",
                        Expr::parse_expression("y-1"),
                        IvpEventDirection::Rising,
                        true,
                    )],
                    IvpEventOptions::try_new(1e-10, 64, 1).unwrap(),
                )
                .unwrap();

            let attempt = prepared.try_solve_with_events_report(None);
            assert!(
                attempt.report.result.is_ok(),
                "Auto {assembly:?} probe={probe_steps} should localize the bound event: {:?}",
                attempt.report.result
            );
            assert_eq!(
                attempt.termination,
                Some(StiffAttemptTermination::TerminalEvent),
                "assembly={assembly:?}, probe={probe_steps}"
            );
            let event = attempt.event_occurrences.unwrap().remove(0);
            assert!((event.time - 0.0475).abs() <= 2e-7);
            assert!((event.state[0] - 1.0).abs() <= 1e-10);
            assert!(attempt.report.telemetry.is_some());

            let trajectory = prepared.trajectory_view().unwrap();
            let last = trajectory.axis.len() - 1;
            assert!((trajectory.axis[last] - event.time).abs() <= 1e-12);
            assert!((trajectory.values[(last, 0)] - 1.0).abs() <= 1e-10);
            assert!(
                trajectory
                    .axis
                    .as_slice()
                    .windows(2)
                    .all(|pair| { pair[1] - pair[0] <= 0.002 + 1e-12 })
            );
        }
    }
}

#[test]
fn lsode2_bound_failure_attempt_report_includes_native_telemetry() {
    let mut config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("2/y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.9),
        0.5,
        0.002,
        1e-8,
        1e-10,
    )
    .with_automatic_adams_bdf_controller()
    .with_native_execution(
        crate::numerical::LSODE2::Lsode2NativeExecutionConfig::native_solve(2_000, 2_000),
    );
    config.first_step = Some(0.002);
    config.telemetry = crate::symbolic::ivp_telemetry::IvpTelemetry::detailed();
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let mut prepared = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare_with_state_bounds(None, bounds)
    .unwrap();

    let attempt = prepared.try_solve_with_report(None);
    assert!(matches!(
        attempt.result,
        Err(StiffAttemptError::Solve(StiffSolveError::Lsode2(
            crate::numerical::LSODE2::Lsode2Error::StateBoundViolation(_)
        )))
    ));
    let telemetry = attempt
        .telemetry
        .expect("a started native failure report should carry the available snapshot");
    let StiffTelemetrySnapshot::Lsode2 { native, .. } = telemetry.snapshot else {
        panic!("expected LSODE2 native telemetry");
    };
    assert!(native.native_step_attempts > 0);
    assert!(attempt.partial_trajectory.is_some());
}

#[test]
fn nonlinear_terminal_event_on_hard_bound_uses_native_accepted_segment() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![Expr::parse_expression("y")];
    let states = vec!["y".to_string()];
    let seed = DVector::from_element(1, 0.5);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        states.clone(),
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.1,
        1e-9,
        1e-11,
        None,
        false,
        Some(0.1),
    );
    let be = BeSolverOptions::new(
        rhs.clone(),
        states.clone(),
        "t".into(),
        1e-10,
        20,
        Some(1e-3),
        0.0,
        1.0,
        seed.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), states.clone(), "t");
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        states,
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.1,
        1e-9,
        1e-11,
    );
    lsode2.first_step = Some(0.1);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 1.0,
                first_step: Some(0.1),
                max_step: 0.1,
                ..RadauConfig::default()
            },
            initial_state: seed.as_slice().to_vec(),
            parameters: Vec::new(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let event = || {
        vec![IvpEventDefinition::new(
            "upper",
            Expr::parse_expression("y-1"),
            IvpEventDirection::Rising,
            true,
        )]
    };
    let event_options = IvpEventOptions::try_new(1e-9, 100, 4).unwrap();
    let exact_event_time = 2.0_f64.ln();

    for request in requests {
        let mut prepared = request
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
        let kind = prepared.kind();
        prepared
            .try_set_events(event(), event_options)
            .unwrap_or_else(|error| panic!("{kind:?} event setup failed: {error}"));

        let attempt = prepared.try_solve_with_events_report(None);
        assert!(
            attempt.report.result.is_ok(),
            "{kind:?} should stop on the nonlinear bound event, got {:?}",
            attempt.report.result
        );
        assert_eq!(
            attempt.termination,
            Some(StiffAttemptTermination::TerminalEvent),
            "{kind:?}"
        );
        let occurrence = attempt
            .event_occurrences
            .as_ref()
            .and_then(|occurrences| occurrences.first())
            .unwrap_or_else(|| panic!("{kind:?} did not report the terminal occurrence"));
        assert_eq!(occurrence.id, "upper");
        assert!(
            (occurrence.time - exact_event_time).abs() <= 2e-3,
            "{kind:?} event time {} differs from exact {exact_event_time}",
            occurrence.time
        );
        assert!((occurrence.state[0] - 1.0).abs() <= 1e-9, "{kind:?}");
        let event_time = occurrence.time;

        if kind == StiffSolverKind::Radau {
            let outcome = attempt.report.result.unwrap();
            let StiffSolveOutcome::Radau(solution) = outcome else {
                panic!("expected Radau solution")
            };
            let (times, states) = solution.output_trajectory().unwrap();
            let last = times.len() - 1;
            assert!((times[last] - event_time).abs() <= 1e-12);
            assert!((states[(0, last)] - 1.0).abs() <= 1e-9);
            assert!(states.iter().all(|value| *value <= 1.0));
        } else {
            attempt.report.result.unwrap();
            let trajectory = prepared.trajectory_view().unwrap();
            let last = trajectory.axis.len() - 1;
            assert!((trajectory.axis[last] - event_time).abs() <= 1e-12);
            assert!((trajectory.values[(last, 0)] - 1.0).abs() <= 1e-9);
            assert!(
                trajectory
                    .values
                    .column(0)
                    .iter()
                    .all(|value| *value <= 1.0)
            );
        }
    }
}

#[test]
fn bdf_nonlinear_bound_events_localize_across_fresh_rebound_segments() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let options = BdfSolverOptions::for_bdf(
        vec![
            Expr::parse_expression("2*p0/y0"),
            Expr::parse_expression("0.5*p1/y1"),
        ],
        vec!["y0".into(), "y1".into()],
        "t".into(),
        0.0,
        DVector::from_vec(vec![0.9, 0.8]),
        0.5,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        None,
    )
    .with_equation_parameters(vec!["p0".into(), "p1".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![1.0, 1.0]));
    let bounds =
        IvpStateBounds::try_new(vec![Some(0.0), Some(0.0)], vec![Some(1.0), Some(1.0)]).unwrap();
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare_with_state_bounds(None, bounds)
        .unwrap();
    let event_options = IvpEventOptions::try_new(1e-10, 100, 4).unwrap();

    prepared
        .try_set_events(
            vec![
                IvpEventDefinition::new(
                    "upper_y0",
                    Expr::parse_expression("y0-1"),
                    IvpEventDirection::Rising,
                    true,
                ),
                IvpEventDefinition::new(
                    "upper_y1",
                    Expr::parse_expression("y1-1"),
                    IvpEventDirection::Rising,
                    true,
                ),
            ],
            event_options,
        )
        .unwrap();

    let first = prepared.try_solve_with_parameter_values_in_interval_and_events_report(
        0.0,
        DVector::from_vec(vec![0.9, 0.8]),
        0.5,
        DVector::from_vec(vec![1.0, 1.0]),
    );
    assert!(first.report.result.is_ok(), "{:?}", first.report.result);
    assert_eq!(
        first.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let first_events = first.event_occurrences.unwrap();
    assert_eq!(first_events.len(), 1);
    assert_eq!(first_events[0].id, "upper_y0");
    assert!((first_events[0].time - 0.0475).abs() <= 2e-8);
    assert!((first_events[0].state[0] - 1.0).abs() <= 1e-10);
    assert!(first_events[0].state.iter().all(|value| *value <= 1.0));

    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "upper_y1",
                Expr::parse_expression("y1-1"),
                IvpEventDirection::Rising,
                true,
            )],
            event_options,
        )
        .unwrap();
    let second = prepared.try_solve_with_parameter_values_in_interval_and_events_report(
        first_events[0].time,
        DVector::from_vec(first_events[0].state.clone()),
        0.5,
        DVector::from_vec(vec![0.0, 1.0]),
    );
    assert_ne!(second.report.solve_id, first.report.solve_id);
    assert!(second.report.result.is_ok(), "{:?}", second.report.result);
    assert_eq!(
        second.termination,
        Some(StiffAttemptTermination::TerminalEvent)
    );
    let second_events = second.event_occurrences.unwrap();
    assert_eq!(second_events.len(), 1);
    assert_eq!(second_events[0].id, "upper_y1");
    assert!(
        (second_events[0].time - 0.36).abs() <= 5e-8,
        "event time={} differs from analytic time 0.36",
        second_events[0].time
    );
    assert!((second_events[0].state[0] - 1.0).abs() <= 1e-10);
    assert!((second_events[0].state[1] - 1.0).abs() <= 1e-10);
    assert!(second_events[0].state.iter().all(|value| *value <= 1.0));

    let trajectory = prepared.trajectory_view().unwrap();
    let last = trajectory.axis.len() - 1;
    assert!((trajectory.axis[last] - second_events[0].time).abs() <= 1e-12);
    assert!((trajectory.values[(last, 0)] - second_events[0].state[0]).abs() <= 1e-12);
    assert!((trajectory.values[(last, 1)] - second_events[0].state[1]).abs() <= 1e-12);
    assert!(trajectory.values.iter().all(|value| *value <= 1.0));
}

#[test]
fn bound_events_then_fresh_parameter_rebind_are_attempt_scoped_across_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![
        Expr::parse_expression("2*p1"),
        Expr::parse_expression("0.5*p2"),
    ];
    let states = vec!["y1".to_string(), "y2".to_string()];
    let parameters = vec!["p1".to_string(), "p2".to_string()];
    let seed = DVector::from_vec(vec![0.9, 0.9]);
    let initial_parameters = DVector::from_vec(vec![1.0, 1.0]);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        states.clone(),
        "t".into(),
        0.0,
        seed.clone(),
        0.5,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.1),
    )
    .with_equation_parameters(parameters.clone())
    .with_equation_parameter_values(initial_parameters.clone());
    let be = BeSolverOptions::new(
        rhs.clone(),
        states.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.1),
        0.0,
        0.5,
        seed.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), states.clone(), "t")
        .with_parameter_names(parameters.clone());
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        states,
        "t".into(),
        0.0,
        seed.clone(),
        0.5,
        0.1,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(parameters)
    .with_equation_parameter_values(initial_parameters.clone());
    lsode2.first_step = Some(0.1);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: vec!["p1".into(), "p2".into()],
            parameter_values: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 0.5,
                first_step: Some(0.1),
                max_step: 0.1,
                ..RadauConfig::default()
            },
            initial_state: seed.as_slice().to_vec(),
            parameters: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let bounds =
        IvpStateBounds::try_new(vec![Some(0.0), Some(0.0)], vec![Some(1.0), Some(1.0)]).unwrap();
    let definitions = || {
        vec![
            IvpEventDefinition::new(
                "upper_y1",
                Expr::parse_expression("y1-1"),
                IvpEventDirection::Rising,
                true,
            ),
            IvpEventDefinition::new(
                "upper_y2",
                Expr::parse_expression("y2-1"),
                IvpEventDirection::Rising,
                true,
            ),
        ]
    };
    let event_options = IvpEventOptions::try_new(1e-9, 100, 4).unwrap();

    for request in requests {
        let mut prepared = request
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
        let kind = prepared.kind();
        prepared
            .try_set_events(definitions(), event_options)
            .unwrap_or_else(|error| panic!("{kind:?} event setup failed: {error}"));

        let first = prepared.try_solve_with_parameter_values_in_interval_and_events_report(
            0.0,
            seed.clone(),
            0.5,
            initial_parameters.clone(),
        );
        let first_id = first.report.solve_id;
        assert!(
            first.report.result.is_ok(),
            "{kind:?}: {:?}",
            first.report.result
        );
        assert_eq!(
            first.termination,
            Some(StiffAttemptTermination::TerminalEvent)
        );
        let first_events = first.event_occurrences.unwrap();
        assert_eq!(first_events.len(), 1, "{kind:?}");
        assert_eq!(first_events[0].id, "upper_y1");
        assert!((first_events[0].time - 0.05).abs() <= 1e-8, "{kind:?}");
        assert!((first_events[0].state[0] - 1.0).abs() <= 1e-9, "{kind:?}");

        let second = prepared.try_solve_with_parameter_values_in_interval_and_events_report(
            first_events[0].time,
            DVector::from_vec(first_events[0].state.clone()),
            0.5,
            DVector::from_vec(vec![0.0, 1.0]),
        );
        assert_ne!(second.report.solve_id, first_id, "{kind:?}");
        assert!(
            second.report.result.is_ok(),
            "{kind:?}: {:?}",
            second.report.result
        );
        assert_eq!(
            second.termination,
            Some(StiffAttemptTermination::TerminalEvent)
        );
        let second_events = second.event_occurrences.unwrap();
        assert_eq!(
            second_events.len(),
            1,
            "{kind:?} stale event occurrence leaked"
        );
        assert_eq!(second_events[0].id, "upper_y2");
        assert!((second_events[0].time - 0.2).abs() <= 1e-8, "{kind:?}");
        assert!((second_events[0].state[0] - 1.0).abs() <= 1e-9, "{kind:?}");
        assert!((second_events[0].state[1] - 1.0).abs() <= 1e-9, "{kind:?}");
        assert!(second_events[0].state.iter().all(|value| *value <= 1.0));
    }
}

#[test]
fn independent_cancellable_rebind_attempts_keep_events_and_bounds_across_all_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![Expr::parse_expression("rate")];
    let states = vec!["y".to_string()];
    let rate_names = vec!["rate".to_string()];
    let seed = DVector::from_element(1, 0.1);
    let seed_rate = DVector::from_element(1, 0.2);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        states.clone(),
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.05,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.02),
    )
    .with_equation_parameters(rate_names.clone())
    .with_equation_parameter_values(seed_rate.clone());
    let be = BeSolverOptions::new(
        rhs.clone(),
        states.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.02),
        0.0,
        1.0,
        seed.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), states.clone(), "t")
        .with_parameter_names(rate_names.clone());
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        states,
        "t".into(),
        0.0,
        seed.clone(),
        1.0,
        0.02,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(rate_names)
    .with_equation_parameter_values(seed_rate.clone());
    lsode2.first_step = Some(0.02);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: vec!["rate".into()],
            parameter_values: seed_rate.as_slice().to_vec(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 1.0,
                first_step: Some(0.02),
                max_step: 0.02,
                ..RadauConfig::default()
            },
            initial_state: seed.as_slice().to_vec(),
            parameters: seed_rate.as_slice().to_vec(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let event_options = IvpEventOptions::try_new(1e-9, 64, 4).unwrap();
    let cancellation_polls = [4, 5, 6, 5];

    for (request, cancellation_poll) in requests.into_iter().zip(cancellation_polls) {
        let mut prepared = request
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
        let kind = prepared.kind();
        prepared
            .try_set_events(
                vec![IvpEventDefinition::new(
                    "quarter",
                    Expr::parse_expression("y-0.25"),
                    IvpEventDirection::Rising,
                    false,
                )],
                event_options,
            )
            .unwrap_or_else(|error| panic!("{kind:?} event setup failed: {error}"));

        let cancelled_before_start = CancellationToken::new();
        cancelled_before_start.cancel();
        let before_start = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_vec(vec![f64::NAN]),
                1.0,
                DVector::zeros(0),
                Some(cancelled_before_start),
            );
        assert_eq!(
            before_start.report.cancellation_at_return,
            StiffCancellationDisposition::CancelledBeforeStart,
            "{kind:?}"
        );
        assert!(matches!(
            before_start.report.result,
            Err(StiffAttemptError::Cancelled(
                StiffCancellationError::BeforeStart { .. }
            ))
        ));
        assert!(before_start.report.telemetry.is_none(), "{kind:?}");
        assert!(before_start.report.partial_trajectory.is_none(), "{kind:?}");
        assert_eq!(before_start.event_occurrences, Some(Vec::new()), "{kind:?}");

        let attempt_a = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_element(1, 0.1),
                1.0,
                DVector::from_element(1, 0.2),
                None,
            );
        let attempt_a_id = attempt_a.report.solve_id;
        assert!(
            attempt_a.report.result.is_ok(),
            "{kind:?}: {:?}",
            attempt_a.report.result
        );
        assert_eq!(
            attempt_a.termination,
            Some(StiffAttemptTermination::TimeBoundReached),
            "{kind:?}"
        );
        assert_eq!(
            attempt_a.event_occurrences.as_ref().unwrap().len(),
            1,
            "{kind:?}"
        );
        assert!(attempt_a.report.telemetry.is_some(), "{kind:?}");
        if kind == StiffSolverKind::Lsode2 {
            let delta = attempt_a
                .lsode2_delta
                .as_ref()
                .expect("LSODE2 attempt report should expose per-call telemetry delta");
            assert_eq!(delta.scope, StiffTelemetryScope::AttemptAndPreparation);
            assert!(delta.native_solve_calls >= 1);
        } else {
            assert!(attempt_a.lsode2_delta.is_none(), "{kind:?}");
        }

        let attempt_b = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_element(1, 0.9),
                1.0,
                DVector::from_element(1, 1.0),
                None,
            );
        assert_ne!(attempt_b.report.solve_id, attempt_a_id, "{kind:?}");
        assert!(attempt_b.report.result.is_err(), "{kind:?}");
        assert_eq!(attempt_b.termination, None, "{kind:?}");
        assert!(
            attempt_b.event_occurrences.as_ref().unwrap().is_empty(),
            "{kind:?}"
        );
        assert_eq!(
            attempt_b
                .report
                .telemetry
                .as_ref()
                .map(|telemetry| telemetry.solve_id),
            Some(attempt_b.report.solve_id),
            "{kind:?} failure telemetry must be scoped to this attempt"
        );
        let failed_partial = attempt_b
            .report
            .partial_trajectory
            .as_ref()
            .unwrap_or_else(|| {
                panic!(
                    "{kind:?} bounds failure should expose a diagnostic partial trajectory: {:?}",
                    attempt_b.report.result
                )
            });
        assert_eq!(
            failed_partial.solve_id, attempt_b.report.solve_id,
            "{kind:?}"
        );

        let attempt_c = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_element(1, 0.2),
                1.0,
                DVector::from_element(1, 0.1),
                None,
            );
        assert_ne!(
            attempt_c.report.solve_id, attempt_b.report.solve_id,
            "{kind:?}"
        );
        assert!(
            attempt_c.report.result.is_ok(),
            "{kind:?}: {:?}",
            attempt_c.report.result
        );
        assert_eq!(
            attempt_c.event_occurrences.as_ref().unwrap().len(),
            1,
            "{kind:?} stale or missing event history"
        );

        let token = CancellationToken::new();
        token.cancel_on_nth_poll_for_test(cancellation_poll);
        let cancelled_during = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_element(1, 0.1),
                1.0,
                DVector::from_element(1, 0.05),
                Some(token),
            );
        assert!(
            matches!(
                cancelled_during.report.result,
                Err(StiffAttemptError::Cancelled(_))
            ),
            "{kind:?}: {:?}",
            cancelled_during.report.result
        );
        assert_eq!(
            cancelled_during.report.cancellation_at_return,
            StiffCancellationDisposition::ObservedBySolver,
            "{kind:?}"
        );
        assert!(
            cancelled_during
                .event_occurrences
                .as_ref()
                .is_some_and(Vec::is_empty),
            "{kind:?} event occurrences leaked from an earlier attempt"
        );
        let partial = cancelled_during
            .report
            .partial_trajectory
            .as_ref()
            .expect("in-flight cancellation should expose diagnostic-only progress");
        assert_eq!(
            partial.solve_id, cancelled_during.report.solve_id,
            "{kind:?}"
        );

        let retry = prepared
            .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
                0.0,
                DVector::from_element(1, 0.2),
                1.0,
                DVector::from_element(1, 0.1),
                None,
            );
        assert!(
            retry.report.result.is_ok(),
            "{kind:?}: {:?}",
            retry.report.result
        );
        assert_ne!(
            retry.report.solve_id, cancelled_during.report.solve_id,
            "{kind:?}"
        );
        assert_eq!(
            retry.event_occurrences.as_ref().unwrap().len(),
            1,
            "{kind:?}"
        );
    }
}

#[test]
fn transactional_segments_publish_only_success_and_retry_from_committed_event_state() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let initial_parameters = DVector::from_vec(vec![1.0, 0.4]);
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("rate")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.0),
        1.2,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.1),
    )
    .with_equation_parameters(vec!["rate".into(), "threshold".into()])
    .with_equation_parameter_values(initial_parameters.clone());
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF callback graph should prepare once");
    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-threshold"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
        )
        .unwrap();
    let mut session = StiffSegmentSession::new(
        prepared,
        0.0,
        DVector::from_element(1, 0.0),
        initial_parameters.clone(),
    )
    .unwrap();

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let before_start = session.try_advance(1.2, initial_parameters.clone(), Some(cancelled));
    assert!(matches!(
        before_start.result,
        Err(StiffAttemptError::Cancelled(
            StiffCancellationError::BeforeStart {
                solver: StiffSolverKind::Bdf
            }
        ))
    ));
    assert_eq!(
        before_start.cancellation,
        StiffCancellationDisposition::CancelledBeforeStart
    );
    assert!(session.last_committed_solution().is_none());
    assert_eq!(session.committed_parameter_values(), &initial_parameters);

    let first = session.try_advance(1.2, initial_parameters.clone(), None);
    let first_id = first.solve_id;
    assert!(first.result.is_ok(), "first segment: {:?}", first.result);
    let first_events = first.event_occurrences.unwrap();
    assert_eq!(first_events.len(), 1);
    assert!((first_events[0].time - 0.4).abs() <= 2e-7);
    let committed_before_failure = session.last_committed_solution().unwrap().clone();
    let committed_endpoint = first_events[0].time;

    let failed = session.try_advance(1.2, DVector::from_vec(vec![f64::NAN, 0.7]), None);
    assert_ne!(failed.solve_id, first_id);
    assert!(failed.result.is_err());
    assert_eq!(
        session.last_committed_solution(),
        Some(&committed_before_failure),
        "failed candidate must not replace the published trajectory"
    );
    assert_eq!(session.committed_parameter_values(), &initial_parameters);
    assert!(failed.partial_trajectory.as_ref().is_none_or(|partial| {
        partial.solve_id == failed.solve_id && partial.axis[0] >= committed_endpoint - 1e-8
    }));

    let retry = session.try_advance(1.2, DVector::from_vec(vec![0.5, 0.7]), None);
    assert_ne!(retry.solve_id, failed.solve_id);
    assert!(retry.result.is_ok(), "retry: {:?}", retry.result);
    assert_eq!(session.committed_parameter_values().as_slice(), &[0.5, 0.7]);
    let committed = session.last_committed_solution().unwrap();
    assert!((committed.x_mesh[0] - committed_endpoint).abs() <= 2e-7);
    assert!((committed.x_mesh[committed.x_mesh.len() - 1] - 1.0).abs() <= 2e-7);
    let retry_events = retry.event_occurrences.unwrap();
    assert_eq!(retry_events.len(), 1);
    assert!((retry_events[0].time - 1.0).abs() <= 2e-7);
    assert_eq!(
        session.committed_event_occurrences().unwrap(),
        retry_events.as_slice()
    );
    session.clear_events();
    assert_eq!(
        session.committed_event_occurrences().unwrap(),
        retry_events.as_slice(),
        "disabling future monitoring must not erase committed event data"
    );
}

#[test]
fn transactional_failure_then_retry_is_isolated_across_all_stiff_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let rhs = vec![Expr::parse_expression("1/(2-rate)")];
    let state_names = vec!["y".to_string()];
    let parameter_names = vec!["rate".to_string(), "threshold".to_string()];
    let initial_state = DVector::from_element(1, 0.0);
    let initial_parameters = DVector::from_vec(vec![1.0, 0.4]);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        0.0,
        initial_state.clone(),
        1.2,
        0.1,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.1),
    )
    .with_equation_parameters(parameter_names.clone())
    .with_equation_parameter_values(initial_parameters.clone());
    let be = BeSolverOptions::new(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.05),
        0.0,
        1.2,
        initial_state.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), state_names.clone(), "t")
        .with_parameter_names(parameter_names.clone());
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        state_names,
        "t".into(),
        0.0,
        initial_state.clone(),
        1.2,
        0.1,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(parameter_names)
    .with_equation_parameter_values(initial_parameters.clone());
    lsode2.first_step = Some(0.1);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: vec!["rate".into(), "threshold".into()],
            parameter_values: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 1.2,
                first_step: Some(0.1),
                max_step: 0.1,
                ..RadauConfig::default()
            },
            initial_state: vec![0.0],
            parameters: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let event_options = IvpEventOptions::try_new(1e-9, 64, 4).unwrap();

    for request in requests {
        let mut prepared = request.prepare(None).unwrap();
        let kind = prepared.kind();
        prepared
            .try_set_events(
                vec![IvpEventDefinition::new(
                    "threshold",
                    Expr::parse_expression("y-threshold"),
                    IvpEventDirection::Rising,
                    true,
                )],
                event_options,
            )
            .unwrap_or_else(|error| panic!("{kind:?} event preparation failed: {error}"));
        let mut session = StiffSegmentSession::new(
            prepared,
            0.0,
            initial_state.clone(),
            initial_parameters.clone(),
        )
        .unwrap();

        let first = session.try_advance(1.2, initial_parameters.clone(), None);
        assert!(
            first.result.is_ok(),
            "{kind:?} first segment: {:?}",
            first.result
        );
        let first_id = first.solve_id;
        let first_events = first.event_occurrences.unwrap();
        assert_eq!(first_events.len(), 1, "{kind:?}");
        assert!((first_events[0].time - 0.4).abs() <= 2e-6, "{kind:?}");
        let published = session.last_committed_solution().unwrap().clone();
        let cancelled_token = CancellationToken::new();
        cancelled_token.cancel();
        let cancelled = session.try_advance(
            1.2,
            DVector::from_vec(vec![0.25, 0.6]),
            Some(cancelled_token),
        );
        assert_ne!(cancelled.solve_id, first_id, "{kind:?}");
        assert!(matches!(
            cancelled.result,
            Err(StiffAttemptError::Cancelled(
                StiffCancellationError::BeforeStart { .. }
            ))
        ));
        assert_eq!(
            session.last_committed_solution(),
            Some(&published),
            "{kind:?} pre-cancelled rebind changed committed output"
        );
        assert_eq!(
            session.committed_parameter_values(),
            &initial_parameters,
            "{kind:?}"
        );
        assert_eq!(
            session.committed_event_occurrences().unwrap(),
            first_events.as_slice(),
            "{kind:?} pre-cancelled rebind changed committed events"
        );

        let failed = session.try_advance(1.2, DVector::from_vec(vec![2.0, 0.7]), None);
        assert_ne!(failed.solve_id, first_id, "{kind:?}");
        assert!(
            failed.result.is_err(),
            "{kind:?} domain-failing candidate unexpectedly succeeded"
        );
        assert_eq!(
            session.last_committed_solution(),
            Some(&published),
            "{kind:?}"
        );
        assert_eq!(
            session.committed_parameter_values(),
            &initial_parameters,
            "{kind:?}"
        );
        if let Some(partial) = &failed.partial_trajectory {
            assert_eq!(partial.solve_id, failed.solve_id, "{kind:?}");
            assert!(partial.axis[0] >= first_events[0].time - 2e-6, "{kind:?}");
        }

        let retry = session.try_advance(1.2, DVector::from_vec(vec![0.5, 0.7]), None);
        assert_ne!(retry.solve_id, failed.solve_id, "{kind:?}");
        assert!(retry.result.is_ok(), "{kind:?} retry: {:?}", retry.result);
        let retry_events = retry.event_occurrences.unwrap();
        assert_eq!(retry_events.len(), 1, "{kind:?}");
        let expected_retry_event_time = 0.4 + (0.7 - 0.4) / (1.0 / (2.0 - 0.5));
        assert!(
            (retry_events[0].time - expected_retry_event_time).abs() <= 3e-6,
            "{kind:?}"
        );
        assert_eq!(
            session.committed_event_occurrences().unwrap(),
            retry_events.as_slice()
        );
        assert_eq!(session.committed_parameter_values().as_slice(), &[0.5, 0.7]);
        let committed = session.last_committed_solution().unwrap();
        assert!(
            (committed.x_mesh[committed.x_mesh.len() - 1] - expected_retry_event_time).abs()
                <= 3e-6,
            "{kind:?}"
        );
    }
}

#[test]
fn transactional_segments_preserve_commit_on_inflight_cancellation_all_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let rhs = vec![Expr::parse_expression("rate")];
    let state_names = vec!["y".to_string()];
    let parameter_names = vec!["rate".to_string()];
    let initial_state = DVector::from_element(1, 0.0);
    let initial_parameters = DVector::from_element(1, 1.0);
    let bdf = BdfSolverOptions::for_bdf(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        0.0,
        initial_state.clone(),
        0.3,
        0.01,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(parameter_names.clone())
    .with_equation_parameter_values(initial_parameters.clone());
    let be = BeSolverOptions::new(
        rhs.clone(),
        state_names.clone(),
        "t".into(),
        1e-10,
        20,
        Some(0.01),
        0.0,
        0.3,
        initial_state.clone(),
    );
    let radau = RadauProblem::new(rhs.clone(), state_names.clone(), "t")
        .with_parameter_names(parameter_names.clone());
    let mut lsode2 = Lsode2ProblemConfig::new(
        rhs,
        state_names,
        "t".into(),
        0.0,
        initial_state.clone(),
        0.3,
        0.01,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(parameter_names)
    .with_equation_parameter_values(initial_parameters.clone())
    .with_automatic_adams_bdf_controller();
    lsode2.first_step = Some(0.01);

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: vec!["rate".into()],
            parameter_values: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 0.3,
                first_step: Some(0.01),
                max_step: 0.01,
                ..RadauConfig::default()
            },
            initial_state: vec![0.0],
            parameters: initial_parameters.as_slice().to_vec(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];
    let cancellation_poll_fallback = [4, 5, 6, 5];
    let preset = StiffPreset::default().with_telemetry(SolverTelemetryMode::Detailed);

    for (request, _fallback_poll) in requests.into_iter().zip(cancellation_poll_fallback) {
        let prepared = request.prepare(Some(&preset)).unwrap();
        let kind = prepared.kind();
        let lifecycle = prepared.lifecycle_snapshot();
        assert_eq!(
            lifecycle.stiff_context_preparations,
            StiffLifecycleMetric::Measured(1),
            "{kind:?} context count is structural, not WSS-derived"
        );
        assert_eq!(
            lifecycle.reprepare_reasons,
            StiffLifecycleMetric::Unsupported,
            "{kind:?} must not infer a native rebuild reason"
        );
        match (&kind, &lifecycle.backend) {
            (
                StiffSolverKind::Bdf,
                StiffLifecycleBackendSnapshot::Bdf {
                    generated_backend_preparations: StiffLifecycleMetric::Measured(_),
                    generated_backend_prepare_ms: StiffLifecycleMetric::Measured(_),
                },
            )
            | (
                StiffSolverKind::BackwardEuler,
                StiffLifecycleBackendSnapshot::BackwardEuler {
                    generated_backend_preparations: StiffLifecycleMetric::Measured(_),
                    generated_backend_prepare_ms: StiffLifecycleMetric::Measured(_),
                },
            )
            | (
                StiffSolverKind::Lsode2,
                StiffLifecycleBackendSnapshot::Lsode2 {
                    callback_backend_preparations: StiffLifecycleMetric::Measured(_),
                    callback_backend_prepare_ms: StiffLifecycleMetric::Measured(_),
                    ..
                },
            ) => {}
            (
                StiffSolverKind::Radau,
                StiffLifecycleBackendSnapshot::Radau {
                    frontend_preparations: StiffLifecycleMetric::NotCollectedYet,
                    preparation_ms: StiffLifecycleMetric::NotCollectedYet,
                    native_backend_preparations: StiffLifecycleMetric::Unsupported,
                },
            ) => {}
            _ => panic!("{kind:?} lifecycle availability/route mismatch: {lifecycle:?}"),
        }
        let mut session = StiffSegmentSession::new(
            prepared,
            0.0,
            initial_state.clone(),
            initial_parameters.clone(),
        )
        .unwrap();
        assert_eq!(
            session.lifecycle_snapshot().stiff_context_preparations,
            StiffLifecycleMetric::Measured(1),
            "{kind:?} lifecycle snapshot belongs to the retained context"
        );
        let first = session.try_advance(0.123, initial_parameters.clone(), None);
        assert!(first.result.is_ok(), "{kind:?}: {:?}", first.result);
        assert_eq!(
            first.termination,
            Some(StiffAttemptTermination::TimeBoundReached),
            "{kind:?}"
        );
        let published = session.last_committed_solution().unwrap().clone();
        let published_parameters = session.committed_parameter_values().clone();

        let token = CancellationToken::new();
        #[cfg(debug_assertions)]
        token.debug_test_cancel_after_accepted_steps(1);
        #[cfg(not(debug_assertions))]
        token.cancel_on_nth_poll_for_test(_fallback_poll);
        let cancelled =
            session.try_advance(0.223, DVector::from_element(1, 2.0), Some(token.clone()));
        assert!(
            matches!(cancelled.result, Err(StiffAttemptError::Cancelled(_))),
            "{kind:?}: {:?}",
            cancelled.result
        );
        assert_eq!(
            cancelled.cancellation,
            StiffCancellationDisposition::ObservedBySolver,
            "{kind:?}"
        );
        assert_eq!(
            session.lifecycle_snapshot().stiff_context_preparations,
            StiffLifecycleMetric::Measured(1),
            "{kind:?} lifecycle data must stay context-scoped"
        );
        #[cfg(debug_assertions)]
        assert_eq!(token.debug_test_accepted_steps_observed(), 1, "{kind:?}");
        let telemetry = cancelled
            .telemetry
            .as_ref()
            .expect("detailed telemetry belongs to the cancelled attempt");
        assert_eq!(telemetry.solve_id, cancelled.solve_id, "{kind:?}");
        let partial = cancelled
            .partial_trajectory
            .as_ref()
            .expect("in-flight cancellation retains diagnostic progress");
        assert_eq!(partial.solve_id, cancelled.solve_id, "{kind:?}");
        assert!(partial.accepted_steps.unwrap_or_default() > 0, "{kind:?}");
        assert_eq!(
            session.last_committed_solution(),
            Some(&published),
            "{kind:?}"
        );
        assert_eq!(session.committed_parameter_values(), &published_parameters);

        let retry = session.retry_committed(0.223, None);
        assert!(retry.result.is_ok(), "{kind:?}: {:?}", retry.result);
        assert_ne!(retry.solve_id, cancelled.solve_id, "{kind:?}");
        assert_eq!(
            retry.termination,
            Some(StiffAttemptTermination::TimeBoundReached),
            "{kind:?}"
        );
        assert_eq!(session.committed_parameter_values(), &published_parameters);
        let committed = session.last_committed_solution().unwrap();
        assert!(
            (committed.x_mesh[committed.x_mesh.len() - 1] - 0.223).abs() <= 0.01,
            "{kind:?}: terminal time was {}",
            committed.x_mesh[committed.x_mesh.len() - 1]
        );
        assert!(
            (committed.values[(committed.values.nrows() - 1, 0)]
                - committed.x_mesh[committed.x_mesh.len() - 1])
                .abs()
                <= 2e-7,
            "{kind:?}"
        );
    }
}

#[test]
fn stiff_api_preserves_lsode2_native_sample_grid_and_dense_output() {
    use crate::numerical::interpolation::trajectory_sampling::SampleGrid;

    let grid = SampleGrid::uniform(0.0, 1.0, 41).unwrap();
    let config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        1.0,
        0.02,
        1e-8,
        1e-10,
    )
    .with_faithful_bdf_solve(4096, 4096)
    .with_sample_grid(grid.clone());
    let mut solver = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("StiffAPI should preserve native LSODE2 output sampling");
    solver.try_solve().unwrap();
    let (times, states) = solver.as_lsode2().unwrap().sampled_result_ref().unwrap();
    assert_eq!(times.as_slice(), grid.times());
    assert_eq!(states.nrows(), grid.len());
    for (&time, state) in times.iter().zip(states.column(0).iter()) {
        assert!((*state - (-time).exp()).abs() < 3e-6);
    }
}

#[test]
fn stiff_api_lsode2_native_events_truncate_output_and_make_terminal_result_noncontinuable() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        2.0,
        0.2,
        1e-8,
        1e-10,
    );
    let mut solver = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("native LSODE2 route should prepare");
    solver
        .try_set_events(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-0.4"),
                IvpEventDirection::Falling,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 8).unwrap(),
        )
        .expect("native LSODE2 should accept events");

    let outcome = solver
        .try_solve()
        .expect("event terminal is a successful solve");
    let StiffSolveOutcome::Lsode2(summary) = outcome else {
        panic!("expected LSODE2 result");
    };
    let expected_time = 2.5_f64.ln();
    assert_eq!(summary.status, "finished_native_terminal_event");
    assert!((summary.final_t.unwrap() - expected_time).abs() <= 2e-6);
    assert!((summary.final_y.as_ref().unwrap()[0] - 0.4).abs() <= 2e-8);
    let events = solver
        .event_occurrences()
        .expect("configured events are visible");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].id, "threshold");
    assert!((events[0].time - expected_time).abs() <= 2e-6);
    let trajectory = solver.trajectory_view().unwrap();
    assert!((trajectory.axis[trajectory.axis.len() - 1] - expected_time).abs() <= 2e-6);
}

#[test]
fn lsode2_does_not_report_time_bound_when_step_limit_stops_short_trajectory() {
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("p*(1-y)")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.4),
        0.5,
        0.002,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(vec!["p".into()])
    .with_equation_parameter_values(DVector::from_element(1, 0.0))
    .with_native_solve(64, 64);
    let request = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    };
    let preset = StiffPreset::default()
        .with_frontend(StiffFrontend::ExprLegacy)
        .with_matrix_layout(StiffMatrixLayout::Dense)
        .with_telemetry(SolverTelemetryMode::Counters)
        .with_logging(SolverLogLevel::Off)
        .with_callback_policy(StiffCallbackPolicy::Sequential);
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
    let mut prepared = request
        .prepare_with_state_bounds(Some(&preset), bounds)
        .unwrap();
    prepared
        .try_set_events(
            vec![IvpEventDefinition::new(
                "upper",
                Expr::parse_expression("y-1"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-10, 64, 1).unwrap(),
        )
        .unwrap();
    let attempt = prepared
        .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
            0.0,
            DVector::from_element(1, 0.4),
            0.5,
            DVector::from_element(1, 0.0),
            None,
        );

    assert!(matches!(
        &attempt.report.result,
        Err(StiffAttemptError::Solve(StiffSolveError::Lsode2(
            crate::numerical::LSODE2::Lsode2Error::NativeIntegrationLimitsExhausted {
                final_t,
                t_bound,
                accepted_steps: 64,
                max_accepted_steps: 64,
                ..
            }
        ))) if *final_t < 0.5 && *t_bound == 0.5
    ));
    assert_eq!(attempt.termination, None);
    let partial = attempt
        .report
        .partial_trajectory
        .as_ref()
        .expect("limit exhaustion should expose diagnostic-only accepted work");
    assert_eq!(partial.accepted_steps, Some(64));
    let actual_t_end = *partial.axis.as_slice().last().unwrap();
    assert!(actual_t_end < 0.5);
    assert!(
        actual_t_end > 0.0,
        "diagnostic partial trajectory should report reached time, got {actual_t_end}"
    );
}

#[test]
fn stiff_api_lsode2_event_evaluation_failure_is_typed_and_keeps_prior_occurrences() {
    use crate::numerical::LSODE2::Lsode2Error;
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-1")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        1.0,
        0.1,
        1e-8,
        1e-10,
    );
    let mut solver = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("native LSODE2 route should prepare");
    solver
        .try_set_events(
            vec![
                IvpEventDefinition::new(
                    "early_crossing",
                    Expr::parse_expression("y-0.8"),
                    IvpEventDirection::Falling,
                    false,
                ),
                IvpEventDefinition::new(
                    "domain_failure",
                    Expr::parse_expression("ln(y-0.3)"),
                    IvpEventDirection::Either,
                    false,
                ),
            ],
            IvpEventOptions::try_new(1e-10, 64, 8).unwrap(),
        )
        .expect("valid event expressions should prepare");

    let report = solver.try_solve_with_events_report(None);
    assert!(matches!(
        report.report.result,
        Err(StiffAttemptError::Solve(StiffSolveError::Lsode2(
            Lsode2Error::EventScan(_)
        )))
    ));
    let occurrences = report
        .event_occurrences
        .expect("configured events should be reported on failure");
    assert_eq!(occurrences.len(), 1);
    assert_eq!(occurrences[0].id, "early_crossing");
    assert!((occurrences[0].time - 0.2).abs() <= 2e-6);
}

#[test]
fn stiff_api_sparse_radau_multispecies_events_stop_on_earliest_terminal_surface() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_constraints::IvpStateBounds;
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    // A stiff sequential reaction chain conserves total mass while crossing
    // two diagnostic surfaces before the terminal product threshold.
    let problem = RadauProblem::new(
        vec![
            Expr::parse_expression("-1000*a"),
            Expr::parse_expression("1000*a-12*b"),
            Expr::parse_expression("12*b"),
        ],
        vec!["a".into(), "b".into(), "c".into()],
        "t",
    );
    let bounds = IvpStateBounds::try_new(vec![Some(-1e-5); 3], vec![Some(1.00001); 3]).unwrap();
    let mut solver = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig {
            t_bound: 1.0,
            rtol: 1e-8,
            atol: 1e-11,
            max_step: 0.025,
            matrix_layout: crate::numerical::Radau::RadauMatrixLayout::Sparse,
            ..RadauConfig::default()
        },
        initial_state: vec![1.0, 0.0, 0.0],
        parameters: Vec::new(),
    }
    .prepare_with_state_bounds(None, bounds)
    .expect("bounded sparse Radau should prepare");
    solver
        .try_set_events(
            vec![
                IvpEventDefinition::new(
                    "reactant_half",
                    Expr::parse_expression("a-0.5"),
                    IvpEventDirection::Falling,
                    false,
                ),
                IvpEventDefinition::new(
                    "reactant_plus_intermediate",
                    Expr::parse_expression("a+b-0.8"),
                    IvpEventDirection::Falling,
                    false,
                ),
                IvpEventDefinition::new(
                    "product_half",
                    Expr::parse_expression("c-0.5"),
                    IvpEventDirection::Rising,
                    true,
                ),
            ],
            IvpEventOptions::try_new(1e-9, 80, 8).unwrap(),
        )
        .expect("composite surfaces should prepare");

    let attempt = solver.try_solve_with_events_report(None);
    let occurrences = attempt
        .event_occurrences
        .expect("event results are requested output");
    assert_eq!(occurrences.len(), 3);
    assert_eq!(occurrences[0].id, "reactant_half");
    assert_eq!(occurrences[1].id, "reactant_plus_intermediate");
    assert_eq!(occurrences[2].id, "product_half");
    assert!(
        occurrences
            .windows(2)
            .all(|pair| pair[0].time < pair[1].time)
    );
    let StiffSolveOutcome::Radau(solution) = attempt.report.result.unwrap() else {
        panic!("expected Radau solution")
    };
    assert!((solution.t - occurrences[2].time).abs() <= 1e-12);
    assert!((solution.y[2] - 0.5).abs() < 1e-7);
    assert!((solution.y.iter().sum::<f64>() - 1.0).abs() < 1e-7);
}

#[test]
fn stiff_api_native_lsode2_handles_composite_nonterminal_and_terminal_events() {
    use crate::numerical::ivp_constraints::IvpStateBounds;
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let config = Lsode2ProblemConfig::new(
        vec![
            Expr::parse_expression("-120*a"),
            Expr::parse_expression("120*a-6*b"),
            Expr::parse_expression("6*b-0.5*c"),
            Expr::parse_expression("0.5*c"),
        ],
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        "t".into(),
        0.0,
        DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0]),
        2.0,
        0.05,
        1e-8,
        1e-11,
    )
    .with_linear_system_structure(Lsode2LinearSystemStructure::Sparse);
    let bounds = IvpStateBounds::try_new(vec![Some(-1e-5); 4], vec![Some(1.00001); 4]).unwrap();
    let mut solver = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare_with_state_bounds(None, bounds)
    .expect("bounded sparse native LSODE2 should prepare");
    solver
        .try_set_events(
            vec![
                IvpEventDefinition::new(
                    "reactant_decay",
                    Expr::parse_expression("a-0.25"),
                    IvpEventDirection::Falling,
                    false,
                ),
                IvpEventDefinition::new(
                    "intermediate_product_fraction",
                    Expr::parse_expression("c+d-0.4"),
                    IvpEventDirection::Rising,
                    true,
                ),
            ],
            IvpEventOptions::try_new(1e-8, 80, 8).unwrap(),
        )
        .expect("native LSODE2 should prepare composite event expressions");

    let outcome = solver
        .try_solve()
        .expect("terminal event is successful completion");
    let StiffSolveOutcome::Lsode2(summary) = outcome else {
        panic!("expected LSODE2 outcome")
    };
    assert_eq!(summary.status, "finished_native_terminal_event");
    let events = solver.event_occurrences().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].id, "reactant_decay");
    assert_eq!(events[1].id, "intermediate_product_fraction");
    assert!(events[0].time < events[1].time);
    assert!((events[1].state[2] + events[1].state[3] - 0.4).abs() < 1e-6);
    let trajectory = solver.trajectory_view().unwrap();
    assert!((trajectory.axis[trajectory.axis.len() - 1] - events[1].time).abs() <= 1e-12);
}

#[test]
fn stiff_api_radau_pre_cancel_with_events_keeps_cancellation_typed() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".into()], "t");
    let mut solver = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig {
            t_bound: 1.0,
            ..RadauConfig::default()
        },
        initial_state: vec![0.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .unwrap();
    solver
        .try_set_events(
            vec![IvpEventDefinition::new(
                "root",
                Expr::parse_expression("y-0.5"),
                IvpEventDirection::Rising,
                true,
            )],
            IvpEventOptions::try_new(1e-8, 32, 2).unwrap(),
        )
        .unwrap();
    let token = CancellationToken::new();
    token.cancel();
    let report = solver.try_solve_with_events_report(Some(token));
    assert!(matches!(
        report.report.result,
        Err(StiffAttemptError::Cancelled(StiffCancellationError::Radau(
            crate::numerical::Radau::api::RadauCancellationError::Cancelled { .. }
        )))
    ));
    assert_eq!(report.event_occurrences.unwrap(), Vec::new());
}

#[test]
fn stiff_api_backward_euler_events_stop_and_unsupported_routes_reject_them_typed() {
    use crate::numerical::BE::{BeSolverOptions, BeStatus};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let mut be = StiffSolverRequest::BackwardEuler {
        options: BeSolverOptions::new(
            vec![Expr::parse_expression("1")],
            vec!["y".into()],
            "t".into(),
            1e-10,
            8,
            Some(0.75),
            0.0,
            1.0,
            DVector::from_element(1, 0.0),
        ),
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    }
    .prepare(None)
    .unwrap();
    be.try_set_events(
        vec![IvpEventDefinition::new(
            "level",
            Expr::parse_expression("y-0.4"),
            IvpEventDirection::Rising,
            true,
        )],
        IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
    )
    .unwrap();
    let report = be.try_solve_with_events_report(None);
    assert!(matches!(
        report.report.result,
        Ok(StiffSolveOutcome::BackwardEuler)
    ));
    let occurrences = report.event_occurrences.unwrap();
    assert_eq!(occurrences.len(), 1);
    assert!((occurrences[0].time - 0.4).abs() <= 1e-9);
    let PreparedStiffSolver::BackwardEuler(be) = be else {
        panic!("expected Backward Euler route")
    };
    assert_eq!(be.status(), BeStatus::StoppedByEvent);
    assert_eq!(be.event_occurrences().len(), 1);
    assert!((be.event_occurrences()[0].time - 0.4).abs() <= 1e-9);

    let bdf_options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-9,
        1e-12,
        None,
        false,
        None,
    );
    let mut reference_bdf = StiffSolverRequest::Bdf {
        options: bdf_options.clone(),
    }
    .prepare(None)
    .unwrap();
    reference_bdf.try_solve().unwrap();
    let (_, reference_states) = reference_bdf.as_bdf().unwrap().get_result_ref();
    let accepted_state_after_event = reference_states
        .row_iter()
        .map(|state| state[0])
        .find(|state| *state <= 0.95)
        .expect("reference BDF trajectory must cross the event level");

    let mut bdf = StiffSolverRequest::Bdf {
        options: bdf_options,
    }
    .prepare(None)
    .unwrap();
    bdf.as_bdf_mut()
        .unwrap()
        .try_set_stop_condition(std::collections::HashMap::from([(
            "y".to_owned(),
            accepted_state_after_event,
        )]))
        .unwrap();
    bdf.try_set_events(
        vec![IvpEventDefinition::new(
            "half_level",
            Expr::parse_expression("y-0.95"),
            IvpEventDirection::Falling,
            true,
        )],
        IvpEventOptions::try_new(1e-10, 64, 1).unwrap(),
    )
    .expect("BDF accepts localized events on its dense-output route");
    let report = bdf.try_solve_with_events_report(None);
    assert!(report.report.result.is_ok());
    let occurrences = report
        .event_occurrences
        .expect("event monitor was configured");
    assert_eq!(occurrences.len(), 1);
    assert!(occurrences[0].terminal);
    assert!(
        (occurrences[0].time - (-0.95_f64.ln())).abs() < 2e-8,
        "event_time={} expected={}",
        occurrences[0].time,
        -0.95_f64.ln()
    );
    assert_eq!(
        bdf.as_bdf().unwrap().status_kind(),
        crate::numerical::BDF::BDF_api::BdfStatus::StoppedByEvent
    );
    let (times, _) = bdf.as_bdf().unwrap().get_result_ref();
    assert!((times[times.len() - 1] - occurrences[0].time).abs() <= 1e-12);
    assert!(matches!(
        bdf.as_bdf_mut()
            .unwrap()
            .try_continue_in_time_with_parameter_values(DVector::zeros(0), 0.2),
        Err(crate::numerical::BDF::BDF_api::BdfSolveError::TerminalEventRequiresFreshRestart)
    ));

    for execution in [
        crate::numerical::StiffAPI::lsode2::Lsode2NativeExecutionConfig::bridge_solve(),
        crate::numerical::StiffAPI::lsode2::Lsode2NativeExecutionConfig::probe_before_bridge(8, 4),
    ] {
        let config = lsode2_config().with_native_execution(execution);
        let mut lsode2 = StiffSolverRequest::Lsode2 {
            config,
            logging_level: None,
        }
        .prepare(None)
        .unwrap();
        let error = lsode2
            .try_set_events(
                vec![IvpEventDefinition::new(
                    "unsupported",
                    Expr::parse_expression("y"),
                    IvpEventDirection::Either,
                    true,
                )],
                IvpEventOptions::try_new(1e-8, 8, 1).unwrap(),
            )
            .unwrap_err();
        assert!(matches!(
            error,
            StiffEventSetupError::Lsode2(
                crate::numerical::LSODE2::Lsode2Error::UnsupportedBackend(_)
            )
        ));
    }
}

#[test]
fn accepted_step_cancellation_precedes_terminal_event_scan_on_stiff_routes() {
    use crate::numerical::BDF::BDF_api::BdfSolverOptions;
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::numerical::ivp_events::{IvpEventDefinition, IvpEventDirection, IvpEventOptions};

    let make_event = || {
        vec![IvpEventDefinition::new(
            "threshold",
            Expr::parse_expression("y-0.4"),
            IvpEventDirection::Rising,
            true,
        )]
    };
    let event_options = || IvpEventOptions::try_new(1e-10, 64, 4).unwrap();

    let mut backward_euler = StiffSolverRequest::BackwardEuler {
        options: BeSolverOptions::new(
            vec![Expr::parse_expression("1")],
            vec!["y".into()],
            "t".into(),
            1e-10,
            8,
            Some(0.75),
            0.0,
            1.0,
            DVector::from_element(1, 0.0),
        ),
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    }
    .prepare(None)
    .unwrap();
    backward_euler
        .try_set_events(make_event(), event_options())
        .unwrap();
    let token = CancellationToken::new();
    token.cancel_on_nth_poll_for_test(4);
    let report = backward_euler.try_solve_with_events_report(Some(token));
    assert!(matches!(
        report.report.result,
        Err(StiffAttemptError::Cancelled(
            StiffCancellationError::BackwardEuler(_)
        ))
    ));
    assert!(report.event_occurrences.unwrap().is_empty());
    let partial = report
        .report
        .partial_trajectory
        .expect("cancelled accepted work must retain its diagnostic endpoint");
    assert_eq!(partial.accepted_steps, Some(1));
    assert_eq!(partial.axis.as_slice(), &[0.0, 0.75]);
    assert_eq!(partial.values[(1, 0)], 0.75);

    let problem = RadauProblem::new(vec![Expr::parse_expression("1")], vec!["y".into()], "t");
    let mut radau = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig {
            t_bound: 1.0,
            first_step: Some(0.75),
            max_step: 1.0,
            ..RadauConfig::default()
        },
        initial_state: vec![0.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .unwrap();
    radau.try_set_events(make_event(), event_options()).unwrap();
    let token = CancellationToken::new();
    token.cancel_on_nth_poll_for_test(4);
    let report = radau.try_solve_with_events_report(Some(token));
    assert!(
        matches!(
            report.report.result,
            Err(StiffAttemptError::Cancelled(StiffCancellationError::Radau(
                crate::numerical::Radau::api::RadauCancellationError::Cancelled { .. }
            )))
        ),
        "unexpected Radau report: {:?}",
        report.report.result
    );
    assert!(report.event_occurrences.unwrap().is_empty());
    let partial = report
        .report
        .partial_trajectory
        .expect("cancelled accepted work must retain its diagnostic endpoint");
    assert_eq!(partial.accepted_steps, Some(1));
    assert_eq!(
        partial.axis.len(),
        1,
        "Radau cancellation snapshot is final-state only"
    );
    assert!((partial.axis[0] - 0.75).abs() <= 1e-14);
    assert!((partial.values[(0, 0)] - 0.75).abs() <= 1e-14);

    let bdf_options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("1")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.0),
        1.0,
        0.75,
        1e-9,
        1e-12,
        None,
        false,
        Some(0.75),
    );
    let mut bdf = StiffSolverRequest::Bdf {
        options: bdf_options,
    }
    .prepare(None)
    .unwrap();
    bdf.try_set_events(make_event(), event_options()).unwrap();
    let token = CancellationToken::new();
    token.cancel_on_nth_poll_for_test(3);
    let report = bdf.try_solve_with_events_report(Some(token));
    assert!(matches!(
        report.report.result,
        Err(StiffAttemptError::Cancelled(StiffCancellationError::Bdf(
            crate::numerical::BDF::BDF_api::BdfSolveError::Cancelled { .. }
        )))
    ));
    assert!(report.event_occurrences.unwrap().is_empty());
    let partial = report
        .report
        .partial_trajectory
        .expect("cancelled accepted BDF work must remain diagnostic");
    assert_eq!(partial.accepted_steps, Some(1));
    assert_eq!(partial.axis.len(), 2);
    assert!((partial.axis[1] - 0.75).abs() <= 1e-14);
    assert!((partial.values[(1, 0)] - 0.75).abs() <= 1e-14);
}

#[test]
fn symbolic_aliases_are_expanded_before_preparation_on_every_stiff_route() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let definitions = || [("decay", Expr::parse_expression("-rate*y"))];
    let states = || vec!["y".to_owned()];
    let initial = DVector::from_element(1, 1.0);
    let t_bound = 0.05;

    let bdf = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("decay")],
        states(),
        "t".into(),
        0.0,
        initial.clone(),
        t_bound,
        0.01,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.001),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 2.0));
    let mut bdf = StiffSolverRequest::Bdf { options: bdf }
        .try_with_substitutions(definitions())
        .unwrap()
        .prepare(None)
        .unwrap();
    bdf.try_solve().unwrap();

    let be = BeSolverOptions::new(
        vec![Expr::parse_expression("decay")],
        states(),
        "t".into(),
        1e-10,
        20,
        Some(0.001),
        0.0,
        t_bound,
        initial.clone(),
    );
    let mut be = StiffSolverRequest::BackwardEuler {
        options: be,
        equation_parameters: vec!["rate".into()],
        parameter_values: vec![2.0],
    }
    .try_with_substitutions(definitions())
    .unwrap()
    .prepare(None)
    .unwrap();
    be.try_solve().unwrap();

    let lsode2 = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("decay")],
        states(),
        "t".into(),
        0.0,
        initial.clone(),
        t_bound,
        0.01,
        1e-8,
        1e-10,
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 2.0));
    let mut lsode2 = StiffSolverRequest::Lsode2 {
        config: lsode2,
        logging_level: None,
    }
    .try_with_substitutions(definitions())
    .unwrap()
    .prepare(None)
    .unwrap();
    lsode2.try_solve().unwrap();

    let radau = RadauProblem::new(vec![Expr::parse_expression("decay")], states(), "t")
        .with_parameter_names(vec!["rate".into()]);
    let mut radau = StiffSolverRequest::Radau {
        problem: radau,
        config: RadauConfig {
            t_bound,
            first_step: Some(0.001),
            max_step: 0.01,
            ..RadauConfig::default()
        },
        initial_state: vec![1.0],
        parameters: vec![2.0],
    }
    .try_with_substitutions(definitions())
    .unwrap()
    .prepare(None)
    .unwrap();
    radau.try_solve().unwrap();
}

#[test]
fn stiff_api_bdf_request_preserves_native_sample_grid_configuration() {
    let grid =
        crate::numerical::interpolation::trajectory_sampling::SampleGrid::uniform(0.0, 0.5, 21)
            .unwrap();
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".to_owned()],
        "t".to_owned(),
        0.0,
        DVector::from_element(1, 1.0),
        0.5,
        0.1,
        1e-9,
        1e-11,
        None,
        false,
        None,
    )
    .try_with_sample_grid(grid.clone())
    .unwrap();
    let mut prepared = StiffSolverRequest::Bdf { options }.prepare(None).unwrap();
    prepared.try_solve().unwrap();

    let bdf = prepared
        .as_bdf()
        .expect("BDF route should remain accessible");
    let (times, states) = bdf
        .sampled_result_ref()
        .expect("facade must preserve native BDF sampled output");
    assert_eq!(times.as_slice(), grid.times());
    assert_eq!(states.nrows(), grid.len());
    assert!((states[(grid.len() - 1, 0)] - (-0.5f64).exp()).abs() < 2e-8);
}

#[test]
fn stiff_api_exposes_bounded_post_solve_dense_history_for_bdf_and_lsode2() {
    use crate::numerical::interpolation::nordsieck_dense_history::DenseHistoryConfig;

    let bdf_options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".to_owned()],
        "t".to_owned(),
        0.0,
        DVector::from_element(1, 1.0),
        0.5,
        0.05,
        1e-9,
        1e-11,
        None,
        false,
        None,
    )
    .with_dense_history(DenseHistoryConfig::new(1 << 20).unwrap());
    let mut bdf = StiffSolverRequest::Bdf {
        options: bdf_options,
    }
    .prepare(None)
    .unwrap();
    bdf.try_solve().unwrap();
    let times = [0.0, 0.19, 0.5];
    let values = bdf.sample_dense_history_at(&times).unwrap();
    for (row, time) in times.into_iter().enumerate() {
        assert!((values[(row, 0)] - (-time).exp()).abs() < 2e-6);
    }

    let config = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.5,
        0.05,
        1e-9,
        1e-11,
    )
    .with_faithful_bdf_solve(4096, 4096)
    .with_dense_history(DenseHistoryConfig::new(1 << 20).unwrap());
    let mut lsode2 = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .unwrap();
    lsode2.try_solve().unwrap();
    let values = lsode2.sample_dense_history_at(&times).unwrap();
    for (row, time) in times.into_iter().enumerate() {
        assert!((values[(row, 0)] - (-time).exp()).abs() < 5e-6);
    }
}

#[test]
fn stiff_substitution_errors_are_typed_configuration_failures() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("alias*y")],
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
    let error = match (StiffSolverRequest::Bdf { options }).try_with_substitutions([
        ("alias", Expr::parse_expression("loop")),
        ("loop", Expr::parse_expression("alias")),
    ]) {
        Ok(_) => panic!("cyclic aliases must be rejected before solver preparation"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        StiffApiError::SymbolicSubstitution {
            solver: StiffSolverKind::Bdf,
            ..
        }
    ));
    assert_eq!(error.stage(), StiffApiErrorStage::Configuration);
}

#[test]
fn backward_euler_grouped_options_bind_parameters_before_symbolic_aliases() {
    let options = BeSolverOptions::new(
        vec![Expr::parse_expression("decay")],
        vec!["y".into()],
        "t".into(),
        1e-10,
        20,
        Some(0.001),
        0.0,
        0.05,
        DVector::from_element(1, 1.0),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 2.0))
    .try_with_substitutions([("decay", Expr::parse_expression("-rate*y"))])
    .unwrap();
    let mut solver = BE::try_new_with_options(options).unwrap();
    solver.try_solve().unwrap();

    let conflicting = BeSolverOptions::new(
        vec![Expr::parse_expression("rate*y")],
        vec!["y".into()],
        "t".into(),
        1e-10,
        20,
        Some(0.001),
        0.0,
        0.05,
        DVector::from_element(1, 1.0),
    )
    .with_equation_parameters(vec!["rate".into()])
    .try_with_substitutions([("rate", Expr::parse_expression("2"))]);
    assert!(matches!(
        conflicting,
        Err(crate::symbolic::substitutions::SymbolicSubstitutionError::ReservedName(name))
            if name == "rate"
    ));
}

#[test]
fn selected_hybrid_settings_reject_a_different_native_request_family() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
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
    let error = match StiffSolverSettings::new(StiffSolverKind::Radau)
        .prepare(StiffSolverRequest::Bdf { options })
    {
        Err(error) => error,
        Ok(_) => panic!("hybrid solver selection must match the built numerical request"),
    };
    assert!(matches!(
        error,
        StiffApiError::SolverKindMismatch {
            selected: StiffSolverKind::Radau,
            request: StiffSolverKind::Bdf
        }
    ));
    assert_eq!(error.stage(), StiffApiErrorStage::Configuration);
}

#[test]
fn stiff_api_forwards_bdf_cancellation_without_erasing_native_snapshot() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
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
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("valid BDF request should prepare");
    let cancellation = crate::numerical::CancellationToken::new();
    cancellation.cancel();

    let error = prepared
        .try_solve_with_cancellation_token(cancellation)
        .expect_err("pre-cancelled BDF should return a typed cancellation failure");
    let StiffCancellationError::Bdf(BdfSolveError::Cancelled { snapshot }) = error else {
        panic!("expected the native BDF cancellation snapshot to pass through");
    };
    assert_eq!(snapshot.current_time, 0.0);
    assert_eq!(snapshot.current_state, vec![1.0]);
}

#[test]
fn attempt_report_uses_fresh_id_and_does_not_reuse_success_after_failed_retry() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.001,
        0.001,
        1e-6,
        1e-9,
        None,
        false,
        Some(0.001),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 1.0))
    .with_max_steps(1);
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF request should prepare");

    let first = prepared.try_solve_with_report(None);
    assert!(
        first.result.is_ok(),
        "first solve should succeed: {:?}",
        first.result
    );
    assert!(first.partial_trajectory.is_none());
    let first_id = first.solve_id;
    assert_eq!(first.telemetry.as_ref().unwrap().solve_id, first_id);

    let second = prepared.try_solve_with_parameter_values_in_interval_report(
        2.0,
        DVector::from_element(1, 1.0),
        3.0,
        DVector::from_element(1, 1.0e8),
    );
    assert!(
        second.result.is_err(),
        "stiff retry should exceed the one-step budget"
    );
    assert_ne!(second.solve_id, first_id);
    assert_eq!(second.telemetry.as_ref().unwrap().solve_id, second.solve_id);
    assert!(second.partial_trajectory.is_some());
    let diagnostic = second.partial_trajectory.unwrap();
    assert_eq!(diagnostic.solve_id, second.solve_id);
    assert_eq!(diagnostic.solver, StiffSolverKind::Bdf);
    assert_eq!(diagnostic.axis.len(), diagnostic.values.nrows());
    assert_eq!(
        diagnostic.axis[0], 2.0,
        "retry prefix must start at the new t0"
    );
    assert_eq!(
        diagnostic.accepted_steps,
        Some(diagnostic.axis.len().saturating_sub(1))
    );
}

#[test]
fn attempt_report_marks_pre_cancelled_state_as_diagnostic_only() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 2.0),
        0.1,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        None,
    );
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF request should prepare");
    let token = crate::numerical::CancellationToken::new();
    token.cancel();

    let report = prepared.try_solve_with_report(Some(token));
    assert!(report.result.is_err());
    let partial = report
        .partial_trajectory
        .expect("cancellation must retain initial state");
    assert_eq!(partial.solve_id, report.solve_id);
    assert_eq!(partial.axis.as_slice(), &[0.0]);
    assert_eq!(partial.values.shape(), (1, 1));
    assert_eq!(partial.values[(0, 0)], 2.0);
    assert_eq!(partial.accepted_steps, Some(0));
}

#[test]
fn attempt_report_does_not_misclassify_native_failure_as_cancellation() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        None,
    )
    .with_max_steps(0);
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF request should prepare before runtime step-limit validation");
    let token = crate::numerical::CancellationToken::new();

    let report = prepared.try_solve_with_report(Some(token.clone()));
    assert!(matches!(
        report.result,
        Err(StiffAttemptError::Solve(StiffSolveError::Bdf(
            BdfSolveError::InvalidMaxSteps
        )))
    ));
    assert_eq!(
        report.cancellation_at_return,
        StiffCancellationDisposition::NotRequested
    );
    assert_eq!(
        report.cancellation_disposition_for(&token),
        StiffCancellationDisposition::NotRequested
    );
}

#[test]
fn attempt_report_distinguishes_completion_before_later_cancel_request() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.01,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        None,
    );
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF request should prepare");
    let token = crate::numerical::CancellationToken::new();

    let report = prepared.try_solve_with_report(Some(token.clone()));
    assert!(report.result.is_ok());
    assert_eq!(
        report.cancellation_at_return,
        StiffCancellationDisposition::NotRequested
    );
    token.cancel();
    assert_eq!(
        report.cancellation_disposition_for(&token),
        StiffCancellationDisposition::CompletedBeforeRequest
    );
}

#[test]
fn attempt_report_pre_cancel_is_scoped_for_all_four_stiff_routes() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let bdf_options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        None,
    );
    let be_options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        10,
        Some(0.01),
        0.0,
        0.1,
        DVector::from_element(1, 1.0),
    );
    let radau_problem =
        RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let lsode2_config = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(64, 64);

    let mut prepared = [
        StiffSolverRequest::Bdf {
            options: bdf_options,
        }
        .prepare(None)
        .expect("BDF should prepare"),
        StiffSolverRequest::BackwardEuler {
            options: be_options,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        }
        .prepare(None)
        .expect("Backward Euler should prepare"),
        StiffSolverRequest::Radau {
            problem: radau_problem,
            config: RadauConfig {
                t_bound: 0.1,
                first_step: Some(0.01),
                ..RadauConfig::default()
            },
            initial_state: vec![1.0],
            parameters: Vec::new(),
        }
        .prepare(None)
        .expect("Radau should prepare"),
        StiffSolverRequest::Lsode2 {
            config: lsode2_config,
            logging_level: None,
        }
        .prepare(None)
        .expect("LSODE2 should prepare"),
    ];

    let expected_kinds = [
        StiffSolverKind::Bdf,
        StiffSolverKind::BackwardEuler,
        StiffSolverKind::Radau,
        StiffSolverKind::Lsode2,
    ];

    for (solver, expected_kind) in prepared.iter_mut().zip(expected_kinds) {
        let token = crate::numerical::CancellationToken::new();
        token.cancel();
        let report = solver.try_solve_with_report(Some(token.clone()));

        assert!(matches!(
            report.result,
            Err(StiffAttemptError::Cancelled(_))
        ));
        assert_eq!(
            report.cancellation_at_return,
            StiffCancellationDisposition::ObservedBySolver
        );
        let telemetry = report
            .telemetry
            .as_ref()
            .expect("pre-start cancellation should retain native telemetry");
        assert_eq!(telemetry.solve_id, report.solve_id);
        let partial = report
            .partial_trajectory
            .as_ref()
            .expect("pre-start cancellation should retain diagnostic state");
        assert_eq!(partial.solve_id, report.solve_id);
        assert_eq!(partial.solver, expected_kind);
        assert_eq!(partial.axis.len(), partial.values.nrows());
        assert_eq!(partial.axis.len(), 1);
        assert_eq!(partial.accepted_steps, Some(0));
        assert_eq!(
            report.cancellation_disposition_for(&token),
            StiffCancellationDisposition::ObservedBySolver
        );
    }
}

#[test]
fn attempt_report_captures_in_flight_cancellation_after_accepted_work() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem, RadauTelemetryMode};

    let bdf = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        Some(0.01),
    );
    let be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-9,
        20,
        Some(0.05),
        0.0,
        0.1,
        DVector::from_element(1, 1.0),
    );
    let radau = StiffSolverRequest::Radau {
        problem: RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t"),
        config: RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.01),
            max_step: 0.01,
            telemetry: RadauTelemetryMode::Counters,
            ..RadauConfig::default()
        },
        initial_state: vec![1.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .unwrap();
    let lsode2 = Lsode2ProblemConfig::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.01,
        1e-7,
        1e-9,
    )
    .with_native_sparse_faer_backend()
    .with_native_solve(64, 64);

    let mut prepared = [
        StiffSolverRequest::Bdf { options: bdf }
            .prepare(None)
            .unwrap(),
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        }
        .prepare(None)
        .unwrap(),
        radau,
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        }
        .prepare(None)
        .unwrap(),
    ];
    let polls_after_one_step = [3, 4, 5, 4];

    for (solver, poll) in prepared.iter_mut().zip(polls_after_one_step) {
        let token = crate::numerical::CancellationToken::new();
        token.cancel_on_nth_poll_for_test(poll);
        let report = solver.try_solve_with_report(Some(token.clone()));

        assert!(
            matches!(report.result, Err(StiffAttemptError::Cancelled(_))),
            "{:?} should report cancellation, got {:?}",
            solver.kind(),
            report.result
        );
        assert_eq!(
            report.cancellation_at_return,
            StiffCancellationDisposition::ObservedBySolver,
            "{:?}",
            solver.kind()
        );
        let telemetry = report
            .telemetry
            .as_ref()
            .expect("in-flight cancellation should retain telemetry");
        assert_eq!(telemetry.solve_id, report.solve_id);
        let partial = report
            .partial_trajectory
            .as_ref()
            .expect("in-flight cancellation should retain diagnostic state");
        assert_eq!(partial.solve_id, report.solve_id);
        assert!(
            partial.accepted_steps.unwrap_or_default() > 0,
            "{:?} must be cancelled after accepted work",
            solver.kind()
        );
        assert_eq!(partial.axis.len(), partial.values.nrows());
    }
}

#[test]
fn failed_initial_state_retry_does_not_reuse_prior_attempt_data() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let bdf = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.02,
        0.01,
        1e-6,
        1e-9,
        None,
        false,
        Some(0.01),
    );
    let be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-9,
        20,
        Some(0.01),
        0.0,
        0.02,
        DVector::from_element(1, 1.0),
    );
    let radau = RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let lsode2 = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_native_solve(64, 64);
    let mut prepared = [
        StiffSolverRequest::Bdf { options: bdf }
            .prepare(None)
            .unwrap(),
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        }
        .prepare(None)
        .unwrap(),
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: 0.02,
                first_step: Some(0.01),
                ..RadauConfig::default()
            },
            initial_state: vec![1.0],
            parameters: Vec::new(),
        }
        .prepare(None)
        .unwrap(),
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        }
        .prepare(None)
        .unwrap(),
    ];

    for solver in &mut prepared {
        let first = solver.try_solve_with_report(None);
        assert!(first.result.is_ok(), "{:?}", solver.kind());
        let first_id = first.solve_id;
        assert!(first.telemetry.is_some(), "{:?}", solver.kind());

        let retry = solver.try_solve_with_initial_state_report(DVector::from_vec(vec![1.0, 2.0]));
        assert!(
            retry.result.is_err(),
            "{:?} should reject wrong state size",
            solver.kind()
        );
        assert_ne!(retry.solve_id, first_id);
        assert!(retry.telemetry.is_none(), "{:?}", solver.kind());
        assert!(retry.partial_trajectory.is_none(), "{:?}", solver.kind());
    }
}

#[test]
fn common_state_bounds_are_enforced_by_all_stiff_routes_and_restarts() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.1)]).unwrap();
    let y0 = DVector::from_element(1, 1.0);
    let interval_end = 0.02;
    let bdf = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        y0.clone(),
        interval_end,
        0.01,
        1e-7,
        1e-9,
        None,
        false,
        Some(0.01),
    );
    let be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-9,
        20,
        Some(0.01),
        0.0,
        interval_end,
        y0.clone(),
    );
    let radau = RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let lsode2 = lsode2_config();

    let requests = vec![
        StiffSolverRequest::Bdf { options: bdf },
        StiffSolverRequest::BackwardEuler {
            options: be,
            equation_parameters: Vec::new(),
            parameter_values: Vec::new(),
        },
        StiffSolverRequest::Radau {
            problem: radau,
            config: RadauConfig {
                t_bound: interval_end,
                first_step: Some(0.01),
                ..RadauConfig::default()
            },
            initial_state: vec![1.0],
            parameters: Vec::new(),
        },
        StiffSolverRequest::Lsode2 {
            config: lsode2,
            logging_level: None,
        },
    ];

    let invalid_initial_bounds = IvpStateBounds::try_new(vec![Some(1.5)], vec![Some(2.0)]).unwrap();
    for request in &requests {
        let error = match request
            .clone()
            .prepare_with_state_bounds(None, invalid_initial_bounds.clone())
        {
            Ok(_) => panic!("out-of-bounds initial state must fail before preparation"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            StiffApiError::InitialStateOutsideBounds { .. }
        ));
    }

    for request in requests {
        let mut prepared = request
            .prepare_with_state_bounds(None, bounds.clone())
            .unwrap();
        prepared.try_solve().unwrap_or_else(|error| {
            panic!(
                "bounded baseline solve failed for {:?}: {error}",
                prepared.kind()
            )
        });
        let error = prepared
            .try_solve_with_initial_state(DVector::from_element(1, 2.0))
            .expect_err("restarting outside the configured bounds must fail");
        assert_eq!(error.solver_kind(), prepared.kind());
        prepared.try_solve().unwrap_or_else(|error| {
            panic!(
                "failed bounds restart mutated {:?}: {error}",
                prepared.kind()
            )
        });
    }
}

#[test]
fn disabled_common_state_bounds_preserve_results_and_callback_work() {
    use crate::numerical::BE::BeSolverOptions;
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};
    use crate::symbolic::ivp_telemetry::IvpTelemetrySnapshot;

    let make_requests = || {
        let y0 = DVector::from_element(1, 1.0);
        let bdf = BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            y0.clone(),
            0.05,
            0.01,
            1e-8,
            1e-10,
            None,
            false,
            Some(0.005),
        );
        let be = BeSolverOptions::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            1e-10,
            20,
            Some(0.005),
            0.0,
            0.05,
            y0.clone(),
        );
        let radau = RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
        let lsode2 = Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            y0,
            0.05,
            0.01,
            1e-8,
            1e-10,
        );
        vec![
            StiffSolverRequest::Bdf { options: bdf },
            StiffSolverRequest::BackwardEuler {
                options: be,
                equation_parameters: Vec::new(),
                parameter_values: Vec::new(),
            },
            StiffSolverRequest::Radau {
                problem: radau,
                config: RadauConfig {
                    t_bound: 0.05,
                    first_step: Some(0.005),
                    max_step: 0.01,
                    ..RadauConfig::default()
                },
                initial_state: vec![1.0],
                parameters: Vec::new(),
            },
            StiffSolverRequest::Lsode2 {
                config: lsode2,
                logging_level: None,
            },
        ]
    };

    let callback_counts = |snapshot: IvpTelemetrySnapshot| {
        (snapshot.residual_evaluations, snapshot.jacobian_evaluations)
    };
    let terminal_and_work =
        |solver: &PreparedStiffSolver, outcome: StiffSolveOutcome| match (solver, outcome) {
            (PreparedStiffSolver::Bdf(native), StiffSolveOutcome::Bdf) => {
                let values = native.get_result_ref().1;
                (
                    values[(values.nrows() - 1, 0)],
                    Some(callback_counts(
                        native
                            .symbolic_ivp_telemetry_snapshot()
                            .expect("Detailed mode exposes symbolic callback counts"),
                    )),
                )
            }
            (PreparedStiffSolver::BackwardEuler(native), StiffSolveOutcome::BackwardEuler) => {
                let values = native.trajectory().1;
                (
                    values[(values.nrows() - 1, 0)],
                    Some(callback_counts(
                        native
                            .symbolic_ivp_telemetry_snapshot()
                            .expect("Detailed mode exposes symbolic callback counts"),
                    )),
                )
            }
            (PreparedStiffSolver::Lsode2(native), StiffSolveOutcome::Lsode2(_)) => {
                let values = native.get_result_ref().1;
                (
                    values[(values.nrows() - 1, 0)],
                    Some(callback_counts(native.telemetry_snapshot())),
                )
            }
            (PreparedStiffSolver::Radau(_), StiffSolveOutcome::Radau(solution)) => (
                solution.y[0],
                Some((
                    solution.telemetry().counters["residual_evaluations"],
                    solution.telemetry().counters["jacobian_evaluations"],
                )),
            ),
            (_, other) => panic!("unexpected outcome for {:?}: {other:?}", solver.kind()),
        };

    let all_none = IvpStateBounds::try_new(vec![None], vec![None]).unwrap();
    assert!(all_none.is_unbounded());
    let preset = StiffPreset::expr_dense().with_telemetry(SolverTelemetryMode::Detailed);

    for (request, bounded_request) in make_requests().into_iter().zip(make_requests()) {
        let mut baseline = request.prepare(Some(&preset)).unwrap();
        let mut no_op_bounds = bounded_request
            .prepare_with_state_bounds(Some(&preset), all_none.clone())
            .unwrap();
        let baseline_outcome = baseline.try_solve().unwrap();
        let bounded_outcome = no_op_bounds.try_solve().unwrap();
        let (baseline_end, baseline_work) = terminal_and_work(&baseline, baseline_outcome);
        let (bounded_end, bounded_work) = terminal_and_work(&no_op_bounds, bounded_outcome);
        assert_eq!(baseline_end, bounded_end, "route {:?}", baseline.kind());
        assert_eq!(baseline_work, bounded_work, "route {:?}", baseline.kind());
    }
}

#[test]
fn failed_bounded_radau_rebind_keeps_previous_facade_binding() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let problem = RadauProblem::new(vec![Expr::parse_expression("rate")], vec!["y".into()], "t")
        .with_parameter_names(vec!["rate".into()]);
    let request = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.01),
            ..RadauConfig::default()
        },
        initial_state: vec![0.0],
        parameters: vec![0.2],
    };
    let bounds = IvpStateBounds::try_new(vec![Some(-0.1)], vec![Some(1.0)]).unwrap();
    let mut prepared = request.prepare_with_state_bounds(None, bounds).unwrap();
    let first = match prepared.try_solve().unwrap() {
        StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("expected Radau solution, got {other:?}"),
    };
    let expected = first.y[0];

    let failed = prepared.try_solve_with_parameter_values(
        DVector::from_element(1, 2.0),
        DVector::from_element(1, 0.8),
    );
    assert!(matches!(failed, Err(StiffSolveError::Radau(_))));

    let retried = match prepared.try_solve().unwrap() {
        StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("expected Radau solution, got {other:?}"),
    };
    assert!((retried.y[0] - expected).abs() <= 1e-12);
}

#[test]
fn callback_diagnostics_use_typed_errors_and_only_report_known_provenance() {
    use crate::numerical::BDF::BDF_solver::BdfStepError;
    use crate::numerical::BE::NR_for_Euler::NreError;
    use crate::numerical::LSODE2::Lsode2Error;
    use crate::symbolic::symbolic_ivp::IvpBackendError;

    let report_for = |error| StiffSolveAttemptReport {
        solve_id: 19,
        result: Err(StiffAttemptError::Solve(error)),
        completed_at: std::time::Instant::now(),
        cancellation_at_return: StiffCancellationDisposition::NotRequested,
        telemetry: None,
        partial_trajectory: None,
    };

    let bdf = report_for(StiffSolveError::Bdf(BdfSolveError::Step(
        BdfStepError::NonFiniteRhs,
    )));
    assert_eq!(
        bdf.callback_failure_diagnostic(),
        Some(StiffCallbackFailureDiagnostic {
            evaluation: StiffCallbackEvaluation::Residual,
            reason: StiffCallbackFailureReason::NonFiniteOutput,
            element_index: None,
            callback_time: None,
        })
    );

    let backward_euler = report_for(StiffSolveError::BackwardEuler(BeError::Newton(
        NreError::NonFiniteCallback { stage: "Jacobian" },
    )));
    assert_eq!(
        backward_euler
            .callback_failure_diagnostic()
            .unwrap()
            .evaluation,
        StiffCallbackEvaluation::Jacobian
    );

    let lsode2 = report_for(StiffSolveError::Lsode2(Lsode2Error::GeneratedBackend(
        IvpBackendError::AtomEvaluationFailure {
            stage: "Jacobian".into(),
            index: 11,
            message: "diagnostic text is intentionally opaque".into(),
        },
    )));
    assert_eq!(
        lsode2.callback_failure_diagnostic(),
        Some(StiffCallbackFailureDiagnostic {
            evaluation: StiffCallbackEvaluation::Jacobian,
            reason: StiffCallbackFailureReason::CallbackFailed,
            element_index: Some(11),
            callback_time: None,
        })
    );

    let unsupported_provenance = report_for(StiffSolveError::Lsode2(Lsode2Error::NativeStep(
        "native callback failure".into(),
    )));
    assert_eq!(unsupported_provenance.callback_failure_diagnostic(), None);
}

#[test]
fn radau_public_typed_error_preserves_callback_evaluation_stage() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let mut prepared = StiffSolverRequest::Radau {
        problem: RadauProblem::new(vec![Expr::parse_expression("ln(y)")], vec!["y".into()], "t"),
        config: RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.01),
            ..RadauConfig::default()
        },
        initial_state: vec![-1.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .expect("Radau symbolic problem should prepare");

    let report = prepared.try_solve_with_report(None);
    assert!(report.result.is_err());
    assert_eq!(
        report.callback_failure_diagnostic(),
        Some(StiffCallbackFailureDiagnostic {
            evaluation: StiffCallbackEvaluation::Residual,
            reason: StiffCallbackFailureReason::NonFiniteOutput,
            element_index: None,
            callback_time: None,
        })
    );
}

#[test]
fn lsode2_attempt_report_exposes_per_call_telemetry_delta() {
    let config = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(64, 64)
        .with_telemetry(crate::numerical::LSODE2::IvpTelemetry::detailed());
    let mut prepared = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("LSODE2 request should prepare");

    let report = prepared.try_solve_with_report_and_telemetry_delta(None);
    assert!(report.report.result.is_ok());
    let delta = report
        .lsode2_delta
        .expect("LSODE2 should have a per-call delta");
    assert!(matches!(
        delta.scope,
        StiffTelemetryScope::Attempt | StiffTelemetryScope::AttemptAndPreparation
    ));
    assert_eq!(delta.native_solve_calls, 1);
    assert!(delta.native_solve_time_ms >= 0.0);
    assert!(delta.native_step_attempts > 0);
    assert_eq!(
        delta.native_after.solve_calls,
        delta.native_before.solve_calls + 1
    );
    assert_eq!(delta.native_before.algorithm_decision_calls, 0);
    assert!(delta.native_after.algorithm_decision_calls > 0);
    assert!(delta.symbolic_residual_evaluations.unwrap_or_default() > 0);
    assert!(delta.symbolic_residual_time.is_some());

    let config = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(64, 64);
    let mut telemetry_off = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("LSODE2 request with telemetry Off should prepare");
    let off_report = telemetry_off.try_solve_with_report_and_telemetry_delta(None);
    let off_delta = off_report.lsode2_delta.unwrap();
    assert_eq!(off_delta.symbolic_residual_evaluations, None);
    assert_eq!(off_delta.symbolic_jacobian_evaluations, None);
    assert_eq!(off_delta.symbolic_residual_time, None);
    assert_eq!(off_delta.symbolic_jacobian_time, None);
}

#[test]
fn radau_attempt_report_retains_last_committed_state_on_native_failure() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem};

    let problem = RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let config = RadauConfig {
        t_bound: 1.0,
        first_step: Some(0.01),
        max_step: 0.01,
        max_steps: 1,
        ..RadauConfig::default()
    };
    let mut prepared = StiffSolverRequest::Radau {
        problem,
        config,
        initial_state: vec![1.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .expect("Radau request should prepare");

    let report = prepared.try_solve_with_report(None);
    assert!(report.result.is_err());
    let telemetry = report
        .telemetry
        .as_ref()
        .expect("failed Radau telemetry retained");
    assert_eq!(telemetry.solve_id, report.solve_id);
    let diagnostic = report
        .partial_trajectory
        .expect("native failure should preserve the last committed Radau state");
    assert_eq!(diagnostic.solve_id, report.solve_id);
    assert_eq!(diagnostic.solver, StiffSolverKind::Radau);
    assert_eq!(diagnostic.axis.len(), 1);
    assert_eq!(diagnostic.axis[0], 0.01);
    assert_eq!(diagnostic.accepted_steps, Some(1));
    assert!(diagnostic.values[(0, 0)].is_finite());
    assert!(diagnostic.values[(0, 0)] < 1.0 && diagnostic.values[(0, 0)] > 0.9);
}

#[test]
fn stiff_api_forwards_backward_euler_cancellation() {
    let options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        10,
        Some(0.05),
        0.0,
        0.1,
        DVector::from_element(1, 1.0),
    );
    let mut prepared = StiffSolverRequest::BackwardEuler {
        options,
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    }
    .prepare(None)
    .expect("valid BE request should prepare");
    let token = crate::numerical::CancellationToken::new();
    token.cancel();

    let error = prepared
        .try_solve_with_cancellation_token(token)
        .expect_err("pre-cancelled BE should stop before the first step");
    let StiffCancellationError::BackwardEuler(BeError::Cancelled { snapshot }) = error else {
        panic!("expected the native BE cancellation snapshot to pass through");
    };
    assert_eq!(snapshot.current_time, 0.0);
    assert_eq!(snapshot.current_state, vec![1.0]);
    assert_eq!(snapshot.completed_steps, 0);
}

#[test]
fn stiff_api_forwards_radau_cancellation_snapshot() {
    use crate::numerical::Radau::api::{RadauConfig, RadauProblem, RadauTelemetryMode};

    let problem = RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let config = RadauConfig {
        t_bound: 1.0,
        telemetry: RadauTelemetryMode::Detailed,
        ..RadauConfig::default()
    };
    let mut prepared = StiffSolverRequest::Radau {
        problem,
        config,
        initial_state: vec![3.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .expect("valid Radau request should prepare");
    let token = crate::numerical::CancellationToken::new();
    token.cancel();

    let error = prepared
        .try_solve_with_cancellation_token(token)
        .expect_err("pre-cancelled Radau solve must not publish a solution");
    let StiffCancellationError::Radau(
        crate::numerical::Radau::api::RadauCancellationError::Cancelled { snapshot },
    ) = error
    else {
        panic!("expected Radau cancellation snapshot to pass through the facade");
    };
    assert_eq!(snapshot.t, 0.0);
    assert_eq!(snapshot.y, vec![3.0]);
    assert_eq!(snapshot.attempts, 0);
    assert_eq!(snapshot.telemetry.mode, RadauTelemetryMode::Detailed);
    assert_eq!(snapshot.telemetry.counters["residual_calls"], 0);
}

#[test]
fn stiff_api_forwards_lsode2_cancellation_snapshot() {
    let config = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(64, 64);
    let mut prepared = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .expect("valid LSODE2 request should prepare");
    let result_before = prepared.as_lsode2().unwrap().get_result();
    let token = crate::numerical::CancellationToken::new();
    token.cancel();

    let error = prepared
        .try_solve_with_cancellation_token(token)
        .expect_err("pre-cancelled LSODE2 solve must not publish a result");
    let StiffCancellationError::Lsode2(crate::numerical::LSODE2::solver::Lsode2Error::Cancelled {
        snapshot,
    }) = error
    else {
        panic!("expected LSODE2 cancellation snapshot through StiffAPI");
    };
    assert_eq!(
        snapshot.route,
        crate::numerical::LSODE2::solver::Lsode2CancellationRoute::NativeIntegration
    );
    assert_eq!(snapshot.current_time, 0.0);
    assert_eq!(snapshot.accepted_times, vec![0.0]);
    assert_eq!(prepared.as_lsode2().unwrap().get_result(), result_before);
}

#[test]
fn borrowed_trajectory_materializes_row_oriented_dataset_only_when_requested() {
    let axis = DVector::from_vec(vec![0.0, 0.5]);
    let values = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let view = StiffTrajectoryView {
        solver: StiffSolverKind::BackwardEuler,
        axis: &axis,
        values: &values,
    };

    let dataset = view
        .to_dataset("time", vec!["a".into(), "b".into()])
        .unwrap();
    assert_eq!(dataset.axis, axis);
    assert_eq!(dataset.variable_names, vec!["a", "b"]);
    assert_eq!(dataset.values.shape(), (2, 2));
    assert_eq!(dataset.values[(0, 0)], 1.0);
    assert_eq!(dataset.values[(0, 1)], 2.0);
    assert_eq!(dataset.values[(1, 0)], 3.0);
    assert_eq!(dataset.values[(1, 1)], 4.0);

    let error = view.to_dataset("time", vec!["only_one_name".into()]);
    assert!(matches!(
        error,
        Err(StiffPostprocessError::InvalidDataset(
            PostprocessError::InvalidDataset(_)
        ))
    ));
}

#[test]
fn stiff_parameter_loop_keeps_each_native_failure_and_continues() {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.2,
        0.02,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 1.0))
    .with_telemetry_mode(BdfTelemetryMode::Counters);
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("valid BDF request should prepare");

    let report = prepared.try_solve_parameter_loop(
        DVector::from_element(1, 1.0),
        &[vec![1.0], vec![], vec![2.0]],
    );

    assert_eq!(report.points.len(), 3);
    assert!(report.points[0].result.is_ok());
    assert!(report.points[1].result.is_err());
    assert!(report.points[2].result.is_ok());
    assert!(report.points[0].telemetry.is_some());
    assert!(report.points[1].telemetry.is_none());
    assert!(report.points[2].telemetry.is_some());
    assert_ne!(report.points[0].solve_id, report.points[1].solve_id);
    assert_ne!(report.points[1].solve_id, report.points[2].solve_id);
    let failed_point = &report.points[1];
    assert!(failed_point.partial_trajectory.is_none());
    for index in [0, 2] {
        let solution = report.points[index].result.as_ref().unwrap();
        assert_eq!(solution.values[(0, 0)], 1.0);
        assert_eq!(solution.values.nrows(), solution.x_mesh.len());
    }
}

#[test]
fn fresh_solve_with_new_initial_state_retains_current_parameter_binding() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;

    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.2,
        0.02,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 2.0))
    .with_telemetry_mode(BdfTelemetryMode::Counters);
    let mut prepared = StiffSolverRequest::Bdf { options }
        .prepare(None)
        .expect("BDF should prepare");

    prepared
        .try_solve_with_initial_state_in_interval(0.0, DVector::from_element(1, 3.0), 0.2)
        .expect("fresh solve with a replacement initial state should succeed");
    let view = prepared.trajectory_view().expect("trajectory is retained");
    assert_eq!(view.values[(0, 0)], 3.0);
    assert!(view.values[(view.values.nrows() - 1, 0)] < 3.0);
    assert!(prepared.telemetry_snapshot().is_ok());
}

#[test]
fn same_interval_initial_state_rebind_is_consistent_across_all_routes() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;
    use crate::numerical::BE::BeTelemetryMode;
    use crate::numerical::LSODE2::IvpTelemetry;
    use crate::numerical::Radau::api::{
        RadauConfig, RadauOutputPolicy, RadauProblem, RadauTelemetryMode,
    };

    let equation = || vec![Expr::parse_expression("-rate*y")];
    let states = || vec!["y".into()];
    let parameters = || vec!["rate".into()];
    let configured_y0 = DVector::from_element(1, 1.0);
    let replacement_y0 = DVector::from_element(1, 3.0);
    let expected_final = 3.0 * (-2.0_f64 * 0.2).exp();

    let bdf_options = BdfSolverOptions::for_bdf(
        equation(),
        states(),
        "t".into(),
        0.0,
        configured_y0.clone(),
        0.2,
        0.01,
        1e-9,
        1e-11,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(parameters())
    .with_equation_parameter_values(DVector::from_element(1, 2.0))
    .with_telemetry_mode(BdfTelemetryMode::Counters);
    let mut bdf = StiffSolverRequest::Bdf {
        options: bdf_options,
    }
    .prepare(None)
    .unwrap();
    bdf.try_solve_with_initial_state(replacement_y0.clone())
        .unwrap();
    let bdf_view = bdf.trajectory_view().unwrap();
    assert_eq!(bdf_view.values[(0, 0)], 3.0);
    assert!((bdf_view.values[(bdf_view.values.nrows() - 1, 0)] - expected_final).abs() < 2e-7);

    let be_options = BeSolverOptions::new(
        equation(),
        states(),
        "t".into(),
        1e-10,
        20,
        Some(0.001),
        0.0,
        0.2,
        configured_y0.clone(),
    )
    .with_telemetry_mode(BeTelemetryMode::Counters);
    let mut be = StiffSolverRequest::BackwardEuler {
        options: be_options,
        equation_parameters: parameters(),
        parameter_values: vec![2.0],
    }
    .prepare(None)
    .unwrap();
    be.try_solve_with_initial_state(replacement_y0.clone())
        .unwrap();
    let be_view = be.trajectory_view().unwrap();
    assert_eq!(be_view.values[(0, 0)], 3.0);
    assert!((be_view.values[(be_view.values.nrows() - 1, 0)] - expected_final).abs() < 0.004);

    let lsode2_config = Lsode2ProblemConfig::new(
        equation(),
        states(),
        "t".into(),
        0.0,
        configured_y0.clone(),
        0.2,
        0.01,
        1e-9,
        1e-11,
    )
    .with_equation_parameters(parameters())
    .with_equation_parameter_values(DVector::from_element(1, 2.0))
    .with_telemetry(IvpTelemetry::counters());
    let mut lsode2 = StiffSolverRequest::Lsode2 {
        config: lsode2_config,
        logging_level: None,
    }
    .prepare(None)
    .unwrap();
    lsode2
        .try_solve_with_initial_state(replacement_y0.clone())
        .unwrap();
    let lsode2_view = lsode2.trajectory_view().unwrap();
    assert_eq!(lsode2_view.values[(0, 0)], 3.0);
    assert!(
        (lsode2_view.values[(lsode2_view.values.nrows() - 1, 0)] - expected_final).abs() < 2e-7
    );

    let radau_problem =
        RadauProblem::new(equation(), states(), "t").with_parameter_names(parameters());
    let radau_config = RadauConfig {
        t_bound: 0.2,
        first_step: Some(0.01),
        max_step: 0.02,
        output: RadauOutputPolicy::Dense,
        telemetry: RadauTelemetryMode::Counters,
        ..RadauConfig::default()
    };
    let mut radau = StiffSolverRequest::Radau {
        problem: radau_problem,
        config: radau_config,
        initial_state: vec![1.0],
        parameters: vec![2.0],
    }
    .prepare(None)
    .unwrap();
    let StiffSolveOutcome::Radau(solution) =
        radau.try_solve_with_initial_state(replacement_y0).unwrap()
    else {
        panic!("Radau facade must preserve the native result type");
    };
    assert_eq!(solution.sample(0.0).unwrap()[0], 3.0);
    assert!((solution.y[0] - expected_final).abs() < 2e-7);
}

fn assert_parameter_loop_outputs_match<NativeTelemetry, NativeError>(
    native: &crate::numerical::ivp_parameter_loop::IvpParameterLoopReport<
        NativeTelemetry,
        NativeError,
    >,
    facade: &StiffParameterLoopReport,
) {
    assert_eq!(native.points.len(), facade.points.len());
    for (native_point, facade_point) in native.points.iter().zip(&facade.points) {
        assert_eq!(native_point.index, facade_point.index);
        assert_eq!(native_point.parameter_values, facade_point.parameter_values);
        assert_eq!(native_point.result.is_ok(), facade_point.result.is_ok());
        if let (Ok(native_solution), Ok(facade_solution)) =
            (&native_point.result, &facade_point.result)
        {
            assert_eq!(native_solution.x_mesh, facade_solution.x_mesh);
            assert_eq!(native_solution.values, facade_solution.values);
        }
    }
}

#[test]
fn stiff_parameter_loop_matches_all_native_routes() {
    use crate::numerical::BDF::BDF_api::BdfTelemetryMode;
    use crate::numerical::BE::BeTelemetryMode;
    use crate::numerical::LSODE2::{IvpTelemetry, Lsode2ProblemConfig};
    use crate::numerical::Radau::api::{
        RadauConfig, RadauOutputPolicy, RadauProblem, RadauSolver, RadauTelemetryMode,
    };

    let parameter_vectors = [vec![0.5], vec![], vec![1.5]];
    let initial_state = DVector::from_element(1, 1.0);

    let bdf_options = || {
        BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            initial_state.clone(),
            0.2,
            0.02,
            1e-8,
            1e-10,
            None,
            false,
            Some(0.01),
        )
        .with_equation_parameters(vec!["rate".into()])
        .with_equation_parameter_values(DVector::from_element(1, 1.0))
        .with_telemetry_mode(BdfTelemetryMode::Counters)
    };
    let mut native_bdf = BdfSolver::new_with_options(bdf_options());
    native_bdf.try_generate().unwrap();
    let native_bdf_report =
        native_bdf.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    let mut facade_bdf = StiffSolverRequest::Bdf {
        options: bdf_options(),
    }
    .prepare(None)
    .unwrap();
    let facade_bdf_report =
        facade_bdf.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    assert_parameter_loop_outputs_match(&native_bdf_report, &facade_bdf_report);
    assert!(matches!(
        facade_bdf_report.points[1].result,
        Err(StiffParameterLoopError::Solve(StiffSolveError::Bdf(_)))
    ));
    for (native, facade) in native_bdf_report
        .points
        .iter()
        .zip(&facade_bdf_report.points)
    {
        if facade.result.is_err() {
            assert!(facade.telemetry.is_none());
            assert!(facade.partial_trajectory.is_none());
            continue;
        }
        let Some(StiffAttemptTelemetry {
            snapshot: StiffTelemetrySnapshot::Bdf { statistics, .. },
            ..
        }) = &facade.telemetry
        else {
            panic!("BDF facade loop must preserve its native telemetry variant");
        };
        assert_eq!(
            native.telemetry.statistics.solve_calls,
            statistics.solve_calls
        );
        assert_eq!(
            native.telemetry.statistics.residual_calls,
            statistics.residual_calls
        );
        assert_eq!(
            native.telemetry.statistics.jacobian_calls,
            statistics.jacobian_calls
        );
    }

    let radau_problem = || {
        RadauProblem::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t",
        )
        .with_parameter_names(vec!["rate".into()])
    };
    let radau_config = RadauConfig {
        t_bound: 0.2,
        first_step: Some(0.02),
        max_step: 0.05,
        output: RadauOutputPolicy::Dense,
        telemetry: RadauTelemetryMode::Counters,
        ..RadauConfig::default()
    };
    let mut native_radau = RadauSolver::prepare(radau_problem(), radau_config.clone()).unwrap();
    let native_radau_report = native_radau.try_solve_parameter_loop(&[1.0], &parameter_vectors);
    let mut facade_radau = StiffSolverRequest::Radau {
        problem: radau_problem(),
        config: radau_config,
        initial_state: vec![1.0],
        parameters: vec![1.0],
    }
    .prepare(None)
    .unwrap();
    let facade_radau_report =
        facade_radau.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    assert_parameter_loop_outputs_match(&native_radau_report, &facade_radau_report);
    assert!(matches!(
        facade_radau_report.points[1].result,
        Err(StiffParameterLoopError::Solve(StiffSolveError::Radau(_)))
    ));
    for (native, facade) in native_radau_report
        .points
        .iter()
        .zip(&facade_radau_report.points)
    {
        if facade.result.is_err() {
            assert!(facade.telemetry.is_none());
            assert!(facade.partial_trajectory.is_none());
            continue;
        }
        match (
            &native.telemetry,
            facade.telemetry.as_ref().map(|attempt| &attempt.snapshot),
        ) {
            (Some(native), Some(StiffTelemetrySnapshot::Radau(facade))) => {
                assert_eq!(native.counters, facade.counters);
            }
            (None, None) => {}
            (native, facade) => panic!(
                "Radau telemetry availability/route differs: native={native:?}, facade={facade:?}"
            ),
        }
    }

    let be_options = || {
        BeSolverOptions::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            1e-9,
            20,
            Some(0.01),
            0.0,
            0.2,
            initial_state.clone(),
        )
        .with_telemetry_mode(BeTelemetryMode::Counters)
    };
    let mut native_be = BE::try_new_with_options(be_options()).unwrap();
    native_be
        .try_set_equation_parameters(Some(&["rate"]))
        .unwrap();
    native_be
        .try_set_parameter_values(DVector::from_element(1, 1.0))
        .unwrap();
    let native_be_report =
        native_be.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    let mut facade_be = StiffSolverRequest::BackwardEuler {
        options: be_options(),
        equation_parameters: vec!["rate".into()],
        parameter_values: vec![1.0],
    }
    .prepare(None)
    .unwrap();
    let facade_be_report =
        facade_be.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    assert_parameter_loop_outputs_match(&native_be_report, &facade_be_report);
    assert!(matches!(
        facade_be_report.points[1].result,
        Err(StiffParameterLoopError::Solve(
            StiffSolveError::BackwardEuler(_)
        ))
    ));
    for (native, facade) in native_be_report.points.iter().zip(&facade_be_report.points) {
        if facade.result.is_err() {
            assert!(facade.telemetry.is_none());
            assert!(facade.partial_trajectory.is_none());
            continue;
        }
        let Some(StiffAttemptTelemetry {
            snapshot:
                StiffTelemetrySnapshot::BackwardEuler {
                    statistics,
                    details,
                    ..
                },
            ..
        }) = &facade.telemetry
        else {
            panic!("Backward Euler facade loop must preserve its native telemetry variant");
        };
        assert_eq!(
            native.telemetry.statistics.solve_calls,
            statistics.solve_calls
        );
        assert_eq!(native.telemetry.details, *details);
    }

    let lsode2_config = || {
        Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            initial_state.clone(),
            0.2,
            0.02,
            1e-8,
            1e-10,
        )
        .with_equation_parameters(vec!["rate".into()])
        .with_equation_parameter_values(DVector::from_element(1, 1.0))
        .with_telemetry(IvpTelemetry::counters())
    };
    let mut native_lsode2 = Lsode2Solver::new(lsode2_config()).unwrap();
    let native_lsode2_report =
        native_lsode2.try_solve_parameter_loop(initial_state.clone(), &parameter_vectors);
    let mut facade_lsode2 = StiffSolverRequest::Lsode2 {
        config: lsode2_config(),
        logging_level: None,
    }
    .prepare(None)
    .unwrap();
    let facade_lsode2_report =
        facade_lsode2.try_solve_parameter_loop(initial_state, &parameter_vectors);
    assert_parameter_loop_outputs_match(&native_lsode2_report, &facade_lsode2_report);
    assert!(matches!(
        facade_lsode2_report.points[1].result,
        Err(StiffParameterLoopError::Solve(StiffSolveError::Lsode2(_)))
    ));
    for (native, facade) in native_lsode2_report
        .points
        .iter()
        .zip(&facade_lsode2_report.points)
    {
        if facade.result.is_err() {
            assert!(facade.telemetry.is_none());
            assert!(facade.partial_trajectory.is_none());
            continue;
        }
        let Some(StiffAttemptTelemetry {
            snapshot:
                StiffTelemetrySnapshot::Lsode2 {
                    statistics,
                    native: native_statistics,
                    ..
                },
            ..
        }) = &facade.telemetry
        else {
            panic!("LSODE2 facade loop must preserve its native telemetry variant");
        };
        assert_eq!(
            native.telemetry.statistics.solve_calls,
            statistics.solve_calls
        );
        assert_eq!(
            native.telemetry.native_statistics.solve_calls,
            native_statistics.solve_calls
        );
        assert_eq!(
            native.telemetry.native_statistics.executed_bdf_count,
            native_statistics.executed_bdf_count
        );
        assert_eq!(
            native.telemetry.native_statistics.native_step_attempts,
            native_statistics.native_step_attempts
        );
        assert_eq!(
            native.telemetry.native_statistics.native_step_accepts,
            native_statistics.native_step_accepts
        );
        assert_eq!(
            native
                .telemetry
                .native_statistics
                .native_step_rejects_error_test,
            native_statistics.native_step_rejects_error_test
        );
        assert_eq!(
            native.telemetry.native_statistics.native_residual_calls,
            native_statistics.native_residual_calls
        );
        assert_eq!(
            native.telemetry.native_statistics.native_jacobian_calls,
            native_statistics.native_jacobian_calls
        );
        assert_eq!(
            native.telemetry.native_statistics.native_linear_solve_calls,
            native_statistics.native_linear_solve_calls
        );
    }
}

#[test]
fn prepared_solver_reports_unavailable_or_solver_specific_trajectory_routes() {
    let bdf = prepare_bdf(
        BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1.0),
            0.1,
            0.025,
            1e-7,
            1e-9,
            None,
            false,
            None,
        ),
        None,
    )
    .unwrap();
    assert!(matches!(
        PreparedStiffSolver::Bdf(bdf).trajectory_view(),
        Err(StiffPostprocessError::ResultUnavailable {
            solver: StiffSolverKind::Bdf
        })
    ));

    let be = prepare_backward_euler(
        BeSolverOptions::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            1e-8,
            20,
            Some(0.01),
            0.0,
            0.1,
            DVector::from_element(1, 1.0),
        ),
        None,
    )
    .unwrap();
    let prepared_be = PreparedStiffSolver::BackwardEuler(be);
    let be_view = prepared_be
        .trajectory_view()
        .expect("BE deliberately retains its initial partial trajectory");
    assert_eq!(be_view.axis.as_slice(), &[0.0]);
    assert_eq!(be_view.values.shape(), (1, 1));
    assert_eq!(be_view.values[(0, 0)], 1.0);

    let lsode = prepare_lsode2(lsode2_config(), None).unwrap();
    assert!(matches!(
        PreparedStiffSolver::Lsode2(lsode).trajectory_view(),
        Err(StiffPostprocessError::ResultUnavailable {
            solver: StiffSolverKind::Lsode2
        })
    ));

    let radau = prepare_radau(
        crate::numerical::Radau::api::RadauProblem::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t",
        ),
        RadauConfig::default(),
        None,
    )
    .unwrap();
    assert!(matches!(
        PreparedStiffSolver::Radau(PreparedRadau {
            solver: radau,
            initial_state: vec![1.0],
            parameters: Vec::new(),
            state_bounds: None,
            events: None,
        })
        .trajectory_view(),
        Err(StiffPostprocessError::RadauSolutionRequired)
    ));
}

#[test]
fn radau_dataset_uses_explicit_dense_output_samples_and_preserves_typed_errors() {
    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t",
    );
    let mut solver = prepare_radau(
        problem,
        RadauConfig {
            t_bound: 1.0,
            output: crate::numerical::Radau::api::RadauOutputPolicy::Dense,
            telemetry: crate::numerical::Radau::api::RadauTelemetryMode::Detailed,
            ..RadauConfig::default()
        },
        None,
    )
    .unwrap();
    let solution = solver.solve(&[1.0]).unwrap();
    assert!(matches!(
        StiffTelemetrySnapshot::from_radau_solution(&solution),
        StiffTelemetrySnapshot::Radau(ref telemetry)
            if telemetry.mode == crate::numerical::Radau::api::RadauTelemetryMode::Detailed
    ));
    let dataset =
        radau_postprocess_dataset(&solution, &[0.0, 0.5, 1.0], "time", vec!["y".into()]).unwrap();
    assert_eq!(dataset.values.shape(), (3, 1));
    assert!((dataset.values[(0, 0)] - 1.0).abs() < 1e-14);
    assert!((dataset.values[(1, 0)] - (-0.5_f64).exp()).abs() < 2e-5);
    assert!((dataset.values[(2, 0)] - (-1.0_f64).exp()).abs() < 2e-5);

    let outside = radau_postprocess_dataset(&solution, &[2.0], "time", vec!["y".into()]);
    assert!(matches!(
        outside,
        Err(StiffPostprocessError::RadauSampling(_))
    ));
}

#[test]
fn postprocessing_plan_failure_keeps_source_trajectory_borrowable() {
    let axis = DVector::from_vec(vec![0.0, 1.0]);
    let values = DMatrix::from_column_slice(2, 1, &[1.0, 0.5]);
    let view = StiffTrajectoryView {
        solver: StiffSolverKind::Lsode2,
        axis: &axis,
        values: &values,
    };
    let target = std::env::temp_dir().join(format!(
        "rst-stiff-postprocess-target-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&target).unwrap();
    let plan = PostprocessPlan::new().write_report(&target);

    let error = view.execute("time", vec!["y".into()], &plan).unwrap_err();
    assert!(matches!(
        error,
        StiffPostprocessError::PlanExecution {
            solver: StiffSolverKind::Lsode2,
            ..
        }
    ));
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(view.values[(1, 0)], 0.5);

    std::fs::remove_dir_all(target).unwrap();
}

#[test]
fn expr_dense_preset_changes_only_shared_axes() {
    let mut radau = RadauConfig::default();
    radau.rtol = 2.5e-5;
    radau.max_steps = 42;
    StiffPreset::expr_dense().apply_radau(&mut radau).unwrap();
    assert_eq!(radau.frontend, RadauFrontend::ExprLegacy);
    assert_eq!(radau.matrix_layout, RadauMatrixLayout::Dense);
    assert_eq!(radau.rtol, 2.5e-5);
    assert_eq!(radau.max_steps, 42);

    let mut be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    be.max_steps = 123;
    StiffPreset::expr_dense().apply_be(&mut be).unwrap();
    assert_eq!(
        be.symbolic_assembly_backend,
        BeSymbolicAssemblyBackend::ExprLegacy
    );
    assert_eq!(be.max_steps, 123);
}

#[test]
fn lambdify_preset_explicitly_disables_backward_euler_aot_resolution() {
    let applicability = StiffPreset::lambdify()
        .describe()
        .solvers
        .into_iter()
        .find(|entry| entry.solver == StiffSolverKind::BackwardEuler)
        .unwrap();
    assert_eq!(
        applicability.applicability,
        StiffPresetApplicability::Supported
    );

    let mut options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        0.1,
        DVector::from_element(1, 1.0),
    );
    options.telemetry_mode = crate::numerical::BE::BeTelemetryMode::Counters;
    options.generated_backend_config.handoff_path =
        Some(std::path::PathBuf::from("unused-be-handoff.json"));
    options.generated_backend_config.build_policy = SymbolicIvpAotBuildPolicy::RequirePrebuilt;

    StiffPreset::lambdify().apply_be(&mut options).unwrap();

    assert!(options.generated_backend_config.resolver.is_none());
    assert!(options.generated_backend_config.handoff_path.is_none());
    assert_eq!(
        options.generated_backend_config.build_policy,
        SymbolicIvpAotBuildPolicy::UseIfAvailable
    );
    let mut solver = prepare_backward_euler(options, None).unwrap();
    solver.try_solve().expect("explicit BE Lambdify solve");
    let (_, states) = solver.get_result();
    assert!(states.unwrap().iter().all(|value| value.is_finite()));
    assert_eq!(
        solver
            .symbolic_ivp_telemetry_snapshot()
            .expect("symbolic route telemetry should be available")
            .execution,
        crate::symbolic::ivp_telemetry::IvpTelemetryExecution::Lambdify
    );
}

#[test]
fn backend_rejects_structured_layout_instead_of_densifying() {
    let mut options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    let error = StiffPreset::default()
        .with_matrix_layout(StiffMatrixLayout::Sparse)
        .apply_be(&mut options)
        .unwrap_err();
    assert!(matches!(
        error,
        StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::BackwardEuler,
            ..
        }
    ));
}

#[test]
fn radau_auto_band_preset_uses_native_symbolic_inference() {
    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![
            Expr::parse_expression("-2*y0 + y1"),
            Expr::parse_expression("y0 - 2*y1 + y2"),
            Expr::parse_expression("y1 - 2*y2"),
        ],
        vec!["y0".into(), "y1".into(), "y2".into()],
        "t",
    );
    let preset = StiffPreset::default().with_matrix_layout(StiffMatrixLayout::BandedAuto);
    let solver = prepare_radau(problem, RadauConfig::default(), Some(&preset))
        .expect("StiffAPI should pass automatic bandwidth to native Radau preparation");

    assert_eq!(
        solver.config().matrix_layout,
        RadauMatrixLayout::Banded { lower: 1, upper: 1 }
    );
}

#[test]
fn route_aware_request_dispatches_without_flattening_native_configs() {
    let radau_request = StiffSolverRequest::Radau {
        problem: crate::numerical::Radau::api::RadauProblem::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t",
        ),
        config: RadauConfig::default(),
        initial_state: vec![1.0],
        parameters: Vec::new(),
    };
    let mut radau = radau_request
        .prepare(Some(&StiffPreset::expr_dense()))
        .expect("Radau request should dispatch to its native preparation");
    assert_eq!(radau.kind(), StiffSolverKind::Radau);
    assert!(radau.as_radau().is_some());
    assert!(radau.as_backward_euler().is_none());
    assert!(matches!(radau.try_solve(), Ok(StiffSolveOutcome::Radau(_))));

    let be_request = StiffSolverRequest::BackwardEuler {
        options: BeSolverOptions::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            1e-8,
            20,
            Some(0.01),
            0.0,
            0.1,
            DVector::from_element(1, 1.0),
        ),
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    };
    let be = be_request
        .prepare(Some(&StiffPreset::expr_dense()))
        .expect("BE request should dispatch to its native preparation");
    assert_eq!(be.kind(), StiffSolverKind::BackwardEuler);
    assert!(be.as_backward_euler().is_some());
    assert!(be.as_radau().is_none());
}

#[test]
fn dispatched_solve_preserves_native_error_and_keeps_solver_available() {
    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t",
    )
    .with_parameter_names(vec!["rate".into()]);
    let mut prepared = StiffSolverRequest::Radau {
        problem,
        config: RadauConfig::default(),
        initial_state: vec![1.0],
        parameters: Vec::new(),
    }
    .prepare(None)
    .unwrap();

    let error = prepared.try_solve().unwrap_err();
    assert_eq!(error.solver_kind(), StiffSolverKind::Radau);
    assert!(matches!(error, StiffSolveError::Radau(ref native)
        if native.kind() == crate::numerical::Radau::api::RadauErrorKind::Shape));
    assert!(std::error::Error::source(&error).is_some());
    assert!(prepared.as_radau().is_some());
}

#[test]
fn composition_rejects_duplicate_axes_and_preserves_independent_profiles() {
    let preset = StiffPreset::expr_dense()
        .compose(StiffPreset::default().with_telemetry(SolverTelemetryMode::Timings))
        .unwrap();
    assert!(matches!(
        StiffPreset::lambdify().compose(StiffPreset::lambdify()),
        Err(StiffApiError::ConflictingPresetAxis("execution"))
    ));
    assert!(matches!(
        preset.compose(StiffPreset::default().with_frontend(StiffFrontend::AtomViewNative)),
        Err(StiffApiError::ConflictingPresetAxis("frontend"))
    ));
    assert!(matches!(
        StiffPreset::default()
            .with_callback_policy(StiffCallbackPolicy::Sequential)
            .compose(
                StiffPreset::default()
                    .with_callback_policy(StiffCallbackPolicy::Auto { min_work: 64 })
            ),
        Err(StiffApiError::ConflictingPresetAxis("callback_policy"))
    ));
}

#[test]
fn named_profiles_change_only_their_declared_axes() {
    assert_eq!(
        StiffPreset::expr_dense().frontend,
        Some(StiffFrontend::ExprLegacy)
    );
    assert_eq!(
        StiffPreset::expr_dense().matrix_layout,
        Some(StiffMatrixLayout::Dense)
    );
    assert_eq!(
        StiffPreset::atom_sparse().frontend,
        Some(StiffFrontend::AtomViewNative)
    );
    assert_eq!(
        StiffPreset::atom_sparse().matrix_layout,
        Some(StiffMatrixLayout::Sparse)
    );
    assert_eq!(
        StiffPreset::expr_banded_auto().matrix_layout,
        Some(StiffMatrixLayout::BandedAuto)
    );
    assert_eq!(
        StiffPreset::automatic_callbacks(48).callback_policy,
        Some(StiffCallbackPolicy::Auto { min_work: 48 })
    );
    assert!(StiffPreset::atom_dense().execution.is_none());
    assert!(StiffPreset::expr_sparse().telemetry.is_none());
    assert_eq!(StiffPreset::solve_1d().required_state_dimension, Some(1));
    assert_eq!(
        StiffPreset::solve_1d().frontend,
        Some(StiffFrontend::ExprLegacy)
    );
    assert_eq!(
        StiffPreset::solve_1d().matrix_layout,
        Some(StiffMatrixLayout::Dense)
    );
}

#[test]
fn preset_catalog_and_composed_descriptions_report_fields_tools_and_constraints() {
    let catalog = StiffPreset::catalog();
    let names = catalog
        .iter()
        .map(|entry| entry.name)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        names.len(),
        catalog.len(),
        "preset catalog names must be unique"
    );
    assert!(names.contains("solve_1d"));
    assert!(names.contains("aot_tcc"));
    let aot_template = catalog
        .iter()
        .find(|entry| entry.name == "aot_tcc")
        .unwrap();
    assert_eq!(
        aot_template.tools_if_aot_build_needed,
        &["cargo", "rustc", "tcc"]
    );
    assert!(aot_template.requires_output_directory);

    let prebuilt = StiffPreset::default()
        .with_execution(StiffExecution::Aot(
            SymbolicIvpGeneratedBackendConfig::require_prebuilt().with_c_tcc(),
        ))
        .describe();
    assert!(prebuilt.tools_if_aot_build_needed.is_empty());

    let banded = StiffPreset::atom_banded_auto().describe();
    assert_eq!(
        banded.fields_changed,
        vec!["symbolic_frontend", "linear_system_layout"]
    );
    assert_eq!(
        banded
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Bdf)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Unsupported
    );
    assert_eq!(
        banded
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Radau)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Supported
    );
    assert_eq!(
        banded
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::BackwardEuler)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Unsupported
    );
    assert_eq!(
        banded
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Lsode2)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Conditional
    );
    assert!(
        banded
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Lsode2)
            .unwrap()
            .constraint
            .unwrap()
            .contains("symbolic")
    );

    let callback_aot = StiffPreset::parallel_callbacks(64)
        .compose(StiffPreset::aot_tcc("unused-catalog-test"))
        .unwrap()
        .describe();
    assert_eq!(
        callback_aot.tools_if_aot_build_needed,
        vec!["cargo", "rustc", "tcc"]
    );
    assert_eq!(
        callback_aot
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Bdf)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Unsupported
    );
    assert_eq!(
        callback_aot
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Radau)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Supported
    );
    assert_eq!(
        callback_aot
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::BackwardEuler)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Unsupported
    );
    assert_eq!(
        callback_aot
            .solvers
            .iter()
            .find(|entry| entry.solver == StiffSolverKind::Lsode2)
            .unwrap()
            .applicability,
        StiffPresetApplicability::Unsupported
    );
}

#[test]
fn every_preset_catalog_entry_matches_its_constructor_description() {
    let cases = [
        ("solve_1d", StiffPreset::solve_1d()),
        ("expr_dense", StiffPreset::expr_dense()),
        ("atom_dense", StiffPreset::atom_dense()),
        ("expr_sparse", StiffPreset::expr_sparse()),
        ("atom_sparse", StiffPreset::atom_sparse()),
        ("expr_banded_auto", StiffPreset::expr_banded_auto()),
        ("atom_banded_auto", StiffPreset::atom_banded_auto()),
        ("lambdify", StiffPreset::lambdify()),
        ("sequential_callbacks", StiffPreset::sequential_callbacks()),
        ("parallel_callbacks", StiffPreset::parallel_callbacks(32)),
        ("automatic_callbacks", StiffPreset::automatic_callbacks(32)),
        ("aot_tcc", StiffPreset::aot_tcc("unused-catalog")),
        ("aot_gcc", StiffPreset::aot_gcc("unused-catalog")),
        ("aot_zig", StiffPreset::aot_zig("unused-catalog")),
        ("aot_rust", StiffPreset::aot_rust("unused-catalog")),
    ];

    assert_eq!(cases.len(), StiffPreset::catalog().len());
    for (name, preset) in cases {
        let entry = StiffPreset::catalog()
            .iter()
            .find(|entry| entry.name == name)
            .unwrap_or_else(|| panic!("missing catalog entry for {name}"));
        let description = preset.describe();
        assert_eq!(description.fields_changed, entry.fields_changed, "{name}");
        assert_eq!(
            description.tools_if_aot_build_needed, entry.tools_if_aot_build_needed,
            "{name}"
        );
        assert_eq!(
            entry.requires_output_directory,
            matches!(preset.execution, Some(StiffExecution::Aot(_))),
            "{name}"
        );
    }
}

#[test]
fn named_aot_profiles_retain_exact_codegen_and_build_policy() {
    let cases = [
        (
            StiffPreset::aot_tcc("unused-tcc"),
            AotCodegenBackend::C,
            Some("tcc"),
        ),
        (
            StiffPreset::aot_gcc("unused-gcc"),
            AotCodegenBackend::C,
            Some("gcc"),
        ),
        (
            StiffPreset::aot_zig("unused-zig"),
            AotCodegenBackend::Zig,
            None,
        ),
        (
            StiffPreset::aot_rust("unused-rust"),
            AotCodegenBackend::Rust,
            None,
        ),
    ];

    for (preset, backend, compiler) in cases {
        let Some(StiffExecution::Aot(config)) = preset.execution else {
            panic!("named AOT profile must explicitly select AOT");
        };
        assert_eq!(config.aot_codegen_backend, backend);
        assert_eq!(config.aot_c_compiler.as_deref(), compiler);
        assert!(matches!(
                config.build_policy,
                SymbolicIvpAotBuildPolicy::BuildIfMissing {
                    profile: crate::symbolic::codegen::rust_backend::codegen_aot_build::AotBuildProfile::Release
                }
            ));
    }
}

#[test]
fn frontend_presets_forward_expr_and_atom_to_all_solver_adapters() {
    for (frontend, ivp_backend, be_backend, radau_frontend, lsode_assembly) in [
        (
            StiffFrontend::ExprLegacy,
            IvpSymbolicAssemblyBackend::ExprLegacy,
            BeSymbolicAssemblyBackend::ExprLegacy,
            RadauFrontend::ExprLegacy,
            Lsode2SymbolicAssemblyBackend::ExprLegacy,
        ),
        (
            StiffFrontend::AtomViewNative,
            IvpSymbolicAssemblyBackend::AtomView,
            BeSymbolicAssemblyBackend::AtomViewNative,
            RadauFrontend::AtomViewNative,
            Lsode2SymbolicAssemblyBackend::AtomView,
        ),
    ] {
        let preset = StiffPreset::default().with_frontend(frontend);
        let bdf = prepare_bdf(
            BdfSolverOptions::for_bdf(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t".into(),
                0.0,
                DVector::from_element(1, 1.0),
                0.1,
                0.025,
                1e-7,
                1e-9,
                None,
                false,
                None,
            ),
            Some(&preset),
        )
        .unwrap();
        assert_eq!(bdf.symbolic_assembly_backend(), ivp_backend);

        let be = prepare_backward_euler(
            BeSolverOptions::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t".into(),
                1e-8,
                20,
                Some(0.01),
                0.0,
                0.1,
                DVector::from_element(1, 1.0),
            ),
            Some(&preset),
        )
        .unwrap();
        assert_eq!(be.symbolic_assembly_backend(), be_backend);

        let radau = prepare_radau(
            crate::numerical::Radau::api::RadauProblem::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t",
            ),
            RadauConfig::default(),
            Some(&preset),
        )
        .unwrap();
        assert_eq!(radau.config().frontend, radau_frontend);

        let lsode = prepare_lsode2(lsode2_config(), Some(&preset)).unwrap();
        assert!(matches!(
            lsode.config().residual_jacobian_source,
            Lsode2ResidualJacobianSource::Symbolic { assembly, .. }
                if assembly == lsode_assembly
        ));
    }
}

#[test]
fn callback_policy_forwards_to_radau_and_is_rejected_by_backward_euler() {
    let mut config = RadauConfig::default();
    StiffPreset::default()
        .with_callback_policy(StiffCallbackPolicy::Auto { min_work: 128 })
        .apply_radau(&mut config)
        .unwrap();
    assert_eq!(
        config.execution_policy,
        RadauExecutionPolicy::Auto { min_work: 128 }
    );

    let mut be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    assert!(matches!(
        StiffPreset::default()
            .with_callback_policy(StiffCallbackPolicy::Sequential)
            .apply_be(&mut be),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::BackwardEuler,
            ..
        })
    ));
}

#[test]
fn bdf_lambdify_policy_and_live_callback_telemetry_cover_completed_solve() {
    let policies = [
        StiffCallbackPolicy::Sequential,
        StiffCallbackPolicy::Auto { min_work: 0 },
        StiffCallbackPolicy::Parallel { min_work: 0 },
    ];
    let mut reference = None::<Vec<f64>>;

    for policy in policies {
        let names = vec!["y0", "y1", "y2", "y3"];
        let options = BdfSolverOptions::for_bdf(
            names
                .iter()
                .map(|name| Expr::parse_expression(&format!("-{name}")))
                .collect(),
            names.iter().map(|name| (*name).to_owned()).collect(),
            "t".into(),
            0.0,
            DVector::from_element(names.len(), 1.0),
            0.08,
            0.01,
            1e-7,
            1e-9,
            None,
            false,
            Some(0.01),
        )
        .with_telemetry_mode(BdfTelemetryMode::Detailed);
        let request = StiffSolverRequest::Bdf { options };
        let preset = StiffPreset::default()
            .with_callback_policy(policy)
            .with_telemetry(SolverTelemetryMode::Detailed);
        let mut solver = StiffSolverSettings::new(StiffSolverKind::Bdf)
            .with_preset(preset)
            .prepare(request)
            .expect("BDF Lambdify scheduling policy should be supported");

        solver.try_solve().expect("BDF solve should succeed");
        let StiffTelemetrySnapshot::Bdf {
            mode,
            statistics,
            symbolic: Some(symbolic),
        } = solver
            .telemetry_snapshot()
            .expect("BDF telemetry snapshot should be available")
        else {
            panic!("BDF should expose native and symbolic telemetry");
        };
        assert_eq!(mode, SolverTelemetryMode::Detailed);
        assert_eq!(
            symbolic.lambdify_execution_policy,
            match policy {
                StiffCallbackPolicy::Sequential => IvpLambdifyExecutionPolicy::Sequential,
                StiffCallbackPolicy::Auto { min_work } => {
                    IvpLambdifyExecutionPolicy::Auto { min_work }
                }
                StiffCallbackPolicy::Parallel { min_work } => {
                    IvpLambdifyExecutionPolicy::Parallel { min_work }
                }
            }
        );
        assert!(statistics.residual_calls > 0);
        assert!(statistics.jacobian_calls > 0);
        assert!(symbolic.residual_evaluations > 0);
        assert!(symbolic.jacobian_evaluations > 0);
        assert!(symbolic.sequential_dispatches + symbolic.parallel_dispatches > 0);
        match policy {
            StiffCallbackPolicy::Sequential => {
                assert_eq!(symbolic.parallel_dispatches, 0);
                assert!(symbolic.sequential_dispatches > 0);
            }
            StiffCallbackPolicy::Parallel { .. } => {
                assert!(symbolic.parallel_dispatches > 0);
            }
            StiffCallbackPolicy::Auto { .. } => {}
        }

        let trajectory = solver
            .trajectory_view()
            .expect("successful BDF solve should expose its trajectory");
        let final_state = trajectory
            .values
            .row(trajectory.values.nrows() - 1)
            .iter()
            .copied()
            .collect::<Vec<_>>();
        if let Some(reference) = &reference {
            for (actual, expected) in final_state.iter().zip(reference) {
                assert!((actual - expected).abs() < 1e-10);
            }
        } else {
            reference = Some(final_state);
        }
    }
}

#[test]
fn telemetry_and_logging_preserve_solver_specific_native_capabilities() {
    let telemetry_cases = [
        (
            SolverTelemetryMode::Off,
            crate::numerical::Radau::api::RadauTelemetryMode::Off,
            BeTelemetryMode::Off,
        ),
        (
            SolverTelemetryMode::Counters,
            crate::numerical::Radau::api::RadauTelemetryMode::Counters,
            BeTelemetryMode::Counters,
        ),
        (
            SolverTelemetryMode::Timings,
            crate::numerical::Radau::api::RadauTelemetryMode::Timings,
            BeTelemetryMode::Timings,
        ),
        (
            SolverTelemetryMode::Detailed,
            crate::numerical::Radau::api::RadauTelemetryMode::Detailed,
            BeTelemetryMode::Detailed,
        ),
    ];

    for (requested, radau_expected, be_expected) in telemetry_cases {
        let preset = StiffPreset::default().with_telemetry(requested);
        let mut radau = RadauConfig::default();
        preset.apply_radau(&mut radau).unwrap();
        assert_eq!(radau.telemetry, radau_expected);

        let mut be = BeSolverOptions::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".into()],
            "t".into(),
            1e-8,
            20,
            Some(0.01),
            0.0,
            1.0,
            DVector::from_element(1, 1.0),
        );
        preset.apply_be(&mut be).unwrap();
        assert_eq!(be.telemetry_mode, be_expected);
    }

    let mut be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    StiffPreset::default()
        .with_logging(SolverLogLevel::Warn)
        .apply_be(&mut be)
        .unwrap();
    assert_eq!(be.logging_level, SolverLogLevel::Warn);

    for level in [
        SolverLogLevel::Off,
        SolverLogLevel::Error,
        SolverLogLevel::Warn,
        SolverLogLevel::Info,
        SolverLogLevel::Debug,
    ] {
        let mut radau = RadauConfig::default();
        StiffPreset::default()
            .with_logging(level)
            .apply_radau(&mut radau)
            .unwrap();
        assert_eq!(radau.logging_level, level);
    }
}

#[test]
fn radau_logging_level_round_trips_through_native_and_stiff_api_configs() {
    use crate::numerical::Radau::api::{RadauNativeSolver, RadauProblem, RadauSolver};

    let problem = || RadauProblem::new(vec![Expr::parse_expression("-y")], vec!["y".into()], "t");
    let native = RadauSolver::prepare(
        problem(),
        RadauConfig::default().with_logging_level(SolverLogLevel::Debug),
    )
    .expect("native Radau config with logging should prepare");
    assert_eq!(native.logging_level(), SolverLogLevel::Debug);
    assert_eq!(native.config().logging_level, SolverLogLevel::Debug);

    let facade = prepare_radau(
        problem(),
        RadauConfig::default(),
        Some(&StiffPreset::default().with_logging(SolverLogLevel::Warn)),
    )
    .expect("StiffAPI should forward the shared logging policy");
    assert_eq!(facade.logging_level(), SolverLogLevel::Warn);
    assert_eq!(facade.config().logging_level, SolverLogLevel::Warn);

    let mut callback_solver = RadauNativeSolver::prepare(
        RadauConfig::default().with_logging_level(SolverLogLevel::Info),
        |_, state: &DVector<f64>| -state,
        Some(|_, _: &DVector<f64>| DMatrix::from_element(1, 1, -1.0)),
    )
    .expect("native callback Radau should accept the shared logging level");
    assert_eq!(callback_solver.logging_level(), SolverLogLevel::Info);
    callback_solver.set_logging_level(SolverLogLevel::Off);
    assert_eq!(callback_solver.config().logging_level, SolverLogLevel::Off);
}

#[test]
fn prepared_facade_reports_effective_telemetry_mode_for_each_native_solver() {
    for mode in [
        SolverTelemetryMode::Off,
        SolverTelemetryMode::Counters,
        SolverTelemetryMode::Timings,
        SolverTelemetryMode::Detailed,
    ] {
        let preset = StiffPreset::default().with_telemetry(mode);
        let bdf = prepare_bdf(
            BdfSolverOptions::for_bdf(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t".into(),
                0.0,
                DVector::from_element(1, 1.0),
                0.1,
                0.025,
                1e-7,
                1e-9,
                None,
                false,
                None,
            ),
            Some(&preset),
        )
        .unwrap();
        let bdf = PreparedStiffSolver::Bdf(bdf);
        assert_eq!(bdf.telemetry_mode(), mode);
        assert!(matches!(
            bdf.telemetry_snapshot(),
            Ok(StiffTelemetrySnapshot::Bdf { mode: actual, .. }) if actual == mode
        ));

        let radau = prepare_radau(
            crate::numerical::Radau::api::RadauProblem::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t",
            ),
            RadauConfig::default(),
            Some(&preset),
        )
        .unwrap();
        let radau = PreparedStiffSolver::Radau(PreparedRadau {
            solver: radau,
            initial_state: vec![1.0],
            parameters: Vec::new(),
            state_bounds: None,
            events: None,
        });
        assert_eq!(radau.telemetry_mode(), mode);
        assert_eq!(
            radau.telemetry_snapshot().unwrap_err(),
            StiffTelemetryError::RadauSolutionRequired
        );

        let be = prepare_backward_euler(
            BeSolverOptions::new(
                vec![Expr::parse_expression("-y")],
                vec!["y".into()],
                "t".into(),
                1e-8,
                20,
                Some(0.01),
                0.0,
                0.1,
                DVector::from_element(1, 1.0),
            ),
            Some(&preset),
        )
        .unwrap();
        let be = PreparedStiffSolver::BackwardEuler(be);
        assert_eq!(be.telemetry_mode(), mode);
        assert!(matches!(
            be.telemetry_snapshot(),
            Ok(StiffTelemetrySnapshot::BackwardEuler { mode: actual, .. }) if actual == mode
        ));

        let lsode = prepare_lsode2(lsode2_config(), Some(&preset)).unwrap();
        let lsode = PreparedStiffSolver::Lsode2(lsode);
        assert_eq!(lsode.telemetry_mode(), mode);
        assert!(matches!(
            lsode.telemetry_snapshot(),
            Ok(StiffTelemetrySnapshot::Lsode2 { mode: actual, .. }) if actual == mode
        ));
    }
}

#[test]
fn preparation_errors_keep_solver_stage_and_native_error_chain() {
    let mut bdf_options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-k*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.025,
        1e-7,
        1e-9,
        None,
        false,
        None,
    );
    bdf_options.equation_parameters = Some(vec!["k".into()]);
    let bdf_error = match prepare_bdf(bdf_options, None) {
        Ok(_) => panic!("missing BDF parameter values must fail preparation"),
        Err(error) => error,
    };
    assert_eq!(bdf_error.solver_kind(), Some(StiffSolverKind::Bdf));
    assert_eq!(bdf_error.stage(), StiffApiErrorStage::Preparation);
    let StiffApiError::Bdf(BdfSolveError::Backend(backend_error)) = &bdf_error else {
        panic!("BDF preparation error should preserve the typed backend error")
    };
    assert!(matches!(
        backend_error,
        crate::symbolic::symbolic_ivp::IvpBackendError::MissingParameterValues { expected: 1 }
    ));
    let native_error = Error::source(&bdf_error).unwrap();
    assert!(native_error.downcast_ref::<BdfSolveError>().is_some());
    assert!(
        Error::source(native_error)
            .unwrap()
            .downcast_ref::<crate::symbolic::symbolic_ivp::IvpBackendError>()
            .is_some()
    );

    let be_options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        0.1,
        DVector::zeros(0),
    );
    let be_error = match prepare_backward_euler(be_options, None) {
        Ok(_) => panic!("empty BE initial state must fail preparation"),
        Err(error) => error,
    };
    assert_eq!(be_error.solver_kind(), Some(StiffSolverKind::BackwardEuler));
    assert_eq!(be_error.stage(), StiffApiErrorStage::Preparation);
    assert!(matches!(
        be_error,
        StiffApiError::BackwardEuler(BeError::InvalidConfiguration(_))
    ));

    let config_error = StiffApiError::DimensionMismatch {
        solver: StiffSolverKind::Radau,
        expected: 1,
        actual: 2,
    };
    assert_eq!(config_error.solver_kind(), Some(StiffSolverKind::Radau));
    assert_eq!(config_error.stage(), StiffApiErrorStage::Configuration);
    assert_eq!(
        StiffApiError::ConflictingPresetAxis("frontend").solver_kind(),
        None
    );
}

#[test]
fn preparation_errors_keep_native_radau_and_lsode2_categories() {
    let radau_problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t",
    );
    let radau_error = match prepare_radau(
        radau_problem,
        RadauConfig {
            t_bound: 0.0,
            ..RadauConfig::default()
        },
        None,
    ) {
        Ok(_) => panic!("invalid Radau interval must fail preparation"),
        Err(error) => error,
    };
    assert_eq!(radau_error.solver_kind(), Some(StiffSolverKind::Radau));
    assert_eq!(radau_error.stage(), StiffApiErrorStage::Preparation);
    assert!(matches!(radau_error, StiffApiError::Radau(_)));
    assert!(Error::source(&radau_error).is_some());

    let mut config = lsode2_config();
    config.controller.max_bdf_order = 0;
    let lsode_error = match prepare_lsode2(config, None) {
        Ok(_) => panic!("invalid LSODE2 controller must fail preparation"),
        Err(error) => error,
    };
    assert_eq!(lsode_error.solver_kind(), Some(StiffSolverKind::Lsode2));
    assert_eq!(lsode_error.stage(), StiffApiErrorStage::Preparation);
    assert!(matches!(
        lsode_error,
        StiffApiError::Lsode2(Lsode2Error::InvalidConfig(_))
    ));
    assert!(Error::source(&lsode_error).is_some());
}

#[test]
fn bdf_adapter_forwards_native_axes_and_rejects_unsupported_layouts() {
    let mut options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.025,
        1e-7,
        1e-9,
        None,
        false,
        None,
    );
    let preset = StiffPreset::default()
        .with_frontend(StiffFrontend::AtomViewNative)
        .with_matrix_layout(StiffMatrixLayout::Dense)
        .with_callback_policy(StiffCallbackPolicy::Auto { min_work: 32 })
        .with_telemetry(SolverTelemetryMode::Counters)
        .with_logging(SolverLogLevel::Warn);
    preset.apply_bdf(&mut options).unwrap();
    assert_eq!(
        options.symbolic_assembly_backend,
        IvpSymbolicAssemblyBackend::AtomView
    );
    assert_eq!(
        options.lambdify_execution_policy,
        crate::symbolic::ivp_telemetry::IvpLambdifyExecutionPolicy::Auto { min_work: 32 }
    );
    assert_eq!(options.telemetry_mode, BdfTelemetryMode::Counters);
    assert_eq!(options.logging_level, SolverLogLevel::Warn);

    options.generated_backend_config.handoff_path = Some(PathBuf::from("unused-test-handoff.json"));
    options.generated_backend_config.build_policy = SymbolicIvpAotBuildPolicy::RequirePrebuilt;
    StiffPreset::lambdify().apply_bdf(&mut options).unwrap();
    assert!(options.generated_backend_config.resolver.is_none());
    assert!(options.generated_backend_config.handoff_path.is_none());
    assert_eq!(
        options.generated_backend_config.build_policy,
        SymbolicIvpAotBuildPolicy::UseIfAvailable
    );

    options.lambdify_execution_policy =
        crate::symbolic::ivp_telemetry::IvpLambdifyExecutionPolicy::Sequential;
    StiffPreset::aot_tcc("unused-test-aot")
        .apply_bdf(&mut options)
        .unwrap();
    assert_eq!(
        options.generated_backend_config.aot_c_compiler.as_deref(),
        Some("tcc")
    );
    assert!(matches!(
        options.generated_backend_config.build_policy,
        SymbolicIvpAotBuildPolicy::BuildIfMissing { .. }
    ));

    assert!(matches!(
        StiffPreset::default()
            .with_matrix_layout(StiffMatrixLayout::BandedAuto)
            .apply_bdf(&mut options),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Bdf,
            ..
        })
    ));

    let aot_fallback = SymbolicIvpGeneratedBackendConfig::defaults();
    assert!(matches!(
        StiffPreset::default()
            .with_execution(StiffExecution::Aot(aot_fallback))
            .apply_bdf(&mut options),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Bdf,
            ..
        })
    ));
    let StiffExecution::Aot(aot_config) =
        StiffPreset::aot_tcc("unused-test-aot").execution.unwrap()
    else {
        unreachable!("TCC profile always selects AOT")
    };
    assert!(matches!(
        StiffPreset::default()
            .with_callback_policy(StiffCallbackPolicy::Parallel { min_work: 16 })
            .with_execution(StiffExecution::Aot(aot_config))
            .apply_bdf(&mut options),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Bdf,
            ..
        })
    ));
}

#[test]
fn lsode2_adapter_preserves_native_controller_and_execution_axes() {
    let mut config = lsode2_config();
    config.controller = crate::numerical::LSODE2::Lsode2ControllerConfig::automatic_adams_bdf();
    config.native_execution =
        crate::numerical::LSODE2::Lsode2NativeExecutionConfig::native_solve(128, 96);
    let solver = prepare_lsode2(config, Some(&StiffPreset::atom_sparse()))
        .expect("shared Atom/Sparse preset should preserve LSODE2-native policies");

    assert_eq!(
        solver.config().controller.mode,
        crate::numerical::LSODE2::Lsode2ControllerMode::AutomaticAdamsBdf
    );
    assert_eq!(
        solver.config().native_execution,
        crate::numerical::LSODE2::Lsode2NativeExecutionConfig::NativeSolve {
            max_step_attempts: 128,
            max_accepted_steps: 96,
        }
    );
    assert_eq!(
        solver.config().residual_jacobian_source,
        Lsode2ResidualJacobianSource::Symbolic {
            assembly: Lsode2SymbolicAssemblyBackend::AtomView,
            execution: Lsode2SymbolicExecutionMode::LambdifyExpr,
        }
    );
    assert_eq!(
        solver.config().resolve_plan().structure,
        Lsode2LinearSystemStructure::Sparse
    );
    assert!(
        solver.config().backend.jacobian_backend
            != crate::numerical::LSODE2::Lsode2JacobianBackend::FiniteDifference
    );
}

#[test]
fn lsode2_banded_auto_is_explicit_and_symbolic_only_at_stiff_api_boundary() {
    let mut config = lsode2_config();
    StiffPreset::default()
        .with_matrix_layout(StiffMatrixLayout::BandedAuto)
        .apply_lsode2(&mut config)
        .unwrap();
    assert_eq!(
        config.linear_system_structure,
        Lsode2LinearSystemStructure::BandedAuto
    );
    assert_eq!(
        config.resolve_plan().linear_solver,
        crate::numerical::LSODE2::Lsode2LinearSolverChoice::LapackFaithfulBandedLu
    );

    let mut numeric = Lsode2ProblemConfig::new_numeric_fd(
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        0.1,
        0.025,
        1e-7,
        1e-9,
        |_t, y| -y,
    );
    assert!(matches!(
        StiffPreset::default()
            .with_matrix_layout(StiffMatrixLayout::BandedAuto)
            .apply_lsode2(&mut numeric),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Lsode2,
            ..
        })
    ));

    let mut conflicting = lsode2_config();
    conflicting.linear_solver_policy =
        Lsode2LinearSolverPolicy::Force(Lsode2LinearSolverChoice::DenseLu);
    assert!(matches!(
        StiffPreset::default()
            .with_matrix_layout(StiffMatrixLayout::BandedAuto)
            .apply_lsode2(&mut conflicting),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Lsode2,
            ..
        })
    ));
}

#[test]
fn lsode2_adapter_forwards_telemetry_and_rust_logging_controls() {
    let preset = StiffPreset::default()
        .with_telemetry(SolverTelemetryMode::Detailed)
        .with_logging(SolverLogLevel::Warn);
    let solver = prepare_lsode2(lsode2_config(), Some(&preset)).unwrap();
    assert_eq!(
        solver.config().telemetry.mode(),
        crate::numerical::LSODE2::IvpTelemetryMode::Detailed
    );
    assert_eq!(solver.logging_level(), SolverLogLevel::Warn);
}

#[test]
fn lsode2_native_configuration_failure_keeps_its_typed_error_source() {
    let mut config = lsode2_config();
    config.controller.max_bdf_order = 0;
    let error = match prepare_lsode2(config, None) {
        Ok(_) => panic!("invalid LSODE2 controller should be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        StiffApiError::Lsode2(Lsode2Error::InvalidConfig(_))
    ));
    let native = Error::source(&error).expect("facade preserves the native LSODE2 error");
    assert!(native.downcast_ref::<Lsode2Error>().is_some());
    assert!(Error::source(native).is_none());
}

#[test]
fn lsode2_generated_backend_error_preserves_its_source_chain() {
    let backend = crate::symbolic::symbolic_ivp::IvpBackendError::GeneratedBackendFailure {
        message: "test backend failure".into(),
    };
    let error = Lsode2Error::GeneratedBackend(backend);
    let source = Error::source(&error).expect("backend cause remains discoverable");
    assert!(
        source
            .downcast_ref::<crate::symbolic::symbolic_ivp::IvpBackendError>()
            .is_some()
    );
}

#[test]
fn lsode2_rejects_nonproduction_prepared_atom_and_invalid_aot_fallback() {
    let mut config = lsode2_config();
    config.residual_jacobian_source = Lsode2ResidualJacobianSource::Symbolic {
        assembly: Lsode2SymbolicAssemblyBackend::AtomView,
        execution: Lsode2SymbolicExecutionMode::PreparedAtom,
    };
    assert!(matches!(
        prepare_lsode2(config, None),
        Err(StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Lsode2,
            ..
        })
    ));

    let mut config = lsode2_config();
    let error = StiffPreset::aot_tcc("unused")
        .with_execution(StiffExecution::Aot(
            SymbolicIvpGeneratedBackendConfig::defaults(),
        ))
        .apply_lsode2(&mut config)
        .unwrap_err();
    assert!(matches!(
        error,
        StiffApiError::UnsupportedCapability {
            solver: StiffSolverKind::Lsode2,
            ..
        }
    ));
}

#[test]
fn lsode2_stiff_request_matches_direct_native_solution() {
    let mut config = lsode2_config();
    config.telemetry = crate::numerical::LSODE2::IvpTelemetry::counters();
    let facade_config = config.clone();
    let mut direct = Lsode2Solver::new(config.clone()).unwrap();
    direct.prepare().unwrap();
    direct.solve().unwrap();

    let mut through_facade = StiffSolverRequest::Lsode2 {
        config: facade_config,
        logging_level: None,
    }
    .prepare(None)
    .unwrap();
    assert_eq!(through_facade.kind(), StiffSolverKind::Lsode2);
    assert!(matches!(
        through_facade.try_solve(),
        Ok(StiffSolveOutcome::Lsode2(_))
    ));

    let (direct_times, direct_states) = direct.get_result();
    let facade_solver = through_facade.as_lsode2().unwrap();
    let (facade_times, facade_states) = facade_solver.get_result();
    assert_eq!(direct_times, facade_times);
    assert_eq!(direct_states.shape(), facade_states.shape());
    assert!(
        direct_states
            .iter()
            .zip(facade_states.iter())
            .all(|(a, b)| a == b)
    );
    assert_eq!(
        direct.telemetry_snapshot(),
        facade_solver.telemetry_snapshot()
    );
}

#[test]
fn lsode2_bridge_request_preserves_direct_bridge_telemetry_and_restart() {
    let config = lsode2_config()
        .with_bridge_solve()
        .with_telemetry(crate::numerical::LSODE2::IvpTelemetry::detailed());
    let mut direct = Lsode2Solver::new(config.clone()).unwrap();
    let mut dispatched = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .unwrap();

    direct.prepare().unwrap();
    direct.solve().unwrap();
    assert!(matches!(
        dispatched.try_solve(),
        Ok(StiffSolveOutcome::Lsode2(_))
    ));

    assert_eq!(
        direct.get_result(),
        dispatched.as_lsode2().unwrap().get_result()
    );
    assert_eq!(
        direct.telemetry_snapshot(),
        dispatched.as_lsode2().unwrap().telemetry_snapshot()
    );
    let direct_native = direct.native_statistics();
    let facade_native = dispatched.as_lsode2().unwrap().native_statistics();
    assert_eq!(
        direct_native.bridge_solve_calls,
        facade_native.bridge_solve_calls
    );
    assert_eq!(
        direct_native.bridge_accepted_steps,
        facade_native.bridge_accepted_steps
    );
    assert_eq!(
        direct_native.algorithm_decision_calls,
        facade_native.algorithm_decision_calls
    );
    assert_eq!(
        direct_native.native_step_attempts,
        facade_native.native_step_attempts
    );
    assert_eq!(
        direct_native.native_step_accepts,
        facade_native.native_step_accepts
    );
    assert_eq!(
        direct_native.native_step_rejects_error_test,
        facade_native.native_step_rejects_error_test
    );
    assert_eq!(
        direct_native.native_step_rejects_nonlinear,
        facade_native.native_step_rejects_nonlinear
    );
    assert_eq!(
        direct_native.native_residual_calls,
        facade_native.native_residual_calls
    );
    assert_eq!(
        direct_native.native_jacobian_calls,
        facade_native.native_jacobian_calls
    );
    assert_eq!(
        direct_native.native_linear_solve_calls,
        facade_native.native_linear_solve_calls
    );

    direct
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    dispatched
        .as_lsode2_mut()
        .unwrap()
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    direct.solve().unwrap();
    assert!(matches!(
        dispatched.try_solve(),
        Ok(StiffSolveOutcome::Lsode2(_))
    ));
    assert_eq!(
        direct.get_result(),
        dispatched.as_lsode2().unwrap().get_result()
    );
}

#[test]
fn lsode2_native_limit_is_typed_failure_in_stiff_api_and_restartable() {
    let config = lsode2_config()
        .with_native_sparse_faer_backend()
        .with_faithful_bdf_solve(1, 1);
    let mut direct = Lsode2Solver::new(config.clone()).unwrap();
    let mut dispatched = StiffSolverRequest::Lsode2 {
        config,
        logging_level: None,
    }
    .prepare(None)
    .unwrap();

    direct.solve().unwrap();
    assert!(matches!(
        dispatched.try_solve(),
        Err(StiffSolveError::Lsode2(
            crate::numerical::LSODE2::Lsode2Error::NativeIntegrationLimitsExhausted { .. }
        ))
    ));
    assert_eq!(direct.status(), "finished_native_faithful_partial");
    assert!(!direct.get_result().0.is_empty());
    let first_partial = dispatched
        .as_lsode2()
        .unwrap()
        .last_native_failure_state()
        .expect("StiffAPI retains the failed native trajectory diagnostically");
    assert!(first_partial.final_t > 0.0 && first_partial.final_t < 0.1);

    direct
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    dispatched
        .as_lsode2_mut()
        .unwrap()
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    direct.solve().unwrap();
    assert!(matches!(
        dispatched.try_solve(),
        Err(StiffSolveError::Lsode2(
            crate::numerical::LSODE2::Lsode2Error::NativeIntegrationLimitsExhausted { .. }
        ))
    ));
    assert_eq!(direct.get_result().1[(0, 0)], 2.0);
    let second_partial = dispatched
        .as_lsode2()
        .unwrap()
        .last_native_failure_state()
        .expect("retry should retain its own diagnostic trajectory");
    assert!((second_partial.final_y[0] - 2.0).abs() < 1e-3);
}

#[test]
fn solve_1d_preset_rejects_non_scalar_requests_before_native_preparation() {
    let preset = StiffPreset::solve_1d();
    let two_eq = vec![
        Expr::parse_expression("-y0"),
        Expr::parse_expression("-2*y1"),
    ];
    let options = BdfSolverOptions::for_bdf(
        two_eq.clone(),
        vec!["y0".into(), "y1".into()],
        "t".into(),
        0.0,
        DVector::from_element(2, 1.0),
        0.1,
        0.025,
        1e-7,
        1e-9,
        None,
        false,
        None,
    );
    assert!(matches!(
        prepare_bdf(options, Some(&preset)),
        Err(StiffApiError::DimensionMismatch {
            solver: StiffSolverKind::Bdf,
            expected: 1,
            actual: 2,
        })
    ));

    let mut lsode = lsode2_config();
    lsode.eq_system = two_eq;
    lsode.values = vec!["y0".into(), "y1".into()];
    lsode.y0 = DVector::from_element(2, 1.0);
    assert!(matches!(
        prepare_lsode2(lsode, Some(&preset)),
        Err(StiffApiError::DimensionMismatch {
            solver: StiffSolverKind::Lsode2,
            expected: 1,
            actual: 2,
        })
    ));

    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![
            Expr::parse_expression("-y0"),
            Expr::parse_expression("-2*y1"),
        ],
        vec!["y0".into(), "y1".into()],
        "t",
    );
    assert!(matches!(
        prepare_radau(problem, RadauConfig::default(), Some(&preset)),
        Err(StiffApiError::DimensionMismatch {
            solver: StiffSolverKind::Radau,
            expected: 1,
            actual: 2,
        })
    ));

    let inconsistent_radau_problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-y0")],
        vec!["y0".into(), "y1".into()],
        "t",
    );
    assert!(matches!(
        prepare_radau(
            inconsistent_radau_problem,
            RadauConfig::default(),
            Some(&preset)
        ),
        Err(StiffApiError::DimensionMismatch {
            solver: StiffSolverKind::Radau,
            expected: 1,
            actual: 2,
        })
    ));

    let be = BeSolverOptions::new(
        vec![
            Expr::parse_expression("-y0"),
            Expr::parse_expression("-2*y1"),
        ],
        vec!["y0".into(), "y1".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        0.1,
        DVector::from_element(2, 1.0),
    );
    assert!(matches!(
        prepare_backward_euler(be, Some(&preset)),
        Err(StiffApiError::DimensionMismatch {
            solver: StiffSolverKind::BackwardEuler,
            expected: 1,
            actual: 2,
        })
    ));
}

#[test]
fn backward_euler_accepts_explicit_lambdify_preset() {
    let mut options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    StiffPreset::lambdify().apply_be(&mut options).unwrap();
    assert!(options.generated_backend_config.resolver.is_none());
    assert!(options.generated_backend_config.handoff_path.is_none());
    assert_eq!(
        options.generated_backend_config.build_policy,
        SymbolicIvpAotBuildPolicy::UseIfAvailable
    );
}

#[test]
fn aot_tcc_profile_is_explicit_and_applies_to_symbolic_native_routes() {
    let preset = StiffPreset::aot_tcc("target/stiffapi-aot");
    let generated = match preset.execution.as_ref().unwrap() {
        StiffExecution::Aot(generated) => generated,
        StiffExecution::Lambdify => panic!("TCC profile must request AOT"),
    };
    assert_eq!(generated.aot_codegen_backend, AotCodegenBackend::C);
    assert_eq!(generated.aot_c_compiler.as_deref(), Some("tcc"));
    assert!(matches!(
        generated.build_policy,
        SymbolicIvpAotBuildPolicy::BuildIfMissing { .. }
    ));

    let mut radau = RadauConfig::default();
    preset.apply_radau(&mut radau).unwrap();
    assert_eq!(radau.execution, RadauExecution::Aot);
    assert!(radau.aot.is_some());

    let mut be = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        1.0,
        DVector::from_element(1, 1.0),
    );
    preset.apply_be(&mut be).unwrap();
    assert_eq!(
        be.generated_backend_config.aot_c_compiler.as_deref(),
        Some("tcc")
    );

    let mut lsode2 = lsode2_config();
    preset.apply_lsode2(&mut lsode2).unwrap();
    assert_eq!(
        lsode2.residual_jacobian_source,
        Lsode2ResidualJacobianSource::Symbolic {
            assembly: Lsode2SymbolicAssemblyBackend::ExprLegacy,
            execution: Lsode2SymbolicExecutionMode::Aot {
                toolchain: Lsode2AotToolchain::CTcc,
                profile: Lsode2AotProfile::Release,
            },
        }
    );
    assert_eq!(
        lsode2.backend.generated_backend.aot_c_compiler.as_deref(),
        Some("tcc")
    );
}

#[test]
fn radau_delegate_preserves_the_native_typed_error() {
    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t",
    );
    let result = prepare_radau(
        problem,
        RadauConfig {
            t_bound: 0.0,
            ..RadauConfig::default()
        },
        None,
    );
    let error = match result {
        Ok(_) => panic!("invalid Radau interval should be rejected"),
        Err(error) => error,
    };
    assert!(matches!(error, StiffApiError::Radau(_)));
    assert!(Error::source(&error).is_some());
}

#[test]
fn backward_euler_delegate_constructs_the_native_solver() {
    let options = BeSolverOptions::new(
        vec![Expr::parse_expression("-y")],
        vec!["y".into()],
        "t".into(),
        1e-8,
        20,
        Some(0.01),
        0.0,
        0.1,
        DVector::from_element(1, 1.0),
    );
    assert!(prepare_backward_euler(options, Some(&StiffPreset::expr_dense())).is_ok());
}

#[test]
fn dispatched_native_solvers_keep_solve_and_continuation_behavior() {
    let problem = crate::numerical::Radau::api::RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t",
    )
    .with_parameter_names(vec!["rate".into()]);
    let config = RadauConfig {
        t_bound: 0.2,
        first_step: Some(0.02),
        max_step: 0.05,
        telemetry: crate::numerical::Radau::api::RadauTelemetryMode::Counters,
        ..RadauConfig::default()
    };
    let mut direct_radau = RadauSolver::prepare(problem.clone(), config.clone()).unwrap();
    let mut dispatched_radau = StiffSolverRequest::Radau {
        problem,
        config,
        initial_state: vec![1.0],
        parameters: vec![0.7],
    }
    .prepare(Some(&StiffPreset::default()))
    .unwrap();
    let direct_solution = direct_radau
        .try_solve_with_parameter_values(&[1.0], &[0.7])
        .unwrap();
    let facade_solution = match dispatched_radau.try_solve().unwrap() {
        StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("expected Radau outcome, got {other:?}"),
    };
    assert!((direct_solution.y[0] - facade_solution.y[0]).abs() < 1e-13);
    assert_eq!(
        direct_solution.telemetry().counters["accepted_steps"],
        facade_solution.telemetry().counters["accepted_steps"]
    );
    assert_eq!(direct_solution.telemetry(), facade_solution.telemetry());
    let direct_continuation = direct_radau
        .try_solve_with_parameter_values(&[1.0], &[1.1])
        .unwrap();
    let facade_continuation = dispatched_radau
        .as_radau_mut()
        .unwrap()
        .try_solve_with_parameter_values(&[1.0], &[1.1])
        .unwrap();
    assert!((direct_continuation.y[0] - facade_continuation.y[0]).abs() < 1e-13);

    let make_be_options = || {
        BeSolverOptions::new(
            vec![Expr::parse_expression("-0.7*y")],
            vec!["y".into()],
            "t".into(),
            1e-9,
            20,
            Some(0.01),
            0.0,
            0.1,
            DVector::from_element(1, 1.0),
        )
        .with_telemetry_mode(BeTelemetryMode::Counters)
    };
    let mut direct_be = BE::try_new_with_options(make_be_options()).unwrap();
    let mut dispatched_be = StiffSolverRequest::BackwardEuler {
        options: make_be_options(),
        equation_parameters: Vec::new(),
        parameter_values: Vec::new(),
    }
    .prepare(Some(&StiffPreset::default()))
    .unwrap();
    direct_be.try_solve().unwrap();
    assert!(matches!(
        dispatched_be.try_solve(),
        Ok(StiffSolveOutcome::BackwardEuler)
    ));
    let direct_states = direct_be.trajectory().1;
    let direct_final = direct_states[(direct_states.nrows() - 1, 0)];
    let facade_be = dispatched_be.as_backward_euler().unwrap();
    let facade_states = facade_be.trajectory().1;
    let facade_final = facade_states[(facade_states.nrows() - 1, 0)];
    assert!((direct_final - facade_final).abs() < 1e-13);
    assert_eq!(
        direct_be.detailed_statistics().accepted_steps,
        facade_be.detailed_statistics().accepted_steps
    );
    assert_eq!(
        direct_be.detailed_statistics(),
        facade_be.detailed_statistics()
    );
    assert_eq!(
        direct_be.get_statistics().accepted_steps_total,
        facade_be.get_statistics().accepted_steps_total
    );
    assert_eq!(
        direct_be.get_statistics().solve_calls,
        facade_be.get_statistics().solve_calls
    );

    direct_be.try_continue_to(0.2).unwrap();
    dispatched_be
        .as_backward_euler_mut()
        .unwrap()
        .try_continue_to(0.2)
        .unwrap();
    let direct_states = direct_be.trajectory().1;
    let direct_final = direct_states[(direct_states.nrows() - 1, 0)];
    let facade_be = dispatched_be.as_backward_euler().unwrap();
    let facade_states = facade_be.trajectory().1;
    let facade_final = facade_states[(facade_states.nrows() - 1, 0)];
    assert!((direct_final - facade_final).abs() < 1e-13);
}

#[test]
fn fresh_parameterized_solve_shortcuts_reset_state_and_reuse_preparation() {
    let make_bdf = || {
        BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1.0),
            0.1,
            0.02,
            1e-8,
            1e-10,
            None,
            false,
            None,
        )
        .with_equation_parameters(vec!["rate".into()])
        .with_equation_parameter_values(DVector::from_element(1, 1.0))
    };
    let make_be = || {
        BeSolverOptions::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            1e-9,
            20,
            Some(0.001),
            0.0,
            0.1,
            DVector::from_element(1, 1.0),
        )
    };
    let make_lsode2 = || {
        Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1.0),
            0.1,
            0.01,
            1e-8,
            1e-10,
        )
        .with_equation_parameters(vec!["rate".into()])
        .with_equation_parameter_values(DVector::from_element(1, 1.0))
    };

    let mut bdf = StiffSolverRequest::Bdf {
        options: make_bdf(),
    }
    .prepare(None)
    .unwrap();
    let mut radau = StiffSolverRequest::Radau {
        problem: crate::numerical::Radau::api::RadauProblem::new(
            vec![Expr::parse_expression("-rate*y")],
            vec!["y".into()],
            "t",
        )
        .with_parameter_names(vec!["rate".into()]),
        config: RadauConfig {
            t_bound: 0.1,
            ..RadauConfig::default()
        },
        initial_state: vec![1.0],
        parameters: vec![1.0],
    }
    .prepare(None)
    .unwrap();
    let mut be = StiffSolverRequest::BackwardEuler {
        options: make_be(),
        equation_parameters: vec!["rate".into()],
        parameter_values: vec![1.0],
    }
    .prepare(None)
    .unwrap();
    let mut lsode2 = StiffSolverRequest::Lsode2 {
        config: make_lsode2(),
        logging_level: None,
    }
    .prepare(None)
    .unwrap();

    let first = DVector::from_element(1, 2.0);
    let first_parameter = DVector::from_element(1, 1.5);
    let first_expected = 2.0 * (-1.5_f64 * 0.1).exp();
    for solver in [&mut bdf, &mut radau, &mut be, &mut lsode2] {
        let outcome = solver
            .try_solve_with_parameter_values(first.clone(), first_parameter.clone())
            .unwrap();
        let terminal = match (&*solver, outcome) {
            (PreparedStiffSolver::Bdf(native), StiffSolveOutcome::Bdf) => {
                let states = native.get_result_ref().1;
                states[(states.nrows() - 1, 0)]
            }
            (PreparedStiffSolver::Radau(_), StiffSolveOutcome::Radau(solution)) => solution.y[0],
            (PreparedStiffSolver::BackwardEuler(native), StiffSolveOutcome::BackwardEuler) => {
                let states = native.trajectory().1;
                states[(states.nrows() - 1, 0)]
            }
            (PreparedStiffSolver::Lsode2(native), StiffSolveOutcome::Lsode2(_)) => {
                let states = native.get_result_ref().1;
                states[(states.nrows() - 1, 0)]
            }
            (_, other) => panic!("solver returned a mismatched outcome: {other:?}"),
        };
        assert!((terminal - first_expected).abs() < 2e-3);
    }

    let second = DVector::from_element(1, 3.0);
    let second_parameter = DVector::from_element(1, 0.8);
    for solver in [&mut bdf, &mut radau, &mut be, &mut lsode2] {
        solver
            .try_solve_with_parameter_values_in_interval(
                0.2,
                second.clone(),
                0.4,
                second_parameter.clone(),
            )
            .unwrap();
    }

    let expected = 3.0 * (-0.8_f64 * 0.2).exp();
    let final_value = |solver: &PreparedStiffSolver| match solver {
        PreparedStiffSolver::Bdf(solver) => {
            solver.get_result_ref().1[(solver.get_result_ref().1.nrows() - 1, 0)]
        }
        PreparedStiffSolver::Radau(_) => panic!("Radau returns its solution from the outcome"),
        PreparedStiffSolver::BackwardEuler(solver) => {
            let states = solver.trajectory().1;
            states[(states.nrows() - 1, 0)]
        }
        PreparedStiffSolver::Lsode2(solver) => {
            let states = solver.get_result_ref().1;
            states[(states.nrows() - 1, 0)]
        }
    };
    assert!((final_value(&bdf) - expected).abs() < 2e-4);
    assert!((final_value(&be) - expected).abs() < 2e-3);
    assert!((final_value(&lsode2) - expected).abs() < 2e-4);
    assert_eq!(bdf.as_bdf().unwrap().get_result_ref().0[0], 0.2);
    assert_eq!(be.as_backward_euler().unwrap().trajectory().0[0], 0.2);
    assert_eq!(lsode2.as_lsode2().unwrap().get_result_ref().0[0], 0.2);

    let radau_solution = match radau.try_solve().unwrap() {
        StiffSolveOutcome::Radau(solution) => solution,
        other => panic!("expected Radau outcome, got {other:?}"),
    };
    assert!((radau_solution.y[0] - expected).abs() < 2e-7);
}

#[test]
fn bdf_dispatch_matches_native_solve_and_discrete_statistics() {
    let make_options = || {
        BdfSolverOptions::for_bdf(
            vec![Expr::parse_expression("-0.7*y")],
            vec!["y".into()],
            "t".into(),
            0.0,
            DVector::from_element(1, 1.0),
            0.1,
            0.025,
            1e-7,
            1e-9,
            None,
            false,
            None,
        )
        .with_telemetry_mode(BdfTelemetryMode::Counters)
    };

    let mut direct = BdfSolver::new_with_options(make_options());
    direct.try_generate().unwrap();
    let mut dispatched = StiffSolverRequest::Bdf {
        options: make_options(),
    }
    .prepare(Some(&StiffPreset::default()))
    .unwrap();
    assert_eq!(dispatched.kind(), StiffSolverKind::Bdf);
    assert!(dispatched.as_bdf().unwrap().is_backend_prepared());

    direct.try_solve().unwrap();
    assert!(matches!(dispatched.try_solve(), Ok(StiffSolveOutcome::Bdf)));

    let (_, direct_states) = direct.get_result_ref();
    let (_, facade_states) = dispatched.as_bdf().unwrap().get_result_ref();
    let direct_final = direct_states[(direct_states.nrows() - 1, 0)];
    let facade_final = facade_states[(facade_states.nrows() - 1, 0)];
    assert!((direct_final - facade_final).abs() < 1e-13);
    let direct_stats = direct.get_statistics();
    let facade_stats = dispatched.as_bdf().unwrap().get_statistics();
    assert_eq!(
        direct_stats.accepted_steps_total,
        facade_stats.accepted_steps_total
    );
    assert_eq!(direct_stats.bdf_nfev_total, facade_stats.bdf_nfev_total);
    assert_eq!(direct_stats.bdf_njev_total, facade_stats.bdf_njev_total);
    assert_eq!(direct_stats.bdf_nlu_total, facade_stats.bdf_nlu_total);

    direct
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    dispatched
        .as_bdf_mut()
        .unwrap()
        .try_restart_with_initial_state(0.0, DVector::from_element(1, 2.0), 0.1)
        .unwrap();
    direct.try_solve().unwrap();
    assert!(matches!(dispatched.try_solve(), Ok(StiffSolveOutcome::Bdf)));
    let (_, direct_states) = direct.get_result_ref();
    let (_, facade_states) = dispatched.as_bdf().unwrap().get_result_ref();
    assert_eq!(direct_states.shape(), facade_states.shape());
    assert!(
        direct_states
            .iter()
            .zip(facade_states.iter())
            .all(|(a, b)| a == b)
    );
}

//! Independent parameter-rebound IVP attempts on one prepared StiffAPI solver.
//!
//! Run with `cargo run --example stiff_api_independent_attempts`.
//! Each attempt supplies a fresh `(t0, y0, t_bound, parameters)` tuple. Bounds
//! and the prepared event callback remain configured, while event history and
//! numerical integration state are local to each attempt.

use RustedSciThe::numerical::BDF::BDF_api::BdfTelemetryMode;
use RustedSciThe::numerical::CancellationToken;
use RustedSciThe::numerical::StiffAPI::{
    IvpEventDefinition, IvpEventDirection, IvpEventOptions, IvpStateBounds, StiffAttemptError,
    StiffPreset, StiffSolverRequest, bdf::BdfSolverOptions,
};
use RustedSciThe::symbolic::symbolic_engine::Expr;
use nalgebra::DVector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("rate")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.1),
        1.0,
        0.02,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(vec!["rate".into(), "threshold".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![0.2, 0.25]))
    .with_telemetry_mode(BdfTelemetryMode::Counters);

    let request = StiffSolverRequest::Bdf { options };
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)])?;
    let mut prepared = request.prepare_with_state_bounds(Some(&StiffPreset::solve_1d()), bounds)?;
    prepared.try_set_events(
        vec![IvpEventDefinition::new(
            "threshold",
            Expr::parse_expression("y-threshold"),
            IvpEventDirection::Rising,
            true,
        )],
        IvpEventOptions::try_new(1e-9, 64, 4)?,
    )?;

    let cancelled_before_start = CancellationToken::new();
    cancelled_before_start.cancel();
    let cancelled = prepared
        .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
            0.0,
            DVector::from_element(1, f64::NAN),
            1.0,
            DVector::zeros(0),
            Some(cancelled_before_start),
        );
    assert!(cancelled.report.result.is_err());
    assert!(cancelled.report.telemetry.is_none());
    assert!(cancelled.report.partial_trajectory.is_none());
    println!(
        "pre-cancelled attempt solve_id={} did no solve work",
        cancelled.report.solve_id
    );

    // A: this independent attempt terminates at the configured event y=0.25.
    let attempt_a = prepared
        .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
            0.0,
            DVector::from_element(1, 0.1),
            1.0,
            DVector::from_vec(vec![0.2, 0.25]),
            None,
        );
    assert!(attempt_a.report.result.is_ok());
    let event_a = attempt_a.event_occurrences.as_ref().unwrap();
    assert_eq!(event_a.len(), 1);
    println!(
        "A solve_id={} stopped at event t={:.6}, y={:.6}; telemetry snapshot={}",
        attempt_a.report.solve_id,
        event_a[0].time,
        event_a[0].state[0],
        attempt_a.report.telemetry.is_some()
    );

    // B: the hard upper bound rejects this trajectory; it is diagnostic-only.
    let attempt_b = prepared
        .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
            0.0,
            DVector::from_element(1, 0.9),
            1.0,
            DVector::from_vec(vec![1.0, 2.0]),
            None,
        );
    assert!(matches!(
        attempt_b.report.result.as_ref(),
        Err(StiffAttemptError::Solve(_))
    ));
    let partial = attempt_b
        .report
        .partial_trajectory
        .as_ref()
        .expect("a bounds failure should retain diagnostic progress");
    assert_eq!(partial.solve_id, attempt_b.report.solve_id);
    assert!(attempt_b.event_occurrences.as_ref().unwrap().is_empty());
    println!(
        "B solve_id={} failed with {:?}; diagnostic points={}, not a solution",
        attempt_b.report.solve_id,
        attempt_b.report.result.as_ref().err(),
        partial.axis.len()
    );

    // C: the same prepared callbacks work again with a new independent seed.
    let attempt_c = prepared
        .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
            0.0,
            DVector::from_element(1, 0.2),
            1.0,
            DVector::from_vec(vec![0.1, 0.25]),
            Some(CancellationToken::new()),
        );
    assert!(attempt_c.report.result.is_ok());
    assert_ne!(attempt_c.report.solve_id, attempt_b.report.solve_id);
    let event_c = attempt_c.event_occurrences.as_ref().unwrap();
    assert_eq!(event_c.len(), 1);
    println!(
        "C solve_id={} stopped at event t={:.6}; occurrence history is attempt-local",
        attempt_c.report.solve_id, event_c[0].time
    );
    Ok(())
}

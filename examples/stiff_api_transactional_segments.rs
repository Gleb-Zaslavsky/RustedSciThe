//! Event-driven IVP segments with transactional publication through StiffAPI.
//!
//! Run with `cargo run --example stiff_api_transactional_segments`.
//! Successful candidates commit their endpoint and parameters. A later bounds
//! failure leaves the last committed segment untouched.

use RustedSciThe::numerical::BDF::BDF_api::BdfTelemetryMode;
use RustedSciThe::numerical::StiffAPI::{
    IvpEventDefinition, IvpEventDirection, IvpEventOptions, IvpStateBounds, StiffPreset,
    StiffSegmentSession, StiffSolverRequest, bdf::BdfSolverOptions,
};
use RustedSciThe::symbolic::symbolic_engine::Expr;
use nalgebra::DVector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("rate")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 0.0),
        1.2,
        0.02,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(vec!["rate".into(), "threshold".into()])
    .with_equation_parameter_values(DVector::from_vec(vec![1.0, 0.4]))
    .with_telemetry_mode(BdfTelemetryMode::Counters);

    let prepared = StiffSolverRequest::Bdf { options }.prepare_with_state_bounds(
        Some(&StiffPreset::solve_1d()),
        IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)])?,
    )?;
    let mut session = StiffSegmentSession::new(
        prepared,
        0.0,
        DVector::from_element(1, 0.0),
        DVector::from_vec(vec![1.0, 0.4]),
    )?;
    session.try_set_events(
        vec![IvpEventDefinition::new(
            "segment_threshold",
            Expr::parse_expression("y-threshold"),
            IvpEventDirection::Rising,
            true,
        )],
        IvpEventOptions::try_new(1e-9, 64, 4)?,
    )?;

    let first = session.try_advance(1.2, DVector::from_vec(vec![1.0, 0.4]), None);
    assert!(first.result.is_ok());
    assert_eq!(
        first.termination.unwrap(),
        RustedSciThe::numerical::StiffAPI::StiffAttemptTermination::TerminalEvent
    );
    println!(
        "segment 1 solve_id={} termination={:?}",
        first.solve_id, first.termination
    );

    // Continue from the committed event point y=0.4 with a new rate/threshold.
    let second = session.try_advance(1.2, DVector::from_vec(vec![0.5, 0.7]), None);
    assert!(second.result.is_ok());
    let committed_before_failure = session.last_committed_solution().unwrap();
    let committed_endpoint =
        committed_before_failure.values[(committed_before_failure.values.nrows() - 1, 0)];
    println!(
        "segment 2 solve_id={} committed y={committed_endpoint:.6}",
        second.solve_id
    );

    // Remove the terminal event so the candidate reaches the hard bound and
    // fails. The session keeps segment 2 as its committed result.
    session.clear_events();
    let failed = session.try_advance(1.2, DVector::from_vec(vec![10.0, 0.7]), None);
    assert!(failed.result.is_err());
    let committed_after_failure = session.last_committed_solution().unwrap();
    let still_committed =
        committed_after_failure.values[(committed_after_failure.values.nrows() - 1, 0)];
    assert_eq!(still_committed, committed_endpoint);
    assert!(failed.partial_trajectory.is_some());
    println!(
        "candidate solve_id={} failed; previous committed endpoint remains y={still_committed:.6}",
        failed.solve_id
    );
    Ok(())
}

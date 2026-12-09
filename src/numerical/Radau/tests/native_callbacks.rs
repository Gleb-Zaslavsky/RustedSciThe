//! Correctness and contract stories for direct native Radau callbacks.

use nalgebra::{DMatrix, DVector};

use super::super::api::{
    RadauConfig, RadauErrorKind, RadauExecution, RadauJacobianSource, RadauNativeSolver,
    RadauTelemetryMode,
};
use crate::numerical::ivp_constraints::IvpStateBounds;

fn config() -> RadauConfig {
    RadauConfig {
        t_bound: 0.5,
        first_step: Some(0.05),
        max_step: 0.1,
        rtol: 1.0e-9,
        atol: 1.0e-11,
        max_newton_iterations: 8,
        telemetry: RadauTelemetryMode::Counters,
        ..RadauConfig::default()
    }
}

#[test]
fn native_analytic_jacobian_callback_reaches_new_core() {
    let mut solver = RadauNativeSolver::prepare(
        config(),
        |_t, y: &DVector<f64>| DVector::from_vec(vec![-y[0]]),
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![-1.0])),
    )
    .unwrap();

    let solution = solver.solve(&[1.0]).unwrap();
    assert_eq!(solver.config().execution, RadauExecution::NativeCallbacks);
    assert_eq!(
        solver.config().jacobian_source,
        RadauJacobianSource::Analytic
    );
    assert_eq!(solution.t, 0.5);
    assert!((solution.y[0] - (-0.5f64).exp()).abs() < 2.0e-8);
    assert!(
        solution.telemetry().counters["jacobian_calls"] > 0,
        "counters={:?}",
        solution.telemetry().counters
    );
    assert!(solution.telemetry().counters["workspace_resizes"] > 0);
}

#[test]
fn native_residual_only_uses_finite_difference_jacobian() {
    let mut solver = RadauNativeSolver::prepare(
        config(),
        |_t, y: &DVector<f64>| DVector::from_vec(vec![-y[0]]),
        Option::<fn(f64, &DVector<f64>) -> DMatrix<f64>>::None,
    )
    .unwrap();

    let solution = solver.solve(&[1.0]).unwrap();
    assert!((solution.y[0] - (-0.5f64).exp()).abs() < 2.0e-7);
    assert!(
        solution.telemetry().counters["jacobian_calls"] > 0,
        "counters={:?}",
        solution.telemetry().counters
    );
    assert!(solution.telemetry().counters["finite_difference_probes"] > 0);
}

#[test]
fn native_finite_difference_bound_rejects_probe_before_rhs_callback() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let mut solver = RadauNativeSolver::prepare(
        RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.01),
            max_step: 0.01,
            ..RadauConfig::default()
        },
        move |_t, _y: &DVector<f64>| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
            DVector::from_vec(vec![0.0])
        },
        Option::<fn(f64, &DVector<f64>) -> DMatrix<f64>>::None,
    )
    .unwrap();
    let bounds = IvpStateBounds::try_new(vec![None], vec![Some(1.0)]).unwrap();

    let error = solver
        .solve_with_state_bounds(&[1.0], &bounds)
        .expect_err("the positive finite-difference probe crosses the upper bound");
    assert_eq!(error.kind(), RadauErrorKind::StateBounds);
    let violation = error.state_bound_violation().unwrap();
    assert_eq!(violation.component(), 0);
    assert!(violation.value() > 1.0);
    assert_eq!(violation.upper(), Some(1.0));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn native_initial_state_bound_is_checked_before_user_callback() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let mut solver = RadauNativeSolver::prepare(
        config(),
        move |_t, _y: &DVector<f64>| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
            DVector::from_vec(vec![0.0])
        },
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![0.0])),
    )
    .unwrap();
    let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();

    let error = solver
        .solve_with_state_bounds(&[1.1], &bounds)
        .expect_err("out-of-range initial state must be rejected");
    assert_eq!(error.kind(), RadauErrorKind::StateBounds);
    assert_eq!(error.state_bound_violation().unwrap().component(), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    let token = crate::numerical::CancellationToken::new();
    token.cancel();
    let error = solver
        .solve_with_state_bounds_and_cancellation_token(&[1.1], &bounds, &token)
        .expect_err("invalid initial state is reported before pre-start cancellation");
    let super::super::api::RadauCancellationError::Solver(error) = error else {
        panic!("bounds validation must not be reported as observed cancellation");
    };
    assert_eq!(error.kind(), RadauErrorKind::StateBounds);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn native_stage_bound_stops_before_rhs_sees_out_of_range_trial_state() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let max_seen = Arc::new(AtomicU64::new(0.0f64.to_bits()));
    let callback_calls = Arc::clone(&calls);
    let callback_max_seen = Arc::clone(&max_seen);
    let mut solver = RadauNativeSolver::prepare(
        RadauConfig {
            t_bound: 0.1,
            first_step: Some(0.1),
            max_step: 0.1,
            ..RadauConfig::default()
        },
        move |_t, y: &DVector<f64>| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
            callback_max_seen.fetch_max(y[0].to_bits(), Ordering::Relaxed);
            DVector::from_vec(vec![1.0])
        },
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![0.0])),
    )
    .unwrap();
    let bounds = IvpStateBounds::try_new(vec![Some(-1.0)], vec![Some(0.01)]).unwrap();

    let error = solver
        .solve_with_state_bounds(&[0.0], &bounds)
        .expect_err("Radau's trial stages exceed the configured state ceiling");
    assert_eq!(error.kind(), RadauErrorKind::StateBounds);
    assert!(error.state_bound_violation().unwrap().value() > 0.01);
    assert!(calls.load(Ordering::Relaxed) > 0);
    assert!(f64::from_bits(max_seen.load(Ordering::Relaxed)) <= 0.01);
}

#[test]
fn native_callback_shapes_and_non_finite_values_are_typed_errors() {
    let mut bad_shape = RadauNativeSolver::prepare(
        config(),
        |_t, _y: &DVector<f64>| DVector::from_vec(vec![1.0, 2.0]),
        Option::<fn(f64, &DVector<f64>) -> DMatrix<f64>>::None,
    )
    .unwrap();
    let shape = bad_shape.solve(&[1.0]).unwrap_err();
    assert_eq!(shape.kind(), RadauErrorKind::Shape);

    let mut bad_jacobian = RadauNativeSolver::prepare(
        config(),
        |_t, y: &DVector<f64>| DVector::from_vec(vec![-y[0]]),
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![f64::NAN])),
    )
    .unwrap();
    let non_finite = bad_jacobian.solve(&[1.0]).unwrap_err();
    assert_eq!(non_finite.kind(), RadauErrorKind::NonFiniteCallback);
}

#[test]
fn native_pre_cancel_returns_initial_snapshot_without_calling_callbacks() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let mut solver = RadauNativeSolver::prepare(
        config(),
        move |_t, y: &DVector<f64>| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
            DVector::from_vec(vec![-y[0]])
        },
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![-1.0])),
    )
    .unwrap();
    let token = crate::numerical::CancellationToken::new();
    token.cancel();

    let error = solver
        .solve_with_cancellation_token(&[2.0], &token)
        .expect_err("pre-cancelled solve must not publish a solution");
    let super::super::api::RadauCancellationError::Cancelled { snapshot } = error else {
        panic!("expected typed cancellation with snapshot");
    };
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(snapshot.t, 0.0);
    assert_eq!(snapshot.y, vec![2.0]);
    assert_eq!(snapshot.attempts, 0);
    assert_eq!(snapshot.accepted_steps, 0);
    assert_eq!(snapshot.telemetry.counters["residual_calls"], 0);
}

#[test]
fn native_cancellation_finishes_active_trial_and_snapshots_only_committed_state() {
    use std::sync::Arc;

    let token = crate::numerical::CancellationToken::new();
    let callback_token = Arc::new(token.clone());
    let config = RadauConfig {
        first_step: Some(0.05),
        rtol: 0.1,
        atol: 0.1,
        ..config()
    };
    let mut solver = RadauNativeSolver::prepare(
        config,
        move |_t, y: &DVector<f64>| {
            callback_token.cancel();
            DVector::from_vec(vec![-y[0]])
        },
        Some(|_t: f64, _y: &DVector<f64>| DMatrix::from_vec(1, 1, vec![-1.0])),
    )
    .unwrap();

    let error = solver
        .solve_with_cancellation_token(&[1.0], &token)
        .expect_err("callback-requested cancellation must stop after this trial");
    let super::super::api::RadauCancellationError::Cancelled { snapshot } = error else {
        panic!("expected typed cancellation with accepted-step snapshot");
    };
    assert_eq!(snapshot.attempts, 1);
    assert_eq!(snapshot.accepted_steps, 1);
    assert_eq!(snapshot.rejected_steps, 0);
    assert_eq!(snapshot.t, 0.05);
    assert!((snapshot.y[0] - (-0.05_f64).exp()).abs() < 1e-3);
    assert!(snapshot.telemetry.counters["residual_calls"] > 0);
}

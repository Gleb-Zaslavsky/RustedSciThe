//! Small multi-step native integration runner for LSODE2.
//!
//! This layer keeps `native_step_engine` focused on one honest step attempt and
//! collects a short sequence of such attempts into one reusable report:
//! - exploratory preflight,
//! - future native warm-up,
//! - and eventually a solver-owned native path inside `solve()`.

use super::config::Lsode2ProblemConfig;
use super::config::{Lsode2StopComparator, Lsode2StopCondition};
use super::native_step_engine::{
    Lsode2NativeStepAttemptReport, Lsode2NativeStepEngine, Lsode2NativeStepMethod,
    PreparedNativeCallbacks,
};
use super::state::Lsode2DenseOutputError;
use super::statistics::Lsode2NativeStatistics;
use crate::numerical::CancellationToken;
use crate::numerical::interpolation::nordsieck_dense_history::NordsieckDenseHistory;
use crate::numerical::interpolation::trajectory_sampling::SampleGrid;
use crate::numerical::ivp_constraints::IvpStateBoundViolation;
use crate::numerical::ivp_events::{
    IvpEventEvaluationError, IvpEventMonitor, IvpEventOccurrence, IvpEventScanError,
};
use crate::symbolic::ivp_telemetry::IvpWarmStage;
use crate::symbolic::symbolic_ivp::IvpBackendError;

#[derive(Debug, Clone, Copy)]
pub struct Lsode2NativeIntegrationLimits {
    pub max_step_attempts: usize,
    pub max_accepted_steps: usize,
}

impl Lsode2NativeIntegrationLimits {
    pub fn new(max_step_attempts: usize, max_accepted_steps: usize) -> Self {
        Self {
            max_step_attempts: max_step_attempts.max(1),
            max_accepted_steps: max_accepted_steps.max(1),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lsode2NativeIntegrationSummary {
    pub first_report: Lsode2NativeStepAttemptReport,
    pub last_report: Lsode2NativeStepAttemptReport,
    pub attempt_reports: Vec<Lsode2NativeStepAttemptReport>,
    pub attempted_steps: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub total_iterations: usize,
    pub reached_t_bound: bool,
    pub reached_stop_condition: bool,
    pub reached_terminal_event: bool,
    pub event_occurrences: Vec<IvpEventOccurrence>,
    pub termination_kind: Lsode2NativeTerminationKind,
    pub final_t: f64,
    pub final_h: f64,
    pub final_y: Vec<f64>,
    pub accepted_t_history: Vec<f64>,
    pub accepted_y_history: Vec<Vec<f64>>,
    /// Optional solver-native samples evaluated from each accepted Nordsieck
    /// polynomial. The ordinary accepted-step trajectory remains unchanged.
    pub sampled_t_history: Option<Vec<f64>>,
    /// Sampled state rows stored contiguously in row-major order.
    pub sampled_y_history: Option<Vec<f64>>,
    /// Optional byte-bounded accepted-step polynomials for later native queries.
    pub dense_history: Option<NordsieckDenseHistory>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lsode2NativeTerminationKind {
    ReachedTBound,
    ReachedStopCondition,
    ReachedTBoundAndStopCondition,
    ReachedTerminalEvent,
    LimitsExhausted,
}

impl Lsode2NativeTerminationKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::ReachedTBound => "reached_t_bound",
            Self::ReachedStopCondition => "reached_stop_condition",
            Self::ReachedTBoundAndStopCondition => "reached_t_bound_and_stop_condition",
            Self::ReachedTerminalEvent => "reached_terminal_event",
            Self::LimitsExhausted => "limits_exhausted",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lsode2NativeIntegrationOutcome {
    pub summary: Option<Lsode2NativeIntegrationSummary>,
    pub cancelled_state: Option<Lsode2NativePartialState>,
    /// Accepted progress retained when a bound/event diagnostic terminates a
    /// native attempt. It is not a successful trajectory.
    pub failed_state: Option<Lsode2NativePartialState>,
    pub state_bound_violation: Option<IvpStateBoundViolation>,
    pub event_error: Option<Lsode2NativeEventError>,
    pub statistics: Lsode2NativeStatistics,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Lsode2NativeEventError {
    Evaluation(IvpEventEvaluationError),
    Scan(IvpEventScanError<Lsode2DenseOutputError>),
}

impl std::fmt::Display for Lsode2NativeEventError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Evaluation(error) => error.fmt(formatter),
            Self::Scan(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Lsode2NativeEventError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            Self::Scan(error) => Some(error),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lsode2NativePartialState {
    pub final_t: f64,
    pub final_h: f64,
    pub final_y: Vec<f64>,
    pub accepted_t_history: Vec<f64>,
    pub accepted_y_history: Vec<Vec<f64>>,
    pub attempted_steps: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub total_iterations: usize,
}

pub fn run_native_integration(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError> {
    run_native_integration_for_method(config, limits, Lsode2NativeStepMethod::BdfLike)
}

pub fn run_native_integration_for_method(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError> {
    run_native_integration_for_method_with_policy(config, limits, method, |_, _| None)
}

pub fn run_native_integration_for_method_with_policy<F>(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    next_method_policy: F,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError>
where
    F: FnMut(
        &Lsode2NativeStepAttemptReport,
        Lsode2NativeStepMethod,
    ) -> Option<Lsode2NativeStepMethod>,
{
    run_native_integration_for_method_with_policy_and_optional_callbacks(
        config,
        limits,
        method,
        None,
        next_method_policy,
        None,
        false,
    )
}

pub(crate) fn run_native_integration_for_method_with_policy_and_optional_callbacks<F>(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    callbacks: Option<&PreparedNativeCallbacks>,
    next_method_policy: F,
    cancellation: Option<&CancellationToken>,
    primary_solve: bool,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError>
where
    F: FnMut(
        &Lsode2NativeStepAttemptReport,
        Lsode2NativeStepMethod,
    ) -> Option<Lsode2NativeStepMethod>,
{
    run_native_integration_for_method_with_policy_optional_callbacks_and_events(
        config,
        limits,
        method,
        callbacks,
        next_method_policy,
        cancellation,
        None,
        primary_solve,
    )
}

pub(crate) fn run_native_integration_for_method_with_policy_optional_callbacks_and_events<F>(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    callbacks: Option<&PreparedNativeCallbacks>,
    next_method_policy: F,
    cancellation: Option<&CancellationToken>,
    events: Option<&mut IvpEventMonitor>,
    primary_solve: bool,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError>
where
    F: FnMut(
        &Lsode2NativeStepAttemptReport,
        Lsode2NativeStepMethod,
    ) -> Option<Lsode2NativeStepMethod>,
{
    run_native_integration_for_method_with_policy_optional_callbacks_events_and_samples(
        config,
        limits,
        method,
        callbacks,
        next_method_policy,
        cancellation,
        events,
        None,
        primary_solve,
    )
}

pub(crate) fn run_native_integration_for_method_with_policy_optional_callbacks_events_and_samples<
    F,
>(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    callbacks: Option<&PreparedNativeCallbacks>,
    next_method_policy: F,
    cancellation: Option<&CancellationToken>,
    mut events: Option<&mut IvpEventMonitor>,
    sample_grid: Option<&SampleGrid>,
    primary_solve: bool,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError>
where
    F: FnMut(
        &Lsode2NativeStepAttemptReport,
        Lsode2NativeStepMethod,
    ) -> Option<Lsode2NativeStepMethod>,
{
    run_native_integration_for_method_with_policy_and_callbacks(
        config,
        limits,
        method,
        callbacks,
        next_method_policy,
        cancellation,
        events,
        sample_grid,
        primary_solve,
    )
}

pub(crate) fn run_native_integration_for_method_with_prepared_callbacks(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    callbacks: &PreparedNativeCallbacks,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError> {
    run_native_integration_for_method_with_policy_and_callbacks(
        config,
        limits,
        method,
        Some(callbacks),
        |_, _| None,
        None,
        None,
        None,
        false,
    )
}

fn run_native_integration_for_method_with_policy_and_callbacks<F>(
    config: &Lsode2ProblemConfig,
    limits: Lsode2NativeIntegrationLimits,
    method: Lsode2NativeStepMethod,
    callbacks: Option<&PreparedNativeCallbacks>,
    mut next_method_policy: F,
    cancellation: Option<&CancellationToken>,
    mut events: Option<&mut IvpEventMonitor>,
    sample_grid: Option<&SampleGrid>,
    primary_solve: bool,
) -> Result<Lsode2NativeIntegrationOutcome, IvpBackendError>
where
    F: FnMut(
        &Lsode2NativeStepAttemptReport,
        Lsode2NativeStepMethod,
    ) -> Option<Lsode2NativeStepMethod>,
{
    if let Some(callbacks) = callbacks {
        callbacks.clear_state_bound_violation();
    }
    let mut engine = {
        let _engine_setup_scope = config
            .telemetry
            .scoped_warm_stage(IvpWarmStage::NativeEngineSetup);
        let engine_result = match callbacks {
            Some(callbacks) => Lsode2NativeStepEngine::from_prepared_callbacks_with_method(
                config, method, callbacks,
            ),
            None => Lsode2NativeStepEngine::from_problem_config_with_method(config, method),
        };
        match engine_result {
            Ok(Some(engine)) => engine,
            Ok(None) => {
                return Ok(Lsode2NativeIntegrationOutcome {
                    summary: None,
                    cancelled_state: None,
                    failed_state: None,
                    state_bound_violation: None,
                    event_error: None,
                    statistics: Lsode2NativeStatistics::default(),
                });
            }
            Err(error) => {
                config.telemetry.record_error();
                if let Some(violation) =
                    callbacks.and_then(PreparedNativeCallbacks::take_state_bound_violation)
                {
                    return Ok(Lsode2NativeIntegrationOutcome {
                        summary: None,
                        cancelled_state: None,
                        failed_state: Some(Lsode2NativePartialState {
                            final_t: config.t0,
                            final_h: 0.0,
                            final_y: config.y0.as_slice().to_vec(),
                            accepted_t_history: vec![config.t0],
                            accepted_y_history: vec![config.y0.as_slice().to_vec()],
                            attempted_steps: 0,
                            accepted_steps: 0,
                            rejected_steps: 0,
                            total_iterations: 0,
                        }),
                        state_bound_violation: Some(violation),
                        event_error: None,
                        statistics: Lsode2NativeStatistics::default(),
                    });
                }
                return Err(error);
            }
        }
    };
    let mut dense_history = config
        .dense_history_config
        .map(|policy| {
            NordsieckDenseHistory::new(config.t0, config.t_bound, config.values.len(), policy)
                .map_err(|error| IvpBackendError::GeneratedBackendFailure {
                    message: format!("invalid LSODE2 dense-history configuration: {error}"),
                })
        })
        .transpose()?;
    if let Some(violation) = callbacks.and_then(PreparedNativeCallbacks::take_state_bound_violation)
    {
        return Ok(Lsode2NativeIntegrationOutcome {
            summary: None,
            cancelled_state: None,
            failed_state: Some(Lsode2NativePartialState {
                final_t: config.t0,
                final_h: engine.state_snapshot().h,
                final_y: engine.current_solution(),
                accepted_t_history: vec![config.t0],
                accepted_y_history: vec![engine.current_solution()],
                attempted_steps: 0,
                accepted_steps: 0,
                rejected_steps: 0,
                total_iterations: 0,
            }),
            state_bound_violation: Some(violation),
            event_error: None,
            statistics: engine.statistics().clone(),
        });
    }
    let _controller_scope = config.telemetry.scoped_warm_stage(IvpWarmStage::Controller);

    let mut first_report: Option<Lsode2NativeStepAttemptReport> = None;
    let mut last_report: Option<Lsode2NativeStepAttemptReport> = None;
    let mut attempt_reports: Vec<Lsode2NativeStepAttemptReport> = Vec::new();
    let mut attempted_steps = 0usize;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut total_iterations = 0usize;
    let mut reached_stop_condition = false;
    let mut reached_terminal_event = false;
    let mut terminal_event_occurrence: Option<IvpEventOccurrence> = None;
    let initial_state = engine.state_snapshot();
    let initial_y = engine.current_solution();
    if let Some(events) = events.as_deref_mut()
        && let Err(error) = events.initialize(initial_state.t, &initial_y)
    {
        return Ok(Lsode2NativeIntegrationOutcome {
            summary: None,
            cancelled_state: None,
            failed_state: Some(Lsode2NativePartialState {
                final_t: initial_state.t,
                final_h: initial_state.h,
                final_y: initial_y.clone(),
                accepted_t_history: vec![initial_state.t],
                accepted_y_history: vec![initial_y],
                attempted_steps: 0,
                accepted_steps: 0,
                rejected_steps: 0,
                total_iterations: 0,
            }),
            state_bound_violation: None,
            event_error: Some(Lsode2NativeEventError::Evaluation(error)),
            statistics: engine.statistics().clone(),
        });
    }
    let mut accepted_t_history = vec![initial_state.t];
    let mut accepted_y_history = vec![initial_y];
    let mut sample_cursor = sample_grid.map(SampleGrid::cursor);
    let mut sampled_t_history = sample_grid.map(|grid| Vec::with_capacity(grid.len()));
    let mut sampled_y_history = if let Some(grid) = sample_grid {
        let value_count = grid.len().checked_mul(config.values.len()).ok_or_else(|| {
            IvpBackendError::GeneratedBackendFailure {
                message: "LSODE2 sampled output size overflowed".to_string(),
            }
        })?;
        let mut values = Vec::new();
        values.try_reserve_exact(value_count).map_err(|error| {
            IvpBackendError::GeneratedBackendFailure {
                message: format!("could not reserve LSODE2 sampled output: {error}"),
            }
        })?;
        Some(values)
    } else {
        None
    };
    let mut sample_state = sample_grid.map(|_| vec![0.0; config.values.len()]);
    if let Some(grid) = sample_grid
        && grid.interval() != (config.t0, config.t_bound)
    {
        return Err(IvpBackendError::GeneratedBackendFailure {
            message: "LSODE2 sample grid interval does not match the configured solve interval"
                .to_string(),
        });
    }
    let stop_conditions = resolve_stop_conditions(config);
    let mut current_method = method;
    let mut cancelled_state = None;

    while attempted_steps < limits.max_step_attempts
        && accepted_steps < limits.max_accepted_steps
        && !reached_stop_condition
        && !reached_terminal_event
        && !reached_t_bound(
            engine.state_snapshot().t,
            config.t_bound,
            engine.state_snapshot().h,
        )
    {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            let state = engine.state_snapshot();
            cancelled_state = Some(Lsode2NativePartialState {
                final_t: state.t,
                final_h: state.h,
                final_y: engine.current_solution(),
                accepted_t_history: std::mem::take(&mut accepted_t_history),
                accepted_y_history: std::mem::take(&mut accepted_y_history),
                attempted_steps,
                accepted_steps,
                rejected_steps,
                total_iterations,
            });
            break;
        }
        engine.clamp_step_to_max_step(config.max_step)?;
        engine.clamp_step_to_t_bound(config.t_bound)?;
        let step_start = engine.state_snapshot();
        let step_start_y = engine.current_solution();
        let step_result = engine.step_once();
        // A Newton trial can cross a bound and be rejected internally while a
        // later correction retry accepts an in-bounds state. In that case the
        // stale trial diagnostic must not trigger a retry after commit. If the
        // attempt itself failed/rejected, however, its trial violation remains
        // actionable because runtime time is still at the saved step start.
        let accepted_state_violation = callbacks.and_then(|callbacks| {
            let state = engine.current_solution();
            let time = engine.state_snapshot().t;
            callbacks.state_bound_violation(time, &state)
        });
        let trial_state_violation = callbacks.and_then(PreparedNativeCallbacks::take_state_bound_violation);
        let attempt_was_not_accepted = !matches!(&step_result, Ok(report) if report.accepted());
        let relevant_violation = accepted_state_violation.or_else(|| {
            attempt_was_not_accepted
                .then_some(trial_state_violation)
                .flatten()
        });
        if let Some(violation) = relevant_violation {
            if events.is_some() {
                let hit_offset =
                    violation.estimate_linear_boundary_hit_offset(step_start.t, &step_start_y);
                if let Some(retry_step) = hit_offset {
                    if retry_step.is_finite()
                        && retry_step != 0.0
                        && retry_step.abs() < step_start.h.abs()
                        && engine.retry_after_state_bound_violation(retry_step).is_ok()
                    {
                        config.telemetry.record_rejected_step();
                        if let Some(callbacks) = callbacks {
                            callbacks.clear_state_bound_violation();
                        }
                        attempted_steps += 1;
                        rejected_steps += 1;
                        continue;
                    }
                }
            }
            config.telemetry.record_error();
            return Ok(Lsode2NativeIntegrationOutcome {
                summary: None,
                cancelled_state: None,
                failed_state: Some(Lsode2NativePartialState {
                    final_t: *accepted_t_history.last().unwrap_or(&config.t0),
                    final_h: engine.state_snapshot().h,
                    final_y: accepted_y_history
                        .last()
                        .cloned()
                        .unwrap_or_else(|| config.y0.as_slice().to_vec()),
                    accepted_t_history: std::mem::take(&mut accepted_t_history),
                    accepted_y_history: std::mem::take(&mut accepted_y_history),
                    attempted_steps,
                    accepted_steps,
                    rejected_steps,
                    total_iterations,
                }),
                state_bound_violation: Some(violation),
                event_error: None,
                statistics: engine.statistics().clone(),
            });
        }
        if accepted_state_violation.is_none()
            && let Some(callbacks) = callbacks
        {
            callbacks.clear_state_bound_violation();
        }
        let report = match step_result {
            Ok(report) => report,
            Err(error) => {
                config.telemetry.record_error();
                return Err(error);
            }
        };
        if first_report.is_none() {
            first_report = Some(report.clone());
        }
        attempt_reports.push(report.clone());
        attempted_steps += 1;
        total_iterations += report.iterations;
        rejected_steps += report.retry_count;
        if report.accepted() {
            config.telemetry.record_accepted_step();
            accepted_steps += 1;
            let state = engine.state_snapshot();
            let accepted_y = engine.current_solution();
            accepted_t_history.push(state.t);
            accepted_y_history.push(accepted_y.clone());

            #[cfg(debug_assertions)]
            if primary_solve && let Some(cancellation) = cancellation {
                cancellation.debug_test_note_accepted_native_step();
            }

            if let Some(history) = dense_history.as_mut() {
                engine.record_last_accepted_dense_segment(history, state.t);
            }

            // Match the other stiff routes: an observed cancellation at an
            // accepted-step boundary takes precedence over event scanning.
            if cancellation.is_some_and(CancellationToken::is_cancelled) {
                last_report = Some(report);
                cancelled_state = Some(Lsode2NativePartialState {
                    final_t: state.t,
                    final_h: state.h,
                    final_y: accepted_y,
                    accepted_t_history: std::mem::take(&mut accepted_t_history),
                    accepted_y_history: std::mem::take(&mut accepted_y_history),
                    attempted_steps,
                    accepted_steps,
                    rejected_steps,
                    total_iterations,
                });
                break;
            }

            if let Some(events) = events.as_deref_mut() {
                match events.scan_accepted_segment(state.t, &accepted_y, |time, output| {
                    engine.interpolate_last_accepted_step_into(time, output)
                }) {
                    Ok(true) => {
                        terminal_event_occurrence = events.terminal_occurrence().cloned();
                        if let Some(occurrence) = &terminal_event_occurrence {
                            if let Some(history) = dense_history.as_mut() {
                                history.truncate_last_segment(occurrence.time);
                            }
                            accepted_t_history.pop();
                            accepted_y_history.pop();
                            accepted_t_history.push(occurrence.time);
                            accepted_y_history.push(occurrence.state.clone());
                            reached_terminal_event = true;
                        }
                    }
                    Ok(false) => {}
                    Err(error) => {
                        config.telemetry.record_error();
                        return Ok(Lsode2NativeIntegrationOutcome {
                            summary: None,
                            cancelled_state: None,
                            failed_state: Some(Lsode2NativePartialState {
                                final_t: *accepted_t_history.last().unwrap_or(&config.t0),
                                final_h: engine.state_snapshot().h,
                                final_y: accepted_y_history
                                    .last()
                                    .cloned()
                                    .unwrap_or_else(|| config.y0.as_slice().to_vec()),
                                accepted_t_history: std::mem::take(&mut accepted_t_history),
                                accepted_y_history: std::mem::take(&mut accepted_y_history),
                                attempted_steps,
                                accepted_steps,
                                rejected_steps,
                                total_iterations,
                            }),
                            state_bound_violation: None,
                            event_error: Some(Lsode2NativeEventError::Scan(error)),
                            statistics: engine.statistics().clone(),
                        });
                    }
                }
            }

            let stopping_state = terminal_event_occurrence
                .as_ref()
                .map_or(accepted_y.as_slice(), |event| event.state.as_slice());
            if let (Some(grid), Some(cursor), Some(times), Some(states), Some(sample_state)) = (
                sample_grid,
                sample_cursor.as_mut(),
                sampled_t_history.as_mut(),
                sampled_y_history.as_mut(),
                sample_state.as_mut(),
            ) {
                let accepted_start = accepted_t_history[accepted_t_history.len() - 2];
                let sample_end = terminal_event_occurrence
                    .as_ref()
                    .map_or(state.t, |event| event.time);
                let indices =
                    cursor
                        .take_interval(accepted_start, sample_end)
                        .map_err(|error| IvpBackendError::GeneratedBackendFailure {
                            message: format!("LSODE2 sample-grid interval routing failed: {error}"),
                        })?;
                for index in indices {
                    let time = grid.times()[index];
                    if time == accepted_start {
                        sample_state
                            .copy_from_slice(&accepted_y_history[accepted_y_history.len() - 2]);
                    } else if time == sample_end {
                        sample_state.copy_from_slice(stopping_state);
                    } else {
                        engine
                            .interpolate_last_accepted_step_into(time, sample_state)
                            .map_err(|error| IvpBackendError::GeneratedBackendFailure {
                                message: format!(
                                    "LSODE2 native sample interpolation failed: {error}"
                                ),
                            })?;
                    }
                    times.push(time);
                    states.extend_from_slice(sample_state);
                }
            }

            reached_stop_condition = {
                let _stop_scope = config
                    .telemetry
                    .scoped_warm_stage(IvpWarmStage::ControllerStopCondition);
                stop_condition_reached(&stop_conditions, stopping_state)
            };
            if !reached_stop_condition && !reached_terminal_event {
                let next_method = {
                    let _switch_scope = config
                        .telemetry
                        .scoped_warm_stage(IvpWarmStage::ControllerMethodPolicy);
                    next_method_policy(&report, current_method)
                };
                if let Some(next_method) = next_method {
                    if next_method != current_method {
                        config.telemetry.record_method_switch();
                        let switch_result = {
                            let _switch_scope = config
                                .telemetry
                                .scoped_warm_stage(IvpWarmStage::ControllerMethodSwitch);
                            engine.switch_method(config, next_method)
                        };
                        if let Err(error) = switch_result {
                            config.telemetry.record_error();
                            return Err(error);
                        }
                        current_method = next_method;
                    }
                }
            }
        } else {
            config.telemetry.record_rejected_step();
            rejected_steps += 1;
        }
        last_report = Some(report);
    }

    if let Some(cancelled_state) = cancelled_state {
        return Ok(Lsode2NativeIntegrationOutcome {
            summary: None,
            cancelled_state: Some(cancelled_state),
            failed_state: None,
            state_bound_violation: None,
            event_error: None,
            statistics: engine.statistics().clone(),
        });
    }

    let summary = match (first_report, last_report) {
        (Some(first_report), Some(last_report)) => {
            let final_state = engine.state_snapshot();
            let reached_t_bound_now = !reached_terminal_event
                && reached_t_bound(final_state.t, config.t_bound, final_state.h);
            let termination_kind = if reached_terminal_event {
                Lsode2NativeTerminationKind::ReachedTerminalEvent
            } else {
                match (reached_t_bound_now, reached_stop_condition) {
                    (true, true) => Lsode2NativeTerminationKind::ReachedTBoundAndStopCondition,
                    (true, false) => Lsode2NativeTerminationKind::ReachedTBound,
                    (false, true) => Lsode2NativeTerminationKind::ReachedStopCondition,
                    (false, false) => Lsode2NativeTerminationKind::LimitsExhausted,
                }
            };
            let final_t = terminal_event_occurrence
                .as_ref()
                .map_or(final_state.t, |event| event.time);
            let final_y = terminal_event_occurrence
                .as_ref()
                .map_or_else(|| engine.current_solution(), |event| event.state.clone());
            let event_occurrences = events
                .as_deref()
                .map_or_else(Vec::new, |monitor| monitor.occurrences().to_vec());
            Some(Lsode2NativeIntegrationSummary {
                first_report,
                last_report,
                attempt_reports,
                attempted_steps,
                accepted_steps,
                rejected_steps,
                total_iterations,
                reached_t_bound: reached_t_bound_now,
                reached_stop_condition,
                reached_terminal_event,
                event_occurrences,
                termination_kind,
                final_t,
                final_h: final_state.h,
                final_y,
                accepted_t_history,
                accepted_y_history,
                sampled_t_history,
                sampled_y_history,
                dense_history,
            })
        }
        (None, None) => None,
        _ => {
            return Err(IvpBackendError::GeneratedBackendFailure {
                message: "native integration loop ended in an inconsistent report state"
                    .to_string(),
            });
        }
    };

    Ok(Lsode2NativeIntegrationOutcome {
        summary,
        cancelled_state: None,
        failed_state: None,
        state_bound_violation: None,
        event_error: None,
        statistics: engine.statistics().clone(),
    })
}

fn reached_t_bound(t: f64, t_bound: f64, h: f64) -> bool {
    let endpoint_tolerance = f64::EPSILON * t.abs().max(t_bound.abs());
    let remaining = t_bound - t;
    if h >= 0.0 {
        remaining <= endpoint_tolerance
    } else {
        remaining >= -endpoint_tolerance
    }
}

#[derive(Debug, Clone)]
struct ResolvedStopCondition {
    index: usize,
    target: f64,
    comparator: Lsode2StopComparator,
    tolerance: f64,
}

fn resolve_stop_conditions(config: &Lsode2ProblemConfig) -> Vec<ResolvedStopCondition> {
    config
        .stop_conditions
        .iter()
        .filter_map(|condition| resolve_stop_condition(config, condition))
        .collect()
}

fn resolve_stop_condition(
    config: &Lsode2ProblemConfig,
    condition: &Lsode2StopCondition,
) -> Option<ResolvedStopCondition> {
    config
        .values
        .iter()
        .position(|name| name == &condition.variable)
        .map(|index| ResolvedStopCondition {
            index,
            target: condition.target,
            comparator: condition.comparator,
            tolerance: condition.tolerance.max(0.0),
        })
}

fn stop_condition_reached(conditions: &[ResolvedStopCondition], y: &[f64]) -> bool {
    conditions.iter().any(|condition| {
        let value = y.get(condition.index).copied().unwrap_or(f64::NAN);
        if !value.is_finite() {
            return false;
        }
        match condition.comparator {
            Lsode2StopComparator::GreaterEqual => value >= condition.target,
            Lsode2StopComparator::LessEqual => value <= condition.target,
            Lsode2StopComparator::AbsDistance => {
                (value - condition.target).abs() <= condition.tolerance
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical::LSODE2::Lsode2ProblemConfig;
    use crate::numerical::ivp_events::{
        IvpEventDefinition, IvpEventDirection, IvpEventOptions, PreparedIvpEvents,
    };
    use crate::symbolic::ivp_telemetry::{IvpTelemetry, IvpTelemetryMode, IvpWarmStage};
    use crate::symbolic::symbolic_engine::Expr;
    use nalgebra::DVector;

    fn exponential_decay_config() -> Lsode2ProblemConfig {
        Lsode2ProblemConfig::new(
            vec![Expr::parse_expression("-y")],
            vec!["y".to_string()],
            "t".to_string(),
            0.0,
            DVector::from_vec(vec![1.0]),
            1.0,
            0.02,
            1e-6,
            1e-8,
        )
    }

    #[test]
    fn native_integration_t_bound_detection_accepts_roundoff_sized_endpoint_gap() {
        let forward_bound = 0.25_f64;
        let forward_one_ulp_before = f64::from_bits(forward_bound.to_bits() - 1);
        let forward_four_ulps_before = f64::from_bits(forward_bound.to_bits() - 4);
        assert!(reached_t_bound(
            forward_one_ulp_before,
            forward_bound,
            forward_bound - forward_one_ulp_before,
        ));
        assert!(!reached_t_bound(
            forward_four_ulps_before,
            forward_bound,
            forward_bound - forward_four_ulps_before,
        ));

        let backward_bound = -0.25_f64;
        let backward_one_ulp_before = f64::from_bits(backward_bound.to_bits() - 1);
        assert!(reached_t_bound(
            backward_one_ulp_before,
            backward_bound,
            backward_bound - backward_one_ulp_before,
        ));
    }

    #[test]
    fn native_integration_dense_runner_collects_multi_step_summary() {
        let outcome = run_native_integration(
            &exponential_decay_config(),
            Lsode2NativeIntegrationLimits::new(4, 2),
        )
        .expect("dense path should run native integration");
        let summary = outcome
            .summary
            .expect("native dense path should produce integration summary");
        assert!(summary.attempted_steps > 0);
        assert_eq!(summary.attempt_reports.len(), summary.attempted_steps);
        assert!(summary.accepted_steps > 0);
        assert!(summary.total_iterations > 0);
        assert!(summary.final_t >= 0.0);
        assert_eq!(summary.final_y.len(), 1);
        assert!(outcome.statistics.native_step_attempts > 0);
        assert!(outcome.statistics.native_residual_calls > 0);
        assert!(outcome.statistics.native_jacobian_calls > 0);
        assert!(outcome.statistics.native_linear_solve_calls > 0);
    }

    #[test]
    fn terminal_event_localizes_after_native_method_handoff() {
        let mut config = exponential_decay_config();
        config.max_step = 0.2;
        config.first_step = Some(0.2);

        let prepared = PreparedIvpEvents::prepare(
            vec![IvpEventDefinition::new(
                "threshold",
                Expr::parse_expression("y-0.4"),
                IvpEventDirection::Falling,
                true,
            )],
            &config.arg,
            &config.values,
            config.equation_parameters.as_deref().unwrap_or_default(),
        )
        .expect("event expression should prepare");
        let parameters = config
            .equation_parameter_values
            .as_ref()
            .map_or(&[][..], DVector::as_slice);
        let mut events = IvpEventMonitor::new(
            prepared,
            IvpEventOptions::try_new(1e-10, 64, 4).unwrap(),
            parameters,
            config.values.len(),
        )
        .expect("event monitor should prepare");

        let mut switch_time = None;
        let outcome = run_native_integration_for_method_with_policy_optional_callbacks_and_events(
            &config,
            Lsode2NativeIntegrationLimits::new(500, 500),
            Lsode2NativeStepMethod::BdfLike,
            None,
            |report, current| {
                if switch_time.is_none() && report.accepted_t().is_some_and(|time| time >= 0.8) {
                    switch_time = report.accepted_t();
                    Some(match current {
                        Lsode2NativeStepMethod::BdfLike => Lsode2NativeStepMethod::AdamsLike,
                        Lsode2NativeStepMethod::AdamsLike => Lsode2NativeStepMethod::BdfLike,
                    })
                } else {
                    None
                }
            },
            None,
            Some(&mut events),
            false,
        )
        .expect("native integration should cross the event after handoff");

        let summary = outcome
            .summary
            .expect("terminal event should produce a summary");
        let switch_time = switch_time.expect("test policy must request the native method handoff");
        assert!(summary.reached_terminal_event);
        assert_eq!(summary.event_occurrences.len(), 1);
        assert!((summary.final_t - 2.5_f64.ln()).abs() <= 2e-6);
        assert!((summary.final_y[0] - 0.4).abs() <= 2e-8);
        assert!(switch_time < summary.final_t);
    }

    #[test]
    fn native_integration_sparse_runner_collects_multi_step_summary() {
        let outcome = run_native_integration(
            &exponential_decay_config().with_native_sparse_faer_backend(),
            Lsode2NativeIntegrationLimits::new(4, 2),
        )
        .expect("sparse path should run native integration");
        let summary = outcome
            .summary
            .expect("native sparse path should produce integration summary");

        assert!(summary.attempted_steps > 0);
        assert_eq!(summary.attempt_reports.len(), summary.attempted_steps);
        assert!(summary.accepted_steps > 0);
        assert!(summary.rejected_steps <= summary.total_iterations);
        assert!(summary.total_iterations > 0);
        assert!(summary.final_t >= 0.0);
        assert_eq!(summary.final_y.len(), 1);
        assert!(outcome.statistics.native_residual_calls > 0);
        assert!(outcome.statistics.native_jacobian_calls > 0);
        assert!(outcome.statistics.native_linear_solve_calls > 0);
    }

    #[test]
    fn native_integration_adams_like_mode_respects_controller_adams_order_cap() {
        let config = exponential_decay_config()
            .with_controller(
                super::super::algorithm::Lsode2ControllerConfig::bdf_only().with_max_adams_order(4),
            )
            .with_native_sparse_faer_backend();
        let outcome = run_native_integration_for_method(
            &config,
            Lsode2NativeIntegrationLimits::new(5, 3),
            Lsode2NativeStepMethod::AdamsLike,
        )
        .expect("adams-like preview should run on sparse native path");

        let summary = outcome
            .summary
            .expect("adams-like sparse path should produce integration summary");
        assert_eq!(summary.first_report.predicted.order, 1);
        assert_eq!(summary.attempt_reports.len(), summary.attempted_steps);
        assert!(summary.accepted_steps > 0);
        assert!(summary.final_t > 0.0);
        assert!(summary.last_report.predicted.order <= 4);
    }

    #[test]
    fn native_integration_populates_shared_typed_telemetry() {
        let telemetry = IvpTelemetry::with_mode(IvpTelemetryMode::Counters);
        let config = exponential_decay_config().with_telemetry(telemetry.clone());
        let outcome = run_native_integration(&config, Lsode2NativeIntegrationLimits::new(4, 2))
            .expect("native integration should populate telemetry");
        let summary = outcome
            .summary
            .expect("integration should produce a summary");
        let snapshot = telemetry.snapshot();

        assert_eq!(
            snapshot.warm_stage(IvpWarmStage::Controller).calls,
            1,
            "one controller scope should cover the integration run"
        );
        assert_eq!(snapshot.accepted_steps, summary.accepted_steps as u64);
        assert!(snapshot.residual_requests > 0);
        assert!(snapshot.jacobian_requests > 0);
        assert!(snapshot.factorization_requests > 0);
        assert!(snapshot.linear_solve_requests > 0);
        assert!(snapshot.warm_stage(IvpWarmStage::RhsSolve).calls > 0);
        assert!(snapshot.warm_stage(IvpWarmStage::ControllerPredictor).calls > 0);
        assert!(snapshot.warm_stage(IvpWarmStage::ControllerStepSetup).calls > 0);
        assert!(snapshot.warm_stage(IvpWarmStage::ControllerIteration).calls > 0);
        assert!(snapshot.warm_stage(IvpWarmStage::ControllerOutcome).calls > 0);
        assert!(
            snapshot
                .warm_stage(IvpWarmStage::ControllerStopCondition)
                .calls
                > 0
        );
        assert!(
            snapshot
                .warm_stage(IvpWarmStage::ControllerMethodPolicy)
                .calls
                > 0
        );
    }
}

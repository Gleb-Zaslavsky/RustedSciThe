# StiffAPI: A Unified Facade for Stiff IVPs

## Opt-In Post-Solve Dense History

BDF and native LSODE2 requests can retain accepted-step polynomial segments
under an explicit positive byte budget via `DenseHistoryConfig`. Query with
`PreparedStiffSolver::sample_dense_history_at`; inspect actual coverage and
memory/eviction status with `dense_history_ref()`. If older segments were
evicted, sampling outside the retained interval returns a typed error. No
history is allocated or copied unless explicitly configured.

StiffAPI lets an application select a production solver and its settings once,
then prepare and run it without maintaining its own dispatch `match` across
BDF, Radau, Backward Euler and LSODE2. Numerical algorithms, symbolic
preparation, AOT, logging, telemetry and result ownership remain native.

## Cooperative Cancellation

`PreparedStiffSolver::try_solve_with_cancellation_token(token)` forwards
cooperative cancellation to BDF, Radau, Backward Euler, and LSODE2. Radau
finishes an active step attempt before returning its last committed `(t, y)`;
LSODE2 native integration observes the token between step attempts, while its
BDF bridge delegates to BDF's safe checkpoint. LSODE2 returns
`StiffCancellationError::Lsode2(Lsode2Error::Cancelled { snapshot })` with the
route, last accepted state/history, native and callback statistics, and the
telemetry snapshot. A cancellation is an error, not a successful partial
trajectory publication; previously visible result data is preserved.

For attempt correlation and opt-in failure diagnostics, use
`try_solve_with_report(token)` or its parameter-rebind/initial-state variants.
The report carries a monotonic `solve_id`, the typed outcome/error, telemetry,
and on failure an explicitly diagnostic-only `StiffDiagnosticTrajectory`.
The ordinary `try_solve()` path does not allocate/copy this report.
`report.callback_failure_diagnostic()` exposes structured callback facts only
when the native typed error retains them (for example, non-finite RHS/Jacobian
or an AtomView entry index). Unknown callback time, trial state, or an
unclassified domain failure remain absent; error display strings are never
parsed to fill them.

For LSODE2, `try_solve_with_report_and_telemetry_delta(token)` additionally
returns a compact per-call delta for symbolic residual/Jacobian counts and
timings plus native solve, step, callback and linear-solve metrics. It also
retains full native LSODE2 statistics immediately before and after the call,
so controller/event counter deltas remain available without duplicating every
field in a second schema. The report still retains the full cumulative native
snapshot; the delta scope indicates whether preparation was included. Symbolic
metrics are `None` when their telemetry mode did not request collection.

The token records the first request timestamp when `cancel()` is called; native
solvers poll only at their documented safe checkpoints. The report distinguishes
`ObservedBySolver`, `RequestedButNotObserved`, `CompletedBeforeRequest`, and
`NotRequested`. A normal solve that completed before a later request remains
successful. Diagnostic state is copied after a failure/cancellation, never on
each integration step.

For Radau and Backward Euler with events configured, cancellation is checked at
the post-accepted-step safe checkpoint before scanning that step for events. If
the request is observed there, the attempt reports cancellation and the accepted
endpoint as diagnostic state; an event inside that step is not published. A
terminal event is reported only when cancellation was not observed at that
checkpoint.

For deterministic downstream cancellation gates, Debug builds expose the
`#[doc(hidden)]` `CancellationToken::debug_test_cancel_after_accepted_steps(n)`
hook. It requests cancellation at the accepted-step checkpoint of the primary
solve; LSODE2 controller probes do not count. The hook, its state and its
call-sites are all compiled out when `debug_assertions` is disabled:

```rust,ignore
let token = CancellationToken::new();
token.debug_test_cancel_after_accepted_steps(1);
let attempt = prepared.try_solve_with_report(Some(token.clone()));
assert!(matches!(attempt.result, Err(StiffAttemptError::Cancelled(_))));
assert_eq!(token.debug_test_accepted_steps_observed(), 1);
assert!(attempt.partial_trajectory.as_ref().is_some_and(|p|
    p.accepted_steps.unwrap_or_default() >= 1));
```

`PreparedStiffSolver::lifecycle_snapshot()` reports preparation separately from
attempt telemetry. `StiffLifecycleSnapshot::stiff_context_preparations` is the
structural count for this prepared StiffAPI context; `backend` retains each
route's native field names and scopes. Values use `StiffLifecycleMetric`:
`Measured(value)`, `NotRequested`, `Unsupported`, or `NotCollectedYet`. The last
state applies, for example, when Radau telemetry was requested but no solve has
yet produced its report. `reprepare_reasons` is currently `Unsupported`: native
routes do not consistently record a typed cause at each backend rebuild site,
so StiffAPI does not infer one from counters. Lifecycle snapshots are
cumulative/context-scoped; use the attempt report for attempt-scoped telemetry.
With telemetry `Off`, native counters and timings are marked `NotRequested`.

## Hard State Bounds

All four production routes accept the same per-component hard bounds through
`StiffSolverRequest::prepare_with_state_bounds`. Bounds are installed before
the first numerical solve; the ordinary `prepare` path remains unchanged.
`None` on either side means that side is unbounded. Out-of-range initial,
trial, finite-difference or accepted states are rejected with native typed
errors; the facade never clips or projects a state.

```rust,ignore
use RustedSciThe::numerical::StiffAPI::{IvpStateBounds, StiffSolverRequest};

let bounds = IvpStateBounds::try_new(
    vec![Some(0.0)],
    vec![Some(1.0)],
)?;
let prepared = request.prepare_with_state_bounds(None, bounds)?;
```

The Python `StiffSolverRequest.prepare` exposes the same policy with optional
`lower_bounds` and `upper_bounds` lists. Entries may be `None` for unbounded
components. If every entry is `None`, the facade treats bounds as disabled so
the solver does not pay for no-op state checks.

## Select a Route and Solve

`StiffSolverRequest` stores a typed configuration for the selected solver. An
application can keep this request in its solution configuration, prepare it
once, and delegate execution to `PreparedStiffSolver::try_solve()`:

```rust,ignore
use RustedSciThe::numerical::StiffAPI::{
    StiffSolveOutcome, StiffSolverRequest, StiffPreset,
};
use RustedSciThe::numerical::Radau::api::{RadauConfig, RadauProblem};
use RustedSciThe::symbolic::symbolic_engine::Expr;

let request = StiffSolverRequest::Radau {
    problem: RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t",
    )
    .with_parameter_names(vec!["rate".into()]),
    config: RadauConfig::default(),
    initial_state: vec![1.0],
    parameters: vec![0.7],
};

let mut solver = request.prepare(Some(&StiffPreset::expr_dense()))?;
let outcome = solver.try_solve()?;
if let StiffSolveOutcome::Radau(solution) = outcome {
    println!("final state: {:?}", solution.y);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

The solver dispatch happens inside `try_solve()`. Application code does not
need to call `as_bdf_mut().try_solve()`, `as_radau_mut().solve(...)`, and so on.
The request intentionally uses an enum of native option types rather than an
untyped string map or a flat bag of unrelated `Option` fields. For example,
`BdfSolverOptions`, `RadauProblem`/`RadauConfig`, `BeSolverOptions` and
`Lsode2ProblemConfig` retain solver-specific settings.

## Hybrid Solver-Settings Adapter

An application such as KiThe can own parsing physical data and constructing
the numerical model, while RST parses only the solver choice and settings from
the same document. Use
`command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document`
to obtain `HybridStiffSettings`, build the native problem in the host
application, then pass its typed `StiffSolverRequest` to
`HybridStiffSettings::prepare`. The adapter checks that the request matches
the selected family and delegates capability validation and preparation to
StiffAPI.

The adapter does not interpret or own domain sections, equations or initial
conditions. Its optional solver-fragment serializer returns only the solver
selector and solver options; the host remains responsible for preserving and
merging its physical document. The existing full-text IVP parser remains the
separate end-to-end RST workflow for documents that contain the equations and
initial conditions themselves. Parsing failures retain `IvpTaskError`, while
request preparation retains typed `StiffApiError` and native solver errors.

## Fresh Runs After Parameter Rebinding

When only the initial state changes and the configured interval is unchanged,
use `try_solve_with_initial_state(y0)`. Use
`try_solve_with_initial_state_in_interval(t0, y0, t_bound)` when the interval
also changes. Both reset native integrator history and solve afresh while
preserving the current parameter binding, prepared symbolic callbacks,
generated artifacts, and solver policy. These are not parameter continuation
or continuation in time.

After preparing a route, use `try_solve_with_parameter_values(y0, values)` to
start a fresh solve with a new initial state and parameter values while keeping
the configured `t0` and `t_bound`. Use
`try_solve_with_parameter_values_in_interval(t0, y0, t_bound, values)` when the
time interval also changes. Both reuse the prepared symbolic/AOT route and reset
the numerical integration state; neither means solution-seeded parameter
continuation or continuation in time.

```rust,ignore
let outcome = prepared.try_solve_with_initial_state(
    nalgebra::DVector::from_vec(vec![1.5]),
)?;
let outcome = prepared.try_solve_with_initial_state_in_interval(
    0.0,
    nalgebra::DVector::from_vec(vec![1.5]),
    1.0,
)?;
let outcome = prepared.try_solve_with_parameter_values(
    nalgebra::DVector::from_vec(vec![1.0]),
    nalgebra::DVector::from_vec(vec![1.2]),
)?;
let outcome = prepared.try_solve_with_parameter_values_in_interval(
    0.0,
    nalgebra::DVector::from_vec(vec![0.8]),
    2.0,
    nalgebra::DVector::from_vec(vec![0.9]),
)?;
```

For a reportable independent run that also needs cooperative cancellation,
configured bounds and events, use
`try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report`.
It accepts a fresh interval, initial state and complete numeric parameter vector
on every call. It does not continue from the preceding endpoint. Prepared
symbolic/AOT callbacks and the configured bounds/event definitions are reused;
only event history and native integration state are reset. The report's
`solve_id` correlates its result, telemetry and diagnostic-only partial
trajectory. For LSODE2, use `lsode2_delta` for per-attempt counters; the nested
native telemetry snapshot is explicitly lifecycle-cumulative. An already
cancelled token returns before applying the candidate state or parameters.

```rust,ignore
let attempt = prepared
    .try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report(
        0.0,
        nalgebra::DVector::from_vec(vec![0.2]),
        1.0,
        nalgebra::DVector::from_vec(vec![0.1]),
        Some(cancellation_token),
    );
match attempt.report.result {
    Ok(outcome) => { /* this attempt's successful outcome */ }
    Err(error) => {
        // `partial_trajectory` is diagnostic output, not a solution.
        eprintln!("attempt {} failed: {error}", attempt.report.solve_id);
    }
}
```

Radau initial values are part of its request (`initial_state` and
`parameters`) because native Radau receives them at every `solve` call. The
other three routes keep their initial state in native configuration. The
number of Radau parameter values must match the declarations in
`RadauProblem::with_parameter_names`.

See `examples/stiff_api_initial_state_rebind.rs` for a complete Rust example
that changes only `y0` through the common facade, and
`examples/stiff_api_independent_attempts.rs` for fresh parameter-rebound
attempts with bounds, terminal events, cancellation-aware reports and retries.

## Output Sampling

Output sampling remains solver-native rather than a flattened StiffAPI result
type. Configure BDF and native LSODE2 with a shared `SampleGrid` before
preparation; Radau accepts its native sampled output policy and evaluates
through collocation dense output. Backward Euler can explicitly resample its
retained accepted trajectory with piecewise-linear interpolation. Early stops
return only requested points reached by the solve; no route extrapolates or
changes its accepted-step trajectory to hit the output grid. Sampling does not
invoke additional RHS or Jacobian callbacks. See each solver guide for its
native setup and accessors. `examples/stiff_api_resampling.rs` demonstrates
BDF-native sampling and then explicitly reduces the materialized trajectory;
`examples/stiff_api_transactional_segments.rs` demonstrates event-driven
segments and preservation of the last committed output after a failed candidate.

## Results and Errors

`StiffSolveOutcome` preserves native result ownership:

- Radau returns its native `RadauSolution`, including dense-output sampling and
  the telemetry report.
- LSODE2 returns its native `Lsode2SolveSummary`; the full trajectory remains
  available on the prepared solver.
- BDF and Backward Euler retain their results on the solver and return a
  success marker in the outcome.

After a failure the caller still owns `PreparedStiffSolver`. `StiffSolveError`
contains the selected solver's original error type and exposes it through
`Error::source()`. Inspect `solver_kind()`, native status or a partial result,
then use the matching typed accessor for native restart/recovery. A partial
`RadauSolution` is not promised: native Radau returns that value only on
success.

The facade does not invent a single restart contract. BDF, BE and LSODE2 have
different continuation/restart rules, while Radau accepts initial values on
each solve. Use native methods through `as_bdf_mut()`,
`as_backward_euler_mut()`, `as_lsode2_mut()` or `as_radau_mut()`. This is a
lifecycle escape hatch, not a place to duplicate solver dispatch.

## Presets and Observability

`StiffPreset` changes only the axes it explicitly declares. For example,
`expr_dense()` selects ExprLegacy and Dense without overriding tolerances, step
controls or controllers. Unsupported combinations return `StiffApiError`
instead of silently switching backends. See the
[contract matrix](CONTRACT_AUDIT.md) for route applicability and constraints.

Telemetry remains native and solver-specific. `telemetry_mode()` reports the
selected mode; `telemetry_snapshot()` is available when the solver owns a
snapshot, and Radau telemetry is obtained from `RadauSolution`. StiffAPI does
not merge counters or sum nested timings. Logging is configured through a
preset using the shared `SolverLogLevel` for all four stiff routes, including
Radau. It defaults to `Off` and is independent of telemetry; enabled logging
uses the crate's scoped timestamped file logger. Direct Radau users can also
set `RadauConfig::logging_level` or call `with_logging_level(...)`.
Import the shared level from `numerical::StiffAPI::SolverLogLevel`.

## Independent Parameter Sweeps

`PreparedStiffSolver::try_solve_parameter_loop(y0, vectors)` applies the same
fixed-initial-state sweep through the solver selected by the request. The
prepared route is reused, but each vector starts a new integration over the
configured interval. The report preserves ordered parameter values, the
time-by-state result and native telemetry per point, or a typed
solver-specific failure. A failed point does not abort the rest of the batch.
This is deliberately not parameter continuation. See
`examples/stiff_api_parameter_loop.rs` and the shared
[`IVP parameter-loop guide`](../IVP_PARAMETER_LOOP_GUIDE_EN.md).

## Postprocessing and Lifecycle

For BDF/BE/LSODE2, `trajectory_view()` provides a borrowed view shaped as
`(time_points, state_variables)`. It can be explicitly converted to a common
`PostprocessDataset` and processed by a `PostprocessPlan`; that conversion
copies arrays. For Radau, pass `RadauSolution` to
`radau_postprocess_dataset()` and provide sampling times explicitly. Dense
output must be requested in the Radau configuration.

Export, plotting, restart, continuation and parameter rebinding are not
implicit and are not forced into an artificial common API. Use the native
accessor for operations whose contracts differ across solver families. The
[contract audit](CONTRACT_AUDIT.md) records detailed route/default/error
differences.

## Localized Events (Pilot)

The Rust facade currently forwards prepared scalar events for Radau and
Backward Euler. Configure them on `PreparedStiffSolver` with
`try_set_events(definitions, options)` and remove them with `clear_events()`.
Read recorded hits through `event_occurrences()` after the solve.
For an opt-in attempt snapshot with the bounded event list tied to the same
`solve_id`, use `try_solve_with_events_report(cancellation)`.
Event expressions use the declared time, state and parameter names and are
evaluated through the reported `ExprLambdify` event backend, independently of
the RHS frontend or AOT callback route. Detection uses accepted-step endpoint
brackets; Radau localizes on collocation dense output, Backward Euler on its
accepted-step linear segment, and native LSODE2 on the accepted Nordsieck
polynomial. Tangencies and multiple roots without a sign change are not
guaranteed to be detected. Crossings are reported in integration order. If the
earliest terminal root has other event roots within the configured
time tolerance, all of those coincident events are reported, with exact ties
retaining declaration order. The returned terminal state is the state at the
earliest terminal root in integration order.

BDF, Radau, Backward Euler and native LSODE2 support localized events. BDF and
LSODE2 use accepted-step Nordsieck interpolants; LSODE2 bridge/probe routes
reject event setup. On terminal detection BDF returns a trajectory truncated
at the root with status `stopped_by_event`, while its internal multistep history
has advanced to the full accepted endpoint. Continuing that hidden history is
rejected; start a fresh segment from the reported event time/state. Reuse the
prepared symbolic route with
`try_solve_with_parameter_values_in_interval_and_events_report(...)`, passing
the event time/state and next parameter vector. This resets native integration
history without rebuilding symbolic callbacks. The explicit two-segment pattern
is covered through StiffAPI for all four routes. LSODE2 uses status
`finished_native_terminal_event` and has the same fresh-restart requirement.
Event-aware Radau ordinary solves, parameter rebinds and cancellation reports
are routed through the same prepared monitor; Backward Euler uses its native
event path.
For Radau, `try_solve_with_parameter_values_in_interval_and_events_report(...)`
ties the bounded occurrence copy to the attempt `solve_id`; the candidate
interval and facade bindings are retained only when the segment succeeds.
Python exposes event setup and occurrences through StiffAPI for BDF, Radau,
Backward Euler and the native LSODE2 route, plus direct symbolic Radau/Backward
Euler. A general atomic multi-route segment lifecycle is available through
`StiffSegmentSession` (see below).

## Transactional Segments

Use `StiffSegmentSession` when a failed candidate must not replace the last
published trajectory or parameter binding. The session owns the prepared
solver so calls cannot bypass its commit boundary:

```rust,ignore
let mut session = StiffSegmentSession::new(prepared, t0, y0, initial_parameters)?;
session.try_set_events(event_definitions, event_options)?;
let attempt = session.try_advance(t_bound, candidate_parameters, Some(token));
if attempt.result.is_ok() {
    let published = session.last_committed_solution().unwrap();
}
let retry = session.retry_committed(next_bound, None);
```

Each advance starts from the committed endpoint and receives a complete
parameter vector. Success atomically publishes trajectory, binding and event
occurrences. Failure/cancellation leaves them intact and keeps typed attempt
telemetry/error plus any partial trajectory in a diagnostic-only report. A
successful report has the typed `termination` reason `TimeBoundReached` or
`TerminalEvent`; failed/cancelled reports have no termination reason. A
pre-requested token is handled before applying candidate state.
`retry_committed` restarts from the published endpoint with the committed
parameter vector.

This contract rolls back published state, not opaque BDF/LSODE2 multistep or
controller history. Native history is discarded after failure and rebuilt on
the next segment. Existing mutating `PreparedStiffSolver` methods are unchanged.

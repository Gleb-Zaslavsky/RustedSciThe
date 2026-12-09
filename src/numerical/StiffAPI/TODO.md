# StiffAPI: Full-Fidelity Stiff IVP Facade

## Independent Cancellation-Aware Parameter-Rebind Attempts (implemented, 2026-12-09)

- [x] Add an additive attempt-report API for explicit `(t0, y0, t_bound,
  parameters)` fresh solves with optional cancellation. The prior continuation
  endpoint is never used as the new initial state.
- [x] Preserve prepared callbacks/AOT artifacts, state bounds, event definitions
  and solver configuration while restarting only native integration state.
- [x] Reset attempt-local event history before each call; attach the new
  `solve_id`, typed outcome, cancellation disposition, event occurrences,
  termination and diagnostic-only failure/cancellation trajectory.
- [x] Return lifecycle-cumulative LSODE2 telemetry with its scope metadata and
  additionally expose a per-call native/symbolic telemetry delta. Pre-cancelled
  attempts return before candidate parameter or state binding and do not reuse
  prior telemetry or partial output.
- [x] Exercise success -> bounds failure -> success, pre-start cancellation,
  in-flight cancellation -> retry, event isolation and solve-id provenance on
  BDF, Radau, Backward Euler and native LSODE2. Python is intentionally outside
  this KiThe request.

## Bounded Post-Solve Native Dense History (implemented, 2026-12-09)

- [x] Forward an explicit byte-budgeted history policy for BDF and native
  LSODE2 while preserving their native solver/result types.
- [x] Expose post-solve query and inspectable retained-range/eviction metadata;
  unsupported routes return typed errors rather than synthesized interpolation.
- [x] Cover Rust and Python request paths, including accuracy and bounded bytes.

## Cross-Solver Sampled Trajectory Output (implemented, 2026-12-09)

- [x] Use the shared `SampleGrid` contract for uniform count or explicit,
  strictly ordered sample times. Preserve forward/backward direction and reject
  extrapolation or invalid grids.
- [x] Keep `StiffAPI` thin and preserve native solver result ownership; the
  facade does not synthesize a lossy common solution or reimplement dense
  interpolation.
- [x] Preserve method honesty: Radau uses collocation dense output; BDF and
  native LSODE2 use their accepted-step Nordsieck evaluators; Backward Euler
  explicitly uses piecewise-linear interpolation over its retained accepted
  trajectory. Unsupported LSODE2 execution routes reject native sampling.
- [x] Return only requested samples actually reached on early stop/event, keep
  exact stop/event state in the existing native result and never pad or
  extrapolate. Sampling does not cause new RHS/Jacobian evaluations or alter
  accepted-step trajectories/counters.
- [x] Cover shared grid validation, native sampling, early termination, event
  truncation, backward integration, bridge rejection and route-level parity in
  solver and StiffAPI tests. Native APIs identify interpolation through their
  documented method-specific sampling entry points rather than a synthetic
  metadata wrapper.
- [x] Provide standalone Python bindings and StiffAPI request support, stubs,
  guides and in-memory sampled result access. Radau StiffAPI requests accept
  either `sample_count` or `sample_times`; Backward Euler resampling remains an
  explicit post-solve operation over retained nodes.
- [x] Keep post-solve interpolation distinct from native dense sampling.
  BDF/LSODE2 do not retain all step polynomials solely for arbitrary later
  queries; no hidden dense-history storage was introduced. The shared
  `interpolation::trajectory_normalization` API can explicitly normalize the
  materialized accepted-node trajectory with linear upsampling or
  source-point downsampling, but this is intentionally not an arbitrary
  high-order post-solve query API.

> Status note (2026-12-08): the KiThe events/bounds/transactional-segment
> deliverable is complete for Rust StiffAPI, IVP TaskDocument and Python
> StiffAPI. Older unchecked design notes below are retained as history; claims
> that transactional publication or route event support is pending are
> superseded by the completed checklist above and the accepted contract in
> `IVP_EVENT_SEGMENT_OPEN_DESIGN.md`.

## IVP Bounds/Events Delivery Review (2026-12-08)

- [x] Make the supported opt-in bounds/events reachable from IVP TaskDocuments.
  Native preflight remains authoritative: nonstiff bounds/events and LSODE2
  bridge/probe events are rejected instead of silently ignored.
- [x] Return bounded event occurrences from the JSON task result and treat an
  intentional terminal event as successful completion. The serialized state
  payload has explicit occurrence/scalar caps and omission metadata.
- [x] Add substantial StiffAPI stop-condition coverage: a sparse multispecies
  reaction chain with competing surfaces, a native LSODE2 stiff reaction chain
  with composite nonterminal/terminal surfaces, route rejection, bounds,
  cancellation ordering and attempt lifecycle.
- [x] Verify two consecutive event-driven segments on BDF, Radau, Backward
  Euler and native LSODE2 using the same prepared symbolic route. The second
  segment starts explicitly from the first localized event `(time, state)` with
  new numeric parameters, receives a new `solve_id`, and reports only its own
  event occurrence. This is a fresh numerical restart, not reuse of hidden
  multistep history beyond an interior terminal root.
- [x] Review disabled-path cost: bounds/events are absent as `Option`s unless
  configured; no event evaluator, trajectory scan, state-history copy or event
  allocation is performed when disabled. Enabled monitors reuse endpoint,
  interpolation and argument buffers; event states are copied only for actual
  occurrences. Bounded output/result copies are opt-in. There remains only the
  predictable optional-policy dispatch in accepted-step loops; no benchmark was
  added because the review found no per-step heap work on the disabled path.
- [x] Add `scripts/release_ivp_symbolic_command_bindings.ps1` for the focused
  Release matrix, ignored Rust stories, Python binding crate and Python contract
  suite. It supports `-OnlyGroup`, persists per-group technical logs and a
  summary, and avoids rerunning a stale Cargo command after the Python stage.
- [x] Verify targeted Debug JSON execution and capability/schema consistency;
  both pass. Focused Python Release contract tests pass (`396 passed, 2
  skipped`), and the post-fix command-interpreter Release group passes
  (`438 passed`).
- [x] Focused Release matrix after the Windows AOT test-path fixes: 11/12
  groups passed on the first run; the remaining `Symbolic` group was rerun
  separately and passed all 1211 tests (0 failed, 0 ignored; 1292.42s test
  time). Combined, every matrix group passed. The initial Symbolic failures
  were three generated-crate links rejected by Windows `LNK1104`; the
  CorrectionNewton and View combustion AOT fixtures now use configurable
  `RST_AOT_TEST_ROOT`/short drive-root paths. These are test-artifact path
  fixes, not numerical/AOT runtime changes. Report:
  `test_reports/ivp_symbolic_command_bindings_release/20261208T204729`.
- [x] Add an additive multi-route `StiffSegmentSession` that owns the prepared
  solver, seed point and committed parameter vector. BDF, Radau, Backward Euler
  and LSODE2 candidate segments can advance with optional cancellation and
  localized events. Success atomically publishes output, parameters and events;
  failure retains typed attempt diagnostics without replacing committed state.
  `retry_committed` starts fresh from the committed endpoint and reapplies the
  complete committed parameter vector.
- [x] Adopt published-state transaction semantics only. Exact BDF/LSODE2 native
  controller and multistep history rollback is not promised. Successful native
  trajectory buffers move into the session to avoid a duplicate full history;
  failed prefixes are copied only by the explicit diagnostic report path.
  Existing mutating APIs remain unchanged.
- [x] Cover pre-cancel-before-bind, success/failure/retry, solve-id separation,
  diagnostic-only partial output and event isolation for all four stiff routes.
  Python exposes the same session and stable array snapshots. See
  [accepted event/segment contract](IVP_EVENT_SEGMENT_OPEN_DESIGN.md).

## KiThe: IVP Events, Hard Bounds and Transactional Segments (implemented, 2026-12-08)

Hard bounds are an additive advertised capability. Localized events are now
supported on BDF, Radau, Backward Euler and LSODE2's native-solve route;
LSODE2 bridge/probe routes reject event setup. Transactional multi-segment
execution is additive through `StiffSegmentSession`; existing one-shot
solve/restart/stop-condition APIs are unchanged.

Shared event core and native routes for BDF, Radau, Backward Euler and LSODE2
now exist. The IVP task parser accepts one event definition and hard bounds on the
supported stiff routes; its JSON result returns bounded event occurrences and
classifies an intentional terminal event as successful completion. Nonstiff
event requests and nonstiff hard bounds fail explicitly during
preflight rather than being ignored.
`ivp_events.rs`
contains validated Expr definitions/options, prepared single-event evaluation,
bounded occurrence storage, a reusable endpoint monitor and safeguarded
bracket bisection. BDF scans accepted Nordsieck dense-output segments. Radau's additive symbolic API scans accepted collocation
segments, reports terminal/nonterminal occurrences, localizes against its
continuous interpolant and truncates dense/sampled output at terminal roots.
Backward Euler scans only accepted steps and localizes on its piecewise-linear
accepted trajectory; native LSODE2 localizes on its accepted Nordsieck
polynomial and truncates published output at a terminal root. BDF uses its
accepted Nordsieck dense-output segment and rejects continuation after an
interior terminal root. All routes use
the explicitly reported `ExprLambdify` event evaluator, independent of RHS
frontend/AOT. LSODE2 terminal-event results have status
`finished_native_terminal_event`: native multistep history remains at the full
accepted endpoint, so continuation is rejected and a fresh restart is required.
The prepared Python StiffAPI forwards events to BDF, Radau, BE and native LSODE2;
the direct LSODE2 wrapper and direct symbolic Radau/BE wrappers are also covered.
Callback-only Radau remains unsupported. LSODE2 bridge/probe capability
rejection is typed. The common transactional segment publication and route
matrix are complete. The LSODE2 interpolation/capability audit is complete: native mode is
supported and bridge/probe modes reject events before integration.
StiffAPI has an opt-in
`try_solve_with_events_report` wrapper that associates the bounded event
occurrence copy with the nested attempt's `solve_id`, without changing the
existing report struct or ordinary solve path.

Route-local progress: Radau, BDF, Backward Euler and LSODE2 now expose opt-in
hard state bounds. `StiffSolverRequest::prepare_with_state_bounds` applies the
same bound value before the first numerical solve on all four routes, including
Radau's value-only solve path. The default `prepare` remains unchanged. This
facade remains unchanged; event localization and transactional publication are
covered independently below.

Radau pilot (also recorded in the local Radau TODO): use only the accepted
collocation segment, including with final-state-only output; truncate dense
output at the event and start the next segment with a fresh session. Audit
stage, initialization and FD callbacks for hard guards, test rejected trials
and preserve the previous accepted result on failure/cancellation.

Transaction audit finding: the existing `try_solve_with_parameter_values*`
methods remain rebind-then-solve operations, not transactional segment calls.
Radau's facade stages its `y0`/parameter vectors and publishes them only after
success; its native solve uses a per-call session and only publishes a solution
on success. BDF, Backward Euler and LSODE2 update persistent parameter slots
before numerical integration, so their current convenience methods must not be
advertised as rollback-safe. Preserve those existing semantics; the new
transactional segment entry point must be additive and isolate candidate
bindings/output first. Radau is the clearest implementation pilot, while the
other routes require explicit isolation of mutable callback parameter slots
and result publication before they can claim atomicity.

Radau event-aware interval calls are now a transactional native pilot, including
hard bounds and cancellation: candidate interval configuration is restored on
validation, numerical failure or cancellation, and StiffAPI cached state and
parameters publish only after success. Native tests cover successful terminal
event completion, bad event parameter shape and pre-cancel rollback; the StiffAPI
interval-rebind regression verifies both interval and binding retention. This
historical Radau pilot was superseded by `StiffSegmentSession`, which provides
the common transactional contract for BDF, Radau, Backward Euler and LSODE2.
The opt-in
`try_solve_with_parameter_values_in_interval_and_events_report` now associates
the segment's copied occurrences with that attempt's `solve_id`; a failed retry
gets a new ID and does not expose prior event occurrences.
The report path also clears event occurrences before validation, so an invalid
candidate interval cannot accidentally attach the preceding successful
attempt's event to the new `solve_id`. This reset is limited to the explicit
report call and does not add work to ordinary solves.

Python now exposes the ordinary opt-in attempt report as a dictionary with
completion, solve ID, cancellation disposition, event occurrences, typed
failure metadata, optional telemetry, and diagnostic-only partial trajectory.
The Python TaskDocument result also exposes typed event occurrences. The
interval-and-events report remains a separate opt-in API; Python's
`StiffSegmentSession` now provides the typed transactional multi-route contract
without flattening failures into a success-only tuple or strings.

1. [x] **Fix the reporting prerequisite.** In `try_solve_with_report(Some(token))`
   ordinary route errors are now returned as `StiffAttemptError::Solve`; only
   native cancellation variants become `Cancelled`. The disposition accessor
   independently verifies a native cancellation variant. The active,
   unrequested-token + `BdfSolveError::InvalidMaxSteps` regression passes;
   the full StiffAPI unit group passes (78 tests), including before-start,
   in-flight and completed-before-request cancellation cases.
2. [x] **Specify the additive segment contract.** The accepted additive contract
   is implemented by `StiffSegmentSession` and documented in
   `IVP_EVENT_SEGMENT_OPEN_DESIGN.md`. One session owns the prepared solver,
   committed point and full parameter vector; events are configured on the
   session and candidate segments are opt-in. The transaction boundary is
   published state, not opaque native history rollback.
   Historical design detail: one request borrows or owns
   `t0, tf, y0, full parameter vector, event definitions, optional hard bounds,
   token`. An event definition is a stable nonempty ID, one scalar `Expr` over
   the model's declared independent variable/state/parameter names, direction
   (`Rising`, `Falling`, `Either` along integration order), and terminal flag.
   Event expressions are prepared once, separately from changing numeric
   parameter values; initial implementation must report their effective
   evaluator backend rather than silently claiming the solver's AOT backend.
   Segment controls include positive finite time tolerance, a nonzero
   localization-iteration cap and a nonzero occurrence cap.
   Validate dimensions, finiteness, interval/direction, unique IDs, limits,
   tolerances, bound ordering and route capabilities without mutating the model.
   Define precedence (proposed: invalid request first, then pre-cancel); assign
   a fresh attempt ID even on rejection, without calling numerical callbacks.
   Reuse attempt reporting; prefer an additive entry point/metadata over
   breaking exhaustive matches on existing public outcome enums.
3. [x] **Transaction prototype before porting.** Candidate numeric
   bindings, working history, telemetry and output from the last published
   segment; share immutable prepared graph/AOT artifacts, not mutable parameter
   slots. Audit eager callbacks during restart/preparation and lazy first solve.
   Publish bindings + solution together only on interval completion or terminal
   event. On validation, pre-cancel, observed cancel, domain or numerical failure,
   retain previous publication unchanged; attach only this attempt's diagnostic
   prefix. Never implement rollback by re-solving or cloning a large trajectory
   each step. Measure peak memory including previous + pending output. If a
   route cannot isolate mutable state, reject it until it can.
   - [x pilot] Radau's native event-aware interval methods restore only the
   small prior config on failure/cancel; StiffAPI retains the prior cached
   state/parameters unless a candidate solve succeeds. No trajectory/history
   is cloned for rollback. Native Radau and facade regressions cover this.
   - [x] Common segment request/report and transactional publication are
   implemented for BDF, Radau, Backward Euler and LSODE2. All-route failure,
   retry, event isolation and cancellation regressions pass in Debug.
4. [x] **Event evaluator and localization.** Prepare stable event IDs and
   fallible scalar functions of `(t, y, parameters)`; bind numeric values
   without rebuilding RHS/Jacobian. Distinguish changing an event expression
   (prepare its evaluator) from enabling an already prepared event. Validate
   rising/falling/either, terminal flag, positive finite time tolerance and
   finite iteration/occurrence budgets. On accepted step endpoints bracket
   continuous sign changes; use a safeguarded root finder on that step's
   verified state interpolant. Tolerance describes time on the numerical
   trajectory, not arbitrary accuracy of the exact ODE state. Never promise
   detection of tangencies or multiple unbracketed roots inside a step.
   Radau now provides a reference implementation through
   `RadauSolver::prepare_events` and `try_solve_with_prepared_events*`: it
   evaluates only accepted collocation output and exposes the effective
   `ExprLambdify` event backend. Backward Euler now has a direct symbolic pilot
   using accepted-step linear interpolation. BDF has an allocation-free
   SciPy-compatible Nordsieck evaluator. BDF now publishes events localized on
   accepted segments; a terminal root is non-continuable because native history
   remains at the accepted-step endpoint. The dense evaluator has scalar retry/order-change and
   two-component analytic tests at multiple interior points per accepted
   step. LSODE2 native Nordsieck localization and bridge/probe rejection are
   implemented and regression-tested.
5. [ ] **Event ordering and publication rules.** Specify direction for backward
   integration, roots at t0/tf, coincident IDs, earliest root in integration
   order, and deterministic ties with cancellation at a safe checkpoint.
   - [x pilot] Crossings are ordered in integration order; for an earliest
   terminal hit, all candidates within `time_tolerance` of that root are
   reported as simultaneous, including candidates declared after the terminal
   event. Stable sorting preserves declaration order for equal localized times.
   Radau and Backward Euler publish the state of the earliest terminal hit,
   not the last terminal in the simultaneous group. Shared-monitor and both
   solver regressions cover this ordering; the 26-test event filter, 19 Radau
   API tests, 65 BE tests and 71 StiffAPI tests passed in Debug.
   The shared accepted-segment scanner now copies event IDs and event states
   only after a crossing is localized; steps with no crossings do not allocate
   per-event ID strings. The event evaluator/monitor remains absent from routes
   without an explicitly configured event set.
   - [x] Define endpoint/re-arming semantics: a root reached at an accepted
   segment endpoint is reported once; departure from that zero on the next
   accepted step does not retrigger it; a later directed recrossing is eligible
   again. An exact zero at the integration start is not itself a crossing and
   is not reported. The shared monitor regression exercises all four cases.
   - [x] Define cancellation precedence at the post-accepted-step checkpoint:
   cancellation wins when observed before event scanning; report the accepted
   endpoint as diagnostic state and do not publish an event from that step.
   Radau, Backward Euler and BDF poll here. A deterministic shared StiffAPI
   regression covers all three routes with a terminal root inside the
   just-accepted step; native LSODE2 retains its own accepted-step cancellation
   boundary.
   Stop at
   the localized state, trim samples/dense output past it. Nonterminal hits do
   not restart the integrator. Define a typed result when the occurrence budget
   is exhausted; never silently lose a terminal event.
6. [x] **Separate capability: hard bounds.** Optional component lower/upper
   limits are supported in BDF, Radau, Backward Euler and LSODE2. Initial
   states are preflight-validated; native callbacks, predictor/Newton/stage and
   perturbed FD states are guarded by the selected route. Bounds reject rather
   than clip/project, and failures stay typed. The additive
   `prepare_with_state_bounds` API and Python `prepare(lower_bounds,
   upper_bounds)` are covered by all-route facade tests. Exhaustive invalid-
   callback-count, restart transaction and performance acceptance remain in
   item 9. All-`None` vectors normalize to disabled bounds. A cross-route
   Detailed regression verifies identical final values and RHS/Jacobian
   callback counts against the no-bounds path for BDF, BE, Radau and LSODE2;
   this confirms the no-extra-check path does not add callback work. Recovery
   by changing steps or FD stencils is not part of this work.
7. [ ] **Report and cost contract.** Distinguish interval completion, terminal
   event, invalid request, pre-start/in-flight cancellation and native failure.
   Record event ID, time and state under the same solve_id; an accepted terminal
   segment is a solution, a failure prefix is not. Nonfinite g, evaluator
   failure, localization failure and unsupported capability are typed, never
   inferred from text. Requested event results are functional output even
   with telemetry Off. Keep optional Detailed tracing bounded with dropped
   counts, independent of text logging and occurrence limits. With events/
   bounds disabled: no extra callback evaluations, history or per-step copies.
   - [x] A separate opt-in `try_solve_with_events_report` now nests the existing
   attempt report and copies the bounded event occurrence list, associating
   both with the same `solve_id` without changing the existing report struct.
   StiffAPI tests cover Radau/BE reports and LSODE2 typed event failure while
   preserving occurrences from earlier accepted steps. Broader all-route
   partial-event and cancellation lifecycle coverage remains.
   - [x] Add an event-aware interval-rebind report; its occurrence copy and
   nested attempt report share the same fresh `solve_id`.
8. [ ] **Common acceptance suite on supported routes and typed rejects elsewhere.** Force a step spanning
   the rising terminal root of y'=1, y(0)=0 at y=0.4; check time/state,
   terminal reason, ID and truncated output. Also test a curved solution
   against an analytic reference, falling/either, endpoint/repeated zeros,
   simultaneous and nonterminal events, invalid/nonfinite/failed evaluators,
   exhausted localization budget, supported reverse routes and explicit rejects.
   Run y'=(p1,p2) from (0,0) with (1,2), stop at (0.4,0.8), restart there
   with (0,2) to (0.4,2) at tf=1, with no immediate retrigger and distinct
   solve_ids. Verify preparation/cache counters or artifact identity prove
   reuse for Lambdify and applicable AOT routes. BDF, Radau, Backward Euler and
   native LSODE2 now have route-specific event localization; nonstiff and
   LSODE2 bridge/probe requests remain typed rejects.
9. [ ] **Adversarial lifecycle gates.** Instrument RHS and Jacobian separately
   to prove zero out-of-bounds invocations (including FD), or typed capability
   rejection before either runs. After success, test invalid bindings, a
   pre-cancelled rebind, deterministic cancellation after accepted work, and
   native/event failure with changed bindings. Verify retained result AND
   bindings, correct diagnostic ID/prefix, then solve again using original
   bindings. Compare disabled-path numerical results/work counts, run native
   Debug regressions, Release matrix and overhead comparison before rollout.
10. [ ] **Delivery.** Publish a route/linear-layout/frontend/callback-source
    capability table distinguishing localized events, hard bounds and atomic
    rebind (including LSODE2 execution modes). Add RU/EN native and Python
    guides + runnable event -> rebind -> fresh segment examples, direct and
    facade binding tests. This is time segmentation, not parameter continuation.

### Current implementation audit

- [x] IVP task parser and JSON schema/runtime accept hard state bounds and a
  single localized event on BDF, Radau, Backward Euler and native LSODE2; unsupported
  routes reject the request with typed errors. Legacy parameter-loop APIs
  retain their route-specific restrictions; `StiffSegmentSession` explicitly
  supports replacement parameter vectors between bounded/event-monitored
  segments.
- [x] Task result envelopes preserve bounded event IDs, times, terminal flags
  and event states. At most 64 occurrences and 4096 state scalars are inlined;
  omitted payload is indicated explicitly. A terminal event is a successful
  task stop (`solver_status=stopped_by_event`), not numerical nonconvergence.
- [x] Off-path audit: absent event monitor returns before event scanning or
  event-state copies; absent bounds use `Option` branches without bound-vector
  clones in solver loops; cancellation performs only the existing optional
  token check at safe points. Event-only storage is allocated during explicit
  event setup, not on ordinary solves. BE's bounds copy is setup-time for the
  finite-difference closure, not per step.
- [x] The common transactional segment contract is accepted and implemented;
  no architectural decision remains open. BDF terminal-root behavior and the
  Python opt-in session API are covered. Existing solve semantics remain
  unchanged, and successful native output buffers move into committed storage
  rather than being cloned for rollback.

## Solve-Attempt Observability

- [x] Add an attempt-scoped `solve_id` and opt-in diagnostic reports for
  direct solve/rebind/initial-state calls and parameter-loop points. Each
  report keeps typed outcome/error and telemetry associated with its ID, with
  native telemetry scope exposed explicitly.
  Ordinary `try_solve()` remains unchanged and does not allocate a report.
- [x] Ensure failed retries and pre-solve validation errors do not expose the
  preceding successful attempt's trajectory or telemetry as current data.
- [x] Return partial accepted output in `StiffDiagnosticTrajectory`, a distinct
  diagnostic-only type, and preserve typed failure chains.
- [x] Extend Radau to retain the last committed state, accepted/rejected counts
  and telemetry on ordinary in-loop failures; the snapshot is copied once on
  failure, not on each step.
- [x] Record first cancellation-request time in `CancellationToken` and report
  whether cancellation was observed or completion preceded the request.
- [x] Add a backward-compatible `callback_failure_diagnostic()` accessor that
  classifies callback errors from existing typed native variants and preserves
  known AtomView element indices. It never parses display strings or copies a
  trial state.
- [ ] Deferred/rejected for the current error/report contract: preserve
  callback evaluation time and trial-state provenance through all four runtime
  adapters. Current native errors do not retain these values, so they cannot
  be exposed honestly by a StiffAPI-only adapter. Do not add fields to existing
  public native error variants or substitute the last accepted state. A future
  implementation requires an explicit opt-in diagnostic side channel captured
  at each callback failure boundary. Radau now preserves its typed
  callback stage through a backward-compatible public `RadauError::stage()`
  accessor. Audit: AtomView backend errors
  retain evaluation stage and entry index, but no time/state; BDF step errors
  reduce several callback failures to unit variants; BE retains typed stage or
  shape/non-finite classification but no time/state; Radau preserves residual /
  Jacobian / other stage without time/state; LSODE2 native-step failures may be flattened to `String`,
  while its generated AtomView errors preserve stage/index. Exact trial
  provenance therefore cannot be reconstructed centrally. Domain
  classification is likewise omitted unless a typed evaluator category exists.
- [x] Add an opt-in report wrapper that computes LSODE2 per-call deltas for
  symbolic residual/Jacobian counts and timings plus core native solve/step,
  callback and linear-solve counters. Preserve the full native snapshot and
  identify whether the delta includes preparation.
- [x] Preserve full LSODE2 native statistics immediately before and after an
  explicit delta-report call, alongside convenience deltas for core counters.
  This exposes every controller/event counter without duplicating a large,
  drift-prone delta schema. Consumers can derive any field delta from the
  bracket snapshots. Radau's preparation-inclusive scope remains explicitly
  labelled.
- [x] Audit the four native telemetry surfaces: they currently retain typed
  counters/snapshots, not per-step event histories. There is no new event buffer
  to bound and no dropped-event counter to report; revisit if event history is
  introduced. Preserve `Off` as no-history.
- [x] Add a cross-route report regression for cancellation before start on all
  four families, asserting fresh attempt ID, native telemetry association and
  diagnostic-only initial state.
- [x] Add deterministic in-flight cancellation through the report API for all
  four routes. A test-only Nth-poll trigger cancels at native safe checkpoints;
  it is compiled only under `cfg(test)` and uses no timed race.
- [x] Document cancellation checkpoints' observable outcomes and the attempt
  reporting API in RU/EN StiffAPI guides.
- [x] Add regressions for success followed by failed retry, per-loop attempt
  IDs, failed-Radau snapshots, all-family pre-start cancellation and
  completion-before-later-request classification. A cross-route successful
  solve followed by invalid initial-state retry also verifies fresh IDs and no
  stale telemetry/trajectory.
- [x] Test callback-diagnostic mapping from typed BDF/BE/LSODE2 errors,
  including an AtomView Jacobian entry index, and verify opaque LSODE2 native
  error text is not classified.
- [ ] Include these reports in worker/serialized result envelopes and Python
  bindings if/when those clients need attempt correlation.

## Fresh Initial-State Solve Shortcut (2026-11-07)

- [x] Add `try_solve_with_initial_state(y0)` for a fresh solve on the
  configured interval and retain `try_solve_with_initial_state_in_interval`
  for an explicit interval change. Both preserve parameter binding and
  prepared callbacks while resetting native IVP history; neither is
  continuation.
- [x] Preserve solver-specific typed restart failures through
  `StiffSolveError::Restart` and expose matching same-interval and explicit-
  interval shortcuts in Python.
- [x] Add all-family parity coverage, Python contract coverage, RU/EN guide
  documentation and runnable Rust/Python examples.

## Programmatic and Hybrid Solver-Settings Entry Points

- [x] Make StiffAPI a self-contained public import boundary for the four stiff
  families (BDF, Radau, Backward Euler and LSODE2): re-export the native
  family-specific config/options and required problem/callback types through
  `StiffAPI::{bdf,radau,backward_euler,lsode2}`. Re-export rather than clone
  native configuration types; keep `StiffPreset` for common policy axes.
- [x] Provide a public route to pair a caller-built numerical problem with
  StiffAPI settings, then use the same validation, capability checks,
  preparation, numerical dispatch, typed errors and telemetry access as the
  ordinary programmatic route. Keep solver-specific controls native and make
  standalone BDF distinct from LSODE2's internal BDF controller.
- [x] Add a separate hybrid IVP settings adapter in `command_interpreter`.
  KiThe owns reading domain/physical data and building equations, RHS,
  variables and initial state. The RST adapter reads only solver selection
  and options from the same document, returns typed StiffAPI-compatible
  settings, and never parses or mutates domain sections. The caller then sends
  its numerical problem and those settings to StiffAPI.
- [x] Keep the existing full-text `task_parser_ivp` workflow intact: it still
  parses equations and initial conditions as well as solver settings. Hybrid
  settings parsing is a separate entry point, not a replacement or migration
  of that workflow.
- [x] Add solver-fragment serialization that extracts only the recognized
  solver section. It returns a fragment without mutating the caller's document;
  the host application remains responsible for preserving/merging its own
  domain-specific sections. Reject ambiguous duplicate common/family-specific
  policy fields rather than silently discarding a setting.
- [x] Debug-check identical scalar-decay IVPs through programmatic StiffAPI
  presets and the hybrid document adapter for BDF, Radau, Backward Euler and
  LSODE2. Compare trajectories and family-relevant discrete telemetry/counters;
  cover BDF max-step/tolerance/first-step/step-budget forwarding, Radau Newton
  iteration limits, BE fixed-step/Newton controls, and LSODE2 controller
  forwarding. Tests: `hybrid_settings_match_programmatic_stiff_routes_for_all_families`
  and `hybrid_family_overrides_are_retained_as_typed_settings` in
  `task_parser_ivp_tests.rs` (2026-10-29).
- [x] Debug-check all four telemetry modes crossed with all five logging levels
  for every stiff family, comparing hybrid and programmatic effective config.
  Test: `hybrid_all_stiff_families_forward_telemetry_and_logging_matrix` in
  `task_parser_ivp_tests.rs` (2026-10-29).
- [x] Verify typed hybrid parse errors, unsupported capability, native BDF
  preparation failure, solver/request family mismatch, duplicate LSODE2/common
  policy rejection, and the distinction between standalone BDF and the
  LSODE2-internal BDF controller. Tests include
  `hybrid_prepare_preserves_typed_parse_native_and_solver_mismatch_errors`.
- [x] Fix the existing LSODE2 task-settings mapping where `Timings` selected
  Detailed native telemetry. The full cross-family parity matrix remains part
  of the open gate below.
- [x] Add native Radau logging with the shared `SolverLogLevel`, default Off,
  independent of telemetry; forward it through StiffPreset, full-text/hybrid
  settings, and emit scoped solve lifecycle messages.
- [x] Add a public-consumer compile test importing solver types only from
  StiffAPI family modules.
- [x] Document Programmatic, Hybrid and Full-text workflows in RU/EN and
  explain the ownership boundary between KiThe and RST in
  `STIFF_API_GUIDE_{RU,EN}.md`.
- [x] Finish the Debug hybrid contract matrix for the exposed family-specific
  settings, telemetry/logging cross-product, duplicate policy, typed failure
  paths and identical-problem result/counter parity. Compiler-backed AOT build
  and artifact-lifecycle tests remain in their existing backend-specific gates;
  this matrix does not compile external toolchains or replace those tests.

## Independent IVP Parameter Loop

- [x] Add one facade loop over BDF, Radau, Backward Euler and LSODE2, dispatching
  to each solver's native loop and retaining the route-specific trajectory,
  telemetry and typed error for each parameter point.
- [x] Keep one fixed `y0` and configured interval for all points. Do not infer
  or reuse prior solutions; this operation is a parameter sweep, not
  continuation.
- [x] Test each facade route against its direct solver loop for values,
  failures, trajectory shape and native telemetry. Add RU/EN guide coverage and
  one Rust example demonstrating solver selection over parameter vectors.
- [x] Add direct-native parity for BDF, Radau, Backward Euler and LSODE2:
  compare successful trajectories and route-specific discrete telemetry, and
  verify each facade retains its typed failure and continues to the next point.
  Debug test: `stiff_parameter_loop_matches_all_native_routes`.
- [x] Run the all-route native parity test in Debug and Release; both passed
  on Windows on 2026-10-28.
- [x] Expose the facade loop in Python with NumPy results and per-point typed
  failure context; test all four routes and add RU/EN guide notes plus a
  runnable Python example.
- [x] Add Debug-correctness-gated combustion parameter-loop scenarios for
  StiffAPI BDF, Radau and LSODE2:
  use the established three-state combustion-like kinetics fixture, sweep ten
  fixed parameter vectors with identical initial conditions and interval, and
  verify every returned trajectory for positivity, conservation, finite values
  and completion at the configured bound. Keep this independent-loop contract
  distinct from continuation. A 128-state shared nonlinear diffusion-chain
  workload is also implemented for BDF. HIRES remains a possible later
  complementary workload, not a blocker for this stress-gate slice.
- [x] Register separate `stiff-api-parameter-loop` performance gates and a
  focused Release matrix. Telemetry-Off full-loop timing is gated; Detailed
  diagnostics run separately. Windows baseline record/compare remains after
  the focused Release matrix on the intended clean revision.

Planning record: 2026-10-26. The first implementation slice is now registered
as `crate::numerical::StiffAPI`: typed composable presets and direct
preparation delegates for Radau, Backward Euler, BDF and the initial LSODE2
adapter. The checklist tracks the
remaining full-fidelity facade work; implemented items are recorded in the
implementation status section below.

## Implementation Status

- [x] Register a public StiffAPI module without removing direct solver APIs.
- [x] Add typed common frontend/layout/telemetry/logging/execution requests.
- [x] Add composable named frontend/layout/callback profiles plus explicit
  Lambdify and TCC/GCC/Zig/Rust AOT lifecycle profiles, including a
  dimension-validated `solve_1d` ExprLegacy+Dense profile that leaves numerical
  controls at native defaults, and a discoverable built-in catalog plus
  per-composition field/tool/applicability descriptions.
- [x] Add a typed callback-scheduling preset axis for Radau and the supported
  BDF/LSODE2 Lambdify callback routes; reject it on Backward Euler and on
  execution routes without a matching native control.
- [x] Reject preset composition that configures an axis twice.
- [x] Add Radau and Backward Euler preparation delegates, preserving native
  errors as typed sources.
- [x] Add the BDF request/dispatch variant and use its fallible native symbolic
  preparation; preserve its Dense-only contract and native result lifecycle.
- [x] Add the first production LSODE2 request/dispatch adapter while retaining
  the complete native `Lsode2ProblemConfig`; forward common frontend, layout,
  Lambdify/AOT, callback scheduling, telemetry and logging policies where
  mappings are exact, and retain LSODE2's typed errors and native lifecycle.
- [x] Keep LSODE2 controller selection and Native/Bridge execution as distinct
  solver-owned axes; reject the experimental `PreparedAtom` route at the
  production StiffAPI boundary.
- [x] Use an explicit public `Lsode2LinearSystemStructure::BandedAuto` state;
  keep `Banded { kl, ku }` as a literal width (including a valid diagonal
  `0,0` band), reject auto-inference at the StiffAPI boundary for numerical
  callbacks, and reject conflicts with a forced native linear solver.
- [x] Reject BE Sparse/Banded requests instead of silently mapping them to
  Dense, and reject forced Lambdify because its native API currently allows
  resolver-selected AOT during preparation.
- [x] Distinguish `BandedAuto` from caller-declared `Banded { lower, upper }`.
- [x] Bring Radau and BVP_sci symbolic layouts to the repository-wide policy:
  infer a conservative width by default and validate optional explicit hints.
  BVP_sci numerical callbacks correctly reject auto-inference without
  symbolic structure.
- [x] Compile, format and run focused StiffAPI tests for configuration
  forwarding, preset conflicts, explicit unsupported requests, typed native
  error sources, AOT toolchain forwarding and both initial delegates.
- [x] Contract-test the ExprLegacy/AtomViewNative selector forwarding through
  all four adapters and verify every preset catalog entry against its actual
  constructor description, including AOT compiler reset/build-profile fields.
- [x] Add a non-allocating common query for the effective Off/Counters/Timings/
  Detailed mode while leaving each solver's full native report available from
  the typed solver accessor.
- [x] Add a consumer-facing typed telemetry snapshot: BDF/BE/LSODE2 preserve
  their native statistics and symbolic lifecycle snapshots in distinct enum
  variants; Radau telemetry is adapted from its owning `RadauSolution`. Do not
  flatten solver-specific counters or nested timing scopes.
- [x] Add typed solver/stage context to facade preparation errors and verify
  native BDF cause chains plus BDF/BE/Radau/LSODE2 error categories. Dispatched
  solve errors retain native types through `StiffSolveError`; postprocessing
  failures retain their typed facade wrapper and native source.
- [x] Preserve `Lsode2Error::GeneratedBackend` through `Error::source()`;
  contract-test both the StiffAPI-to-LSODE2 wrapper and the LSODE2-to-symbolic
  backend source chain.
- [x] Move the growing StiffAPI unit-test module to `tests.rs`, keeping the
  public facade implementation separate and the test module able to exercise
  private adapter mappings.
- [x] Confirm that prepared facade variants retain direct native access to
  result, telemetry and solver-owned postprocessing APIs; no synthetic common
  trajectory is created where result ownership differs (notably Radau).
- [x] Add a borrowed row-oriented trajectory view for BDF/BE/LSODE2, with an
  explicit owned-dataset conversion and plan execution. Preserve solver-specific
  initial/partial-result semantics and reject unsolved placeholders.
- [x] Add the Radau dense-output adapter from `RadauSolution` plus explicit
  sample times; preserve native sampling errors and require Dense output to
  have been requested at preparation.
- [x] Add a route-aware request/dispatch enum that carries `RadauProblem` plus
  `RadauConfig`, Radau run values, `BdfSolverOptions`, or native
  `BeSolverOptions` without flattening their distinct model semantics.
- [x] Add `PreparedStiffSolver::try_solve()` so application code can execute
  the configured family without a solver-specific dispatch match. Preserve
  solver-native result ownership and typed failures; keep the prepared value
  available after failure for native inspection/recovery.
- [x] Add typed `PreparedStiffSolver::try_restart_with_initial_state()`
  dispatch for all four solver families. Preserve per-solver restart behavior,
  validate the shared interval/state invariants, and retain Radau's prepared
  parameters while replacing its segment initial state.
- [x] Add focused direct-native parity tests for solve, result state and
  discrete telemetry through the unified solve method for BDF, Radau, BE and
  LSODE2, plus a typed Radau parameter-shape failure/source-chain check.
- [ ] Complete solver-by-solver failure/restart parity after dispatched solve:
  prove partial results remain accessible where native APIs retain them and
  that restart/time-segment operations still delegate to native semantics. Radau's
  failure does not promise a partial `RadauSolution` because its native API
  returns that value only on success.
- [x] Complete the four-solver defaults, lifecycle/error ownership, telemetry
  payload/scope semantics, logging availability and postprocessing boundaries
  in [CONTRACT_AUDIT.md](CONTRACT_AUDIT.md). The facade preserves each native
  solver object and does not flatten its result/error/lifecycle API.
- [x] Check the StiffAPI route constraints against adapter validation and
  contract tests. The capability ledger records unsupported combinations;
  independent axes are not advertised as a valid Cartesian product.

## Purpose And Non-Negotiable Boundaries

StiffAPI is a thin Rust facade over existing production stiff solver APIs.
A physical application, such as a combustion calculator, should supply its
model and solution configuration without implementing its own solver enum,
dispatch match and option-forwarding layer. That adaptation belongs here.

- Preserve the full supported production API, not merely the intersection
  shared by every solver. Solver-specific features remain first-class.
- Delegate numerical work, symbolic preparation, AOT, scheduling, workspace
  ownership and postprocessing to existing implementations.
- Do not implement another integrator, Jacobian engine, controller, error
  estimator, interpolation scheme, logger or postprocessing framework.
- Preserve both ExprLegacy and AtomViewNative as independent frontends.
- Support native telemetry and logging wherever the underlying solver does;
  do not invent instrumentation for solvers/routes that do not provide it.
- Preserve rich native error types, categories and causal chains.
- Keep existing direct solver APIs available and behaviorally unchanged.
- Do not route StiffAPI through the deliberately narrower ODE_api2 facade.
- Do not expose experimental, abandoned or deprecated routes just because
  their Rust symbols are public. Record their exclusion explicitly.
- Never silently ignore a setting, densify a structured Jacobian, replace an
  explicitly requested route, or redefine a native numerical tolerance.

Reference: [RST architectural guideline](../../RST_ARCHITECTURAL_GUIDELINE.md).
TODO contains decisions and work status. Numerical tables and interpretation
belong in future story documents and `test_reports/`, not in this file.

## 1. Native Surface And Scope Audit

- [ ] Inventory the production entry points of BDF, Radau, Backward Euler and
  LSODE2. Audit constructors, public option types, builders, setters, callback
  hooks, execution methods, result methods and postprocessing entry points.
- [ ] Check whether other stiff solver families qualify for the public scope.
  Record their production status and inclusion decision; do not treat the
  initial four families as proof that every stiff solver is already covered.
- [ ] Build a route-by-route contract ledger with: native symbol, meaning,
  default, valid combinations, facade entry point, validation rule, native
  error mapping, parity test and documentation reference.
- [ ] Classify each capability as implemented, missing, unavailable natively,
  or excluded because it is experimental/legacy. A missing production
  capability is a debt, not something closed by labeling it unsupported.
- [ ] Include lifecycle, telemetry, logging and postprocessing in the ledger;
  an option-only audit is insufficient.
- [ ] Identify reusable native/shared configuration and result types before
  creating facade types. Any proposed core refactor must have a separate
  justification; do not reshape numerical internals merely to fit the facade.

Initial source anchors, subject to the audit:

- [BDF](../BDF/BDF_api.rs): BdfSolverOptions, typed execution, parameter and
  restart methods, native callback/backend hooks, result borrowing and export.
- [BE](../BE/mod.rs): BeSolverOptions, fallible lifecycle methods, fixed-step
  and heuristic-step behavior, continuation, result access and plotting.
- [Radau](../Radau/api.rs): RadauProblem, RadauConfig, symbolic/native solvers,
  fresh value-bound solves, RadauSolution and sampling methods.
- [LSODE2 config](../LSODE2/config.rs) and [solver](../LSODE2/solver.rs):
  controller family, native/bridge execution, structures/backends, callback
  sources, stop conditions, telemetry and declarative postprocessing.

## 2. Configuration And Ownership Contract

- [ ] Separate model definition, run inputs, solver configuration and prepared
  solver ownership. Keep ordered variables/parameters explicit, including
  initial state, time interval and parameter values for each run.
- [ ] Design typed solver selection with solver-specific option variants.
  Avoid string-keyed option bags and a giant flat struct of unrelated Options.
- [ ] Give each setting exactly one authoritative value. If convenience
  presets/overrides are provided, define precedence and reject conflicting
  specifications rather than silently accepting the last value.
- [ ] Reuse existing native types where practical. Where adapters are needed,
  centralize and test the mapping instead of duplicating configuration logic
  across constructors, setters and execution paths.
- [ ] Preserve native defaults unless a facade default is deliberately stated.
  Record every such difference. Facade logging and telemetry default to Off
  under the architectural guideline; audit native defaults rather than
  assuming all current constructors already comply.
- [ ] Provide inspectable resolved configuration and execution provenance:
  requested/effective frontend, layout, backend, execution policy and AOT
  lifecycle. Use existing native provenance where available.
- [ ] Define a capability query and combination validator backed by the same
  adapter rules. Independent axis lists are not a valid-combination matrix.
- [ ] Validate configurations before expensive preparation or filesystem side
  effects where possible; delegate authoritative native checks without
  duplicating numerical validation algorithms.

### Named Presets And Explicit Overrides

The facade should offer a rich, discoverable set of small-job and execution
profiles so application code can choose a numerical policy without spelling
out every low-level field. A preset is a typed configuration recipe, not a
new solve algorithm and not a universal promise of cross-solver support.

- [x] Define named, composable presets for common facade axes: ExprLegacy or
  AtomViewNative frontend, Dense/Sparse/Banded layout, Lambdify or AOT
  execution, and Sequential/Parallel/Auto policy where the selected solver
  actually supports each choice. Solver adapters reject unsupported routes.
- [x] Include a scalar one-state profile (`solve_1d`): request
  ExprLegacy plus Dense and leave all solver-specific tolerances, step policy,
  order, retry limits and controller settings at native defaults. Validate
  both equation and initial-state dimensions before preparation; one state
  does not imply a nonstiff problem or select a solver family.
- [x] Include AOT/toolchain profiles analogous to `solve_tcc` and, where
  supported, GCC/Zig variants. Each profile must explicitly name every field
  it changes, including required execution mode, compiler/toolchain, build
  profile/optimization level and artifact/cache lifecycle as applicable.
  Never silently fall back to Lambdify or another compiler when a requested
  tool or artifact is missing.
- [x] Add named profiles for recurring, explainable workflows such
  as quick symbolic prototyping, sparse large systems, banded chains, repeated
  AOT solves or measured parallel workloads. Prefer composing a small axis
  preset with a toolchain preset over a combinatorial list of near-duplicates.
- [x] Settle Rust naming and distinguish applying configuration from solving:
  use `solve_1d` for the checked one-state profile, `aot_tcc`/`aot_gcc`/
  `aot_zig`/`aot_rust` for AOT profiles, and keep profile application separate
  from native solver execution.
- [x] Define exact composition and precedence. A preset changes only its
  declared fields; unspecified values remain native defaults. Explicit caller
  overrides must have one deterministic precedence, appear in resolved
  configuration, and never be silently overwritten by a later preset.
- [x] Reject incompatible compositions before native preparation with the
  normal typed unsupported/configuration error. Preset applicability must be
  solver-aware; do not claim that a union of capability axes is a valid
  Cartesian product.
- [x] Keep common execution presets separate from solver-specific numerical
  tuning. If named bundles for BDF order, BE step/tolerance, Radau retry or
  LSODE2 method/controller are later needed, define them as explicit typed
  solver-specific profiles with their own documentation and parity tests.
- [x] Expose a preset catalog/description that reports changed facade axes,
  solver applicability constraints, state-dimension requirements and tool
  requirements. Request-level validation remains authoritative for conditions
  that depend on a model's native callback source.

## 3. Faithful Option Forwarding

- [ ] Forward ExprLegacy/AtomViewNative preparation through the corresponding
  production routes, with no Expr differentiation hidden behind an Atom label.
- [ ] Forward Dense/Sparse/Banded layout and applicable factorization policies,
  structural patterns, bandwidth metadata and supplied Jacobians. Do not
  promise every layout for every solver or materialize dense intermediates.
- [ ] Preserve supported symbolic, analytic-callback and numerical-Jacobian
  sources, including their ownership and validation contracts.
- [ ] Forward Lambdify/AOT selection, supported codegen backends/toolchains
  (including TCC/GCC/Zig where available), compiler options, optimization
  levels, artifact locations/resolvers and cache policies.
- [ ] Preserve build-if-missing, rebuild and require-prebuilt semantics,
  missing-tool/artifact failures and explicitly allowed fallback. Compiler
  names alone must not stand in for the complete AOT configuration.
- [ ] Preserve distinct preparation, Lambdify callback and AOT chunk scheduling
  policies, worker settings and Auto decisions where natively available.
- [ ] Forward step/order/retry/budget/stop-condition controls without adding
  facade-level loops that change solver behavior or counter definitions.
- [ ] Keep BE nonlinear tolerance and iteration limits distinct from adaptive
  integration rtol/atol. Expose its fixed step and documented native heuristic
  explicitly, never as an adaptive error-controlled scheme.
- [ ] Keep LSODE2 Auto/Adams/BDF controller choice distinct from Native/Bridge
  execution. Validate actual combinations; neither axis implies the other.
- [ ] Audit configuration hooks outside native option structs. Any typed native
  access escape hatch is supplementary, not a substitute for planned facade
  coverage or an excuse to push dispatch back into physical applications.

## 4. Thin Execution And Lifecycle

- [x] Own the chosen native solver and delegate solve through
  `PreparedStiffSolver::try_solve()`, without application-side solver dispatch.
  Select the solver at the operation boundary, not inside callbacks or solver
  iterations. Preparation remains a separate explicit operation.
- [ ] Preserve native prepared resources and parameter binding; never rebuild
  symbolic expressions, callbacks or AOT artifacts on every facade call.
- [x] Audit parameter binding versus continuation semantics. Request
  construction supplies initial values; `PreparedStiffSolver` exposes fresh-run
  shortcuts separately from BDF's time-segment parameter switch and from
  solution-seeded parameter continuation.
- [x] Add typed fresh-run shortcuts for all four families: one keeps the
  configured interval and accepts `(y0, values)`; the other accepts
  `(t0, y0, t_bound, values)`. Both preserve native error types and reuse the
  prepared symbolic/AOT route.
- [x] Contract-test repeated fresh runs with changed parameter values and
  initial states across BDF, Radau, BE and LSODE2, including both interval
  forms and numerical results against the analytic solution.
- [ ] Extend lifecycle tests for invalid/empty/mismatched parameter vectors,
  failures during rebind/reset/solve, partial native state after failure, and
  telemetry/cache evidence that symbolic preparation and AOT artifacts are
  not rebuilt.
- [ ] Decide separately whether to expose a value-only `set_parameter_values`
  operation through the facade; it is not required by the fresh-run shortcuts.
- [x] Define fresh solve, parameter rebinding and restart separately. Fresh
  solve shortcuts now make the reset-and-run semantics explicit; BDF's
  time-segment parameter switch retains its distinct name and behavior.
- [x] Keep solution-seeded parameter continuation out of the IVP parameter-loop
  API for now. IVP loops intentionally restart each point from the same caller
  `y0`; BDF time-segment continuation remains a distinct native operation.
- [ ] Define which changes invalidate preparation and which reuse it. Forward
  native invalidation rules; do not build a second cache with different keys.
- [ ] Treat changing solver family as construction of a different solver.
  Physical state/time may be transferred explicitly; integration history,
  factorization state and multistep order must not be silently transplanted.
- [ ] Preserve native partial results and recovery semantics after failures.
  Specify whether retry/restart/reprepare is required for each operation.
  Initial `StiffSolveError` behavior is implemented and source-preserving; the
  remaining matrix is tracked under this section.
- [ ] Do not add blanket panic interception or a new threaded execution layer.
  Use fallible production APIs; audit unavoidable panic-only operations and
  define their handling explicitly before promising a fallible facade method.

## 5. Results And Postprocessing

Current native surface findings and remaining gaps:

- BDF exposes a borrowed trajectory, CSV export and plotting. StiffAPI can
  build/execute the common postprocessing plan from its borrowed trajectory.
  Native CSV export still returns `Box<dyn Error>`, so its output failure is
  not discriminated as finely as the solver's typed numerical errors.
- Backward Euler exposes its initial/partial trajectory and legacy plotting;
  StiffAPI routes the borrowed trajectory through the shared dataset/plan API.
- Radau returns a `RadauSolution` from `solve(y0)` rather than retaining a
  trajectory on `RadauSolver`. The StiffAPI adapter samples its native dense
  output into a common dataset only at explicit caller-supplied times; the
  caller must request Dense output when preparing Radau.
- LSODE2 already converts its stored trajectory to `PostprocessDataset` and
  executes `PostprocessPlan`, returning typed `PostprocessError`; StiffAPI now
  also exposes a borrowed trajectory view without cloning the retained arrays.

The common borrowed trajectory is not a common solver result/status type.
Owned dataset conversion intentionally copies arrays; callers that only need
inspection should keep the borrowed view. Export/plot/report parity is
intentionally provided by the typed native solver accessors rather than a
second cross-solver output API; see [CONTRACT_AUDIT.md](CONTRACT_AUDIT.md).

- [ ] Provide convenient common result access while retaining complete typed
  native results/statuses. Audit orientation, sample ordering, initial/final
  point inclusion, partial output and FinalOnly/trajectory policies. Initial
  dispatch outcomes preserve RadauSolution/LSODE2 summary while BDF/BE results
  remain borrowed from the prepared solver; full result-shape parity remains.
- [ ] Prefer borrowed views or explicit ownership transfer where supported.
  Do not require cloning whole trajectories merely to inspect final state or
  statistics. Make unavoidable conversions and allocation costs explicit.
- [ ] Expose native dense output/sampling, including reusable output buffers
  where supported. Do not manufacture equivalent interpolation for a solver
  that does not provide it; retain native domain and shape errors.
- [x] Settle the facade postprocessing boundary: common trajectory datasets
  and declarative plans use `Utils::postprocessing`; native export/plot/report
  methods remain available through typed solver accessors where formats,
  optional tools or error types differ. No duplicate cross-solver output layer
  is introduced; see [CONTRACT_AUDIT.md](CONTRACT_AUDIT.md).
- [ ] Preserve labels, variable order, output paths, overwrite rules and typed
  postprocessing errors. File output/plotting remain explicit user actions;
  obtaining a solution must not trigger them implicitly.
- [ ] Keep solve success distinct from a subsequent postprocessing failure;
  retain the numerical result when export or rendering fails.
- [ ] Test result parity, sampling and exported content against direct native
  calls, plus missing results, invalid paths and unavailable external tools.

## 6. Typed Errors Without Information Loss

Current error-surface findings:

| Solver | Preparation payload | Runtime operation contract | Source-chain status |
| --- | --- | --- | --- |
| BDF | `BdfSolveError` with configuration/backend/step/budget variants | Native BDF lifecycle is exposed through the typed accessor; solve status is solver-owned | BDF facade wrapping and backend cause chain are tested |
| Backward Euler | `BeError` separates configuration/backend/generated backend/Newton/underflow/step-limit | Native solve/status and continuation semantics remain on BE | `BeError` exposes backend/Newton sources; StiffAPI wrapper tested |
| Radau | `RadauError` carries stable `RadauErrorKind` and message | fresh `solve`, restart and sampling return `RadauError` | Public Radau error intentionally has no nested source; facade preserves the typed error object and kind |
| LSODE2 | `Lsode2Error` separates unsupported/config/generated-backend/native-step | `solve`, restart, reconfigure, parameter update and probes return `Lsode2Error` | Generated-backend variant now forwards its `IvpBackendError` source; other string-backed variants have no deeper source |

- [x] Preserve native error variants and causal chains for dispatched solves
  in `StiffSolveError`; add facade stage context only to preparation and
  configuration failures. The prepared solver remains available after failure.
- [x] Fix and test the LSODE2 generated-backend source-chain gap.
- [x] Audit operation/error parity at the facade boundary. Prepared variants
  retain the native solver, so runtime statuses, partial results, restart and
  reconfigure errors are not translated or discarded. LSODE2 Native partial
  result/restart and Bridge solve/restart are now direct-vs-facade tested;
  additional solver-specific recovery behavior remains covered by each native
  solver's own contract suite rather than duplicated in StiffAPI.

- [x] Design typed error envelopes distinguishing facade configuration/lifecycle
  failures from native solver, preparation/AOT, output and postprocessing
  failures. Preserve native errors as typed payloads wherever provided.
- [x] Preserve std::error::Error source chains and native discriminants; StiffAPI
  does not parse Debug/Display text or collapse native failures into strings.
- [x] Attach solver/stage context only to facade-owned preparation errors;
  native operation errors retain their native details and type.
- [x] Preserve distinctions among unsupported/configuration, callback,
  convergence/step, generated-backend and postprocessing failures by retaining
  the native error enums and typed postprocessing wrapper.
- [x] Preserve native non-error statuses and partial results. The LSODE2
  Native limit/restart contract is covered through dispatch; see the audit.
- [x] Test representative native variants/source chains and facade-owned
  invalid-selection errors in `tests.rs`.

## 7. Telemetry And Logging Forwarding

- [x] Expose live BDF symbolic callback telemetry through StiffAPI instead of
  the preparation-time snapshot (2026-11-02). Verify Sequential, Auto and forced
  Parallel with Detailed telemetry; keep native BDF solver counters distinct
  from symbolic callback evaluation/dispatch counters. Regression:
  `bdf_lambdify_policy_and_live_callback_telemetry_cover_completed_solve`.

Current telemetry access parity:

| Solver | StiffAPI snapshot | Native data retained | Availability boundary |
| --- | --- | --- | --- |
| BDF | `StiffTelemetrySnapshot::Bdf` | shared `IvpBackendStatistics`, optional live symbolic preparation/callback snapshot | native statistics are cumulative solver-level work; symbolic snapshot reads the shared callback telemetry handle after solve, while the preparation-only accessor remains available |
| Backward Euler | `StiffTelemetrySnapshot::BackwardEuler` | shared IVP statistics, BE/NRE-specific counters/timings, optional symbolic lifecycle snapshot | initial/partial solve lifecycle is native; disabled mode can yield zero/default statistics |
| LSODE2 | `StiffTelemetrySnapshot::Lsode2` | effective shared statistics, LSODE2-native controller/step statistics, symbolic telemetry snapshot | shared view may represent Bridge/BDF or faithful native scopes; `Lsode2TelemetryScope` and native field names remain authoritative |
| Radau | `StiffTelemetrySnapshot::Radau` | complete `RadauTelemetryReport`, including scope metadata and adaptive trace | report is owned by `RadauSolution`; prepared solver alone cannot supply a solve report |

- [x] Contract-test the typed snapshot route for all four solver variants and
  all four configured telemetry modes; separately verify the Radau
  solution-owned report adapter and its typed pre-solve availability error.
- [x] Document native telemetry payload ownership, scopes, cumulative
  semantics, measured-zero versus absent values, and solver-specific
  availability in [CONTRACT_AUDIT.md](CONTRACT_AUDIT.md). Typed snapshots
  retain complete native statistics types rather than a field-copy schema.
- [x] Add direct-vs-facade discrete telemetry parity for BE, Radau and LSODE2
  Bridge as well as the existing BDF/LSODE2 native routes. Compare counters,
  not elapsed timings across separate executions.
- [ ] Confirm logging sink setup/error behavior and native summary-table
  preservation for every supported solver; do not add a facade logger.

- [x] Forward Off/Counters/Timings/Detailed through native configuration only;
  StiffAPI adds no clock reads or telemetry collection of its own.
- [x] Preserve native reports/snapshots, scopes, units and lifecycle attribution
  by carrying native telemetry types without flattening/copying fields.
- [x] Keep telemetry solver-specific: unavailable values remain unavailable,
  measured zeros remain zero, and inclusive scopes are not summed as disjoint.
- [x] Test direct-vs-facade counters for the covered matched routes; timings are
  observations and are not asserted equal across separate runs.
- [ ] Forward logging levels and use the existing log/simplelog infrastructure.
  Enabled logging must have the existing persistent text sink and discoverable
  location, with typed setup/I/O errors rather than silent log loss.
- [ ] Preserve the timestamped, one-file-per-process logger lifecycle and any
  native iteration/final summary tables. Do not install competing loggers,
  duplicate solver messages or convert logs into synthetic telemetry.
- [ ] Test logging/telemetry independently, including Off, enabled levels,
  pre-existing logger setup, file failure and native report access.

## 8. Correctness And Capability Matrices

- [ ] Establish adapter architecture first with Radau and BE, whose differing
  tolerance/output/lifecycle semantics expose false generalizations early;
  then complete BDF and LSODE2. Each adapter remains independently testable.
- [ ] Reuse native tests/examples and matched initial conditions/configurations.
  For each supported route compare direct native execution against StiffAPI:
  effective settings, numerical results, statuses and discrete telemetry.
- [ ] Test defaults and non-default forwarding of every supported field, not
  merely constructor success. Detect dropped setters and accidental fallback.
- [ ] Test every preset against its declared field diff, native defaults for
  all untouched fields, explicit-override precedence, resolved provenance,
  valid solver applicability and typed rejection of invalid compositions.
- [ ] Check AOT presets against missing compiler, build/link failure, missing
  prebuilt artifact and cache/rebuild policies. A requested preset must not
  degrade silently into another execution route.
- [x] Record solver-specific supported/rejected frontend, layout, execution,
  logging and callback constraints in [CONTRACT_AUDIT.md](CONTRACT_AUDIT.md),
  with route rejection/forwarding contracts in `tests.rs`. Do not infer a
  Cartesian product from independent axes.
- [ ] Extend AOT lifecycle/chunking combinations and cross-platform optional
  tool behavior when those routes change; the present audit does not claim a
  Windows/Linux integration matrix.
- [ ] Cover parameters, repeated preparation, warm solve, restart, continuation,
  failure recovery, output policies, postprocessing and telemetry modes.
- [ ] Add independent expected-value/reference checks for representative cases;
  equality with a direct native call alone does not prove mathematical accuracy.
- [ ] Run focused Debug correctness tests during development. Do not require a
  fresh release build for each mapping or validation change.
- [ ] Verify Windows and Linux behavior, including optional compiler/plotting
  tools, paths and typed missing-dependency failures.
- [ ] Run preset contract tests on both Windows and Linux for supported
  toolchains; distinguish platform-unavailable tools from invalid solver
  combinations in errors and capability reports.

## 9. Performance And Four-Stage Stabilization

- [ ] Measure facade overhead against direct calls on the same production
  solver: validation/setup, cold preparation, warm solve, continuation and
  explicit result/postprocessing conversions. Keep telemetry modes matched.
- [ ] Check allocations and retained workspace for repeated fixed-size runs;
  do not substitute logical resize counters for allocator/RSS measurements.
- [ ] Include at least two representative large native workloads and a small
  call-overhead case. Reuse existing benches/story fixtures; do not repeat
  unrelated core algorithm comparisons or introduce noisy tiny perf-gates.
- [ ] Record hypotheses, route/settings metadata, absolute timings, variation
  and counters in Tabled reports under test_reports and curated story documents.
  Establish that the thin wrapper adds no callback-loop work or hidden O(n^2)
  conversion. Do not claim an optimization from noise-level changes.
- [ ] Stage 1: run all relevant release tests, including ignored parity/story
  correctness tests with required NumPy/SciPy environments.
- [ ] Stage 2: compare relevant perf-gates against existing compatible baselines;
  investigate regressions, instability or telemetry incompatibility before
  overwriting any reference.
- [ ] Stage 3: run relevant solver/facade bench and story matrices, inspect
  test_reports, compare historical story evidence and record conclusions.
- [ ] Stage 4: only after acceptance, record and compare approved new baselines
  with --force where warranted, from a fixed source revision and environment.
  Never rebaseline unrelated solvers or overwrite evidence to hide a failure.

## 10. Documentation, Examples And Future Python API

- [x] Add initial Rust RU/EN guides explaining full-fidelity adaptation,
  solver differences,
  native defaults versus explicit facade policy, lifecycle and failure recovery.
  These guides describe current behavior and do not claim complete route/default
  parity coverage. See [RU](STIFF_API_GUIDE_RU.md) and
  [EN](STIFF_API_GUIDE_EN.md).
- [ ] Document the preset catalog in RU/EN: purpose, exact fields changed,
  untouched solver defaults, valid solver routes, external tool requirements,
  override precedence and how to inspect effective configuration.
- [ ] Add thoroughly commented existing-model examples, including a combustion
  calculator selecting the solver by configuration without application-side
  native dispatch. Include AOT, structured layouts and parameter series where
  supported; do not suggest every combination is universally available.
- [ ] Document telemetry/logging and postprocessing end to end, including
  accessing native-specific details without losing the common facade workflow.
- [ ] Link capability/default/error matrices and measured overhead evidence.
  Mark partial implementation honestly; comments must explain semantic choices,
  not merely repeat field names.
- [ ] After Rust stabilization, plan Python bindings as a thin wrapper around
  StiffAPI rather than reimplementing its dispatch/validation logic in Python.
  Follow the Python architectural guideline, NumPy contracts and typed stubs.
  Preserve existing dedicated Python solver classes.

### Python Preset Forwarding (Implemented; Publication Checks Deferred)

- [x] Export the native StiffAPI preset selector/catalog and configuration
  application surface through PyO3. Python must call the Rust preset
  implementation; do not maintain a parallel Python table or re-encode its
  default/override rules in the convenience wrapper.
- [x] Preserve solver-specific native option types or equivalent typed Python
  facades alongside common presets. A profile such as scalar+Expr+Dense must
  not hide BE's step settings, LSODE2's method/execution axes, or the other
  native solver-specific controls.
- [x] Add preset symbols and accepted values to package exports,
  `.pyi`, capability descriptors and API inventory. Invalid combinations
  must surface the established typed Python errors with solver/route context.
- [x] Test Rust-versus-Python resolved configuration parity, profile
  composition, explicit overrides, typed invalid-combination failures,
  missing AOT artifact behavior and unchanged numerical results for equivalent
  direct-wrapper and facade configurations. The Python contract matrix covers
  all four solver families and ExprLegacy/AtomNative.
- [x] Provide Python examples for the small scalar workflow, an explicit
  frontend/layout choice, and AOT/TCC when available. Explain what each preset
  leaves at native defaults and how to inspect the effective route.
- [x] Add prepared lifecycle operations, solver-owned telemetry/status/output,
    typed postprocessing plans, and RU/EN guides with runnable solver-selection,
    continuation and reaction-chain examples.
- [ ] Before 0.1.6, run installed-wheel checks on Windows and Linux and measure
    only Python-boundary overhead for preset construction, validation, dispatch
    and result conversion. Do not repeat native solver/compiler performance
    studies in facade benchmarks.

## Completion Criteria

- [ ] Every approved production capability of each included solver is available
  through the facade, with a tested path; remaining gaps prevent declaring
  that solver's full API coverage complete.
- [ ] Native behavior, lifecycle, errors, observability and postprocessing are
  preserved; any intentional facade policy difference is explicit and tested.
- [ ] Direct native APIs and ODE_api2 still work independently. No numerical
  algorithm or production callback loop was rewritten merely for this facade.
- [ ] Debug matrices, release gates, overhead evidence, guides and examples
  are complete for the declared Windows/Linux scope.

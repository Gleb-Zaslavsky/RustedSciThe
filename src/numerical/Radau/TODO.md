# Radau: New Architecture and Delivery Plan

## Shared IVP Output Sampling Contract (planned)

- [ ] Align standalone Radau's existing `RadauSolution::sample_many` with the
  common IVP sampling specification: uniform-count grid and explicit-time
  grid, common validation and documented ordering/endpoint semantics.
- [ ] Preserve Radau's native collocation dense output; do not route samples
  through a coarser saved trajectory or constrain integration steps to the
  requested output grid.
- [ ] Match the shared early-stop/event contract: only emit requested times
  reached by the solve, retain the exact event endpoint separately, and never
  extrapolate/pad. Keep existing API behavior where possible and add adapters
  rather than silently changing `sample_many` semantics.
- [ ] Add shared-contract tests for backward integration, endpoints, invalid
  grids, event-truncated output and equality of solve work/final state with
  sampling on/off. Verify Python standalone sampling as part of the bindings
  work.

## IVP Events and Transactional Segments (implemented, 2026-12-08)

Follow the [shared contract and acceptance fixtures](../StiffAPI/TODO.md#kithe-ivp-events-hard-bounds-and-transactional-segments-implemented-2026-12-08).
- [x] Add an opt-in shared hard-bounds value type and guard symbolic/native
  Radau residual, analytic-Jacobian, collocation-stage and finite-difference
  probe inputs before user callbacks. Violations are typed and expose component,
  time, value and limits; no clipping or numerical retry is performed. Public
  Radau calls validate the initial state before callbacks. BDF, Backward Euler,
  LSODE2, StiffAPI and Python bounds plumbing are also present; focused bounds,
  event and lifecycle tests pass in Debug.
- [x] Make the interval-taking fresh-solve operation transactional for request
  and solve failures: restore the previous configured interval unless the new
  interval solve succeeds. Regression: `interval_solve_validation_failure_preserves_previous_interval`.
- [x] Add cancellation-aware interval solves, with and without hard bounds;
  an unsuccessful attempt restores the previously configured interval and
  returns the current attempt's typed cancellation/error. Pre-cancel rollback
  is covered by `cancelled_interval_solve_preserves_previous_interval_and_reports_cancelled_attempt`.
  Prepared-event interval variants now share that rollback path, including
  hard bounds; `cancelled_event_interval_segment_restores_interval_and_keeps_attempt_events_empty`
  verifies pre-cancel behavior.
- [x] Localize events on the accepted collocation dense-output
  segment in `new/solver.rs`, even when public output is final-state-only.
  Ordinary `FinalOnly` now skips materializing/cloning an owned segment; its
  workspace polynomial remains available for predictor use. A counted adaptive
  runner regression verifies zero segment-materialization requests for
  `FinalOnly` and one per accepted step for `Dense`. Event-enabled solves still
  use borrowed/reusable workspace interpolation. The symbolic Radau API can
  prepare a monitor once, rebind event parameters, inspect accepted segments,
  stop at a localized terminal root and truncate Dense/Sampled output. Native
  event batches are ordered in integration time; all roots within the event
  time tolerance of the first terminal root are reported, and Radau stops at
  that earliest terminal state even if a later terminal event is also in the
  batch. A regression covers declaration order differing from root order.
  callback-only event entry points are intentionally unsupported; the symbolic
  StiffAPI route reports typed event failures. Initial endpoint handling and
  cancellation-before-event ordering are covered by route tests. Rejected trials
  cannot generate hits; event-only scans do not retain full dense history.
- [x] Candidate interval configuration is restored on event-aware
  validation/solve failure and cancellation; StiffAPI state/parameter fields
  publish only on success. Tests cover success, bad event parameter shape and
  pre-cancel rollback. The solve session continues to share immutable prepared
  callbacks and does not clone trajectory history.
- [x] Use the common `StiffSegmentSession` request/attempt report for Radau.
  Candidate event occurrences and trajectory are committed only after success;
  cancellation/failure diagnostics remain attempt-scoped and cannot be mistaken
  for a published event solution. Cross-route regressions cover fresh solve IDs,
  pre-cancel, in-flight cancel, failed rebind, preserved commit and retry.
- [x] Audit state-bound checks at initial state, collocation/RHS callback,
  finite-difference probe and native callback boundaries. Regression coverage
  includes `symbolic_finite_difference_bound_rejects_probe_before_evaluator`,
  `native_finite_difference_bound_rejects_probe_before_rhs_callback`,
  `native_initial_state_bound_is_checked_before_user_callback` and
  `native_stage_bound_stops_before_rhs_sees_out_of_range_trial_state`; shared
  StiffAPI tests cover transaction/cancellation ordering and segment restart.

## StiffAPI Attempt Diagnostics

- [x] Retain the last committed Radau state, accepted/rejected step counts and
  available telemetry for ordinary typed failures as well as cancellation,
  without exposing a partial trajectory as a solution.
- [x] Correlate opt-in StiffAPI reports with a `solve_id`; a failed retry must not
  expose a prior successful solution or telemetry as the current attempt.
- [x] Add Radau failure snapshot and report-ID regressions while retaining
  existing safe cancellation checkpoints.
- [x] Preserve the native callback/solver stage through public `RadauError::stage()`
  without adding fields to public error variants; StiffAPI can distinguish
  residual and Jacobian callback failures when Radau reports that stage.
- [x] Verify cancellation during an active trial snapshots only the last
  committed Radau state (`native_cancellation_finishes_active_trial_and_snapshots_only_committed_state`).
- [x] Add deterministic in-flight cancellation report regression through the
  common StiffAPI attempt envelope.

## Independent IVP Parameter Loop

- [x] Add `try_solve_parameter_loop(y0, parameter_vectors)` over the prepared
  Radau model. Every call uses the same `y0` and interval; Radau does not carry
  a prior state between solves, so this is a sweep and not continuation.
- [x] Return each detached `RadauSolution`/sampled trajectory and its attached
  telemetry report, or its typed `RadauError`; retain failed points and proceed
  to the next parameter vector.
- [x] Test success/failure/success, parity with independent solves, identical
  initial conditions, route-specific output policy and per-solve telemetry.
  Add RU/EN guide notes and a Rust example.
- [x] Expose the direct Python API with NumPy trajectories, typed per-point
  errors and telemetry; add contract tests, both guide updates and an example.

Decision date: 2026-10-03.
Status: R0 archive and scaffold are in place. The Lambdify and AtomViewNative
callback frontends now share one explicit prepared/session callback boundary,
and the adaptive Radau IIA order-5 kernel is connected through a reusable
session workspace. Backend selection now creates one Dense/Banded/Sparse
workspace variant at session preparation; native compact Banded/CSC Sparse
factor/solve paths are connected to the symbolic Lambdify/AtomView adaptive
route. The shared generated-IVP AOT lifecycle is now connected to the public
route for ExprLegacy and AtomViewNative across Dense, Sparse and Banded.
Debug route coverage is complete. The first complete release corpus and
compact worker/AOT matrices are now archived; remaining work is limited to
portable policy criteria, deeper failure/retention evidence and final
production documentation.
The new `RadauSolver` facade is now the documented/public route. Archived
`Radau_main`/Newton modules are crate-private reference code; production
`ODE_api` and `ODE_api2` no longer construct them. `UniversalODESolver::radau`
and `SolverType::Radau` route through the new production implementation; the
universal facade also accepts native residual callbacks and an optional
analytic Jacobian. A residual-only native route uses the typed forward-
difference fallback. The historical order switch remains intentionally absent.
This plan supersedes the 2026-09-30 incremental repair plan in this file.
BDF development is paused; its residual debts remain in its own TODO.

## 2026-10-05 Native Callback Boundary

- [x] Add a public `RadauNativeSolver` for native residual callbacks with an
  optional analytic dense Jacobian. Keep the analytic adapter separate from
  the finite-difference adapter so their contracts and telemetry remain
  explicit.
- [x] Route `UniversalODESolver::with_native_ode_callbacks` through the new
  production Radau implementation for both `(residual, jacobian)` and
  `(residual, None)` forms. Native callbacks currently require Dense layout;
  symbolic Lambdify/AOT routes retain Dense/Sparse/Banded support.
- [x] Reuse the Radau numerical core workspace for direct callbacks, including
  dimension validation, typed shape/non-finite errors, Jacobian/LU reuse and
  output policy. The direct callback entry point now sizes its workspace
  before the first residual call.
- [x] Expose `NativeCallbacks` in the public execution enum instead of
  misreporting a prepared native model as Lambdify.
- [x] Count finite-difference residual probes separately from solver-level
  Jacobian calls, so a residual-only route cannot hide its `n+1` RHS work
  behind one Jacobian evaluation.
- [ ] Extend native callback adapters to structured Sparse/Banded layouts only
  if a direct callback contract for compact Jacobian output is required; do
  not introduce dense-to-structured conversion implicitly.

## 2026-10-04 Release-Infrastructure Follow-up

- [x] Add a dense AOT reconnect path for a fresh consumer process. A durable
  resolver now reopens the published runtime and registers the process-local
  linked backend instead of assuming that the producer's registry survives a
  process boundary.
- [x] Make dense producer lifecycle telemetry failure-safe: a failed artifact
  registration or runtime publication records a failed link result; an
  in-process linked-runtime reuse records runtime readiness without inventing
  another link attempt or link success.
- [x] Persist the producer's `AotCodegenBackend` in the durable registry
  handoff. `RequirePrebuilt` reconnect now uses that provenance for Dense,
  Sparse and Banded routes; legacy version-1 handoffs remain readable with an
  explicit unknown-backend fallback.
- [x] Add compact table reports for the Radau workload benchmark. The compact
  report separates Lambdify solver rows, AOT solver rows and AOT callback-only
  rows; overlapping preparation, callback, solve and continuation scopes are
  never added together. Report files use the existing profile-aware reporting
  helper.
- [x] Add `scripts/radau_release_matrix.ps1` for sequential overnight runs of
  fast stories, ignored/release stories, worker-count Lambdify compact reports,
  the matched AOT compact report and the process-isolated handoff. The default
  mode is non-fail-fast: each step has its own technical log, failures are
  recorded in `nightly_summary.md`, and the queue continues. `-FailOnAny`
  provides an opt-in nonzero final exit code for CI; `-PlanOnly` validates the
  queue without invoking Cargo.
- [x] Run the new process-isolated parent story in a release environment with
  `tcc`; the final release run reports both ExprLegacy and AtomViewNative
  producer/consumer children exiting successfully. The debug child smoke is
  not used as the release evidence.
- [x] Implement AOT explicit-Jacobian support. ExprLegacy and AtomViewNative
  now carry the caller's row-major Jacobian through Dense, Sparse and compact
  Banded codegen. AtomView lowers explicit entries directly to Atom evaluators;
  no residual re-differentiation or Expr round-trip is used. The Jacobian
  payload participates in the generated artifact identity, preventing cache
  reuse across different explicit Jacobians.
- [ ] Add explicit cache-state fields to the public lifecycle report if the
  existing resolution hit/miss counters are insufficient to distinguish
  durable artifact hit, process-local runtime reuse, dynamic reconnect and
  publication. Keep `link_ms` limited to actual load/link work.
- [x] Add ignored diagnostic stories for the previously missing policy and
  continuation axes: Lambdify/AOT full-solve policy parity with callback versus
  solve attribution, AOT fresh-versus-prepared series at `1/4/16` targets,
  64-target AOT artifact/build retention, and public telemetry scope/
  applicability semantics. These stories report compact Tabled rows and do
  not impose portable timing thresholds.
- [~] Use the new diagnostic stories to collect evidence before adding gates.
  They establish dispatch decisions, numerical parity, no-rebuild continuation
  behavior and counter/scope semantics; a portable Parallel/Auto crossover
  still requires controlled release measurements on the target host.

Latest debug-only regression note (2026-10-04): an asymmetric compact Banded
assembly bug was found and fixed. The solver used `lower` for the upper-side
row bound and `upper` for the lower-side bound, which rejected valid
`lower=2, upper=1` layouts with `InvalidBandedSlot`. The direct backend gate
and both symbolic frontend diffusion parity routes now cover this case. No
release timing claim is attached to the fix.

Companions: [LSODE2](../LSODE2/TODO.md), [BE](../BE/TODO.md),
[BDF](../BDF/TODO.md).

## 2026-10-04 Release Corpus Audit

This section records the current interpretation of the Radau release corpus.
It deliberately separates implementation status, release evidence and
performance hypotheses. A passing debug child smoke test is not release
evidence for a process boundary.

- [x] **P0 - close process-isolated AOT handoff in release.** The final
  release corpus passes the producer/consumer handoff for both frontends. The
  durable registry handoff is version 2 and carries producer backend
  provenance; version 1 remains readable as a legacy record with unknown
  backend. Evidence is archived in
  `commands/process_isolated_release_final.log`.
- [x] **P0 - make the AOT lifecycle counters authoritative.** The final
  release lifecycle story reports `consumer_builds=0`, `consumer_links=1`,
  `reconnects=1`, `rebuild_builds=1` and `rebuild_links=1`. Compact performance
  rows remain timing summaries; lifecycle counters belong to the story report.
- [x] **P0 - rerun the lifecycle/invalidation gates after the explicit
  Jacobian fix.** The complete release ignored corpus passes the six-route
  frontend/layout matrix, explicit-Jacobian parity and schema/layout/frontend
  invalidation with typed `Aot` errors. The old explicit-Jacobian failure
  archive is superseded.
- [~] **P1 - add deterministic compiler/toolchain failure coverage.** The
  missing-compiler case now passes in release with typed `Aot` classification.
  Timeout, compile-failure, link-failure and missing-runtime rows still need
  the same compact evidence. Keep these tests separate from correctness gates.
- [~] **P1 - complete process-isolated execution-policy evidence.** Release
  compact tables cover Lambdify at workers `1/4/12` and AOT at worker `12`,
  with separate callback-only, full-solve and continuation columns. A
  portable Auto crossover criterion is still not established.
- [~] **P1 - measure continuation retention.** Add repeated parameter-series
  evidence for prepared AOT sessions: no rebuild/relink on value-only rebind,
  stable workspace capacity, bounded retained buffers and no monotonic runtime
  or artifact growth. Debug now covers a 64-cycle rebind/restart series and
  stable workspace/state capacities; release AOT retention and runtime-growth
  evidence remain open. Test restart separately from parameter continuation.
- [x] **P1 - isolate the large Dense AtomView anomaly.** The dedicated
  attribution story showed that the earlier AOT full-solve drift was caused by
  the diagnostic test omitting the matched `first_step`/`max_step` setup on the
  AOT branch, not by Dense linear algebra or AtomView code. With
  `initial_h_abs=1e-3`, all four routes use the same five-attempt trajectory,
  `35` residual calls, `3` factorizations and zero endpoint drift at `n=128`.
  The public telemetry now reports `initial_h_abs` so this lifecycle mismatch
  cannot be hidden in a future compact table.
- [x] **P1 - validate large callback/full-solve scaling.** Release compact
  reports cover matched DiffusionChain `128/512/1024/2048`, Lambdify workers
  `1/4/12`, and AOT `w12`, with callback/full-solve/continuation columns. The
  ignored release stage and trajectory stories also pass. Keep absolute
  callback/solver timings separate; Criterion warnings are not regressions by
  themselves.
- [~] **P1 - correct telemetry semantics.** `allocations=0` currently appears
  even where the report cannot prove that no heap allocation occurred. It is
  now explicitly documented as a logical workspace/materialization event
  count, not a process-wide allocator hook. Add separate counters for
  Jacobian pattern evaluation, structured value writes, output writes, copies,
  chunks and dispatches. The public report now carries sticky applicability
  markers for parallel dispatch and AOT chunking so `0` is not misread as a
  failed dispatch. Distinguish zero from not-applicable for any remaining
  worker/chunk fields; release compact reports still need to consume all of
  these fields consistently.
- [~] **P1 - close the release telemetry gaps found on 2026-10-04.** The
  archived release large-workload report showed `jacobian_evaluations=0` for
  successful Sparse/Banded factor-and-solve rows. The production fix now counts
  structured evaluator work as `jacobian_evaluations` and keeps projection,
  copy and validation in `jacobian_output_assemblies`, without double-counting
  scalar evaluator work. The corrected contract is covered by the telemetry
  stories; rerun the release subset before replacing the historical baseline.
  Keep `allocations=0` documented as a logical event count until a separate
  allocator instrument is intentionally added.
- [x] **P1 - expose adaptive initial-step provenance.** Timing telemetry now
  records the actual initial absolute step after explicit configuration or
  automatic probing, separately from per-attempt adaptive traces. Release
  attribution confirms that Lambdify and AOT preserve the configured initial
  step and trajectory when the test lifecycle is matched.
- [x] **P1 - investigate structured AtomView AOT link scope.** The earlier
  `0.47--0.52 ms` AtomView Sparse/Banded values included structured runtime
  publication in the link scope, while ExprLegacy stopped the link scope
  before publication. The production lifecycle now closes `AotLink` after
  artifact registration and measures publication separately. Debug stage
  evidence reports comparable sub-millisecond link scopes for every route;
  the old values remain historical and are not a linker benchmark.
- [~] **P1 - repair continuation break-even evidence.** The continuation story
  now reports `cold_prepare_ms`, `prepared_series_ms`, `prepared_total_ms` and
  `fresh_cached_series_ms` separately. It explicitly labels the fresh route as
  cached `BuildIfMissing`, so cold amortization and warm value-only ratios are
  not conflated. Larger repeated matrices and a portable crossover criterion
  remain open.
- [x] **P1 - add process-isolated structured AOT handoff.** The parent story
  now covers all six frontend/layout routes: ExprLegacy and AtomViewNative
  across Dense, Sparse and Banded. Each fresh consumer reports zero builds,
  one link/reconnect and zero endpoint drift against its Lambdify reference.
- [~] **P1 - make scope relationships machine-readable.** Preparation,
  callback, solve and continuation scopes overlap by design. Add scope kind and
  parent identity (or an equivalent non-additivity marker) so consumers cannot
  sum child timings into an inclusive parent twice. The public report now
  exposes `timing_scopes` with `Inclusive`, `Child` and `Standalone` metadata;
  keep `link_ms` limited to actual load/link work. The ignored lifecycle scope
  story now asserts child-parent relationships, finite/nonnegative timings and
  one-build/one-link cold provenance. Release report consumers still need to
  adopt this metadata before the item can be closed.
- [~] **P2 - finish compact report capture.** Keep raw Criterion output as an
  optional archive, but make release commands write compact table summaries by
  default. A report must include completion status, selected dimensions/routes,
  profile, toolchain, host metadata and an explicit interrupted/empty status.
  The Radau compact report now emits report version, profile, host OS/arch,
  worker count, continuation count, completion status and compiler
  applicability. Interrupted-run propagation and full telemetry columns
  remain open.

- [x] **P1 - make the combined policy runner failure-safe.** The initially
  empty `w4/n512` report was reproduced cleanly and then passed with all three
  policies, producing a 42-row report. The earlier empty result was caused by
  competing stale release processes, not by a solver or benchmark failure.
  Keep release matrix jobs sequential and never overlap Cargo/bench processes.

Release evidence (2026-10-04, profile `release`):

- Fast stories: `69 passed, 0 failed, 17 ignored`.
- Complete ignored corpus: `17 passed, 0 failed`; the process-isolated Dense
  AOT handoff also passes independently for both frontends.
- Process-isolated AOT: both ExprLegacy and AtomViewNative producer/consumer
  children exited with status `ok`.
- Compact archive:
  `test_reports/Radau_release_manual/20261004T162851Z/stories/`.
  This is a story-only release corpus; benchmark baselines are intentionally
  not inferred from it.

Observed release facts, not universal performance claims:

- Structured Sparse/Banded routes are substantially more competitive than
  Dense on diffusion-like workloads; this is a layout result, not evidence of
  a universal AtomView or ExprLegacy winner.
- AtomView can improve preparation or callback time while the full solve is
  slower because factorization/linear stages dominate. These axes must remain
  separate in reports and conclusions.
- The current story-only release run does not establish a new large-`n`
  benchmark baseline. Its matched AOT stage matrix does establish small-case
  lifecycle facts: preparation is roughly `17-22 ms` for both frontends,
  while warm callback times are in the same sub-millisecond range. Dense
  full-solve time remains close between frontends; structured Sparse/Banded
  rows are much cheaper than Dense on diffusion-like workloads.
- AOT callback-only rows are not automatically faster than Lambdify: cold
  build/materialization remains visible, while warm callback and continuation
  comparisons must be read separately. The compact rows preserve these scopes
  instead of adding them.
- Large trajectory parity shows zero reported drift for the sampled workloads.
  The 64-target AOT retention story keeps one artifact key and one build/link
  pair per frontend. Fair continuation amortization, portable policy
  crossover and compiler failure coverage remain open.
- The old explicit-Jacobian release failures are no longer valid evidence;
  they must not be used as a regression claim after the current support was
  added. The release lifecycle failures are superseded by the final release
  corpus; public cache-state detail and timeout/compile/link classification
  remain open. The archived release run exposed structured Jacobian counter
  semantics and an AtomView structured-link timing discrepancy as separate
  telemetry investigations. The counter semantics are now fixed in code; the
  archived numbers remain historical until the corrected release subset is
  rerun.

Corrected ignored-story rerun (2026-10-04 17:26 UTC, archive
`test_reports/Radau_release_manual/20261004T172658Z/`):

- `18 passed, 0 failed` in the release ignored-story corpus, including AOT,
  continuation, policy, large-performance, telemetry and process-isolated
  stories. This is story evidence only; no benchmark baseline is inferred.
- The structured Jacobian telemetry fix is validated: successful large rows
  report `jacobian_evaluations=1` instead of the historical false zero. Output
  projection/copy/validation remains separately classified as
  `jacobian_output_assemblies`.
- AOT six-route parity remains exact, with zero endpoint drift and stable
  one-build/one-link artifact provenance. Dense lifecycle scope checks pass for
  both frontends.
- AOT preparation in the tested small matrix is roughly `18.1--19.5 ms` for
  AtomView versus `18.9--23.7 ms` for ExprLegacy. Structured AtomView
  `link_ms` remains `0.429--0.556 ms` versus `0.008--0.010 ms` for ExprLegacy;
  dense scope checks show about `0.008 ms` for both. Keep this as a separate
  scope-attribution debt, not as a linker benchmark.
- Large Lambdify callback/full-solve results remain workload/layout-sensitive:
  AtomView wins some Dense and ThreeBody rows, while ExprLegacy wins selected
  Sparse/Banded and small CombustionLike rows. No global frontend default is
  justified by this corpus.
- Continuation evidence is now lifecycle-honest and exact, but the tested
  `1/4/16` targets do not establish a portable break-even. The long retention
  story keeps one artifact and one build/link pair over 64 targets.
- Forced parallel dispatch is numerically correct but can be much slower on
  small workloads; Auto correctly remains sequential there. A worker-count
  break-even matrix still belongs to benchmark work, not this story archive.

Targeted lifecycle correction (2026-10-04):

- The structured AtomView `link_ms` anomaly is closed as a scope-attribution
  bug. `AotLink` no longer includes structured runtime publication; the stage
  matrix now reports link timings in the same scope for ExprLegacy and
  AtomView, while publication remains a separate stage. The `0.429--0.556 ms`
  values above are historical and must not be used as a linker benchmark.
- The process-isolated handoff story now covers all six routes
  (`ExprLegacy`/`AtomViewNative` x `Dense`/`Sparse`/`Banded`) with
  `consumer_builds=0`, `consumer_links=1`, `reconnects=1` and `max_diff=0`.
- Structured reconnect paths now record link attempts/results and reconnects
  consistently instead of leaving Sparse/Banded consumers at `0` link
  attempts despite a successful dynamic handoff.

Representative large release benchmark (`radau_large_diffusion_1024_ab`,
2026-10-04, `diffusion-chain`, `n=1024`, sequential, continuation count 4):

- The compact report completed all 18 rows with `status=ok`. It compares both
  Lambdify frontends and both AOT frontends across Dense, Sparse and Banded;
  solver and AOT callback-only scopes are separate. Canonical report:
  `test_reports/Radau_release_manual/20261004T172658Z/Radau_Bench/release/
  radau_large_diffusion_1024_ab.md`.
- AtomView preparation is substantially cheaper than ExprLegacy. For Lambdify
  it is about `16.9--19.8 ms` versus `199.0--203.2 ms`; for AOT it is about
  `50.7--55.2 ms` versus `213.5--255.7 ms`. This confirms a large preparation
  advantage on a large structured workload.
- Lambdify AtomView callback execution is faster than ExprLegacy on Dense,
  Sparse and Banded (`29.4` vs `87.8 ms`, `1.95` vs `2.39 ms`, and `3.06`
  vs `4.44 ms`). Full solve remains close or slightly worse for AtomView,
  because Dense linear stages dominate and structured solve costs are already
  small (`+9%` Sparse, `+8%` Banded in this single run).
- AOT full solve is effectively tied on Dense (`689.99` vs `693.92 ms`),
  AtomView is faster on Sparse (`5.79` vs `6.32 ms`) and slightly slower on
  Banded (`1.92` vs `1.79 ms`). AOT callback-only execution is sub-millisecond
  on structured layouts, but AtomView is not universally faster there
  (`0.602` vs `0.558 ms` Sparse; `0.634` vs `0.566 ms` Banded).
- Four-target continuation does not yet amortize AOT cold preparation against
  Lambdify on this run. This is not an AOT failure: the AOT callback path is
  materially cheaper, but the measured series is too short and full solve
  work remains dominant. A separate bounded count-16/count-64 campaign is
  needed for a real continuation break-even claim.
- No performance conclusion should be based on the raw console log: the
  compact markdown table is the source of truth; compiler warnings and
  Criterion chatter are technical output only.

## Mandate and Sources

Build a new Radau beside the archived implementation. Use three distinct sources:

1. SciPy Radau for numerical equations and adaptive-controller behavior.
2. Optimized LSODE2/shared IVP infrastructure for symbolic preparation, AOT,
   Lambdify, layouts, execution policy, lifecycle, reporting and useful adapters.
3. Old Radau as a runnable regression reference and measured historical baseline.

The target backend matrix is
`Lambdify/AOT x ExprLegacy/AtomViewNative x Dense/Sparse/Banded`.
Native numerical RHS plus analytic/constant/finite-difference Jacobians are
additional entry points. The numerical engine must not depend on expressions,
code generation, or which frontend prepared a callback.

Reuse implementation where ownership and contracts fit. Prefer a narrow adapter
or a small, documented duplication to importing an entire LSODE2 integrator or
creating a general framework that obscures Radau. Shared changes must preserve
LSODE2, BE and BDF behavior and receive focused regression checks.

The initial implementation plan cited SciPy v1.16.2; that citation is historical,
not the current parity baseline. The auditable Python reference now pins the
official SciPy v1.18.1 sources and hashes in
[`ivp_scipy_reference/TODO.md`](../ivp_scipy_reference/TODO.md). Use that
version for numerical-core parity and retain the upstream license/provenance.
Explicitly document every intentional numerical or API deviation.

## Verified Starting Point and Reference Limits

Source inspection, not a fresh timing run, establishes the following:

- `Radau_main_old.rs` expands stage equations symbolically in
  `construct_radau_system`. `try_solve` prepares the symbolic backend again.
  `Radau_newton_old.rs::iteration` calls prepared numerical closures and factors
  a stage Jacobian each iteration. Symbolic operations *inside each current
  Newton iteration* have not been demonstrated; instrument actual call sites
  before repeating that explanation of the old solver's cost.
- `_step_impl` passes `t_new` to symbolic Newton while the native context uses
  `self.t`; stage expressions contain `t + c_i*h`. Nonautonomous old-route
  agreement therefore needs an independent oracle before use as a reference.
- `Order7` falls back to Order5. The adaptive branch is a placeholder, public
  status is string-based, LU failure can panic, and the loop has a hardcoded
  million-iteration limit. The library initializes a global logger.
- Expanded Order5 Newton uses 3n unknowns. At n=100 its 300x300 real matrix alone
  contains 90,000 values (720,000 bytes), versus 10,000 values for the original
  ODE Jacobian. This is a sizing calculation, not a measured speedup.
- Existing tests, native/FD routes, options, AOT configuration and statistics
  are assets to retain. The old implementation is not an oracle for its known
  defects, and its fixed-step timings do not directly rank adaptive solvers.

## Target Ownership and Module Boundaries

Proposed names are design sketches, not an API stability commitment.

| Component | Responsibility and ownership |
| --- | --- |
| `config.rs`, `error.rs` | Typed policies, tolerances, budgets, capability validation and contextual errors |
| `prepared.rs`, `callbacks.rs` | Shared immutable model/schema/plans/runtime owner; per-session callback bindings and scratch |
| `state.rs`, `workspace.rs` | Committed numerical state and reusable candidate/stage/FD/linear/output buffers |
| `coefficients.rs`, `collocation.rs` | Fixed Radau5 coefficients, transforms and modified Newton kernel |
| `controller.rs`, `step.rs` | Error estimate, retry/acceptance, refresh decisions and transactional step commit |
| `linear/` | Real/complex shifted-system contracts and Dense/Sparse/Banded adapters |
| `dense_output.rs`, `output.rs` | Continuous interpolation, requested samples, final-only and bounded output |
| `solver.rs`, `continuation.rs` | Prepare/solve/restart/rebind lifecycle and public facade |
| `telemetry.rs` | Radau numerical stages plus shared IVP preparation/lifecycle telemetry |
| `tests/` | Small correctness modules first; thematic story modules later |

A prepared model owns or shares equations/plans, schema, layout and loaded AOT
artifact. A session owns its parameter values, mutable evaluators, workspace,
Jacobian/factors, controller, result policy and telemetry. Sharing an immutable
plan must not share mutable parameter bindings or scratch between sessions.
Callback signatures should be fallible and write into caller-owned storage;
owned-return callbacks may have an explicit compatibility adapter.

## Delivery Order and Acceptance Gates

### R0. Freeze the Reference and Preserve Reachability

- [x] Rename implementation/test files to `Radau_main_old.rs`,
  `Radau_newton_old.rs`, `Radau_newton_par_old.rs`, `Radau_test_old.rs`.
  Keep this TODO and new documentation unsuffixed.
- [x] Keep `src/numerical/Radau.rs` as the facade, exposing a clearly identified
  legacy namespace and the new modules. Inventory `ODE_api.rs`, `ODE_api2.rs`,
  task parser, examples, ShootingBVP and LSODE2 test imports before migration.
  Use explicit temporary aliases where needed; a rename must not silently
  replace the solver behind existing callers.
- [x] Preserve legacy tests. Do not
  silently repair numerical legacy behavior and then label it the old baseline.
- [ ] Capture selected legacy baseline metadata before changing numerical
  behavior, with distinct archive identifiers.
- [x] Record known old-route defects and reference eligibility per workload.

The archive is currently wired through `#[path]` compatibility modules, and
the old test suite remains enabled as a reference. The new `new/` and `tests/`
directories now contain the first typed contract/workspace scaffolds. No
user-facing behavior has moved to them; the temporary `dead_code` allowance in
`new/mod.rs` must be removed when the first production route is enabled.

### Implementation checkpoint after R0

- [x] Typed configuration, callback output contracts, and typed error boundary
  exist without changing the legacy production route.
- [x] Immutable prepared-model key and mutable session separate preparation,
  parameter values, numeric generations, and reusable workspace storage.
- [x] Dense real/complex shifted-matrix storage fills destination buffers and
  supports ownership transfer into a future factorization without a clone.
- [x] LU validity keys include Jacobian generation, step generation, shift, and
  matrix layout; factorization code must consume this key rather than use a
  time-only or parameter-only cache condition.
- [x] Connect the first dense Radau IIA order-5 modified-Newton step to the
  session-owned workspace. This is a correctness slice only: it does not yet
  provide adaptive control, rollback/retry, trajectory output or structured
  linear backends.
- [x] Add an internal `LinearSystemBackend` contract with explicit
  `assemble/factor/solve/invalidate` operations and a prepared backend choice.
- [x] Add backend-owned reusable Dense, compact Banded and CSC Sparse storage.
  Structured assembly accepts only its native Jacobian value format; there is
  no dense conversion or silent fallback.
- [x] Select the backend workspace once while constructing a session. The
  numerical scalar/Newton path does not branch on layout per operation.
- [x] Implement native complex Banded/Sparse factor/solve and connect those
  variants to the full transformed Radau step. Banded uses a reusable compact
  real block buffer; Sparse uses reusable triplet staging. The public AOT and
  generic closure matrices remain separate gates.

Local debug verification after the numerical-core, workspace, public-API and
AOT passes (2026-10-04): the complete `numerical::Radau` filter, including the
archived route, passes `66` with `0` failures and `7` ignored stories in the
current Radau namespace. The AOT stories compile as ignored release gates; no
toolchain-backed AOT run or release benchmark was run for this change. The
public API layout gate passes for Sparse and Banded selection.

Gate: legacy remains buildable and callable; new and old reports have distinct
identifiers; migration is compile-checked across affected callers.

### R1. Contracts, Errors and Reuse Audit

- [x] Define typed frontend, execution, matrix and Jacobian-source policies.
  Represent constant, state-dependent, symbolic and FD Jacobians explicitly.
  Reject unsupported combinations instead of silently falling back.
- [x] Define validated tolerances, interval/direction, first/max step,
  Newton/retry/step budgets and output policy. The public facade exposes these
  policies with typed validation; bounded progress callbacks remain open.
- [x] Separate configuration, preparation, callback, layout, linear solve,
  convergence, step-underflow, budget, continuation and output errors.
  Preserve source errors and t/h/stage/iteration/backend context.
- [x] `try_*` APIs must propagate expected failures without internal
  unwrap/expect or NaN sentinels. Document user-callback panic behavior; a
  fallible API cannot promise to repair arbitrary panicking foreign callbacks.
  The initial slice now uses `RadauConfigError` and `RadauUnsupportedRoute`;
  contextual source-error preservation remains part of the callback/AOT slices.
- [ ] Select the narrowest reusable infrastructure using the inventory below.
  Avoid exposing BDF-specific matrix/error types as new Radau public contracts.
- [x] Implement Off telemetry semantics and stage definitions alongside the
  first code, not after performance work. `RadauTelemetry::Off` avoids clock
  reads and counter updates; `Counters` and `Timings` are explicit modes.

Gate: invalid input and unsupported routes fail before costly preparation;
tiny debug tests cover errors, ownership, telemetry Off and isolated sessions.

### R2. Numerical Core and Dense Shifted Systems

The baseline method is adaptive, three-stage Radau IIA order 5, with embedded
third-order error control and cubic continuous output. Other orders remain
legacy-only or explicitly unsupported until independently implemented and tested.
See the pinned public method contract above.

- [x] Port transformed collocation, weighted convergence tests and modified
  Newton using one real and one complex shifted system:
  `(mu_real/h) I - J` and `(mu_complex/h) I - J`.
- [x] Implement and correctness-test the first dense real/complex Radau IIA
  order-5 collocation/Newton step with in-place LU factorizations, SciPy's
  eigentransformed systems and reusable three-stage workspace. Keep the full
  adaptive port below this checkpoint.
- [x] Add the embedded third-order error estimate and return its normalized
  error norm from the dense step. Step acceptance/retry policy remains below.
- [x] Connect the first adaptive Dense driver around the validated step: keep
  committed state separate from trial output, support forward/backward time,
  bounded retries, endpoint clipping and typed step-budget/underflow failures.
  Exact SciPy refresh/predictor parity and continuous output remain separate
  migration gates.
- [x] Mirror retry, stale-J refresh, accepted-step refresh and factor retention
  decisions, including convergence-rate and step-change conditions. The
  implementation keeps Jacobian/factor generations explicit and refreshes
  them only at the corresponding adaptive boundaries.
- [x] Port step prediction, rejection/error correction, clipping, initial-step
  selection and continuous-output predictor. Track committed versus trial
  state; rejected attempts retain the previous committed interpolant and the
  initial RHS probe is reused without a second callback. Accepted cubic
  segments are now available through the public output policy.
- [x] Create and maintain a stage-by-stage source-to-Rust fidelity ledger,
  including defaults, inequalities, controller stages, dense output, status,
  counter semantics and refresh reasons. The canonical mapping and current
  debug evidence are in [`ivp_scipy_reference/TODO.md`](../ivp_scipy_reference/TODO.md)
  and [`RADAU_STORY_TESTS.md`](RADAU_STORY_TESTS.md). Different linear
  backends need tolerance-based agreement, not bitwise-identical trajectories.
- [x] Add Rust/Python debug parity for backward integration, automatic initial
  step selection on stiff-scalar and HIRES, invalid oversized explicit
  `first_step`, step underflow and accepted-step exhaustion semantics. The
  extended table is archived at
  `test_reports/Radau_SciPy_Parity/debug/numerical__Radau__tests__scipy_parity__radau_scipy_extended_direction_initial_step_and_failure_story.md`.
- [x] Perturb tolerance around the final clipped Robertson stale-J refresh
  boundary and add an independent stiff workload. At `rtol=8e-8` with the same
  explicit first step, Rust and SciPy both take 20 accepted/2 rejected steps
  and 7 Jacobian calls; at the base `rtol=1e-7`, the known backend-sensitive
  refresh branch remains. The 8-state HIRES fixture independently matches
  139 accepted/5 rejected steps and 3 Jacobian evaluations. This confirms the
  refresh-count delta tracks a nearby numerical boundary rather than a stable
  controller-policy difference. See the extended SciPy parity table.
- [x] Reuse original n-dimensional RHS/J only. Build stage values numerically.
  No expanded symbolic 3n equations, differentiation, codegen or compilation
  is allowed in the step/Newton loop.
- [x] Provide owned/in-place factorization and solve boundaries where supported,
  keeping candidate state separate for safe rollback and retry.

Gate: analytic nonautonomous, stiff decay, coupled linear and nonlinear cases,
step rejection, backward integration and endpoint interpolation pass in debug.
Instrumented work checks verify J/LU reuse and invalidation.

### R3. Sparse and Banded Shifted-System Support

This is the main adaptation risk. The inspected LSODE2 adapters and shared
`DirectLinearSolver` take `f64`; copying them is insufficient for Radau's
complex shift. Internal complex linear algebra does not require a complex-valued
public ODE API.

- [x] Probe complex factor/solve capability in the installed dense/sparse
  dependencies before choosing adapters. Reuse algorithms/kernels, not
  LSODE2's real-only executor and controller.
- [x] For Banded, choose and validate native complex band LU or an equivalent
  real representation. A prototype candidate for `(A+i*bI)z=r` is
  `[[A,-bI],[bI,A]]`; interleave real/imaginary components per state to retain
  local bandwidth instead of placing the two vectors in distant blocks.
  Verify pivoting, permutation, solve residuals and storage bounds.
- [x] Form shifts directly in destination storage. Sparse storage must include
  diagonal positions even when the original J has no structural diagonal.
  Cache pattern ordering/analysis where the backend permits it.
- [x] Keep compact Jacobian band storage distinct from LU storage with pivot
  fill. Reject out-of-band entries; never silently discard them.
- [x] Never allocate a dense n-by-n matrix as an intermediate for a structured
  route. Report any explicitly requested fallback and its reason.
- [x] Define factor validity by J generation, h/shift, layout, parameters and
  backend identity. A time-only cache key is insufficient; session generation
  invalidation covers parameter rebind and restart.
- [x] Compare real/complex shifted solves across layouts against a small dense
  oracle before enabling full trajectories.

Gate: all layouts solve identical small systems within tolerance, reject invalid
structures and preserve rollback. Large structured storage has no hidden dense
allocation. Symbolic Lambdify Sparse/Banded trajectories now use the same
adaptive numerical core. Public layout-aware closure callbacks remain open.

### R4. Symbolic Preparation and Backend Matrix

- [x] Implement the first Lambdify preparation slice: compile expressions once,
  reuse a session-owned `[t, parameters..., state...]` argument buffer, and
  write residual/Jacobian outputs in place. Validate the expression schema
  before calling the symbolic lambdifier. Keep the immutable plan separate
  from mutable workspace, matching the LSODE2 callback boundary.
- [x] Keep AOT explicit and non-fallback: the new route selects the shared
  generated-IVP lifecycle and returns typed configuration/lifecycle errors
  rather than silently falling back to Lambdify.
- [x] Implement the first AtomView preparation slice beside Lambdify: convert
  the residual Expr graph to packed Atoms once, derive dependency-aware state
  Jacobian entries when no explicit dense Jacobian is supplied, and reuse one
  `[t, parameters..., state...]` variable ABI for all prepared evaluators.
- [x] Add one `PreparedSymbolicCallbacks` dispatch boundary with matched
  workspaces for ExprLegacy/Lambdify and AtomViewNative. Frontend selection is
  explicit and mismatch errors are typed; there is no hidden fallback.
- [x] Connect the Lambdify/AtomView callback boundary to the first adaptive
  Dense numerical core. Both ExprLegacy and AtomViewNative now use the same
  acceptance/retry driver without rebuilding prepared callbacks.
- [x] Connect the first AtomViewNative callback slice to the shared
  `symbolic_ivp` preparation and borrowed-slice evaluator API. The adapter now
  keeps the complete `Expr -> Atom -> native evaluator` pipeline in the shared
  module and does not materialize Atom back into Expr.
- [x] Connect ExprLegacy and AtomViewNative to the new numerical core through
  the shared IVP callback boundary and audited lifecycle adapters.
- [x] Mirror the LSODE2 separation of axes: symbolic assembly
  (`ExprLegacy`/`AtomViewNative`) must remain distinct from execution
  (`Lambdify`/`AOT`) and from callback scheduling (`Sequential`/`Parallel`/
  `Auto`). Do not infer a frontend winner from one aggregate solve number.
- [x] Apply the same `Sequential`/`Parallel`/`Auto` policy to Lambdify and AOT
  callbacks. Dense, Sparse and compact Banded AOT routes receive policy-aware
  residual/Jacobian chunking; the public policy remains sequential by default.
- [x] Measure residual and Jacobian independently in the existing compact
  benchmark. Its callback row now reports total `callback_ms` together with
  `residual_ms` and `jacobian_ms`; release evidence still needs to be refreshed
  with the expanded table. Small systems may favor ExprLegacy because its cold
  preparation and dense scalar closure path are cheaper; large systems may
  favor AtomView because shared atom preparation, dependency-aware Jacobian
  plans and native evaluators amortize better. Keep these as separate gates.
- [x] Reuse one prepared symbolic system for AtomView residual and Jacobian,
  as LSODE2 does, while keeping mutable argument/output scratch in the session
  workspace. Do not convert the same equations to AtomView twice.
- [x] Add one layout-aware Jacobian callback boundary for Dense, Sparse and
  compact Banded output. AtomView uses its prepared native entry pattern;
  ExprLegacy uses its prepared explicit Jacobian entries. Symbolic Lambdify
  factor/solve backends now consume this contract without dense conversion.
- [x] Add a Lambdify parameter-series correctness story: value changes reuse
  the immutable prepared plan and workspace capacity while residual/Jacobian
  results change with the supplied parameter.
- [x] Add a symbolic callback session: immutable frontend plans are shared,
  while parameter values, generation and evaluator workspace remain isolated
  per continuation session. Invalid rebinds are typed and transactional.
- [x] Add a combined symbolic step boundary so one mutable prepared callback
  session supplies both residual and Jacobian calls. Parameter rebinds now
  affect the next dense step without rebuilding the symbolic plan.
- [x] Add a debug warm-callback performance story with separate residual and
  Jacobian `ns/call` output and a workspace-capacity assertion. This is a
  diagnostic baseline, not a noise-sensitive hard gate.
- [x] Route Lambdify preparation through optional Radau frontend telemetry;
  `Off` performs no timing reads, while `Timings` records the preparation
  scope separately from callback counters.
- [x] Instrument both Lambdify assembly branches (`ExprLegacy` and
  `AtomViewNative`) for argument binding, residual/Jacobian evaluation,
  parameter rebind, dense output writes and Sparse/Banded projection.
  Instrument all selected linear backend dispatch variants for shifted
  assembly, factorization, real/complex solve and invalidation. Parent and
  child scopes are documented as non-additive.
- [x] Add fast debug gates proving the telemetry contract for both symbolic
  branches, both structured callback projections, Dense linear dispatch and
  workspace resize timing. Keep these tests counter/timing-shape checks, not
  machine-dependent performance thresholds.
- [x] Keep `LSODE2/native_jacobian.rs` out of the Radau public contract. Its
  `BdfJacobian`/BDF storage types are solver-specific; Radau reuses the
  solver-neutral preparation and native evaluator pieces from `symbolic_ivp`.
  If further extraction is needed, move only a narrow shared component and
  retain compatibility wrappers for LSODE2.
- [ ] Decide after matched baselines whether Radau needs independent residual
  and Jacobian frontend selection. The initial API may select one assembly
  route for the problem, but it must not make such a mixed route impossible.
- [x] Expose both symbolic routes as explicit user-selectable API choices in
  `RadauSolver`. Do not auto-switch between them in a correctness run: matched
  ExprLegacy and AtomView results remain an independent implementation check.
- [x] Prepare dependency patterns/layout/evaluator plans once. Retain optimized
  sparse dependency traversal, lazy bridges, parameter-free paths and reusable
  output workspaces; forbid accidental deep Atom clones or dense pattern scans
  on structured models.
- [x] Prepare residual and Jacobian through one coordinated AOT lifecycle.
  Preserve the runtime owner/library lifetime; do not build the same artifact
  separately for residual and J. Report intentional multiple artifacts.
- [x] Validate the six AOT frontend/layout routes currently supported by the
  public API: ExprLegacy/AtomViewNative x Dense/Sparse/Banded. Lambdify and
  AOT remain separate execution axes; generic closure structured callbacks
  remain a separate capability gate.
- [x] Cover `BuildIfMissing -> RequirePrebuilt -> RebuildAlways`, process
  handoff provenance, parameter-value reuse and zero-build consumer reconnect.
  The ignored AOT lifecycle story now verifies these policies through the
  public Radau facade and checks the empty-resolver typed failure path.
- [x] Add a `RequirePrebuilt` invalidation story for parameter schema, matrix
  layout and frontend changes; these mismatches must return typed AOT errors
  rather than silently falling back.
- [ ] Extend that lifecycle gate to Jacobian-pattern invalidation and compiler
  timeout/error propagation once the shared codegen layer exposes deterministic
  timeout injection for story tests.
- [x] Record requested and resolved policy, compiler/profile, keys, lookup
  outcomes, reconnects, build/link attempts/successes and publication separately.
  A cache hit does not imply no build under RebuildAlways. The shared AOT
  snapshot is exposed through Radau telemetry without work in Off mode.

Gate: callback/layout parity, one intended preparation lifecycle, and zero cold
symbolic/build stages during a prepared solve. Missing toolchains are explicit
skips or typed failures, never fabricated coverage.

### R5. FD Jacobians, Workspace and Continuation

- [ ] Reuse or narrowly adapt validated original-RHS FD machinery. Maintain
  perturbation buffers and adaptive increments; count probes separately.
- [ ] Use compact structural sparsity/coloring for structured FD. A structural
  mask is a promise across the permitted parameter domain, not a numerical
  zero pattern inferred at one state. A batch/vectorized route requires an
  actual batch callback contract, not an unused boolean.
- [x] Reuse stage states, RHS values, transforms, corrections, scales, shifted
  matrices and output assembly in the numerical and structured linear paths.
  Avoid per-iteration argument packing, vector-return copies and intermediate
  layout allocations. FD-specific scratch remains an open R5 item.
- [ ] Specify `restart(y0, interval)` and `continue_with_parameters(values)`
  separately. Value-only changes retain prepared closures/plans/artifacts and
  reset numeric caches/history as required at a discontinuity.
- [x] Add the first internal continuation owner with transactional parameter
  rebind and `restart(y0, interval)`. Same-dimension restart reuses the state
  buffer and prepared model; the full adaptive solver integration remains
  below this contract.
- [ ] Keep parameter updates transactional; session parameters cannot mutate
  another session. Schema, dimension, pattern or backend changes require a
  validated rebuild rather than a stale-plan reuse.
- [x] Retain only necessary interpolation/history and honor final-only and
  sampled/dense output. `FinalOnly` performs no trajectory-history allocation;
  streaming output and repeated-series retention bounds remain open.

Gate: rebound/restart matches a fresh reference at the same piecewise problem,
no symbolic preparation or compilation occurs on value-only changes, and failed
updates leave a usable previous session.

### R6. Reports, Story Matrices and Bounded Benchmarks

Fast correctness checks accompany R0-R5. Broad story/performance coverage follows
once the routes work; it must reuse the same cases and adapters.

- [ ] Extend shared workload definitions where needed: analytic forced systems,
  stiff scalar, Robertson, HIRES, nonlinear combustion, dense coupled systems,
  diffusion, asymmetric bands and irregular sparse systems. Use LSODE2/BE/BDF
  reference trajectories where appropriate and independent analytic checks.
- [ ] Cover trajectories, tolerance refinement, invariants, layout parity,
  constant/state-dependent/FD J, lifecycle, typed failures, restart/rebind,
  shared-session isolation, output policies and telemetry modes.
- [ ] All tests that print numerical errors, counts or timings also archive
  them using `Utils::test_reporting`. Keep debug/release and old/new separated;
  report write failure must be visible. Persist useful failure diagnostics too.
- [ ] Complete bounded Criterion groups under `benches/`: preparation-only,
  callback-only, transformed Newton, real/complex factor/solve, warm solve,
  cold E2E, prebuilt reconnect and parameter series.
- [x] Make Criterion sample size and measurement window configurable through
  `RADAU_BENCH_SAMPLE_SIZE` and `RADAU_BENCH_MEASUREMENT_SECONDS`, without
  changing compact release rows.
- [x] Add `scripts/radau_statistical_baseline.ps1` as a non-fail-fast runner
  for repeated Lambdify, policy and optional AOT groups. It archives a compact
  campaign summary, one compact table per step under `tables/`, and raw
  Criterion output in per-step logs under `technical/`. The runner is
  non-fail-fast and supports `-PlanOnly`.
- [x] Add `-ConvertExistingRoot` to the statistical runner so a completed
  archive can be converted from UTF-16 technical logs into `tables/*.md`
  without rerunning an expensive benchmark. The release archive
  `test_reports/Radau_statistical_baseline/20261006T103537Z/` now contains
  Lambdify, policy and AOT statistical tables.
- [~] Establish host/profile-specific statistical baselines from repeated
  runs. The first complete capture used `sample_size=20`, a `3 s` measurement
  window and finished `3/3` groups successfully. It is a valid repeated
  statistical capture, but not yet a hard regression gate.
- [ ] Run a second independent baseline on the same release machine with the
  same workload/layout/frontend/policy/worker matrix and archive the
  structured `target/criterion` data together with the Markdown tables. Do
  not rely only on Criterion's local `change/p-value`, because its comparison
  baseline can be replaced by later runs.
- [ ] Define hard regression thresholds only after the matched pair exists:
  compare medians and confidence intervals, require an absolute materiality
  floor, and do not gate sub-millisecond rows by percentage alone.
- [x] Current harness covers preparation-only, callback-only, transformed
  Newton/linear-kernel, warm solve, cold E2E and value-only parameter series;
  prebuilt reconnect is covered by the ignored lifecycle story. The release
  compact archive also records host/profile/worker metadata.
- [x] Add the pre-release large workload story split into callback-only and
  full-solve stages. It reuses the shared workload corpus, records absolute
  callback/solver timings and counters, and compares Dense/Sparse/Banded plus
  both Lambdify frontends without asserting a portable ratio.
- [x] Add an ignored long-trajectory story for DiffusionChain that compares
  ExprLegacy/AtomViewNative and all native layouts at sampled output points,
  then checks value-only continuation against a freshly prepared reference.
- [x] Make the Criterion policy matrix dimension-selectable through
  `RADAU_BENCH_POLICY_DIFFUSION_DIMENSIONS`; this permits the LSODE2-style
  worker-count sweep without changing benchmark source.
- [x] Start dense measurements at n=3/8/32/64/100 and structured at
  n=128/512/1024/2048. The current compact release archive covers the large
  structured dimensions; huge dense baselines remain explicitly budgeted.
- [ ] Compare matched accuracy, endpoint/output policy, lifecycle, work counters,
  telemetry setting and host/toolchain metadata. Measure Off timings separately
  from detailed attribution; use repeated samples and absolute time changes.
- [x] The current AOT/Lambdify parity story and workload-matched bench use the
  same endpoint policy and workload definitions; release host/profile/worker
  and prebuilt lifecycle evidence is archived.
- [~] Add a process-isolated `Sequential/Parallel/Auto` sweep with explicit
  worker counts and separate callback/full-solve break-even summaries. The
  current release compact tables provide worker-count evidence, but not a
  portable crossover criterion.
- [x] Add release trajectory-drift evidence for ThreeBody/combustion-like
  workloads and independent reference checks comparable to LSODE2's long
  workload stories. The DiffusionChain trajectory gate and nonlinear slices
  pass in the complete ignored release corpus.
- [~] Add compiler/toolchain timeout and typed-failure rows, schema/layout/
  Jacobian-pattern invalidation rows, and host/toolchain metadata to the AOT
  release archive. Invalidation and metadata are covered; timeout and
  compile/link/missing-runtime failure rows remain open.
- [ ] Split long continuation/toolchain/policy sweeps into selectable jobs with
  duration estimates. Preserve logs, raw Criterion data and completion status.
  Zero selected tests and interrupted runs cannot count as passed gates.
- [ ] Numerical legacy comparisons require the same problem and independent
  accuracy check. Show cold setup separately and match accuracy when comparing
  old fixed-step and new adaptive timings.

Current debug infrastructure slice (2026-10-04):
`tests/error_contracts.rs` covers typed configuration/callback failures;
`tests/workloads.rs` covers shared StiffScalar, Robertson, CombustionLike,
ThreeBody and DiffusionChain fixtures, frontend/layout parity, Dense/Sparse/
Banded continuation parity and repeated parameter rebind capacity.
`tests/aot.rs` covers a direct generated callback ABI/sign contract, the
six-route ExprLegacy/AtomViewNative x Dense/Sparse/Banded solve/continuation
matrix, the three-policy AOT matrix, the BuildIfMissing/RequirePrebuilt/
RebuildAlways handoff lifecycle, schema/layout/frontend invalidation and a
workload stage-breakdown story with cache/lowering/materialization/build/link/
publication timings. `tests/process_isolated.rs` adds a fresh-process
producer/consumer handoff for both AOT frontends.
`tests/large_performance.rs` adds ignored, compiler-independent release gates
for sampled large DiffusionChain trajectories, nonlinear CombustionLike and
ThreeBody trajectory slices, continuation-vs-fresh parity, and callback-only
versus full-solve stage/counter attribution. The complete ignored release
execution of this corpus now passes and is archived.
The ignored workload parity story also compares AOT and Lambdify endpoints on
StiffScalar, Robertson, CombustionLike, ThreeBody and DiffusionChain.
`tests/policy_stories.rs`, `tests/continuation_stories.rs` and
`tests/telemetry_stories.rs` add compact tables for policy/full-solve
attribution, AOT continuation probes and public scope/counter semantics.
The route/policy stories confirm one prepared artifact per route and
value-only continuation without another build/link. They remain ignored
because they invoke an external compiler; they are not release timing claims.

`benches/radau_workloads.rs` now exposes bounded
`cold-prepare`, `warm-callbacks`, `full-solve`, `linear-kernel` and selectable
`continuation-N` views for both Lambdify frontends and applicable layouts. The
opt-in `RADAU_BENCH_POLICY_MATRIX=1` group compares Sequential/Parallel/Auto
for warm callbacks, full solve and continuation. The opt-in
`RADAU_BENCH_AOT=1` group is workload-matched to the Lambdify corpus and
covers ExprLegacy/AtomViewNative, Dense/Sparse/Banded where applicable,
cold preparation, callback-only, warm solve and continuation. Diffusion sizes
can be selected with `RADAU_BENCH_AOT_DIFFUSION_DIMENSIONS`, continuation
counts with `RADAU_BENCH_CONTINUATION_COUNTS`, and the policy matrix is
intended to be repeated in separate processes with different
`RAYON_NUM_THREADS`. The compact release matrix is now a timing baseline;
ordinary Criterion sampling remains a separate statistical follow-up.

Gate: debug correctness is quick and compiler-independent in its default slice;
release matrices expose actual coverage, absolute costs and uncertainty.
No hard wall-clock ratios are asserted in ordinary unit tests.

### R7. Facade Migration and Completion

- [x] Migrate production universal ODE facades away from the archived Radau
  implementation. Historical selectors remain source-compatible but fail with
  `LegacyRadauDisabled`; the typed `RadauSolver` is the replacement route.
- [x] Add public Lambdify examples for one-shot and parameter-continuation
  solves, plus a frontend/layout comparison guide.
- [x] Add bounded public AOT examples for one-shot and parameter-continuation
  solves. They skip cleanly when `tcc` is unavailable and never imply a
  compiler-independent AOT guarantee.
- [x] Add `RADAU_USER_GUIDE_EN.md` and `RADAU_USER_GUIDE_RU.md`, documenting
  frontend/layout selection, continuation, output retention, telemetry and the
  workload-dependent nature of performance. There is no universal fastest
  Dense/Sparse/Banded or ExprLegacy/AtomViewNative route.
- [x] Expose all shared AOT preparation stages in the public Radau telemetry:
  cache lookup, input ABI, problem key, Atom plan, lowering, source
  generation, materialization, build, link and publication, alongside
  attempts/successes, reconnects, artifact keys and runtime readiness.
- [ ] Run targeted shared-code compatibility gates during development, then the
  agreed release story/benchmark corpus. Record remaining debts by severity.
- [x] Keep the old numerical implementation available only as crate-internal
  reference tests until the migration evidence is archived; it is no longer a
  public solver module or a production facade route.

Gate: production claims identify the tested routes, toolchains and constraints;
each optimization has both correctness evidence and a comparable measurement.

## Reuse Inventory

| Existing source | Planned use | Boundary to check |
| --- | --- | --- |
| `symbolic/symbolic_ivp.rs` | Expr/Atom preparation, parameter schemas and fallible callback contracts | Prepared plan versus mutable binding ownership |
| `symbolic/symbolic_ivp_generated.rs` | Dense/Sparse/Banded AOT preparation and `PreparedIvpAotRuntime` | Coordinated residual/J preparation and runtime lifetime |
| `symbolic/ivp_telemetry.rs` | Cold stages, evaluator stages and lifecycle events | Radau numerical stages stay Radau-owned |
| `LSODE2/native_jacobian.rs` | `NativeAtomJacobianRuntime`, into-buffer methods, pattern/band layout | BDF-shaped compatibility returns must not leak into new API |
| `LSODE2/linear_backends.rs`, `somelinalg/banded/` | Structured storage and tested factor/solve primitives | Real-only adapters need a complex-shift strategy |
| `LSODE2/native_executor.rs` | Lessons from invalidation and scoped work counters | Its real shifts and integrator semantics are not Radau's |
| `numerical/ivp_workloads.rs`, shared stiff references | Reusable equations, parameters and analytic checks | Keep fixtures solver-independent |
| `Utils/test_reporting.rs`, LSODE2 story support | Profile-aware reports and lifecycle harness patterns | No dependency on test-only internals from production/benches |

If reuse requires extraction, move the smallest solver-independent component
with compatibility wrappers and focused tests. Reusing shared symbolic code
does not require moving the whole LSODE2 module.

## Telemetry Contract: Implement with Each Stage

Off is the default: no telemetry clock reads, mutex/atomic updates, formatting,
report allocations or logging attributable to disabled instrumentation. Necessary
numerical bookkeeping remains active. Counters adds integer work accounting;
Timings adds coarse stages; Detailed adds explicitly requested attribution.
Measure the residual mode-dispatch overhead instead of claiming mathematically
zero instruction cost.

Cold preparation needs independent scopes for validation/schema/binding,
Expr-to-Atom conversion, dependency/pattern/layout construction, differentiation,
simplification, residual/J evaluator plans, bridge materialization, AOT identity/
lookup, lowering, source generation, file materialization, build, load/link,
publication and session initialization. Use both call counts and timings to
detect duplicated work. Label parent/child scopes; never sum overlapping scopes.

Warm work needs RHS/J and FD probes, stage evaluation and transforms, Newton
iterations/convergence reasons, real/complex shifted assembly, analysis,
factorization and solves, J/factor reuse/invalidation, predictor, error estimate,
accept/reject/retry, interpolation, output and parameter rebind/reset costs.
Differentiate a factorization pair from two numeric factorizations; separate
solver RHS counts, FD probes and benchmark preflight calls.

Copies, allocations, output writes, chunks, worker counts and dispatches must
state whether they are exact counters, estimates or external measurements.
Attach full provenance to producer and consumer rows independently. Avoid
`matrix=Unknown` for a selected layout and never infer consumer counters from
producer labels. No library-owned global logger; diagnostics are opt-in.

## Documentation and Evidence Layout

Create these thematic documents as implementation reaches each topic:

- `RADAU_STORY_TESTS.md`: index, commands, coverage and evidence rules.
- `RADAU_STORY_CORRECTNESS.md`: numerical fidelity and independent references.
- `RADAU_STORY_BACKENDS.md`: layouts, Lambdify/AOT and frontend comparisons.
- `RADAU_STORY_LIFECYCLE.md`: provenance, restart, continuation and retention.
- `RADAU_BENCHMARKS.md`: matched measurements, absolute deltas and bounded jobs.
- `RADAU_STORY_OLD.md`: known limitations and old baseline eligibility.
- `RADAU_USER_GUIDE_EN.md` / `RADAU_USER_GUIDE_RU.md`: final supported API.

New reports use `test_reports/Radau/{debug,release}/` and separate immutable
archives; legacy uses a distinct `Radau_old` suite. Markdown conclusions cite
the exact log/run, revision, profile and route. Preserve useful measurements;
mark superseded conclusions explicitly.

## First Implementation Pass and Deferred Decisions

Start with R0-R2: archive naming/imports, typed contracts, reuse adapters,
telemetry Off/Counters, dense real/complex kernel, transactional adaptive core
and small analytic debug gates. Design all layouts now; implement R3 structured
adapters next, followed by the complete backend matrix and continuation.
Continue unit correctness and reporting throughout. Heavy release benchmarks
follow once enough changes accumulate to justify one bounded campaign.

Open decisions to resolve by small local prototypes: complex Banded strategy,
installed complex Sparse capabilities, minimal extraction of native callback
runtimes, per-session parameter isolation and owned factorization interfaces.
These are explicit implementation tasks, not assumed existing features.

Do not expand initial scope to multiple Radau orders, DAEs/mass matrices, a
second LSODE2 controller, automatic parallelism without evidence, or mandatory
Python tests. Real-valued ODEs with internal complex shifted solves are the
initial contract. Any future extension requires its own numerical evidence.

## 2026-10-06 Overnight Release Conclusions and Next Work

- [x] **Record the complete release corpus.** The archive
  `test_reports/Radau_release_manual/20261005T211620Z/` completed all seven
  queued steps with `7 passed, 0 failed`. It covers fast/ignored stories,
  Lambdify workers `1/4/12`, matched AOT/Lambdify worker `12`, continuation,
  policy, lifecycle, telemetry and process-isolated handoff.
- [x] **Close release correctness/lifecycle evidence.** The six AOT
  frontend/layout routes, endpoint/dense-output parity, continuation reuse,
  typed invalidation/failure classification and process-isolated Dense/Sparse/
  Banded handoff are green in the final corpus. The old structured `link_ms`
  discrepancy is superseded by the corrected scope attribution.
- [x] **Record the performance boundary honestly.** AtomView has a very large
  preparation advantage on large DiffusionChain workloads. AOT callback and
  full-solve results remain layout/workload dependent: large Banded benefits,
  Sparse is close, and Dense full solve can be slower because linear stages
  dominate. No universal frontend, AOT or Parallel winner is established.
- [x] **Clarify worker telemetry.** Public reports now expose
  `worker_count` as the effective Rayon pool size and
  `configured_worker_count` as the positive `RAYON_NUM_THREADS` request, or
  zero when no request was supplied. This avoids treating host availability,
  process configuration and callback worker invocations as the same metric.
- [x] **Clarify worker telemetry and compact reports.** Public reports expose
  effective versus configured worker counts, and compact benchmark report
  version 3 records both fields explicitly. Preserve explicit meanings for
  `allocations`, applicability, chunks, dispatches, copies and output writes.
- [~] **Finish telemetry QoL.** A process-wide allocator hook is intentionally
  not part of the current low-overhead telemetry contract; add one only as an
  explicit opt-in diagnostic if allocation provenance becomes a release gate.
- [~] **Investigate Dense AOT full-solve cost.** Use the expanded attribution
  table with matched initial step, trajectory, accepted/rejected steps,
  Jacobian refreshes and factorization counts. First classify the result as
  callback, controller/invalidation, factorization, real solve or complex solve
  dominated. Do not change the backend until the same trajectory is confirmed.
- [~] **Parallel/Auto remains evidence-driven.** Preserve the safe Auto
  fallback. A portable crossover requires repeated fixed-host measurements
  with explicit configured/effective worker counts and separate callback/full-
  solve criteria; no hard threshold should be inferred from this corpus.
- [ ] **Optional stronger baseline.** Repeat the compact dense attribution at
  `n=1024/2048` with multiple samples and archive the stage-share columns
  before changing the dense linear kernel. The release `n=512` rerun is now
  archived and shows `linear_ms=97.0%/96.8%`, factorization
  `69.2%/69.1%`, callback `0.8%/0.9%` for AOT ExprLegacy/AtomViewNative;
  all four matched routes retain the same trajectory and factorization count.

## 2026-10-07 Statistical Baseline Capture

- [x] **Complete the first repeated statistical capture.** The archive
  `test_reports/Radau_statistical_baseline/20261006T224358Z/` completed all
  three groups (`lambdify`, `lambdify_policy`, `aot`) with `3 passed, 0 failed`.
  It contains `92 + 164 + 374 = 630` compact Criterion rows, `sample_size=20`,
  a three-second measurement window, `n=512`, and continuation counts `4/16`.
  The group durations were approximately `928 s`, `1382 s` and `3166 s`.
- [x] **Record the current performance boundary.** In the matched Lambdify
  table, DiffusionChain `n=512` Dense preparation is `8.91 ms` for AtomView
  versus `56.84 ms` for ExprLegacy. The same run shows that callback and full
  solve are different questions: AtomView is about `1.71 ms` versus `1.61 ms`
  for the Sparse callback but about `1.75 ms` versus `2.25 ms` for full solve;
  on Banded `1-1`, AtomView callback is faster (`2.84 ms` versus `3.34 ms`)
  while full solve is slightly slower (`1.09 ms` versus `0.98 ms`).
- [x] **Record workload sensitivity.** ThreeBody Dense strongly favors
  AtomView in this capture for preparation, callback and full solve, while
  small CombustionLike Dense rows are close or favor ExprLegacy. This is
  consistent with preparation complexity and linear-layout cost, not evidence
  of a universal frontend winner.
- [~] **Do not interpret Criterion verdict words as release regressions.** The
  compact rows preserve Criterion's local `improved/regressed/no-change`
  classification, but this campaign is the first immutable capture at this
  archive path. A hard regression claim requires a second matched capture on
  the same host/profile and comparison of medians, intervals and absolute
  materiality floors.
- [ ] **Create the matched candidate baseline pair.** Repeat the same three
  groups after the next performance change, preserving dimensions, workload,
  frontend, layout, policy, worker and toolchain metadata. Only then define
  percentage-plus-absolute thresholds; sub-millisecond rows must not be gated
  by percentage alone.

## 2026-10-07 Remaining Debt Review

The following items remain open after the completed correctness, lifecycle and
production release review. They are not evidence of a numerical-core failure;
they define the boundaries of the current supported scope and the next
infrastructure/performance work.

### P1 - Supported-scope and lifecycle completeness

- [ ] **Structured native callbacks.** Extend the public analytic callback
  adapter beyond Dense so Sparse and compact Banded can accept native residual
  and Jacobian closures without routing through symbolic projection. Keep the
  current symbolic Dense/Sparse/Banded routes unchanged.
- [ ] **Finite-difference Jacobian contract.** Complete validated original-RHS
  FD machinery with reusable perturbation buffers, adaptive increments and
  probe counters. Add structural sparsity/coloring only with an explicit
  structural promise; do not infer a permanent pattern from one state.
- [ ] **Continuation retention release evidence.** Repeat long value-only
  parameter series in release and record rebuild/relink counts, retained
  capacities, artifact growth and runtime drift. Keep continuation break-even
  workload-specific; do not introduce a universal threshold.
- [ ] **Restart contract.** Finish the public `restart(y0, interval)` contract
  separately from value-only parameter continuation. Verify numeric history and
  factorization invalidation while retaining prepared symbolic/AOT artifacts.
- [ ] **Deterministic AOT failure matrix.** Add typed, reproducible rows for
  compiler timeout, compile failure, link failure, missing runtime and
  Jacobian-pattern invalidation. These are lifecycle diagnostics, not ordinary
  numerical correctness gates.
- [ ] **Public lifecycle cache state.** Expose explicit cache-hit/miss,
  publication and runtime-readiness fields so a compact report never has to
  infer lifecycle state from build/link counters.

### P1 - Telemetry and release QoL

- [ ] **Machine-readable scope consumption.** Make all compact report writers
  consume `Inclusive`, `Child` and `Standalone` scope metadata, including
  parent identity, so overlapping timings cannot be added accidentally.
- [ ] **Telemetry applicability semantics.** Keep `allocations` documented as
  a logical workspace/materialization event count. Distinguish zero from
  not-applicable for workers, chunks, dispatches, copies, output writes and
  structured Jacobian work. Add an allocator hook only as explicit opt-in.
- [ ] **Process-isolated policy sweep.** Repeat Sequential/Parallel/Auto with
  explicit worker counts and separate callback/full-solve summaries. Preserve
  the safe Auto fallback; no portable crossover criterion is promised yet.
- [ ] **Bounded release jobs.** Split long continuation, toolchain and policy
  campaigns into selectable jobs with duration estimates. Interrupted or empty
  jobs must be recorded as incomplete rather than passed.

### P2 - Statistical and performance evidence

- [ ] **Matched statistical candidate baseline.** After the next
  performance-related change, repeat the archived three-group campaign on the
  same host, profile, toolchain, worker configuration and workload matrix.
  Define hard thresholds only from the matched pair, using confidence
  intervals plus absolute materiality floors.
- [ ] **Large Dense attribution extension.** Optionally repeat the matched
  Dense AOT attribution at `n=1024/2048`, preserving trajectory, initial step,
  Jacobian refresh and factorization counters. Do not modify the Dense backend
  based on an unmatched wall-clock result.
- [ ] **Legacy/reference metadata.** Capture the remaining old-Radau reference
  metadata and maintain independent numerical checks when comparing old and
  new implementations. Do not use old fixed-step timings as a performance
  gate for the adaptive solver.
- [ ] **Shared compatibility sweep.** Run the agreed shared-code compatibility
  gates after changes to symbolic-IVP, AOT lifecycle, linear backends or public
  facades, then archive the result with the applicable toolchain metadata.

Production status at this checkpoint: the supported symbolic and AOT routes
are release-ready for the documented Dense/Sparse/Banded scope, while the
items above remain explicit follow-up work rather than hidden assumptions.

## 2026-10-11 Full Release Test Gate

- [x] Run every test under `numerical::Radau`, including ignored stories, in
  release with one test thread. Result: `180 passed; 0 failed; 0 ignored`.
- [x] Confirm the pinned SciPy parity stories, AOT lifecycle and process-
  isolated handoff all execute in this pass. All completed successfully.
- [x] Confirm compact report status: 48 Markdown artifacts in
  `test_reports/Radau_release_manual/all_tests_20261011T193922Z/`, including
  current reports and archives, all report `status: passed`.

Release log:
`test_reports/Radau_release_manual/all_tests_20261011T193922Z/technical/radau_all_tests.log`.
This closes the current Radau release-test gate. The P1/P2 items above remain
future API-scope, telemetry-QoL, or optional statistical-baseline work; they
were not required by this correctness/fidelity release pass.

## 2026-10-23 IVP Symbolic Follow-up Review

- [x] Verify the public Radau four-mode contract end-to-end, not only through
  internal telemetry helpers: `Off`, `Counters`, `Timings` and `Detailed` all
  preserve the same numerical result; counter-only and timing-only maps remain
  disjoint, while `Detailed` returns both. Covered by
  `tests::api::public_solver_telemetry_modes_obey_four_mode_contract`.
- [x] Correct the `UniversalODESolver` production Radau telemetry forwarding:
  default is `Off`, and the selected four-mode value is passed into
  `RadauConfig`. Configuration contract and non-test `cargo check --lib` are
  recorded in `RADAU_STORY_TESTS.md` (2026-10-23).
- [x] **Compact ExprLegacy Jacobian callback preparation.** `LambdifyPlan` now
  compiles only structural nonzeros and uses row offsets for Dense output;
  Dense/Sparse/Banded output contracts remain unchanged. Debug layout parity
  and compiled-closure-count coverage passed. Release paired preparation A/B
  on DiffusionChain reduced callback preparation by `31.5%` at `n=1024` and
  `34.3%` at `n=2048`; retained Jacobian closure slots fell by `99.7%` and
  `99.9%`, respectively. Detailed results and limitations are in
  `RADAU_STORY_TESTS.md` (2026-10-23). This proves a large cold callback-plan
  improvement, not a full `RadauSolver::prepare` or end-to-end solve speedup;
  full-solve claims remain open until matched stage evidence is collected.
- [ ] Do not prioritize Dense callback optimization from the current large
  Dense AOT story: at `n=512`, linear work is `96.8-97.0%` of full-solve wall
  time, while callbacks are below `1%`. Any Dense full-solve optimization must
  target the linear/Newton path unless new stage evidence changes this split.
- [ ] The Banded callback path still constructs a band pattern per call, and
  parallel evaluation materializes a temporary value vector (now only for
  compact nonzero Jacobian entries). The previous per-call copy of the full
  band-entry list was removed as part of compact Expr evaluation. Measure the
  remaining costs in a matched full-solve workload before changing them;
  current reports do not establish that they are material.

## 2026-10-23 Expr Coordinate Jacobian Decision

- [x] For ExprLegacy Lambdify with the analytic Jacobian source and no explicit
  `.with_jacobian(...)`, derive `df/dy` through the shared coordinate-form
  Expr builder. Sparse uses dependency filtering and Banded uses the
  bandwidth-aware builder with out-of-band validation. Dense keeps dense
  numeric output while avoiding a dense symbolic derivative matrix.
- [x] Preserve explicit Jacobian precedence, requested FiniteDifference, and
  AOT's explicit-Jacobian contract. Keep AtomViewNative on its existing shared
  Atom path.
- [x] Add public API parity tests across Dense/Sparse/Banded and verify that
  FiniteDifference remains selected when requested. Export the derivative
  preparation stage as `symbolic_jacobian_ms` in the public telemetry map.
- [x] Add a large release A/B story covering differentiation, callback
  compilation, public `RadauSolver::prepare`, and complete solve. On
  DiffusionChain `n=256..1024`, seven interleaved Sparse/Banded pairs showed
  `69.0-88.1%` lower preparation time and `63.5-85.7%` lower prepare+solve
  time, with exact final-state parity and matching discrete solver counters.
  Full results are in `RADAU_STORY_TESTS.md` and the archived report under
  `test_reports/Radau_Expr_Coordinate_Jacobian/release/`.
- [ ] Extend the same full-solve check to a large nonlinear workload before
  generalizing this measured gain beyond structured DiffusionChain systems.

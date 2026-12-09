# Stiff API

## Post-Solve Dense Queries

For BDF and LSODE2, `StiffSolverRequest.bdf(...)` and
`StiffSolverRequest.lsode2(...)` forward an optional `dense_history_max_bytes`
setting to the native solver. After `prepared.solve()`, call
`prepared.sample_dense_history_at(times)` to evaluate the retained native
polynomial history; `prepared.dense_history_info()` reports its byte usage and
retained time interval. The byte budget is required to be positive and bounds
retained segments; queries outside the interval still in memory fail with a
typed postprocessing error. No history is retained by default. Radau already
provides its own dense-output solution object; this history option is specific
to BDF and LSODE2.

Stiff requests preserve each method's output contract. BDF and native LSODE2
accept either `sample_count` or `sample_times` and expose native Nordsieck
samples separately from the accepted-step trajectory. LSODE2 bridge/probe
routes reject this native-only output mode. Radau requests use
`output="sampled"` with either `sample_count` or `sample_times` and evaluate
through collocation dense output. Backward Euler instead offers explicit
post-solve piecewise-linear resampling over its retained trajectory; it does
not alter the fixed-step solve. None of these options constrain adaptive
internal steps or add RHS/Jacobian evaluations.

For pre-preparation named-expression aliases across all four IVP routes, see
the [symbolic substitutions guide](SYMBOLIC_SUBSTITUTIONS_GUIDE_EN.md).

`StiffSolverRequest` is a Python facade over the Rust StiffAPI. It centralizes
common route selection and native solve dispatch without converting the four
solver families into a lowest-common-denominator solver. Each request is built
with the selected solver's own numerical controls, then prepared and solved by
Rust. Results retain their ordinary solver-specific Python type.

## Shared options and presets

Use `SolverOptions` for the shared symbolic frontend, Lambdify/AOT execution,
matrix layout, callback scheduling, telemetry and logging controls. Use a
`StiffPreset` when a reusable profile should override only selected shared
axes. Preset composition and applicability are validated by the Rust core;
unsupported combinations raise typed exceptions rather than being silently
changed.

Inspect the built-in profiles with `StiffPreset.catalog()` and the exact
overrides/applicability of a composed profile with `preset.describe()`. The
`fields_changed` list is the authoritative set of changed axes; unset axes keep
the selected native solver's defaults. Composition rejects two profiles that
set the same axis instead of implementing a hidden last-writer-wins rule.

```python
from rustedscithe import Expr, SolverOptions, StiffPreset, StiffSolverRequest

request = StiffSolverRequest.bdf(
    [Expr.parse("-rate*y")],
    ["y"],
    "t",
    [1.0],
    0.0,
    1.0,
    max_step=0.05,
    parameters=["rate"],
    parameter_values=[0.7],
    options=SolverOptions(telemetry="detailed"),
)
prepared = request.prepare(StiffPreset.solve_1d())
solution = prepared.solve()
print(solution.states()[-1])
print(solution.telemetry_report())
```

`prepare()` consumes a request exactly once. It returns a native prepared
facade; `solve()` performs native dispatch and returns the selected solver's
detached result. In a configuration-driven application, choose the
solver-specific request factory when constructing the calculation, then keep
the prepared object behind the application's solver boundary. Python does not
reimplement numerical stepping or callback scheduling.

## Hard state bounds

`prepare(lower_bounds=..., upper_bounds=...)` optionally applies component-wise
hard limits to BDF, Radau, Backward Euler and LSODE2. Each list has one entry per
state; use `None` for an unbounded side. Bounds are validated before the first
numerical callback. An invalid initial or trial state produces a typed error;
the facade does not clip or project values. Omitting both arguments preserves
the native route behavior and adds no bound checks. Lists containing only
`None` are normalized to the same disabled path.

```python
request = StiffSolverRequest.bdf(
    [Expr.parse("-y")], ["y"], "t", [1.0], 0.0, 0.1, 0.01
)
prepared = request.prepare(lower_bounds=[0.0], upper_bounds=[1.0])
solution = prepared.solve()
```

After a solve, `PreparedStiffSolver.status` exposes the selected solver's
native status when available. `trajectory_arrays()` explicitly copies the
retained BDF, Backward Euler or LSODE2 trajectory into owned NumPy arrays with
shapes `(time_points,)` and `(time_points, state_variables)`. Radau keeps output
on `RadauSolution`; use its sampling methods instead. Calling
`trajectory_arrays()` before a trajectory exists raises a typed configuration
error.

`telemetry_snapshot()` returns a solver-tagged mapping: `solver` and `mode` are
at the top level, while the selected solver's native counters, timings, report
and AOT details remain nested under its solver key. Metric names are not merged
across solver families. Radau telemetry is obtained from the `RadauSolution`
returned by `solve()`.

`solve_with_report()` is the explicit diagnostic alternative to `solve()`. It
returns a mapping containing `solve_id`, `completed`, scope-labelled telemetry,
and either the ordinary solver result or a typed error summary (`category`,
`native_kind`, message and source chain). On failure, an available trajectory
is returned separately as `partial_trajectory` with `diagnostic_only=True`;
it is never placed in the successful `result` field. The `solve_id` is repeated
in the telemetry and partial-trajectory mappings. `event_occurrences` is reset
and captured for this attempt (`None` when the selected route has no event
monitor). Python callback exceptions, when present, are retained in
`python_callback_error`. Pass a `CancellationToken` to request cooperative
cancellation from another Python thread; the native solve releases the GIL
while running and Python callbacks reattach it as needed. The report's
`cancellation` field distinguishes a request observed by the solver from a
request arriving after completion. This is not a hard timeout: keep the
external supervisor timeout as the final process-level limit.

`StiffPostprocessPlan` is a thin Python builder over the core Rust output plan.
It can write CSV/text, a compact report, Plotters/Gnuplot images or a terminal
plot. `prepared.postprocess(plan, axis_name, variable_names)` applies it to
retained BDF, Backward Euler or LSODE2 data. For Radau, call
`RadauSolution.postprocess(plan, sample_times, axis_name, variable_names)`;
the caller chooses explicit sample times because Radau owns dense/sampled
output on its detached solution. The return mapping reports each action's
`status`, path and optional message; optional Gnuplot absence is reported as
`skipped`, not treated as a solve failure.

`restart(t0, y0, t_end)` starts a new segment on the same prepared solver and
returns the ordinary solver-specific solution object. Symbolic preparation,
AOT artifacts and shared policy remain attached to the native instance.

Fresh parameterized solves use the common `solve_with_parameter_values(y0,
values)` or `solve_with_parameter_values_in_interval(t0, y0, t_end, values)`
methods. Both start a new initial-value solve and retain prepared symbolic/AOT
resources. The first keeps the configured interval; the second changes it.
When only the initial state changes on the configured interval, use
`solve_with_initial_state(y0)`. Use
`solve_with_initial_state_in_interval(t0, y0, t_end)` when the interval also
changes. Both keep the current parameter binding and prepared route while
resetting integrator history. These are fresh solves, not parameter or time
continuation.

Time-segment continuation remains solver-specific:

- `continue_bdf_with_parameters(values, t_end)` advances from BDF's last
  accepted point and resets its multistep numerical history.
- `continue_backward_euler(t_end, parameter_values=None)` extends the current
  trajectory and optionally rebinds parameters.
- `continue_lsode2_with_parameters(values, t_end)` starts at LSODE2's last
  successful endpoint, rebinds values and delegates the segment reset to its
  native restart path.

Each time-segment method returns the ordinary solver-specific result. Calling
one on the wrong prepared solver raises a typed unsupported-route error. Radau
fresh solves use the same facade-level `solve_with_parameter_values` methods as
the other solver families.

## Solver-specific controls

- `StiffSolverRequest.bdf(...)` keeps BDF order, first-step, maximum-step and
  work-budget controls. Its result is `BdfSolution`.
- `StiffSolverRequest.radau(...)` takes the initial state as part of the
  request, supports an optional analytic Jacobian, `output="dense"` for
  arbitrary interpolation, and `output="sampled", sample_times=[...]` to
  retain only requested output points. Sampled output can be queried only at
  those times. Its result is `RadauSolution`; Radau logging is currently
  unsupported and a non-off logging request is rejected.
- `StiffSolverRequest.backward_euler(...)` retains the fixed-step `h` and
  Newton controls. If `h` is omitted, the native solver's existing heuristic
  remains in effect. Its result is `BackwardEulerSolution`.
- `StiffSolverRequest.lsode2(...)` keeps `method="bdf"`, `"adams"` or
  `"auto"` independent from `native_execution="native"`, `"bridge"` or
  `"probe_before_bridge"`. Its result is `Lsode2Solution`. The factory accepts
  either symbolic equations or a pair of `residual_callback(time, state)` and
  `jacobian_callback(time, state)` callables. Python callbacks are Lambdify-only;
  AOT cannot embed Python callables, and inferred band width requires symbolic
  equations. For a banded callback route, provide both `band_lower` and
  `band_upper` in `SolverOptions`. Callback exceptions are surfaced as
  `CallbackError` with the original Python exception as `__cause__`.

All symbolic factories validate declared state, time and parameter names before
native preparation. Declared parameters require matching finite values where
the selected solver needs an initial binding. AOT toolchain, artifact policy
and output location remain explicit in `SolverOptions`; selecting AOT may
invoke an external compiler during native preparation.

## Telemetry and errors

`prepared.telemetry_mode` reports the effective native collection mode. The
detached result exposes that solver's counters, timing data, AOT provenance and
diagnostics using its established API. These fields are intentionally not
flattened into a synthetic common schema because native counters and timing
scopes differ by solver. Typed native failures are mapped through the existing
Python solver exception hierarchy with solver/route context preserved.

`restart()` changes the interval and initial state without rebinding parameters.
Use the fresh parameterized solve shortcuts when both parameter values and
initial conditions need to change.

Runnable application examples are `examples/stiff_api_solver_selection.py`
(four-family selection and output plan) and `examples/stiff_api_restart.py`
(prepared BDF restart). `examples/stiff_api_solver_lifecycle.py` demonstrates native
time-segment continuation for BDF/BE/LSODE2 and a fresh parameterized Radau
solve, while `examples/stiff_api_reaction_chain.py`
selects among the stiff solvers for an exact two-species reaction chain. They
print results for orientation; they are not performance benchmarks.
`examples/stiff_api_parameter_rebind.py` also demonstrates a fresh solve with
a replacement initial state across all four solver routes.

## Localized Events (Pilot)

The prepared StiffAPI exposes native scalar-event localization for Radau,
Backward Euler and LSODE2's `native_solve` route. Configure
`IvpEvent(id, expression, direction,
terminal=False)` with `IvpEventOptions(time_tolerance, ...)` through
`prepared.try_set_events(...)`; after a solve, `prepared.event_occurrences`
returns the bounded occurrences for that attempt. Clear the monitor with
`prepared.clear_events()`. Event expressions use the native Expr evaluator and
are independent of the RHS AOT/Lambdify route. BDF uses its accepted-step
Nordsieck interpolant; after a terminal root its internal history is ahead of
the published root, so continue only from a fresh solve. LSODE2 bridge and
probe routes report `event_capability == "unsupported"` and reject event
setup instead of silently ignoring it. A terminal LSODE2 event truncates the
published trajectory and sets status `finished_native_terminal_event`; because
its internal multistep history remains at the accepted step endpoint, this
result cannot be continued. Use an explicit fresh restart for another segment.
See `examples/stiff_api_events.py`. Event detection brackets accepted-step
endpoint sign changes; tangencies or multiple roots inside one
accepted step are not guaranteed to be found.
The same Expr event objects are available on the direct symbolic
`RadauSolver` and `BackwardEulerSolver` wrappers; callback-only Radau does not
accept them because it has no declared symbolic event namespace.

## Transactional Segments

Use `request.prepare_segment_session(initial_time, initial_state,
parameter_values, ...)` when a failed or cancelled candidate must not replace
the last successful result. The request is transferred to the session and is
no longer used separately. Configure optional `IvpEvent` definitions with
`try_set_events`.

`try_advance(t_end, parameter_values, cancellation=None)` starts a candidate
from the last published point and takes the complete replacement parameter
vector. It returns an attempt-report dictionary whose `termination` is
`time_bound_reached` or `terminal_event` on success and `None` on failure or
cancellation. Success publishes the new
arrays, parameters and event occurrences together; failure/cancellation keeps
the previous publication and reports typed error, telemetry and any
diagnostic-only partial trajectory. `last_committed_arrays()` returns `None`
before the first successful segment, then detached NumPy copies of the last
published mesh and solution matrix.
`retry_committed(t_end)` starts a fresh attempt from the saved point and
parameters; committed event hits are available as `committed_event_occurrences`.

A pre-requested `CancellationToken` stops the candidate before applying its
state or parameter binding. The contract is transactional for published state,
not bit-exact rollback of hidden BDF/LSODE2 multistep or controller history:
after failure, the next segment is a fresh numerical restart. Existing
mutating `PreparedStiffSolver` methods retain their prior semantics.

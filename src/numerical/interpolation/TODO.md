# Interpolation and Trajectory Sampling TODO

## Shared IVP Sampling Primitives (implemented, 2026-12-09)

- [x] Add solver-independent validation/building of a requested sample grid:
  uniform count over a finite interval or caller-provided finite, ordered
  times. Define endpoint inclusion, duplicate-time, single-point interval,
  forward/backward direction and overflow behavior explicitly.
- [x] Provide reusable primitives for locating requested times in accepted
  intervals and filling row-oriented multivariate output. Keep per-component
  evaluation on one shared set of interval indices; reuse buffers and avoid
  per-sample heap allocations.
- [x] Keep interpolation policy explicit in the result. Solver-native dense
  evaluators remain owned by solver modules; this shared module must not
  pretend linear/PCHIP postprocessing is equivalent to native dense output.
- [x] Do not extrapolate by default. Early termination returns only requested
  times within the reached interval; gaps/segment boundaries must not be
  interpolated across unless a caller explicitly selects such a policy.
- [x] Test scalar and multicomponent data, both time directions, exact node
  reuse, invalid/nonfinite/unsorted requests, and invariant-preserving linear
  interpolation. Assess parallel execution only after profiling; initial
  implementation should be deterministic and allocation-conscious.
- [x] Keep source-point reduction (`select_points`) as a separate future API:
  it selects original rows and must not be conflated with resampling onto new
  times. The explicit `trajectory_normalization` API now provides both
  uniform, curvature-ranked and gradient-aware source-row selection alongside
  automatic uniform-grid linear upsampling when the requested size is larger.

Implemented in `trajectory_sampling.rs`: `SampleGrid`, `SampleGridCursor` and
explicit `linear_resample`. Tests cover malformed grids, both directions,
subintervals, exact nodes, and no-extrapolation behavior. Solver-native dense
evaluation remains owned by each solver. `trajectory_normalization.rs` adds an
explicit post-solve point-count adapter for already materialized trajectories;
its linear interpolation is not presented as solver-native dense output.

## Automatic Trajectory Normalization (implemented, 2026-12-09)

- [x] Automatically choose interpolation when `target_count` is larger and
  original-row reduction when it is smaller; preserve the trajectory and its
  endpoints without mutating solver output.
- [x] Provide uniform, curvature-ranked and state-space gradient-aware point
  selection. Selection is deterministic, component-normalized and falls back
  to uniform indices for a constant path.
- [x] Expose the operation in Rust and Python, with tests for sharp transitions,
  constant states, both time directions and requested count.
- [x] Keep this an explicit data-preparation API, not an implicit solver
  postprocess stage. Upsampling remains piecewise-linear and does not promise
  invariant preservation.

## Bounded Native Dense History for BDF and LSODE2 (implemented, 2026-12-09)

- [x] Add an opt-in byte-budgeted history of accepted native polynomial
  segments. `None` remains the default and performs no coefficient copying or
  history allocation in the step path.
- [x] Support BDF product-form and LSODE2 Nordsieck segments; permit queries
  after solve and return the exact retained interval when older segments were
  evicted. Queries outside that interval return a typed error.
- [x] Do not let history allocation/budget exhaustion fail or alter the solve;
  expose stopped/failed state and retained-byte/eviction metadata.
- [x] Carry configuration and query APIs through StiffAPI and Python. Validate
  that standalone and facade routes do not retain history unless requested.
- [x] Before release, complete the full Debug IVP suite, Python contract suite
  and Debug example matrix; record any unrelated pre-existing failures without
  masking them. Debug IVP: 1,028 passed; Python contract: 408 passed, 2 skipped;
  137 non-interactive examples passed and all 149 example targets compile.
  Twelve intentionally interactive animation/viewer examples were compile-checked
  but not held open during the unattended run.

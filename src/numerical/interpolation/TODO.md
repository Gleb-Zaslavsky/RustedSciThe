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
  times.

Implemented in `trajectory_sampling.rs`: `SampleGrid`, `SampleGridCursor` and
explicit `linear_resample`. Tests cover malformed grids, both directions,
subintervals, exact nodes, and no-extrapolation behavior. Solver-native dense
evaluation remains owned by each solver.

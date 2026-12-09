# Trajectory Normalization

`normalize_trajectory` reshapes an already computed, row-oriented trajectory
to a requested number of time samples. It does not rerun an IVP solver and does
not alter the original result.

```python
from rustedscithe import normalize_trajectory

# times: (n,), states: (n, state_count)
normalized = normalize_trajectory(times, states, target_count=256)
print(normalized.operation)
dataset_times = normalized.times_array()
dataset_states = normalized.states_array()
```

When increasing the number of points, the function creates a uniform grid and
uses piecewise-linear interpolation. When reducing points, `downsample="uniform"`
selects approximately uniform source rows, while the default
`downsample="curvature"` favors rows with larger component-scale-normalized
local deviation from linear behavior. Both reduction policies preserve the
first and last points and the input time direction. The result reports the
operation (`unchanged`, `linear_interpolation`, `uniform_point_selection`,
`curvature_point_selection`, or `gradient_aware_point_selection`).

For state trajectories where steep changes should receive more retained
samples, use `downsample="gradient_aware"`. It selects original rows at
approximately uniform cumulative distance in component-scale-normalized state
space; constant trajectories fall back to uniform-in-index selection.

This is a dataset-normalization utility, not solver-native dense output.
Upsampling is linear and may not preserve invariants or sharp features between
the original points; use a solver's native sampling API when its method-specific
dense interpolant is required. The source must have finite, strictly monotone
times and finite state values. Extrapolation is not performed.

Run the example with `python examples/trajectory_normalization.py` from
`bindings/python/`.

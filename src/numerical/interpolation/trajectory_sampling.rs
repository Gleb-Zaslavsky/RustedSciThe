//! Validated output-time grids and allocation-free routing of samples to
//! accepted integration intervals.
//!
//! This module deliberately does not interpolate state values. Each solver
//! evaluates the returned sample range with its own dense-output method.

use nalgebra::DMatrix;
use std::ops::Range;

/// A strictly monotone set of requested output times inside a solve interval.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleGrid {
    times: Vec<f64>,
    start: f64,
    end: f64,
}

impl SampleGrid {
    /// Build `count` evenly spaced samples including both endpoints.
    pub fn uniform(start: f64, end: f64, count: usize) -> Result<Self, SampleGridError> {
        validate_interval(start, end)?;
        if count < 2 {
            return Err(SampleGridError::UniformCountTooSmall { count });
        }
        let mut times = Vec::new();
        times
            .try_reserve_exact(count)
            .map_err(|_| SampleGridError::AllocationFailed { count })?;
        let denominator = (count - 1) as f64;
        let delta = end - start;
        for i in 0..count {
            // Assign endpoints exactly; interior arithmetic avoids cumulative drift.
            let time = if i == 0 {
                start
            } else if i + 1 == count {
                end
            } else {
                start + delta * (i as f64 / denominator)
            };
            if !time.is_finite() {
                return Err(SampleGridError::GeneratedTimeNonFinite { index: i });
            }
            times.push(time);
        }
        Self::explicit_for_interval(times, start, end)
    }

    /// Validate caller-provided times against the solve interval.
    ///
    /// Times must be strictly ordered in the same direction as integration,
    /// finite, non-empty, and within `[start, end]` (direction-aware).
    pub fn explicit(times: Vec<f64>, start: f64, end: f64) -> Result<Self, SampleGridError> {
        validate_interval(start, end)?;
        Self::explicit_for_interval(times, start, end)
    }

    fn explicit_for_interval(
        times: Vec<f64>,
        start: f64,
        end: f64,
    ) -> Result<Self, SampleGridError> {
        if times.is_empty() {
            return Err(SampleGridError::Empty);
        }
        let forward = end > start;
        for (index, &time) in times.iter().enumerate() {
            if !time.is_finite() {
                return Err(SampleGridError::TimeNonFinite { index });
            }
            if (forward && (time < start || time > end))
                || (!forward && (time > start || time < end))
            {
                return Err(SampleGridError::TimeOutsideInterval {
                    index,
                    time,
                    start,
                    end,
                });
            }
            if index > 0 {
                let prev = times[index - 1];
                let ordered = if forward { time > prev } else { time < prev };
                if !ordered {
                    return Err(SampleGridError::NotStrictlyOrdered {
                        index,
                        previous: prev,
                        current: time,
                    });
                }
            }
        }
        Ok(Self { times, start, end })
    }

    #[inline]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    #[inline]
    pub fn interval(&self) -> (f64, f64) {
        (self.start, self.end)
    }

    #[inline]
    pub fn cursor(&self) -> SampleGridCursor<'_> {
        SampleGridCursor {
            grid: self,
            next: 0,
            previous_end: None,
        }
    }
}

/// Resample an already materialized row-oriented trajectory with piecewise
/// linear interpolation. This is intentionally separate from solver-native
/// dense sampling: callers choose it explicitly and no extrapolation occurs.
///
/// `values[(i, j)]` is variable `j` at `source_times[i]`; the returned matrix
/// has shape `(sample_grid.len(), values.ncols())`.
pub fn linear_resample(
    source_times: &[f64],
    values: &DMatrix<f64>,
    sample_grid: &SampleGrid,
) -> Result<DMatrix<f64>, LinearResampleError> {
    if source_times.len() != values.nrows() {
        return Err(LinearResampleError::RowCountMismatch {
            times: source_times.len(),
            rows: values.nrows(),
        });
    }
    if source_times.is_empty() {
        return Err(LinearResampleError::EmptySource);
    }
    for (index, &time) in source_times.iter().enumerate() {
        if !time.is_finite() {
            return Err(LinearResampleError::SourceTimeNonFinite { index });
        }
        if index > 0 {
            let previous = source_times[index - 1];
            let forward = sample_grid.end > sample_grid.start;
            if (forward && time <= previous) || (!forward && time >= previous) {
                return Err(LinearResampleError::SourceTimesNotStrictlyOrdered {
                    index,
                    previous,
                    current: time,
                });
            }
        }
    }
    let forward = sample_grid.end > sample_grid.start;
    let requested_start = sample_grid.times[0];
    let requested_end = sample_grid.times[sample_grid.len() - 1];
    let source_start = source_times[0];
    let source_end = source_times[source_times.len() - 1];
    if source_times.len() == 1 {
        if sample_grid.times.iter().any(|&time| time != source_start) {
            return Err(LinearResampleError::SourceDoesNotCoverGrid {
                source_start,
                source_end,
                grid_start: requested_start,
                grid_end: requested_end,
            });
        }
        let mut output = DMatrix::zeros(sample_grid.len(), values.ncols());
        for row in 0..sample_grid.len() {
            for column in 0..values.ncols() {
                output[(row, column)] = values[(0, column)];
            }
        }
        return Ok(output);
    }
    if (forward && (source_start > requested_start || source_end < requested_end))
        || (!forward && (source_start < requested_start || source_end > requested_end))
    {
        return Err(LinearResampleError::SourceDoesNotCoverGrid {
            source_start,
            source_end,
            grid_start: requested_start,
            grid_end: requested_end,
        });
    }

    let mut lower_indices = Vec::new();
    lower_indices
        .try_reserve_exact(sample_grid.len())
        .map_err(|_| LinearResampleError::AllocationFailed {
            count: sample_grid.len(),
        })?;
    let mut lower = 0usize;
    for (sample_index, &time) in sample_grid.times.iter().enumerate() {
        while lower + 1 < source_times.len() - 1
            && if forward {
                source_times[lower + 1] < time
            } else {
                source_times[lower + 1] > time
            }
        {
            lower += 1;
        }
        lower_indices.push(lower);
        if sample_index > 0 {
            debug_assert!(if forward {
                sample_grid.times[sample_index] > sample_grid.times[sample_index - 1]
            } else {
                sample_grid.times[sample_index] < sample_grid.times[sample_index - 1]
            });
        }
    }

    let mut output = DMatrix::zeros(sample_grid.len(), values.ncols());
    for column in 0..values.ncols() {
        for (row, (&time, &lower)) in sample_grid
            .times
            .iter()
            .zip(lower_indices.iter())
            .enumerate()
        {
            let left_time = source_times[lower];
            if time == left_time {
                output[(row, column)] = values[(lower, column)];
                continue;
            }
            let upper = lower + 1;
            let right_time = source_times[upper];
            if time == right_time {
                output[(row, column)] = values[(upper, column)];
                continue;
            }
            let fraction = (time - left_time) / (right_time - left_time);
            output[(row, column)] = values[(lower, column)]
                + fraction * (values[(upper, column)] - values[(lower, column)]);
        }
    }
    Ok(output)
}

#[derive(Clone, Debug, PartialEq)]
pub enum LinearResampleError {
    RowCountMismatch {
        times: usize,
        rows: usize,
    },
    EmptySource,
    SourceTimeNonFinite {
        index: usize,
    },
    SourceTimesNotStrictlyOrdered {
        index: usize,
        previous: f64,
        current: f64,
    },
    SourceDoesNotCoverGrid {
        source_start: f64,
        source_end: f64,
        grid_start: f64,
        grid_end: f64,
    },
    AllocationFailed {
        count: usize,
    },
}

impl std::fmt::Display for LinearResampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot linearly resample trajectory: {self:?}")
    }
}

impl std::error::Error for LinearResampleError {}

/// Stateful, allocation-free cursor that assigns every requested time to one
/// accepted interval. Intervals are consumed in integration order and may
/// share endpoints; a grid point on a shared endpoint is returned only once.
pub struct SampleGridCursor<'a> {
    grid: &'a SampleGrid,
    next: usize,
    previous_end: Option<f64>,
}

impl SampleGridCursor<'_> {
    /// Return indices in the grid belonging to `[step_start, step_end]` for
    /// the first step and `(step_start, step_end]` thereafter.
    pub fn take_interval(
        &mut self,
        step_start: f64,
        step_end: f64,
    ) -> Result<Range<usize>, SampleGridError> {
        if !step_start.is_finite() || !step_end.is_finite() {
            return Err(SampleGridError::StepEndpointNonFinite {
                start: step_start,
                end: step_end,
            });
        }
        if step_start == step_end {
            return Err(SampleGridError::ZeroLengthStep { time: step_start });
        }
        let forward = self.grid.end > self.grid.start;
        if (forward && step_end < step_start) || (!forward && step_end > step_start) {
            return Err(SampleGridError::StepDirectionMismatch {
                start: step_start,
                end: step_end,
            });
        }
        if let Some(previous_end) = self.previous_end {
            if step_start != previous_end {
                return Err(SampleGridError::DiscontinuousSteps {
                    expected_start: previous_end,
                    actual_start: step_start,
                });
            }
        } else if step_start != self.grid.start {
            return Err(SampleGridError::FirstStepDoesNotStartAtGridStart {
                expected: self.grid.start,
                actual: step_start,
            });
        }

        let first = self.next;
        while self.next < self.grid.len() {
            let time = self.grid.times[self.next];
            let inside = if forward {
                time <= step_end
            } else {
                time >= step_end
            };
            if !inside {
                break;
            }
            // The first point on the integration interval is included once.
            if first == 0 || time != step_start {
                self.next += 1;
            } else {
                break;
            }
        }
        self.previous_end = Some(step_end);
        Ok(first..self.next)
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.next == self.grid.len()
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.grid.len() - self.next
    }
}

fn validate_interval(start: f64, end: f64) -> Result<(), SampleGridError> {
    if !start.is_finite() || !end.is_finite() {
        return Err(SampleGridError::IntervalEndpointNonFinite { start, end });
    }
    if start == end {
        return Err(SampleGridError::ZeroLengthInterval { time: start });
    }
    if !(end - start).is_finite() {
        return Err(SampleGridError::IntervalSpanNonFinite { start, end });
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub enum SampleGridError {
    IntervalEndpointNonFinite {
        start: f64,
        end: f64,
    },
    IntervalSpanNonFinite {
        start: f64,
        end: f64,
    },
    ZeroLengthInterval {
        time: f64,
    },
    UniformCountTooSmall {
        count: usize,
    },
    AllocationFailed {
        count: usize,
    },
    GeneratedTimeNonFinite {
        index: usize,
    },
    Empty,
    TimeNonFinite {
        index: usize,
    },
    TimeOutsideInterval {
        index: usize,
        time: f64,
        start: f64,
        end: f64,
    },
    NotStrictlyOrdered {
        index: usize,
        previous: f64,
        current: f64,
    },
    StepEndpointNonFinite {
        start: f64,
        end: f64,
    },
    ZeroLengthStep {
        time: f64,
    },
    StepDirectionMismatch {
        start: f64,
        end: f64,
    },
    DiscontinuousSteps {
        expected_start: f64,
        actual_start: f64,
    },
    FirstStepDoesNotStartAtGridStart {
        expected: f64,
        actual: f64,
    },
}

impl std::fmt::Display for SampleGridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid IVP sample grid: {self:?}")
    }
}

impl std::error::Error for SampleGridError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn routed(grid: &SampleGrid, steps: &[(f64, f64)]) -> Vec<f64> {
        let mut cursor = grid.cursor();
        let mut result = Vec::with_capacity(grid.len());
        for &(start, end) in steps {
            let range = cursor.take_interval(start, end).unwrap();
            result.extend_from_slice(&grid.times()[range]);
        }
        assert!(cursor.is_complete());
        result
    }

    #[test]
    fn uniform_grid_includes_exact_endpoints_without_cumulative_drift() {
        let grid = SampleGrid::uniform(0.1, 1.0, 4).unwrap();
        assert_eq!(grid.times().first(), Some(&0.1));
        assert_eq!(grid.times().last(), Some(&1.0));
        assert!((grid.times()[1] - 0.4).abs() < 1e-15);
        assert!((grid.times()[2] - 0.7).abs() < 1e-15);
    }

    #[test]
    fn explicit_grid_accepts_single_point_and_backward_order() {
        assert_eq!(SampleGrid::explicit(vec![0.5], 0.0, 1.0).unwrap().len(), 1);
        let grid = SampleGrid::explicit(vec![1.0, 0.5, 0.0], 1.0, 0.0).unwrap();
        assert_eq!(
            routed(&grid, &[(1.0, 0.7), (0.7, 0.0)]),
            vec![1.0, 0.5, 0.0]
        );
    }

    #[test]
    fn cursor_assigns_shared_step_endpoints_once_and_allows_empty_steps() {
        let grid = SampleGrid::explicit(vec![0.0, 0.25, 0.5, 0.75, 1.0], 0.0, 1.0).unwrap();
        assert_eq!(
            routed(&grid, &[(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]),
            vec![0.0, 0.25, 0.5, 0.75, 1.0]
        );
        let grid = SampleGrid::explicit(vec![0.0, 1.0], 0.0, 1.0).unwrap();
        assert_eq!(
            routed(&grid, &[(0.0, 0.2), (0.2, 0.7), (0.7, 1.0)]),
            vec![0.0, 1.0]
        );
    }

    #[test]
    fn cursor_reports_reached_prefix_after_early_stop() {
        let grid = SampleGrid::uniform(0.0, 1.0, 5).unwrap();
        let mut cursor = grid.cursor();
        let first = cursor.take_interval(0.0, 0.3).unwrap();
        let second = cursor.take_interval(0.3, 0.6).unwrap();
        assert_eq!(&grid.times()[first], &[0.0, 0.25]);
        assert_eq!(&grid.times()[second], &[0.5]);
        assert_eq!(cursor.remaining(), 2);
    }

    #[test]
    fn rejects_invalid_grids_and_discontinuous_or_wrong_direction_steps() {
        assert!(matches!(
            SampleGrid::uniform(0.0, 1.0, 1),
            Err(SampleGridError::UniformCountTooSmall { .. })
        ));
        assert!(matches!(
            SampleGrid::explicit(vec![], 0.0, 1.0),
            Err(SampleGridError::Empty)
        ));
        assert!(matches!(
            SampleGrid::explicit(vec![0.0, 0.0], 0.0, 1.0),
            Err(SampleGridError::NotStrictlyOrdered { .. })
        ));
        assert!(matches!(
            SampleGrid::explicit(vec![0.0, f64::NAN], 0.0, 1.0),
            Err(SampleGridError::TimeNonFinite { .. })
        ));
        assert!(matches!(
            SampleGrid::explicit(vec![-1.0], 0.0, 1.0),
            Err(SampleGridError::TimeOutsideInterval { .. })
        ));
        let grid = SampleGrid::uniform(0.0, 1.0, 2).unwrap();
        let mut cursor = grid.cursor();
        cursor.take_interval(0.0, 0.5).unwrap();
        assert!(matches!(
            cursor.take_interval(0.4, 1.0),
            Err(SampleGridError::DiscontinuousSteps { .. })
        ));
        let mut cursor = grid.cursor();
        assert!(matches!(
            cursor.take_interval(0.0, -0.5),
            Err(SampleGridError::StepDirectionMismatch { .. })
        ));
    }

    #[test]
    fn linear_resample_handles_multivariate_forward_and_backward_trajectories() {
        let values = DMatrix::from_row_slice(3, 2, &[0.0, 1.0, 1.0, 3.0, 2.0, 5.0]);
        let forward = SampleGrid::uniform(0.0, 2.0, 5).unwrap();
        let output = linear_resample(&[0.0, 1.0, 2.0], &values, &forward).unwrap();
        assert_eq!(output.shape(), (5, 2));
        assert_eq!((output[(0, 0)], output[(0, 1)]), (0.0, 1.0));
        assert_eq!((output[(2, 0)], output[(2, 1)]), (1.0, 3.0));
        assert_eq!((output[(4, 0)], output[(4, 1)]), (2.0, 5.0));
        assert!((output[(1, 0)] - 0.5).abs() < 1e-14);
        assert!((output[(3, 1)] - 4.0).abs() < 1e-14);

        let backward = SampleGrid::uniform(2.0, 0.0, 5).unwrap();
        let reversed = DMatrix::from_row_slice(3, 2, &[2.0, 5.0, 1.0, 3.0, 0.0, 1.0]);
        let output = linear_resample(&[2.0, 1.0, 0.0], &reversed, &backward).unwrap();
        assert_eq!((output[(0, 0)], output[(0, 1)]), (2.0, 5.0));
        assert_eq!((output[(4, 0)], output[(4, 1)]), (0.0, 1.0));
    }

    #[test]
    fn linear_resample_rejects_shape_nonmonotone_and_extrapolation() {
        let grid = SampleGrid::uniform(0.0, 1.0, 3).unwrap();
        let values = DMatrix::from_element(2, 1, 1.0);
        assert!(matches!(
            linear_resample(&[0.0], &values, &grid),
            Err(LinearResampleError::RowCountMismatch { .. })
        ));
        assert!(matches!(
            linear_resample(&[0.0, 0.0], &values, &grid),
            Err(LinearResampleError::SourceTimesNotStrictlyOrdered { .. })
        ));
        let short_grid = SampleGrid::uniform(-0.1, 0.9, 3).unwrap();
        assert!(matches!(
            linear_resample(&[0.0, 1.0], &values, &short_grid),
            Err(LinearResampleError::SourceDoesNotCoverGrid { .. })
        ));
    }

    #[test]
    fn linear_resample_supports_subinterval_and_single_node_exact_samples() {
        let values = DMatrix::from_column_slice(2, 1, &[2.0, 4.0]);
        let subgrid = SampleGrid::explicit(vec![0.25, 0.75], 0.0, 1.0).unwrap();
        let output = linear_resample(&[0.0, 1.0], &values, &subgrid).unwrap();
        assert!((output[(0, 0)] - 2.5).abs() < 1e-14);
        assert!((output[(1, 0)] - 3.5).abs() < 1e-14);

        let point = SampleGrid::explicit(vec![0.5], 0.0, 1.0).unwrap();
        let singleton = DMatrix::from_column_slice(1, 1, &[7.0]);
        assert_eq!(
            linear_resample(&[0.5], &singleton, &point).unwrap()[(0, 0)],
            7.0
        );
        assert!(matches!(
            linear_resample(&[0.5], &singleton, &subgrid),
            Err(LinearResampleError::SourceDoesNotCoverGrid { .. })
        ));
    }
}

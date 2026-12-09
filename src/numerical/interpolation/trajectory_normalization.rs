//! Explicitly normalize an already computed row-oriented trajectory to a
//! requested point count. This does not call or mutate an IVP solver.

use std::error::Error;
use std::fmt;

use nalgebra::DMatrix;

use super::trajectory_sampling::{
    LinearResampleError, SampleGrid, SampleGridError, linear_resample,
};

/// Policy used only when the requested output has fewer points than the input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DownsamplePolicy {
    /// Select indices at approximately equal intervals, always retaining ends.
    Uniform,
    /// Prefer points with the largest local deviation from linear behavior.
    #[default]
    Curvature,
    /// Select nodes approximately uniformly in normalized state-space distance.
    GradientAware,
}

/// Describes which explicit normalization operation produced the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizationOperation {
    Unchanged,
    LinearInterpolation,
    UniformPointSelection,
    CurvaturePointSelection,
    GradientAwarePointSelection,
}

/// Owned row-major-by-time normalized trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedTrajectory {
    times: Vec<f64>,
    states: DMatrix<f64>,
    operation: NormalizationOperation,
}

impl NormalizedTrajectory {
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// `states[(i, j)]` is state component `j` at `times[i]`.
    pub fn states(&self) -> &DMatrix<f64> {
        &self.states
    }

    pub const fn operation(&self) -> NormalizationOperation {
        self.operation
    }
}

/// Normalize a materialized trajectory without changing the numerical solve.
///
/// Automatically selects the operation by comparing `target_count` with the
/// input length. Larger targets use uniform-grid piecewise-linear interpolation;
/// smaller targets select original points according to `downsample`. Equal
/// counts return a copy unchanged. All operations retain endpoints and time
/// direction. Curvature ties and gradient-aware distance quantiles are
/// deterministic.
pub fn normalize_trajectory(
    times: &[f64],
    states: &DMatrix<f64>,
    target_count: usize,
    downsample: DownsamplePolicy,
) -> Result<NormalizedTrajectory, TrajectoryNormalizationError> {
    validate_source(times, states, target_count)?;

    if target_count == times.len() {
        return Ok(NormalizedTrajectory {
            times: times.to_vec(),
            states: states.clone(),
            operation: NormalizationOperation::Unchanged,
        });
    }

    if target_count > times.len() {
        let grid = SampleGrid::uniform(times[0], times[times.len() - 1], target_count)
            .map_err(TrajectoryNormalizationError::Grid)?;
        let values = linear_resample(times, states, &grid)
            .map_err(TrajectoryNormalizationError::LinearInterpolation)?;
        return Ok(NormalizedTrajectory {
            times: grid.times().to_vec(),
            states: values,
            operation: NormalizationOperation::LinearInterpolation,
        });
    }

    let indices = match downsample {
        DownsamplePolicy::Uniform => uniform_indices(times.len(), target_count),
        DownsamplePolicy::Curvature => curvature_indices(times, states, target_count),
        DownsamplePolicy::GradientAware => gradient_indices(times.len(), states, target_count),
    };
    let mut selected_times = Vec::with_capacity(target_count);
    let mut selected_states = DMatrix::zeros(target_count, states.ncols());
    for (row, &source_row) in indices.iter().enumerate() {
        selected_times.push(times[source_row]);
        selected_states
            .row_mut(row)
            .copy_from(&states.row(source_row));
    }
    let operation = match downsample {
        DownsamplePolicy::Uniform => NormalizationOperation::UniformPointSelection,
        DownsamplePolicy::Curvature => NormalizationOperation::CurvaturePointSelection,
        DownsamplePolicy::GradientAware => NormalizationOperation::GradientAwarePointSelection,
    };
    Ok(NormalizedTrajectory {
        times: selected_times,
        states: selected_states,
        operation,
    })
}

fn validate_source(
    times: &[f64],
    states: &DMatrix<f64>,
    target_count: usize,
) -> Result<(), TrajectoryNormalizationError> {
    if times.len() < 2 {
        return Err(TrajectoryNormalizationError::SourceTooShort { rows: times.len() });
    }
    if states.nrows() != times.len() {
        return Err(TrajectoryNormalizationError::RowCountMismatch {
            times: times.len(),
            rows: states.nrows(),
        });
    }
    if states.ncols() == 0 {
        return Err(TrajectoryNormalizationError::EmptyStateDimension);
    }
    if target_count < 2 {
        return Err(TrajectoryNormalizationError::TargetCountTooSmall {
            count: target_count,
        });
    }
    for (index, &time) in times.iter().enumerate() {
        if !time.is_finite() {
            return Err(TrajectoryNormalizationError::TimeNonFinite { index });
        }
    }
    let forward = times[1] > times[0];
    for index in 1..times.len() {
        let previous = times[index - 1];
        let current = times[index];
        if (forward && current <= previous) || (!forward && current >= previous) {
            return Err(TrajectoryNormalizationError::TimesNotStrictlyOrdered {
                index,
                previous,
                current,
            });
        }
    }
    for (index, value) in states.iter().enumerate() {
        if !value.is_finite() {
            return Err(TrajectoryNormalizationError::StateValueNonFinite { index });
        }
    }
    Ok(())
}

fn uniform_indices(source_count: usize, target_count: usize) -> Vec<usize> {
    let denominator = (target_count - 1) as f64;
    let last = (source_count - 1) as f64;
    (0..target_count)
        .map(|index| {
            if index == 0 {
                0
            } else if index + 1 == target_count {
                source_count - 1
            } else {
                ((index as f64 * last / denominator).round() as usize).min(source_count - 1)
            }
        })
        .collect()
}

fn curvature_indices(times: &[f64], states: &DMatrix<f64>, target_count: usize) -> Vec<usize> {
    let interior_count = target_count - 2;
    if interior_count == 0 {
        return vec![0, times.len() - 1];
    }

    let scales = (0..states.ncols())
        .map(|column| {
            states
                .column(column)
                .iter()
                .fold(0.0_f64, |scale, value| scale.max(value.abs()))
                .max(f64::MIN_POSITIVE)
        })
        .collect::<Vec<_>>();
    let mut ranked = Vec::with_capacity(times.len() - 2);
    for index in 1..times.len() - 1 {
        let fraction = (times[index] - times[index - 1]) / (times[index + 1] - times[index - 1]);
        let mut score = 0.0_f64;
        for column in 0..states.ncols() {
            let scale = scales[column];
            let left = states[(index - 1, column)] / scale;
            let center = states[(index, column)] / scale;
            let right = states[(index + 1, column)] / scale;
            let linear_prediction = left * (1.0 - fraction) + right * fraction;
            score = score.max((center - linear_prediction).abs());
        }
        ranked.push((index, score));
    }

    ranked.sort_unstable_by(|(left_index, left_score), (right_index, right_score)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| left_index.cmp(right_index))
    });
    let mut indices = Vec::with_capacity(target_count);
    indices.push(0);
    indices.extend(
        ranked
            .into_iter()
            .take(interior_count)
            .map(|(index, _)| index),
    );
    indices.push(times.len() - 1);
    indices.sort_unstable();
    indices
}

fn gradient_indices(source_count: usize, states: &DMatrix<f64>, target_count: usize) -> Vec<usize> {
    if target_count == 2 {
        return vec![0, source_count - 1];
    }
    let scales = (0..states.ncols())
        .map(|column| {
            states
                .column(column)
                .iter()
                .fold(0.0_f64, |scale, value| scale.max(value.abs()))
                .max(f64::MIN_POSITIVE)
        })
        .collect::<Vec<_>>();
    let mut cumulative = Vec::with_capacity(source_count);
    cumulative.push(0.0);
    for row in 1..source_count {
        let mut squared_distance = 0.0;
        for (column, scale) in scales.iter().enumerate() {
            let delta = states[(row, column)] / scale - states[(row - 1, column)] / scale;
            squared_distance += delta * delta;
        }
        cumulative.push(cumulative[row - 1] + squared_distance.sqrt());
    }
    let total_distance = *cumulative.last().unwrap_or(&0.0);
    if total_distance == 0.0 || !total_distance.is_finite() {
        return uniform_indices(source_count, target_count);
    }

    let mut selected = Vec::with_capacity(target_count);
    selected.push(0);
    let mut lower_bound = 1;
    for slot in 1..target_count - 1 {
        let progress = total_distance * slot as f64 / (target_count - 1) as f64;
        let upper_bound = source_count - (target_count - slot);
        let mut candidate = lower_bound;
        while candidate < upper_bound && cumulative[candidate] < progress {
            candidate += 1;
        }
        if candidate > lower_bound
            && (cumulative[candidate - 1] - progress).abs()
                <= (cumulative[candidate] - progress).abs()
        {
            candidate -= 1;
        }
        selected.push(candidate);
        lower_bound = candidate + 1;
    }
    selected.push(source_count - 1);
    selected
}

#[derive(Debug, Clone, PartialEq)]
pub enum TrajectoryNormalizationError {
    SourceTooShort {
        rows: usize,
    },
    RowCountMismatch {
        times: usize,
        rows: usize,
    },
    EmptyStateDimension,
    TargetCountTooSmall {
        count: usize,
    },
    TimeNonFinite {
        index: usize,
    },
    TimesNotStrictlyOrdered {
        index: usize,
        previous: f64,
        current: f64,
    },
    StateValueNonFinite {
        index: usize,
    },
    Grid(SampleGridError),
    LinearInterpolation(LinearResampleError),
}

impl fmt::Display for TrajectoryNormalizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceTooShort { rows } => {
                write!(
                    formatter,
                    "source trajectory has {rows} rows; at least two are required"
                )
            }
            Self::RowCountMismatch { times, rows } => write!(
                formatter,
                "trajectory has {times} times but {rows} state rows",
            ),
            Self::EmptyStateDimension => formatter.write_str("trajectory has no state columns"),
            Self::TargetCountTooSmall { count } => {
                write!(formatter, "target count must be at least two, got {count}")
            }
            Self::TimeNonFinite { index } => {
                write!(formatter, "source time at index {index} is not finite")
            }
            Self::TimesNotStrictlyOrdered {
                index,
                previous,
                current,
            } => write!(
                formatter,
                "source times are not strictly monotone at index {index}: {previous} then {current}",
            ),
            Self::StateValueNonFinite { index } => {
                write!(
                    formatter,
                    "source state value at flat index {index} is not finite"
                )
            }
            Self::Grid(error) => write!(formatter, "invalid normalization grid: {error}"),
            Self::LinearInterpolation(error) => {
                write!(formatter, "trajectory interpolation failed: {error}")
            }
        }
    }
}

impl Error for TrajectoryNormalizationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Grid(error) => Some(error),
            Self::LinearInterpolation(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_adds_uniform_linear_samples_for_linear_data() {
        let times = vec![0.0, 0.4, 1.0];
        let states = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 1.8, 3.2, 3.0, 5.0]);
        let output = normalize_trajectory(&times, &states, 9, DownsamplePolicy::Curvature).unwrap();
        assert_eq!(
            output.operation(),
            NormalizationOperation::LinearInterpolation
        );
        assert_eq!(output.states().shape(), (9, 2));
        assert_eq!(output.times()[0], 0.0);
        assert_eq!(output.times()[8], 1.0);
        for (index, time) in output.times().iter().enumerate() {
            assert!((output.states()[(index, 0)] - (1.0 + 2.0 * time)).abs() < 1e-12);
            assert!((output.states()[(index, 1)] - (2.0 + 3.0 * time)).abs() < 1e-12);
        }
    }

    #[test]
    fn downsampling_uniform_and_curvature_preserve_endpoints_and_direction() {
        let times = vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let states =
            DMatrix::from_column_slice(9, 1, &[0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let uniform = normalize_trajectory(&times, &states, 3, DownsamplePolicy::Uniform).unwrap();
        assert_eq!(
            uniform.operation(),
            NormalizationOperation::UniformPointSelection
        );
        assert_eq!(uniform.times(), &[8.0, 4.0, 0.0]);

        let curved = normalize_trajectory(&times, &states, 3, DownsamplePolicy::Curvature).unwrap();
        assert_eq!(
            curved.operation(),
            NormalizationOperation::CurvaturePointSelection
        );
        assert_eq!(curved.times(), &[8.0, 6.0, 0.0]);
        assert_eq!(curved.states()[(1, 0)], 10.0);

        let gradient =
            normalize_trajectory(&times, &states, 3, DownsamplePolicy::GradientAware).unwrap();
        assert_eq!(
            gradient.operation(),
            NormalizationOperation::GradientAwarePointSelection
        );
        assert_eq!(gradient.times(), &[8.0, 6.0, 0.0]);
        assert_eq!(gradient.states()[(1, 0)], 10.0);
    }

    #[test]
    fn equal_count_is_explicitly_reported_without_interpolation() {
        let times = [0.0, 1.0];
        let states = DMatrix::from_row_slice(2, 1, &[1.0, 2.0]);
        let output = normalize_trajectory(&times, &states, 2, DownsamplePolicy::Curvature).unwrap();
        assert_eq!(output.operation(), NormalizationOperation::Unchanged);
        assert_eq!(output.states(), &states);
    }

    #[test]
    fn normalization_rejects_malformed_and_non_finite_trajectories() {
        let states = DMatrix::from_row_slice(2, 1, &[1.0, 2.0]);
        assert!(matches!(
            normalize_trajectory(
                &[0.0],
                &DMatrix::from_element(1, 1, 1.0),
                2,
                DownsamplePolicy::Uniform
            ),
            Err(TrajectoryNormalizationError::SourceTooShort { .. })
        ));
        assert!(matches!(
            normalize_trajectory(&[0.0, 1.0], &states, 1, DownsamplePolicy::Uniform),
            Err(TrajectoryNormalizationError::TargetCountTooSmall { .. })
        ));
        assert!(matches!(
            normalize_trajectory(
                &[0.0, 1.0],
                &DMatrix::from_element(3, 1, 1.0),
                3,
                DownsamplePolicy::Uniform
            ),
            Err(TrajectoryNormalizationError::RowCountMismatch { .. })
        ));
        assert!(matches!(
            normalize_trajectory(
                &[0.0, 1.0],
                &DMatrix::zeros(2, 0),
                3,
                DownsamplePolicy::Uniform
            ),
            Err(TrajectoryNormalizationError::EmptyStateDimension)
        ));
        assert!(matches!(
            normalize_trajectory(&[0.0, 0.0], &states, 3, DownsamplePolicy::Uniform),
            Err(TrajectoryNormalizationError::TimesNotStrictlyOrdered { .. })
        ));
        assert!(matches!(
            normalize_trajectory(
                &[0.0, 1.0],
                &DMatrix::from_row_slice(2, 1, &[1.0, f64::NAN]),
                3,
                DownsamplePolicy::Uniform
            ),
            Err(TrajectoryNormalizationError::StateValueNonFinite { .. })
        ));
    }
}

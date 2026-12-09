//! Python API for explicit post-solve trajectory normalization.

use nalgebra::DMatrix;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use rustedscithe_core::numerical::interpolation::trajectory_normalization::{
    DownsamplePolicy, NormalizationOperation, NormalizedTrajectory,
    normalize_trajectory as normalize_native,
};

use crate::errors::InvalidConfigurationError;

/// Owned normalized trajectory with its selected interpolation/reduction mode.
#[pyclass(name = "TrajectoryNormalizationResult", module = "rustedscithe")]
pub struct PyTrajectoryNormalizationResult {
    inner: NormalizedTrajectory,
}

#[pymethods]
impl PyTrajectoryNormalizationResult {
    /// Name the operation used to reach the requested point count.
    #[getter]
    fn operation(&self) -> &'static str {
        match self.inner.operation() {
            NormalizationOperation::Unchanged => "unchanged",
            NormalizationOperation::LinearInterpolation => "linear_interpolation",
            NormalizationOperation::UniformPointSelection => "uniform_point_selection",
            NormalizationOperation::CurvaturePointSelection => "curvature_point_selection",
            NormalizationOperation::GradientAwarePointSelection => "gradient_aware_point_selection",
        }
    }

    /// Return normalized independent-variable coordinates.
    fn times(&self) -> Vec<f64> {
        self.inner.times().to_vec()
    }

    /// Return one state vector per normalized coordinate.
    fn states(&self) -> Vec<Vec<f64>> {
        (0..self.inner.states().nrows())
            .map(|row| self.inner.states().row(row).iter().copied().collect())
            .collect()
    }

    /// Return normalized coordinates as a NumPy vector.
    fn times_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        crate::numpy_support::vector(py, self.inner.times())
    }

    /// Return normalized states as a row-major NumPy matrix.
    fn states_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        crate::numpy_support::matrix(py, &self.states())
    }

    fn __repr__(&self) -> String {
        format!(
            "TrajectoryNormalizationResult(points={}, states={}, operation='{}')",
            self.inner.times().len(),
            self.inner.states().ncols(),
            self.operation(),
        )
    }
}

#[pyfunction(name = "normalize_trajectory")]
#[pyo3(signature=(times, states, target_count, downsample="curvature"))]
pub fn normalize_trajectory_py(
    times: PyReadonlyArray1<'_, f64>,
    states: PyReadonlyArray2<'_, f64>,
    target_count: usize,
    downsample: &str,
) -> PyResult<PyTrajectoryNormalizationResult> {
    let times = times.as_array().iter().copied().collect::<Vec<_>>();
    let state_view = states.as_array();
    let rows = state_view.nrows();
    let columns = state_view.ncols();
    let mut row_major = Vec::with_capacity(rows.saturating_mul(columns));
    for row in 0..rows {
        for column in 0..columns {
            row_major.push(state_view[(row, column)]);
        }
    }
    let states = DMatrix::from_row_slice(rows, columns, &row_major);
    let policy = match downsample.trim().to_ascii_lowercase().as_str() {
        "uniform" => DownsamplePolicy::Uniform,
        "curvature" => DownsamplePolicy::Curvature,
        "gradient_aware" => DownsamplePolicy::GradientAware,
        other => {
            return Err(InvalidConfigurationError::new_err(format!(
                "downsample must be 'uniform', 'curvature', or 'gradient_aware', got '{other}'"
            )));
        }
    };
    let inner = normalize_native(&times, &states, target_count, policy)
        .map_err(|error| InvalidConfigurationError::new_err(error.to_string()))?;
    Ok(PyTrajectoryNormalizationResult { inner })
}

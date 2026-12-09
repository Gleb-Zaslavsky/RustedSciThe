//! Thin Python representations of the native IVP event contract.

use pyo3::prelude::*;

use rustedscithe_core::numerical::ivp_events::{
    IvpEventDefinition, IvpEventDirection, IvpEventOccurrence, IvpEventOptions,
};

use crate::errors::InvalidConfigurationError;
use crate::expr::PyExpr;

/// A scalar zero-crossing event attached to an IVP model.
#[pyclass(name = "IvpEvent", module = "rustedscithe")]
#[derive(Clone)]
pub struct PyIvpEvent {
    pub(crate) inner: IvpEventDefinition,
}

#[pymethods]
impl PyIvpEvent {
    /// Define a scalar event surface `expression == 0` over `(t, y, parameters)`.
    #[new]
    #[pyo3(signature=(id, expression, direction, terminal=false))]
    fn new(id: String, expression: PyExpr, direction: &str, terminal: bool) -> PyResult<Self> {
        if id.trim().is_empty() {
            return Err(InvalidConfigurationError::new_err(
                "event id must not be empty",
            ));
        }
        let direction = match direction.trim().to_ascii_lowercase().as_str() {
            "rising" => IvpEventDirection::Rising,
            "falling" => IvpEventDirection::Falling,
            "either" => IvpEventDirection::Either,
            _ => {
                return Err(InvalidConfigurationError::new_err(
                    "event direction must be 'rising', 'falling' or 'either'",
                ));
            }
        };
        Ok(Self {
            inner: IvpEventDefinition::new(id, expression.inner, direction, terminal),
        })
    }

    #[getter]
    /// Stable caller-defined event identifier.
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    /// Whether this event terminates integration when localized.
    fn terminal(&self) -> bool {
        self.inner.terminal
    }
}

/// Numerical limits for event localization and retained occurrences.
#[pyclass(name = "IvpEventOptions", module = "rustedscithe")]
#[derive(Clone)]
pub struct PyIvpEventOptions {
    pub(crate) inner: IvpEventOptions,
}

#[pymethods]
impl PyIvpEventOptions {
    /// Set event-time localization tolerance and bounded work/history limits.
    #[new]
    #[pyo3(signature=(time_tolerance, max_localization_iterations=64, max_occurrences=1024))]
    fn new(
        time_tolerance: f64,
        max_localization_iterations: usize,
        max_occurrences: usize,
    ) -> PyResult<Self> {
        let inner =
            IvpEventOptions::try_new(time_tolerance, max_localization_iterations, max_occurrences)
                .map_err(|error| InvalidConfigurationError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }
}

/// Localized event data copied from one solve attempt.
#[pyclass(name = "IvpEventOccurrence", module = "rustedscithe")]
#[derive(Clone)]
pub struct PyIvpEventOccurrence {
    inner: IvpEventOccurrence,
}

impl From<IvpEventOccurrence> for PyIvpEventOccurrence {
    fn from(inner: IvpEventOccurrence) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyIvpEventOccurrence {
    #[getter]
    /// Identifier from the corresponding `IvpEvent` definition.
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    /// Localized independent-variable coordinate.
    fn time(&self) -> f64 {
        self.inner.time
    }

    #[getter]
    /// State interpolated at the localized event coordinate.
    fn state(&self) -> Vec<f64> {
        self.inner.state.clone()
    }

    #[getter]
    /// Whether this occurrence stopped the solver.
    fn terminal(&self) -> bool {
        self.inner.terminal
    }
}

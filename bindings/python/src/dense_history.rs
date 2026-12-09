use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustedscithe_core::numerical::interpolation::nordsieck_dense_history::NordsieckDenseHistory;

pub(crate) fn history_info<'py>(
    py: Python<'py>,
    history: Option<&NordsieckDenseHistory>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let Some(history) = history else {
        result.set_item("configured", false)?;
        result.set_item("max_bytes", py.None())?;
        result.set_item("retained_bytes", py.None())?;
        result.set_item("retained_interval", py.None())?;
        result.set_item("evicted_segments", py.None())?;
        result.set_item("recording_stopped", py.None())?;
        result.set_item("allocation_failed", py.None())?;
        result.set_item("covers_solve_interval", py.None())?;
        return Ok(result);
    };

    result.set_item("configured", true)?;
    result.set_item("max_bytes", history.max_bytes())?;
    result.set_item("retained_bytes", history.retained_bytes())?;
    result.set_item("retained_interval", history.retained_interval())?;
    result.set_item("evicted_segments", history.evicted_segments())?;
    result.set_item("recording_stopped", history.recording_stopped())?;
    result.set_item("allocation_failed", history.allocation_failed())?;
    result.set_item("covers_solve_interval", history.covers_solve_interval())?;
    Ok(result)
}

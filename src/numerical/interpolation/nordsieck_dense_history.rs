//! Opt-in, byte-bounded retention of accepted Nordsieck dense-output segments.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroUsize;

use nalgebra::DMatrix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolynomialForm {
    BdfProduct,
    Nordsieck,
}

/// Explicit opt-in history retention budget. A finite positive byte budget is
/// required so enabling native post-solve queries cannot grow memory unbounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseHistoryConfig {
    max_bytes: NonZeroUsize,
}

impl DenseHistoryConfig {
    pub fn new(max_bytes: usize) -> Result<Self, DenseHistoryError> {
        Ok(Self {
            max_bytes: NonZeroUsize::new(max_bytes).ok_or(DenseHistoryError::ZeroByteBudget)?,
        })
    }

    pub fn max_bytes(self) -> usize {
        self.max_bytes.get()
    }
}

#[derive(Debug, Clone, PartialEq)]
struct DenseSegment {
    valid_start: f64,
    valid_end: f64,
    expansion_end: f64,
    scale: f64,
    order: usize,
    dimension: usize,
    form: PolynomialForm,
    coefficients: Vec<f64>,
}

impl DenseSegment {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.coefficients.capacity() * std::mem::size_of::<f64>()
    }

    fn contains(&self, time: f64) -> bool {
        time >= self.valid_start.min(self.valid_end) && time <= self.valid_start.max(self.valid_end)
    }

    fn evaluate_into(&self, time: f64, output: &mut [f64]) {
        match self.form {
            PolynomialForm::BdfProduct => {
                for (component, value) in output.iter_mut().enumerate() {
                    *value = self.coefficients[component];
                }
                let mut product = 1.0;
                for index in 0..self.order {
                    let shift = self.expansion_end - self.scale * index as f64;
                    let denominator = self.scale * (index + 1) as f64;
                    product *= (time - shift) / denominator;
                    for (component, value) in output.iter_mut().enumerate() {
                        *value +=
                            self.coefficients[(index + 1) * self.dimension + component] * product;
                    }
                }
            }
            PolynomialForm::Nordsieck => {
                let offset = (time - self.expansion_end) / self.scale;
                let last = self.order * self.dimension;
                output.copy_from_slice(&self.coefficients[last..last + self.dimension]);
                for derivative_order in (0..self.order).rev() {
                    let base = derivative_order * self.dimension;
                    for (value, coefficient) in output
                        .iter_mut()
                        .zip(&self.coefficients[base..base + self.dimension])
                    {
                        *value = *value * offset + coefficient;
                    }
                }
            }
        }
    }
}

/// A bounded rolling history of accepted native dense-output polynomials.
/// Disabled solvers do not construct this value or copy accepted-step data.
#[derive(Debug, Clone, PartialEq)]
pub struct NordsieckDenseHistory {
    solve_start: f64,
    solve_end: f64,
    dimension: usize,
    max_bytes: usize,
    retained_bytes: usize,
    evicted_segments: usize,
    recording_stopped: bool,
    allocation_failed: bool,
    segments: VecDeque<DenseSegment>,
}

impl NordsieckDenseHistory {
    pub fn new(
        solve_start: f64,
        solve_end: f64,
        dimension: usize,
        config: DenseHistoryConfig,
    ) -> Result<Self, DenseHistoryError> {
        if !solve_start.is_finite() || !solve_end.is_finite() || solve_start == solve_end {
            return Err(DenseHistoryError::InvalidSolveInterval {
                start: solve_start,
                end: solve_end,
            });
        }
        if dimension == 0 {
            return Err(DenseHistoryError::EmptyStateDimension);
        }
        Ok(Self {
            solve_start,
            solve_end,
            dimension,
            max_bytes: config.max_bytes(),
            retained_bytes: 0,
            evicted_segments: 0,
            recording_stopped: false,
            allocation_failed: false,
            segments: VecDeque::new(),
        })
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub fn evicted_segments(&self) -> usize {
        self.evicted_segments
    }

    pub fn allocation_failed(&self) -> bool {
        self.allocation_failed
    }

    pub fn recording_stopped(&self) -> bool {
        self.recording_stopped
    }

    pub fn retained_interval(&self) -> Option<(f64, f64)> {
        Some((
            self.segments.front()?.valid_start,
            self.segments.back()?.valid_end,
        ))
    }

    pub fn covers_solve_interval(&self) -> bool {
        if self.recording_stopped || self.allocation_failed {
            return false;
        }
        let Some((start, end)) = self.retained_interval() else {
            return false;
        };
        start == self.solve_start && end == self.solve_end
    }

    /// Record the BDF accepted-step product-form interpolant. This performs
    /// work only when the caller has explicitly enabled history retention.
    pub fn record_bdf_step(
        &mut self,
        interval: (f64, f64),
        expansion_end: f64,
        scale: f64,
        order: usize,
        differences: &DMatrix<f64>,
    ) {
        if self.recording_stopped || !self.valid_metadata(interval, expansion_end, scale, order) {
            return;
        }
        let Some(count) = order
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(self.dimension))
        else {
            self.allocation_failed = true;
            self.recording_stopped = true;
            return;
        };
        if differences.nrows() < order + 1 || differences.ncols() != self.dimension {
            self.recording_stopped = true;
            return;
        }
        let Some(mut coefficients) = self.allocate_coefficients(count) else {
            return;
        };
        for row in 0..=order {
            for column in 0..self.dimension {
                coefficients.push(differences[(row, column)]);
            }
        }
        self.push_segment(DenseSegment {
            valid_start: interval.0,
            valid_end: interval.1,
            expansion_end,
            scale,
            order,
            dimension: self.dimension,
            form: PolynomialForm::BdfProduct,
            coefficients,
        });
    }

    /// Record an accepted LSODE Nordsieck segment. Coefficients must contain
    /// rows `0..=order`, each with `dimension` values, in order-major layout.
    pub fn record_nordsieck_step(
        &mut self,
        interval: (f64, f64),
        expansion_end: f64,
        scale: f64,
        order: usize,
        coefficients: &[f64],
    ) {
        if self.recording_stopped || !self.valid_metadata(interval, expansion_end, scale, order) {
            return;
        }
        let Some(count) = order
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(self.dimension))
        else {
            self.allocation_failed = true;
            self.recording_stopped = true;
            return;
        };
        if coefficients.len() < count {
            return;
        }
        let Some(mut owned) = self.allocate_coefficients(count) else {
            return;
        };
        owned.extend_from_slice(&coefficients[..count]);
        self.push_segment(DenseSegment {
            valid_start: interval.0,
            valid_end: interval.1,
            expansion_end,
            scale,
            order,
            dimension: self.dimension,
            form: PolynomialForm::Nordsieck,
            coefficients: owned,
        });
    }

    /// Restrict the most recently accepted segment after a terminal event.
    pub fn truncate_last_segment(&mut self, end: f64) {
        let Some(last) = self.segments.back_mut() else {
            return;
        };
        if last.contains(end) {
            last.valid_end = end;
        }
    }

    /// Evaluate strictly ordered times from the retained native polynomial
    /// history. Queries outside the retained interval return a typed error.
    pub fn sample_at(&self, times: &[f64]) -> Result<DMatrix<f64>, DenseHistoryError> {
        if times.is_empty() {
            return Err(DenseHistoryError::EmptyQuery);
        }
        let (retained_start, retained_end) = self
            .retained_interval()
            .ok_or(DenseHistoryError::NoRetainedSegments)?;
        let forward = retained_end > retained_start;
        for (index, &time) in times.iter().enumerate() {
            if !time.is_finite() {
                return Err(DenseHistoryError::QueryTimeNonFinite { index });
            }
            if index > 0 {
                let ordered = if forward {
                    time > times[index - 1]
                } else {
                    time < times[index - 1]
                };
                if !ordered {
                    return Err(DenseHistoryError::QueryTimesNotStrictlyOrdered { index });
                }
            }
            if (forward && (time < retained_start || time > retained_end))
                || (!forward && (time > retained_start || time < retained_end))
            {
                return Err(DenseHistoryError::TimeNotRetained {
                    time,
                    retained_start,
                    retained_end,
                });
            }
        }

        let value_count = times
            .len()
            .checked_mul(self.dimension)
            .ok_or(DenseHistoryError::OutputSizeOverflow)?;
        let mut values = Vec::new();
        values.try_reserve_exact(value_count).map_err(|_| {
            DenseHistoryError::OutputAllocationFailed {
                values: value_count,
            }
        })?;
        let mut output = vec![0.0; self.dimension];
        let mut segment_index = 0;
        for &time in times {
            while segment_index + 1 < self.segments.len()
                && !self.segments[segment_index].contains(time)
            {
                segment_index += 1;
            }
            let segment = self
                .segments
                .get(segment_index)
                .filter(|segment| segment.contains(time))
                .ok_or(DenseHistoryError::TimeNotRetained {
                    time,
                    retained_start,
                    retained_end,
                })?;
            segment.evaluate_into(time, &mut output);
            values.extend_from_slice(&output);
        }
        Ok(DMatrix::from_row_slice(
            times.len(),
            self.dimension,
            &values,
        ))
    }

    fn valid_metadata(
        &self,
        interval: (f64, f64),
        expansion_end: f64,
        scale: f64,
        order: usize,
    ) -> bool {
        interval.0.is_finite()
            && interval.1.is_finite()
            && interval.0 != interval.1
            && expansion_end.is_finite()
            && scale.is_finite()
            && scale != 0.0
            && order > 0
    }

    fn allocate_coefficients(&mut self, count: usize) -> Option<Vec<f64>> {
        let payload_bytes = count.checked_mul(std::mem::size_of::<f64>());
        let segment_bytes =
            payload_bytes.and_then(|bytes| bytes.checked_add(std::mem::size_of::<DenseSegment>()));
        if segment_bytes.is_none_or(|bytes| bytes > self.max_bytes) {
            self.recording_stopped = true;
            return None;
        }
        let mut coefficients = Vec::new();
        if coefficients.try_reserve_exact(count).is_err() {
            self.allocation_failed = true;
            self.recording_stopped = true;
            return None;
        }
        Some(coefficients)
    }

    fn push_segment(&mut self, segment: DenseSegment) {
        let bytes = segment.bytes();
        if bytes > self.max_bytes {
            self.recording_stopped = true;
            return;
        }
        while self
            .retained_bytes
            .checked_add(bytes)
            .is_none_or(|needed| needed > self.max_bytes)
        {
            let Some(evicted) = self.segments.pop_front() else {
                self.recording_stopped = true;
                return;
            };
            self.retained_bytes -= evicted.bytes();
            self.evicted_segments += 1;
        }
        if self.segments.try_reserve(1).is_err() {
            self.allocation_failed = true;
            self.recording_stopped = true;
            return;
        }
        self.retained_bytes += bytes;
        self.segments.push_back(segment);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DenseHistoryError {
    InvalidSolveInterval {
        start: f64,
        end: f64,
    },
    EmptyStateDimension,
    ZeroByteBudget,
    NoRetainedSegments,
    EmptyQuery,
    QueryTimeNonFinite {
        index: usize,
    },
    QueryTimesNotStrictlyOrdered {
        index: usize,
    },
    TimeNotRetained {
        time: f64,
        retained_start: f64,
        retained_end: f64,
    },
    OutputSizeOverflow,
    OutputAllocationFailed {
        values: usize,
    },
}

impl fmt::Display for DenseHistoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSolveInterval { start, end } => {
                write!(
                    formatter,
                    "dense history interval must be finite and non-empty, got [{start}, {end}]"
                )
            }
            Self::EmptyStateDimension => {
                formatter.write_str("dense history requires at least one state")
            }
            Self::ZeroByteBudget => {
                formatter.write_str("dense history byte budget must be positive")
            }
            Self::NoRetainedSegments => {
                formatter.write_str("no native dense-output segments were retained")
            }
            Self::EmptyQuery => {
                formatter.write_str("dense history query must contain at least one time")
            }
            Self::QueryTimeNonFinite { index } => {
                write!(formatter, "query time at index {index} is not finite")
            }
            Self::QueryTimesNotStrictlyOrdered { index } => write!(
                formatter,
                "query times are not strictly ordered at index {index}"
            ),
            Self::TimeNotRetained {
                time,
                retained_start,
                retained_end,
            } => write!(
                formatter,
                "time {time} is outside retained dense-history interval [{retained_start}, {retained_end}]"
            ),
            Self::OutputSizeOverflow => formatter.write_str("dense history output size overflowed"),
            Self::OutputAllocationFailed { values } => write!(
                formatter,
                "could not allocate {values} dense history output values"
            ),
        }
    }
}

impl std::error::Error for DenseHistoryError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_nordsieck_history_answers_queries_after_solve() {
        let mut history =
            NordsieckDenseHistory::new(0.0, 1.0, 1, DenseHistoryConfig::new(4096).unwrap())
                .unwrap();
        // y(t) = 1 + 2t + 3t^2 on two contiguous intervals.
        history.record_nordsieck_step((0.0, 0.5), 0.5, 0.5, 2, &[2.75, 2.5, 0.75]);
        history.record_nordsieck_step((0.5, 1.0), 1.0, 0.5, 2, &[6.0, 4.0, 0.75]);
        let values = history.sample_at(&[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap();
        for (row, time) in [0.0_f64, 0.25, 0.5, 0.75, 1.0].into_iter().enumerate() {
            assert!((values[(row, 0)] - (1.0 + 2.0 * time + 3.0 * time * time)).abs() < 1e-12);
        }
        assert!(history.covers_solve_interval());
    }

    #[test]
    fn byte_budget_evicts_old_segments_and_reports_query_range() {
        let one_segment_bytes =
            std::mem::size_of::<DenseSegment>() + 3 * std::mem::size_of::<f64>();
        let mut history = NordsieckDenseHistory::new(
            0.0,
            1.0,
            1,
            DenseHistoryConfig::new(one_segment_bytes).unwrap(),
        )
        .unwrap();
        let coefficients = [1.0, 2.0, 0.0];
        history.record_nordsieck_step((0.0, 0.5), 0.5, 0.5, 2, &coefficients);
        history.record_nordsieck_step((0.5, 1.0), 1.0, 0.5, 2, &coefficients);
        assert_eq!(history.evicted_segments(), 1);
        assert_eq!(history.retained_interval(), Some((0.5, 1.0)));
        assert!(!history.covers_solve_interval());
        assert!(matches!(
            history.sample_at(&[0.25]),
            Err(DenseHistoryError::TimeNotRetained { .. })
        ));
    }

    #[test]
    fn bdf_history_uses_the_native_product_form() {
        let mut history =
            NordsieckDenseHistory::new(0.0, 1.0, 1, DenseHistoryConfig::new(4096).unwrap())
                .unwrap();
        let d = DMatrix::from_column_slice(2, 1, &[1.0, 0.5]);
        history.record_bdf_step((0.0, 1.0), 1.0, 1.0, 1, &d);
        let values = history.sample_at(&[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(values.column(0).as_slice(), &[0.5, 0.75, 1.0]);
    }
}

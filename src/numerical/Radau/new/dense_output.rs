//! Cubic Radau continuous-output interpolation.
//!
//! A segment owns the state at the beginning of an accepted step and the
//! three cubic coefficients produced by the collocation step.  Keeping the
//! segment self-contained makes output evaluation independent from the
//! mutable Newton workspace and prevents a later retry from changing an
//! already accepted trajectory.

use super::error::RadauError;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RadauDenseOutputSegment {
    t_old: f64,
    h: f64,
    y_old: Vec<f64>,
    q: Vec<f64>,
}

impl RadauDenseOutputSegment {
    pub(crate) fn new(
        t_old: f64,
        h: f64,
        y_old: Vec<f64>,
        q: Vec<f64>,
    ) -> Result<Self, RadauError> {
        let dimension = y_old.len();
        if dimension == 0
            || !t_old.is_finite()
            || !h.is_finite()
            || h == 0.0
            || q.len() != dimension.saturating_mul(3)
            || y_old.iter().any(|value| !value.is_finite())
            || q.iter().any(|value| !value.is_finite())
        {
            return Err(RadauError::InvalidDenseOutput);
        }
        Ok(Self { t_old, h, y_old, q })
    }

    pub(crate) fn interval(&self) -> (f64, f64) {
        (self.t_old, self.t_old + self.h)
    }

    pub(crate) fn truncate_to(&mut self, t: f64) -> Result<(), RadauError> {
        let (start, end) = self.interval();
        let lo = start.min(end);
        let hi = start.max(end);
        if !t.is_finite() || t < lo || t > hi {
            return Err(RadauError::OutputTimeOutsideInterval { t });
        }
        let new_h = t - self.t_old;
        if new_h == 0.0 {
            return Err(RadauError::InvalidDenseOutput);
        }
        let ratio = new_h / self.h;
        let dimension = self.dimension();
        for index in 0..dimension {
            self.q[index] *= ratio;
            self.q[dimension + index] *= ratio * ratio;
            self.q[2 * dimension + index] *= ratio * ratio * ratio;
        }
        self.h = new_h;
        Ok(())
    }

    pub(crate) fn dimension(&self) -> usize {
        self.y_old.len()
    }

    pub(crate) fn evaluate_into(&self, t: f64, output: &mut [f64]) -> Result<(), RadauError> {
        Self::evaluate_coefficients_into(self.t_old, self.h, &self.y_old, &self.q, t, output)
    }

    pub(crate) fn evaluate_coefficients_into(
        t_old: f64,
        h: f64,
        y_old: &[f64],
        q: &[f64],
        t: f64,
        output: &mut [f64],
    ) -> Result<(), RadauError> {
        let dimension = y_old.len();
        if dimension == 0 || q.len() != dimension.saturating_mul(3) {
            return Err(RadauError::InvalidDenseOutput);
        }
        if output.len() != dimension {
            return Err(RadauError::ShapeMismatch {
                stage: super::error::RadauStage::Output,
                expected: dimension,
                actual: output.len(),
            });
        }
        if !t_old.is_finite() || !h.is_finite() || h == 0.0 {
            return Err(RadauError::InvalidDenseOutput);
        }
        let start = t_old;
        let end = t_old + h;
        let lo = start.min(end);
        let hi = start.max(end);
        if !t.is_finite() || t < lo || t > hi {
            return Err(RadauError::OutputTimeOutsideInterval { t });
        }
        let x = (t - t_old) / h;
        let x2 = x * x;
        let x3 = x2 * x;
        for (index, value) in output.iter_mut().enumerate() {
            *value = y_old[index]
                + q[index] * x
                + q[dimension + index] * x2
                + q[2 * dimension + index] * x3;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RadauDenseOutputHistory {
    dimension: usize,
    segments: Vec<RadauDenseOutputSegment>,
}

impl RadauDenseOutputHistory {
    pub(crate) fn new(dimension: usize) -> Self {
        Self {
            dimension,
            segments: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, segment: RadauDenseOutputSegment) -> Result<(), RadauError> {
        if segment.dimension() != self.dimension {
            return Err(RadauError::ShapeMismatch {
                stage: super::error::RadauStage::Output,
                expected: self.dimension,
                actual: segment.dimension(),
            });
        }
        self.segments.push(segment);
        Ok(())
    }

    pub(crate) fn segments(&self) -> &[RadauDenseOutputSegment] {
        &self.segments
    }

    pub(crate) fn truncate_after(&mut self, t: f64) -> Result<(), RadauError> {
        let Some(index) = self.segments.iter().position(|segment| {
            let (start, end) = segment.interval();
            t >= start.min(end) && t <= start.max(end)
        }) else {
            return Err(RadauError::OutputTimeOutsideInterval { t });
        };
        if self.segments[index].interval().0 == t {
            self.segments.truncate(index);
            return Ok(());
        }
        self.segments.truncate(index + 1);
        let last = self
            .segments
            .last_mut()
            .ok_or(RadauError::InvalidDenseOutput)?;
        if last.interval().1 != t {
            last.truncate_to(t)?;
        }
        Ok(())
    }

    pub(crate) fn evaluate_into(&self, t: f64, output: &mut [f64]) -> Result<(), RadauError> {
        if output.len() != self.dimension {
            return Err(RadauError::ShapeMismatch {
                stage: super::error::RadauStage::Output,
                expected: self.dimension,
                actual: output.len(),
            });
        }
        let segment = self
            .segments
            .iter()
            .find(|segment| {
                let (start, end) = segment.interval();
                t >= start.min(end) && t <= start.max(end)
            })
            .ok_or(RadauError::OutputTimeOutsideInterval { t })?;
        segment.evaluate_into(t, output)
    }

    pub(crate) fn sample(&self, times: &[f64]) -> Result<Vec<f64>, RadauError> {
        let mut values = vec![0.0; times.len().saturating_mul(self.dimension)];
        for (row, &time) in times.iter().enumerate() {
            self.evaluate_into(
                time,
                &mut values[row * self.dimension..(row + 1) * self.dimension],
            )?;
        }
        Ok(values)
    }
}

#[cfg(test)]
mod truncation_tests {
    use super::{RadauDenseOutputHistory, RadauDenseOutputSegment};

    fn segment(t_old: f64, h: f64) -> RadauDenseOutputSegment {
        RadauDenseOutputSegment::new(t_old, h, vec![1.0], vec![2.0, -0.5, 0.25]).unwrap()
    }

    #[test]
    fn truncating_segment_preserves_polynomial_values_before_root() {
        let mut original = segment(0.0, 1.0);
        let mut truncated = original.clone();
        truncated.truncate_to(0.4).unwrap();
        for time in [0.0, 0.1, 0.25, 0.4] {
            let mut expected = [0.0];
            let mut actual = [0.0];
            original.evaluate_into(time, &mut expected).unwrap();
            truncated.evaluate_into(time, &mut actual).unwrap();
            assert!((expected[0] - actual[0]).abs() < 1e-14);
        }
        assert_eq!(truncated.interval(), (0.0, 0.4));
    }

    #[test]
    fn history_truncates_in_reverse_integration_order() {
        let mut history = RadauDenseOutputHistory::new(1);
        history.push(segment(1.0, -0.5)).unwrap();
        history.push(segment(0.5, -0.5)).unwrap();
        history.truncate_after(0.8).unwrap();
        assert_eq!(history.segments().len(), 1);
        assert_eq!(history.segments()[0].interval(), (1.0, 0.8));
    }
}

//! Shared, solver-independent constraints for IVP state vectors.

use std::error::Error;
use std::fmt;

/// Per-component hard state limits. `None` means that side is unbounded.
#[derive(Debug, Clone, PartialEq)]
pub struct IvpStateBounds {
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
}

/// Invalid bounds configuration, rejected before numerical callbacks run.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum IvpStateBoundsConfigError {
    #[error("lower and upper bounds must have the same non-zero dimension")]
    DimensionMismatch { lower: usize, upper: usize },
    #[error("state bound at component {component} must be finite")]
    NonFiniteBound { component: usize },
    #[error("lower bound exceeds upper bound at component {component}")]
    ReversedBounds { component: usize },
}

/// First state component found outside its configured hard interval.
///
/// Equality compares IEEE-754 bit patterns so the diagnostic remains usable
/// inside typed solver errors without weakening their `Eq` contract.
#[derive(Debug, Clone, Copy)]
pub struct IvpStateBoundViolation {
    time: f64,
    component: usize,
    value: f64,
    lower: Option<f64>,
    upper: Option<f64>,
}

impl IvpStateBounds {
    pub fn try_new(
        lower: Vec<Option<f64>>,
        upper: Vec<Option<f64>>,
    ) -> Result<Self, IvpStateBoundsConfigError> {
        if lower.is_empty() || lower.len() != upper.len() {
            return Err(IvpStateBoundsConfigError::DimensionMismatch {
                lower: lower.len(),
                upper: upper.len(),
            });
        }
        for component in 0..lower.len() {
            let lo = lower[component];
            let hi = upper[component];
            if lo.is_some_and(|value| !value.is_finite())
                || hi.is_some_and(|value| !value.is_finite())
            {
                return Err(IvpStateBoundsConfigError::NonFiniteBound { component });
            }
            if matches!((lo, hi), (Some(lo), Some(hi)) if lo > hi) {
                return Err(IvpStateBoundsConfigError::ReversedBounds { component });
            }
        }
        Ok(Self { lower, upper })
    }

    pub fn dimension(&self) -> usize {
        self.lower.len()
    }

    /// True when neither side constrains any component.
    pub fn is_unbounded(&self) -> bool {
        self.lower.iter().all(Option::is_none) && self.upper.iter().all(Option::is_none)
    }

    pub(crate) fn is_on_boundary(&self, state: &[f64]) -> bool {
        state.iter().enumerate().any(|(component, &value)| {
            self.lower[component] == Some(value) || self.upper[component] == Some(value)
        })
    }

    pub fn validate_dimension(&self, dimension: usize) -> Result<(), IvpStateBoundsConfigError> {
        if self.dimension() != dimension {
            return Err(IvpStateBoundsConfigError::DimensionMismatch {
                lower: self.dimension(),
                upper: dimension,
            });
        }
        Ok(())
    }

    /// Return the first violation without allocating or modifying the state.
    pub(crate) fn violation(&self, time: f64, state: &[f64]) -> Option<IvpStateBoundViolation> {
        state.iter().enumerate().find_map(|(component, &value)| {
            let lower = self.lower[component];
            let upper = self.upper[component];
            let outside = !value.is_finite()
                || lower.is_some_and(|bound| value < bound)
                || upper.is_some_and(|bound| value > bound);
            outside.then_some(IvpStateBoundViolation {
                time,
                component,
                value,
                lower,
                upper,
            })
        })
    }
}

impl IvpStateBoundViolation {
    pub fn time(self) -> f64 {
        self.time
    }

    pub fn component(self) -> usize {
        self.component
    }

    pub fn value(self) -> f64 {
        self.value
    }

    pub fn lower(self) -> Option<f64> {
        self.lower
    }

    pub fn upper(self) -> Option<f64> {
        self.upper
    }

    /// Estimate a shorter retry step from the linear path between the accepted
    /// state and a rejected trial. This estimate is not the event occurrence:
    /// the event monitor determines that from the next accepted native segment
    /// and its interpolation policy. No state is projected and no callback is
    /// evaluated here.
    pub(crate) fn estimate_linear_boundary_hit_offset(
        self,
        start_time: f64,
        start_state: &[f64],
    ) -> Option<f64> {
        let trial_time = self.time;
        let component = self.component;
        let start_value = *start_state.get(component)?;
        let boundary = if self.upper.is_some_and(|upper| self.value > upper) {
            self.upper?
        } else if self.lower.is_some_and(|lower| self.value < lower) {
            self.lower?
        } else {
            return None;
        };
        let state_delta = self.value - start_value;
        let time_delta = trial_time - start_time;
        if !start_time.is_finite()
            || !start_value.is_finite()
            || !boundary.is_finite()
            || !state_delta.is_finite()
            || !time_delta.is_finite()
            || state_delta == 0.0
            || time_delta == 0.0
        {
            return None;
        }
        let fraction = (boundary - start_value) / state_delta;
        if !fraction.is_finite() || !(0.0..1.0).contains(&fraction) {
            return None;
        }
        // Keep the retry relative to the accepted point. If converting the
        // offset back to an absolute time rounds to the rejected endpoint,
        // retreat by one representable time value so the retry is genuinely
        // interior and cannot re-evaluate RHS beyond a strict bound.
        let mut hit_offset = time_delta * fraction;
        let mut hit_time = start_time + hit_offset;
        let hit_is_interior = |time: f64| {
            if time_delta > 0.0 {
                time > start_time && time < trial_time
            } else {
                time < start_time && time > trial_time
            }
        };
        if !hit_is_interior(hit_time) {
            hit_time = if time_delta > 0.0 {
                trial_time.next_down()
            } else {
                trial_time.next_up()
            };
            hit_offset = hit_time - start_time;
        }
        if !hit_offset.is_finite() || hit_offset == 0.0 || !hit_is_interior(hit_time) {
            return None;
        }
        Some(hit_offset)
    }
}

impl PartialEq for IvpStateBoundViolation {
    fn eq(&self, other: &Self) -> bool {
        self.time.to_bits() == other.time.to_bits()
            && self.component == other.component
            && self.value.to_bits() == other.value.to_bits()
            && option_f64_bits_eq(self.lower, other.lower)
            && option_f64_bits_eq(self.upper, other.upper)
    }
}

impl Eq for IvpStateBoundViolation {}

fn option_f64_bits_eq(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

impl fmt::Display for IvpStateBoundViolation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "IVP state component {}={} at t={} is outside [{:?}, {:?}]",
            self.component, self.value, self.time, self.lower, self.upper
        )
    }
}

impl Error for IvpStateBoundViolation {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_validate_configuration_and_report_first_violation() {
        let bounds =
            IvpStateBounds::try_new(vec![Some(0.0), None], vec![Some(2.0), Some(4.0)]).unwrap();
        bounds.validate_dimension(2).unwrap();
        assert!(bounds.violation(0.5, &[1.0, 4.0]).is_none());
        let violation = bounds.violation(0.5, &[1.0, 4.1]).unwrap();
        assert_eq!(violation.component(), 1);
        assert_eq!(violation.value(), 4.1);
        assert_eq!(violation.upper(), Some(4.0));
        assert!(matches!(
            bounds.validate_dimension(1),
            Err(IvpStateBoundsConfigError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn bounds_reject_nonfinite_and_reversed_limits() {
        assert!(matches!(
            IvpStateBounds::try_new(vec![Some(f64::NEG_INFINITY)], vec![None]),
            Err(IvpStateBoundsConfigError::NonFiniteBound { component: 0 })
        ));
        assert!(matches!(
            IvpStateBounds::try_new(vec![Some(2.0)], vec![Some(1.0)]),
            Err(IvpStateBoundsConfigError::ReversedBounds { component: 0 })
        ));
    }

    #[test]
    fn all_unbounded_components_are_recognized_as_a_noop_policy() {
        let bounds = IvpStateBounds::try_new(vec![None, None], vec![None, None]).unwrap();
        assert!(bounds.is_unbounded());

        let bounded = IvpStateBounds::try_new(vec![Some(0.0)], vec![None]).unwrap();
        assert!(!bounded.is_unbounded());
    }

    #[test]
    fn boundary_retry_offset_survives_large_absolute_time_origin() {
        let bounds = IvpStateBounds::try_new(vec![Some(0.0)], vec![Some(1.0)]).unwrap();
        let violation = bounds.violation(1003.6, &[1.000000000000006]).unwrap();
        let offset = violation
            .estimate_linear_boundary_hit_offset(1003.2, &[0.9])
            .expect("interior boundary fraction should remain representable as a step offset");
        assert!(offset > 0.0);
        assert!(offset < 0.4);
        assert!(1003.2 + offset < violation.time());
    }
}
